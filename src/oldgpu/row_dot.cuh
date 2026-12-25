// src/oldgpu/row_dot.cuh - how a kernel reads and decodes a weight row for its dot products (row_tile.cuh).
//
// The 32 lanes of backend/common/expert_math.hpp are held four to a thread: eight threads own a row, a warp four rows.
// A thread reads its four neighbours in one access and issues the reads of kSpan elements before it waits for the
// first.  Weight rounding, lane order and reduction order are those of the contract, so the bits are too.
#pragma once

#include "backend/common/lowbit_decode.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::oldgpu::row {

using backend::QuantFormat;

constexpr int kRowThreads = 8;   ///< threads of a row
constexpr int kSpan = 256;       ///< elements read ahead
constexpr int kLongSpan = 1024;  ///< the same with one lane to a thread, which has the registers for it

#define ROW_FN __device__ __forceinline__

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
constexpr bool kBeforeSm70 = true;
#else
constexpr bool kBeforeSm70 = false;
#endif
/// Before sm_70 the read-only load is the faster one for packed weights and what many rows share.  Only for memory that the
/// launch does not write.
template <typename T>
ROW_FN T cached(const T* p) {
    if constexpr (kBeforeSm70) return __ldg(p);
    else return *p;
}
ROW_FN uint32_t u16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
ROW_FN uint32_t u32_2(const uint8_t* p) { return u16(p) | (u16(p + 2) << 16); }   ///< a word on a 2-byte boundary
ROW_FN uint32_t u32(const uint8_t* p) { return *reinterpret_cast<const unsigned int*>(p); }
ROW_FN uint32_t u32_cached(const uint8_t* p) { return cached(reinterpret_cast<const unsigned int*>(p)); }
ROW_FN float half(uint32_t bits) { return __half2float(__ushort_as_half(static_cast<uint16_t>(bits))); }
ROW_FN float byte_u(uint32_t w, int i) { return static_cast<float>((w >> (8 * i)) & 255u); }
ROW_FN float byte_s(uint32_t w, int i) { return static_cast<float>(static_cast<int8_t>(w >> (8 * i))); }

// A conversion from integer to float takes four times as long as a sum or a byte_perm.  So codes become floats by their
// place under the exponent of 1, and the step to the weight is an FMA of exact terms with the one rounding of
// lowbit_decode.hpp's.  Before sm_70 a conversion takes no longer, and a span with `converted`, which gives the bits of
// `at`, is read by that where one row runs alone (accumulate).
/// 1 + (b & 127) / 128 for byte i of w, b, whose top bit is set.
ROW_FN float unit(uint32_t w, int i) { return __uint_as_float(__byte_perm(w, 0x3Fu, 0x4055u | (static_cast<uint32_t>(i) << 8))); }
/// 1 + b / 2^15 for byte i of w.
ROW_FN float unit8(uint32_t w, int i) { return __uint_as_float(__byte_perm(w, 0x3F80u, 0x5406u | (static_cast<uint32_t>(i) << 4))); }
/// v[i] = s * (code i - Zero) for the codes of `Bits` bits in the upper bits of w's bytes, below a set top bit; s times
/// 2^Bits + Zero is exact.
template <int Bits, int Zero>
ROW_FN void centred(uint32_t w, float s, float (&v)[4]) {
    const float a = s * static_cast<float>(1 << Bits), b = s * -static_cast<float>((1 << Bits) + Zero);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = fmaf(a, unit(w, i), b);
}
/// v[i] = s * code i + m, rounded once, for codes as centred takes them.
template <int Bits>
ROW_FN void above(uint32_t w, float s, float m, float (&v)[4]) {
    const float a = s * static_cast<float>(1 << Bits);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = fmaf(a, unit(w, i) - 1.0f, m);
}
/// w rotated left; a rotation to the right by r is one to the left by 32 - r.
ROW_FN uint32_t turned(uint32_t w, int left) { return __funnelshift_lc(w, w, static_cast<uint32_t>(left) & 31u); }
/// v as the CPU holds it: `Round`, the nearest BF16 value, ties to even.
template <bool Round>
ROW_FN float stored(float v) {
    if constexpr (Round) {
        const uint32_t u = __float_as_uint(v);
        return __uint_as_float((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
    } else {
        return v;
    }
}

// A read takes the memory unit as long for one word a thread as for four, and longer the more rows the warp reads, so a
// span is read in few whole aligned words, a different one on each thread, and passed on by shuffles.  Every thread of
// the warp takes part.  Such a Span has its `read` in two parts, so that a caller can have several loads under way before
// the first shuffle waits for one: `load`, then `share`.
/// v of thread `from` of the caller's row.
ROW_FN uint32_t of_thread(uint32_t v, int from) { return __shfl_sync(0xFFFFFFFFu, v, (threadIdx.x & 24) + from); }
/// v of the thread whose number differs in the bits `x`.
ROW_FN uint32_t across(uint32_t v, int x) { return __shfl_xor_sync(0xFFFFFFFFu, v, x); }

template <QuantFormat F> constexpr int kBlockElems = backend::lowbit::block_elems(F);

/// Thread t's view of G groups of 32 elements, kBytes long: `read` issues the reads, `at(g, v)` gives elements
/// 32 g + 4 t + {0..3}. More formats are specialised in files of their own, which a kernel includes beside this one.
template <QuantFormat F, int G, bool Round = false>
struct Span;

template <int G>
struct Span<QuantFormat::F32, G> {
    static constexpr int kBytes = 128 * G;
    float4 w[G];
    ROW_FN void read(const uint8_t* p, int t) {
#pragma unroll
        for (int g = 0; g < G; ++g) w[g] = reinterpret_cast<const float4*>(p)[8 * g + t];
    }
    ROW_FN void at(int g, float (&v)[4]) const { v[0] = w[g].x, v[1] = w[g].y, v[2] = w[g].z, v[3] = w[g].w; }
};

template <int G, bool Bf>
struct SpanHalf {
    static constexpr int kBytes = 64 * G;
    uint2 w[G];
    ROW_FN void read(const uint8_t* p, int t) {
#pragma unroll
        for (int g = 0; g < G; ++g) w[g] = reinterpret_cast<const uint2*>(p)[8 * g + t];
    }
    ROW_FN void at(int g, float (&v)[4]) const {
        if constexpr (Bf) {
            v[0] = __uint_as_float(w[g].x << 16), v[1] = __uint_as_float(w[g].x & 0xffff0000u);
            v[2] = __uint_as_float(w[g].y << 16), v[3] = __uint_as_float(w[g].y & 0xffff0000u);
        } else {
            v[0] = half(w[g].x), v[1] = half(w[g].x >> 16), v[2] = half(w[g].y), v[3] = half(w[g].y >> 16);
        }
    }
};
template <int G> struct Span<QuantFormat::BF16, G> : SpanHalf<G, true> {};
template <int G> struct Span<QuantFormat::F16, G> : SpanHalf<G, false> {};

template <int G, bool Round>
struct Span<QuantFormat::Q8_0, G, Round> {
    static constexpr int kBytes = 34 * G;
    uint32_t d[G], q[G];
    bool late;
    ROW_FN void load(const uint8_t* p, int t) requires (G == 8) {
        // Two blocks are 17 words: a scale, 32 codes and a scale over words 0 to 8, 32 codes in words 9 to 16.  The odd
        // rows of a matrix with an odd number of blocks a row begin half a word late, and there the codes that
        // straddled words are whole and the others straddle.
        late = (reinterpret_cast<uintptr_t>(p) & 2) != 0;
#pragma unroll
        for (int g = 0; g < G; g += 2) {
            const uint8_t* b = p + 34 * g - (late ? 2 : 0);
            q[g] = u32_cached(b + 4 * t + (late ? 4 : 0)), q[g + 1] = u32_cached(b + 36 + 4 * t), d[g] = u32_cached(b + (!late ? 32 : t == 0 ? 0 : 68));
        }
    }
    ROW_FN void share(int t) requires (G == 8) {
#pragma unroll
        for (int g = 0; g < G; g += 2) {
            const uint32_t one = q[g], two = q[g + 1], edge = d[g];
            const uint32_t split = late ? two : one, whole = late ? one : two, after = of_thread(split, (t + 1) & 7);
            const uint32_t joined = __funnelshift_rc(split, t == 7 ? edge : after, 16), low = of_thread(split, 0) & 0xffffu;
            const uint32_t high = of_thread(edge, 0) >> 16;
            q[g] = late ? whole : joined, q[g + 1] = late ? joined : whole;
            d[g] = late ? high : low, d[g + 1] = late ? low : high;
        }
    }
    ROW_FN void read(const uint8_t* p, int t) {
        if constexpr (G == 8) {
            load(p, t), share(t);
        } else {
#pragma unroll
            for (int g = 0; g < G; ++g) d[g] = u16(p + 34 * g), q[g] = u32_2(p + 34 * g + 2 + 4 * t);
        }
    }
    ROW_FN void at(int g, float (&v)[4]) const {
        const float s = half(d[g]), a = 32768.0f * s, b = -(32768.0f + 128.0f) * s;
        const uint32_t c = q[g] ^ 0x80808080u;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = stored<Round>(fmaf(a, unit8(c, i), b));
    }
    ROW_FN void converted(int g, float (&v)[4]) const {
        const float s = half(d[g]);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = stored<Round>(s * byte_s(q[g], i));
    }
};

/// Q4_K, and Q5_K with its plane of fifth bits: FP16 steps of the scales and minimums, their six bits, the codes.
template <bool Five>
struct SpanK {
    static constexpr int kBytes = Five ? 176 : 144;
    uint4 head;
    uint32_t c[4], fifth;
    ROW_FN void read(const uint8_t* p, int t) {
        head = *reinterpret_cast<const uint4*>(p);
        fifth = Five ? u32(p + 16 + 4 * t) : 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) c[i] = u32(p + (Five ? 48 : 16) + 32 * i + 4 * t);
    }
    /// The scales or minimums of groups 0 to 3, or 4 to 7, each to bits 1 to 6 of its byte.
    ROW_FN static uint32_t six(uint32_t first, uint32_t nibbles, bool last) {
        return (last ? (nibbles & 0x1e1e1e1eu) | ((first >> 1) & 0x60606060u) : (first << 1) & 0x7e7e7e7eu) | 0x80808080u;
    }
    ROW_FN void at(int g, float (&v)[4]) const {
        const float d = 64.0f * half(head.x), m = 64.0f * half(head.x >> 16);
        const bool last = g >= 4;
        const float s = fmaf(d, unit(six(head.y, head.w << 1, last), g & 3), -d), low = fmaf(-m, unit(six(head.z, head.w >> 3, last), g & 3), m);
        const uint32_t w = c[g >> 1];
        if constexpr (Five)
            above<5>(((g & 1 ? w >> 2 : w << 2) & 0x3c3c3c3cu) | (turned(fifth, 6 - g) & 0x40404040u) | 0x80808080u, s, low, v);
        else
            above<4>(((g & 1 ? w >> 1 : w << 3) & 0x78787878u) | 0x80808080u, s, low, v);
    }
    ROW_FN void converted(int g, float (&v)[4]) const requires Five {
        const int at = 8 * (g & 3);
        uint32_t sc = head.y >> at, mn = head.z >> at;
        if (g >= 4) sc = ((head.w >> at) & 15u) | ((sc >> 2) & 48u), mn = ((head.w >> (at + 4)) & 15u) | ((mn >> 2) & 48u);
        const float s = half(head.x) * static_cast<float>(sc & 63u), low = half(head.x >> 16) * static_cast<float>(mn & 63u);
        const uint32_t high = g < 4 ? fifth << (4 - g) : fifth >> (g - 4), c4 = c[g >> 1] >> (4 * (g & 1));
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = fmaf(s, byte_u((c4 & 0x0f0f0f0fu) | (high & 0x10101010u), i), -low);
    }
};
template <> struct Span<QuantFormat::Q4_K, 8> : SpanK<false> {};
template <> struct Span<QuantFormat::Q5_K, 8> : SpanK<true> {};

template <bool Round>
struct Span<QuantFormat::Q6_K, 8, Round> {
    static constexpr int kBytes = 210;
    uint32_t low[4], top[2], sc[4], d;
    uint32_t shift;
    int side;
    ROW_FN void load(const uint8_t* p, int t) {   // the 32-byte planes, then the scales' five words
        const uint8_t* b = p - (reinterpret_cast<uintptr_t>(p) & 2);
        side = (t >> 2) * 8, shift = 8 * static_cast<uint32_t>(p - b);
#pragma unroll
        for (int i = 0; i < 4; ++i) low[i] = u32_cached(b + 32 * i + 4 * t);
        top[0] = u32_cached(b + 128 + 4 * t), top[1] = u32_cached(b + 160 + 4 * t), d = u32_cached(b + 192 + 4 * min(t, 4));
    }
    ROW_FN void share(int t) {
        uint32_t w[7] = {low[0], low[1], low[2], low[3], top[0], top[1], d}, tail[5];
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const uint32_t after = of_thread(t == 0 ? w[i + 1] : w[i], (t + 1) & 7);
            (i < 4 ? low[i] : top[i - 4]) = __funnelshift_rc(w[i], after, shift);
        }
#pragma unroll
        for (int i = 0; i < 5; ++i) tail[i] = of_thread(w[6], i);
#pragma unroll
        for (int i = 0; i < 4; ++i) sc[i] = __funnelshift_rc(tail[i], tail[i + 1], shift);
        d = tail[4] >> shift;
    }
    ROW_FN void read(const uint8_t* p, int t) { load(p, t), share(t); }
    ROW_FN void at(int g, float (&v)[4]) const {
        const int h = g >> 2, i = g & 3;
        const uint32_t w = low[2 * h + (i & 1)];
        const float s = half(d) * static_cast<float>(static_cast<int8_t>(sc[g >> 1] >> (16 * (g & 1) + side)));
        if constexpr (kBeforeSm70) {   // a conversion is as fast as a byte_perm there
            const uint32_t q = ((i < 2 ? w : w >> 4) & 0x0f0f0f0fu) | (((top[h] >> (2 * i)) & 0x03030303u) << 4);
#pragma unroll
            for (int k = 0; k < 4; ++k) v[k] = s * (byte_u(q, k) - 32.0f);
        } else {
            centred<6, 32>(((i < 2 ? w << 1 : w >> 3) & 0x1e1e1e1eu) | (turned(top[h], 5 - 2 * i) & 0x60606060u) | 0x80808080u, s, v);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = stored<Round>(v[k]);
    }
};

/// The levels of four 4-bit codes, one code a byte, each plus 128.
ROW_FN uint32_t iq4_levels(uint32_t c) {
    uint32_t sel = (c | (c >> 4)) & 0x00ff00ffu;
    sel = (sel | (sel >> 8)) & 0x7777u;
    const uint32_t up = ((c >> 3) & 0x01010101u) * 255u;
    return (__byte_perm(0x3F2D1801u, 0x766A5D4Fu, sel) & ~up) | (__byte_perm(0xA6998D81u, 0xF1D9C5B5u, sel) & up);
}

template <>
struct Span<QuantFormat::IQ4_XS, 8> {
    static constexpr int kBytes = 136;
    uint2 head;
    uint32_t c[8];
    int shift;
    ROW_FN void load(const uint8_t* p, int t) {
        head = *reinterpret_cast<const uint2*>(p);
        shift = t < 4 ? 0 : 4;
#pragma unroll
        for (int g = 0; g < 8; g += 2) c[g] = u32(p + 8 + 16 * g + 4 * t);
    }
    ROW_FN void share(int t) {
#pragma unroll
        for (int g = 0; g < 8; g += 2) {
            const uint32_t mine = c[g], other = across(mine, 4);
            c[g] = t < 4 ? mine : other, c[g + 1] = t < 4 ? other : mine;
        }
    }
    ROW_FN void read(const uint8_t* p, int t) { load(p, t), share(t); }
    ROW_FN void at(int g, float (&v)[4]) const {
        const int ls = static_cast<int>(((head.y >> (4 * g)) & 15u) | (((head.x >> (16 + 2 * g)) & 3u) << 4)) - 32;
        const float a = 32768.0f * half(head.x) * static_cast<float>(ls);
        const uint32_t q = iq4_levels((c[g] >> shift) & 0x0f0f0f0fu);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = a * (unit8(q, i) - (1.0f + 128.0f / 32768.0f));   // both sides of the product exact
    }
    ROW_FN void converted(int g, float (&v)[4]) const {
        const int ls = static_cast<int>(((head.y >> (4 * g)) & 15u) | (((head.x >> (16 + 2 * g)) & 3u) << 4)) - 32;
        const float s = half(head.x) * static_cast<float>(ls);
        const uint32_t q = iq4_levels((c[g] >> shift) & 0x0f0f0f0fu) ^ 0x80808080u;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = s * byte_s(q, i);
    }
};

/// The 16 bytes of codes at `At` in each of eight blocks of `Bytes` bytes, 4 k + 2 of them.  After `share` c[g] is word
/// t & 3 of block g's, which thread t ^ 4 wants too.
template <int Bytes, int At>
struct SplitCodes {
    uint32_t c[8];
    bool late;   ///< of two blocks one has its codes in whole words, the other half a word past them: which one depends on p
    ROW_FN void load(const uint8_t* p, int t) {
        const bool second = t >= 4;
        late = (reinterpret_cast<uintptr_t>(p) & 2) != 0;
        const uint8_t* const w = p + At + 4 * (t & 3);
#pragma unroll
        for (int j = 0; j < 4; ++j) c[2 * j] = u32(w + Bytes * (2 * j + late) - 2 + 4 * second);
        c[1] = u32(w + Bytes * (2 * second + !late)), c[5] = u32(w + Bytes * (4 + 2 * second + !late));
    }
    ROW_FN void share(int t) {
        const bool second = t >= 4;
        uint32_t split[4], whole[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t mine = c[2 * j], other = across(mine, 4);
            split[j] = __funnelshift_rc(second ? other : mine, second ? mine : other, 16);
        }
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const uint32_t mine = c[2 * j + 1], other = across(mine, 4);
            whole[j] = second ? other : mine, whole[j + 1] = second ? mine : other;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) c[2 * j] = late ? whole[j] : split[j], c[2 * j + 1] = late ? split[j] : whole[j];
    }
};
/// The halves h of eight threads, two a word.
ROW_FN void share_halves(uint32_t h, int t, uint32_t (&d)[4]) {
    const uint32_t other = across(h, 1), two = t & 1 ? other | (h << 16) : h | (other << 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) d[i] = of_thread(two, 2 * i);
}

/// Blocks of an FP16 step and 16 bytes of codes: eight, or one.
template <int G>
struct Blocks18;
template <>
struct Blocks18<8> {
    static constexpr int kBytes = 144;
    SplitCodes<18, 2> codes;
    uint32_t d[4];
    ROW_FN void load(const uint8_t* p, int t) { codes.load(p, t), d[0] = u16(p + 18 * t); }
    ROW_FN void share(int t) { codes.share(t), share_halves(d[0], t, d); }
    ROW_FN void read(const uint8_t* p, int t) { load(p, t), share(t); }
    ROW_FN uint32_t word(int g) const { return codes.c[g]; }
    ROW_FN float step(int g) const { return half(d[g >> 1] >> (16 * (g & 1))); }
};
template <>
struct Blocks18<1> {
    static constexpr int kBytes = 18;
    uint32_t d, c;
    ROW_FN void read(const uint8_t* p, int t) { d = u16(p), c = u32_2(p + 2 + 4 * (t & 3)); }
    ROW_FN uint32_t word(int) const { return c; }
    ROW_FN float step(int) const { return half(d); }
};

template <int G>
struct Span<QuantFormat::IQ4_NL, G> : Blocks18<G> {
    ROW_FN void at(int g, float (&v)[4]) const {
        const float s = this->step(g), a = 32768.0f * s, b = -(32768.0f + 128.0f) * s;
        const uint32_t q = iq4_levels((this->word(g) >> (threadIdx.x & 4)) & 0x0f0f0f0fu);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = fmaf(a, unit8(q, i), b);
    }
};

/// Blocks of an FP16 step and 64 codes of two bits, eight groups or two: thread t takes byte t of either half.
struct SpanQ2_0 {
    ROW_FN static void values(uint32_t byte, float s, float (&v)[4]) {
        const uint32_t codes = (byte & 0x33u) * 0x00020020u | (byte & 0xccu) * 0x00800800u;   // code i to bits 5 and 6 of byte i
        centred<2, 1>((codes & 0x60606060u) | 0x80808080u, s, v);
    }
};
template <>
struct Span<QuantFormat::Q2_0, 8> : SpanQ2_0 {
    static constexpr int kBytes = 72;
    uint32_t c[2], d[2];   ///< c[h]: the byte of half h of each block
    ROW_FN void load(const uint8_t* p, int t) {   // threads that take bytes of the same word read it for one block each
        const uint8_t* b = p + 18 * (t & 3);
        c[0] = u32_2(b + 2 + 4 * (t >> 2)), c[1] = u32_2(b + 10 + 4 * (t >> 2)), d[0] = u16(b);
    }
    ROW_FN void share(int t) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {   // the 4 x 4 bytes turned
            uint32_t w = c[h], o = across(w, 2);
            w = t & 2 ? (w & 0xffff0000u) | (o >> 16) : (w & 0xffffu) | (o << 16);
            o = across(w, 1);
            c[h] = t & 1 ? (w & 0xff00ff00u) | ((o >> 8) & 0x00ff00ffu) : (w & 0x00ff00ffu) | ((o & 0x00ff00ffu) << 8);
        }
        const uint32_t other = across(d[0], 1), two = t & 1 ? other | (d[0] << 16) : d[0] | (other << 16);
        d[0] = of_thread(two, 0), d[1] = of_thread(two, 2);
    }
    ROW_FN void read(const uint8_t* p, int t) { load(p, t), share(t); }
    ROW_FN void at(int g, float (&v)[4]) const { values(c[g & 1] >> (8 * (g >> 1)), half(d[g >> 2] >> (16 * ((g >> 1) & 1))), v); }
};
template <>
struct Span<QuantFormat::Q2_0, 2> : SpanQ2_0 {
    static constexpr int kBytes = 18;
    uint32_t c[2], d;
    ROW_FN void read(const uint8_t* p, int t) { d = u16(p), c[0] = p[2 + t], c[1] = p[10 + t]; }
    ROW_FN void at(int g, float (&v)[4]) const { values(c[g], half(d), v); }
};

/// What the grid formats share: thread t is half t & 1 of 8-element group t >> 1 in every sub-block.  The sign flip and
/// the products round as decode_elem's.
struct SpanGrid {
    /// The nibble of signs of half `h` coded by 7 bits, the eighth being their parity.
    ROW_FN static uint32_t parity_signs(uint32_t s7, int h) {
        s7 &= 127u;
        return ((s7 | ((__popc(s7) & 1u) << 7)) >> (4 * h)) & 15u;
    }
    template <typename T>
    ROW_FN static uint32_t half_entry(const T& entry, int h) { return reinterpret_cast<const uint32_t*>(&entry)[h]; }
    ROW_FN static void values(float scale, uint32_t entry, uint32_t signs, float (&v)[4]) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            v[i] = __uint_as_float(__float_as_uint(scale * byte_u(entry, i)) ^ (((signs >> i) & 1u) << 31));
    }
};

template <>
struct Span<QuantFormat::IQ2_XXS, 8> : SpanGrid {
    static constexpr int kBytes = 66;
    uint32_t d, aux[8], e[8];
    int l, h;
    ROW_FN void read(const uint8_t* p, int t) {
        l = t >> 1, h = t & 1, d = u16(p);
#pragma unroll
        for (int g = 0; g < 8; ++g) aux[g] = u32_2(p + 6 + 8 * g), e[g] = half_entry(iq2xxs_grid[p[2 + 8 * g + l]], h);
    }
    ROW_FN void at(int g, float (&v)[4]) const {
        values(half(d) * (0.5f + static_cast<float>(aux[g] >> 28)) * 0.25f, e[g], parity_signs(aux[g] >> (7 * l), h), v);
    }
};

template <>
struct Span<QuantFormat::IQ2_XS, 8> : SpanGrid {
    static constexpr int kBytes = 74;
    uint32_t d, q[8], e[8], sc[8];
    int l, h;
    ROW_FN void read(const uint8_t* p, int t) {
        l = t >> 1, h = t & 1, d = u16(p);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            q[g] = u16(p + 2 + 8 * g + 2 * l), sc[g] = p[66 + g];
            e[g] = half_entry(iq2xs_grid[q[g] & 511u], h);
        }
    }
    ROW_FN void at(int g, float (&v)[4]) const {
        const uint32_t s = (sc[g] >> (l < 2 ? 0 : 4)) & 15u;
        values(half(d) * (0.5f + static_cast<float>(s)) * 0.25f, e[g], parity_signs(q[g] >> 9, h), v);
    }
};

template <>
struct Span<QuantFormat::IQ2_S, 8> : SpanGrid {
    static constexpr int kBytes = 82;
    uint32_t d, e[8], sc[8], sign[8];
    int l, h;
    ROW_FN void read(const uint8_t* p, int t) {
        l = t >> 1, h = t & 1, d = u16(p);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t q = p[2 + 4 * g + l] | ((static_cast<uint32_t>(p[66 + g]) << (8 - 2 * l)) & 0x300u);
            sc[g] = p[74 + g], sign[g] = p[34 + 4 * g + l];
            e[g] = half_entry(iq2s_grid[q], h);
        }
    }
    ROW_FN void at(int g, float (&v)[4]) const {
        const uint32_t s = (sc[g] >> (l < 2 ? 0 : 4)) & 15u;
        values(half(d) * (0.5f + static_cast<float>(s)) * 0.25f, e[g], sign[g] >> (4 * h), v);
    }
};

template <>
struct Span<QuantFormat::IQ3_XXS, 8> : SpanGrid {
    static constexpr int kBytes = 98;
    uint32_t d, aux[8], e[8];
    int l, h;
    ROW_FN void read(const uint8_t* p, int t) {
        l = t >> 1, h = t & 1, d = u16(p);
#pragma unroll
        for (int g = 0; g < 8; ++g) aux[g] = u32_2(p + 66 + 4 * g), e[g] = iq3xxs_grid[p[2 + 8 * g + t]];
    }
    ROW_FN void at(int g, float (&v)[4]) const {
        values(half(d) * (0.5f + static_cast<float>(aux[g] >> 28)) * 0.5f, e[g], parity_signs(aux[g] >> (7 * l), h), v);
    }
};

template <>
struct Span<QuantFormat::IQ3_S, 8> : SpanGrid {
    static constexpr int kBytes = 110;
    uint32_t d, e[8], sc[4], sign[8];
    int h;
    ROW_FN void read(const uint8_t* p, int t) {
        const int l = t >> 1;
        h = t & 1, d = u16(p);
#pragma unroll
        for (int i = 0; i < 4; ++i) sc[i] = p[106 + i];
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t q = p[2 + 8 * g + t] | ((static_cast<uint32_t>(p[66 + g]) << (8 - t)) & 256u);
            sign[g] = p[74 + 4 * g + l];
            e[g] = iq3s_grid[q];
        }
    }
    ROW_FN void at(int g, float (&v)[4]) const {
        const uint32_t s = (sc[g >> 1] >> (4 * (g & 1))) & 15u;
        values(half(d) * static_cast<float>(1 + 2 * s), e[g], sign[g] >> (4 * h), v);
    }
};

template <typename S, int G, int V>
ROW_FN void accumulate(const S& s, const float* const (&x)[V], int at, int t, float (&a)[V][4]) {
    constexpr bool kCache = V == 1 && S::kBytes <= 34 * G;   // more tokens or wider weights gain nothing from it
    float4 xk[V][G];
#pragma unroll
    for (int k = 0; k < V; ++k)
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float4* from = reinterpret_cast<const float4*>(x[k] + at) + 8 * g + t;
            xk[k][g] = kCache ? cached(from) : *from;
        }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float v[4];
        if constexpr (kBeforeSm70 && requires { s.converted(g, v); }) s.converted(g, v);
        else s.at(g, v);
#pragma unroll
        for (int k = 0; k < V; ++k) {
            a[k][0] = fmaf(v[0], xk[k][g].x, a[k][0]);
            a[k][1] = fmaf(v[1], xk[k][g].y, a[k][1]);
            a[k][2] = fmaf(v[2], xk[k][g].z, a[k][2]);
            a[k][3] = fmaf(v[3], xk[k][g].w, a[k][3]);
        }
    }
}

/// Element i of a row, in whole reads.
template <QuantFormat F>
ROW_FN float element(const uint8_t* w, int i) {
    if constexpr (F == QuantFormat::F32) return __uint_as_float(u32(w + 4 * i));
    else if constexpr (F == QuantFormat::BF16) return __uint_as_float(u16(w + 2 * i) << 16);
    else if constexpr (F == QuantFormat::F16) return half(u16(w + 2 * i));
    else {
        static_assert(F == QuantFormat::Q8_0);
        const uint8_t* block = w + 34 * (i >> 5);
        return half(u16(block)) * static_cast<float>(static_cast<int8_t>(block[2 + (i & 31)]));
    }
}

/// The same dot products with one lane to a thread, on thread 0 of the warp: for the formats without blocks of their own
/// and few, long rows, where the lanes' chains and not the memory set the time.
template <QuantFormat F, bool Round = false, int V>
ROW_FN void dot_lanes(const uint8_t* w, const float* const (&x)[V], int cols, float (&a)[V]) {
#pragma unroll
    for (int k = 0; k < V; ++k) a[k] = 0.0f;
    int i = threadIdx.x & 31;
    const auto spans = [&]<int G>() {   // of G groups, read before the first is summed
        for (; i + 32 * G <= cols + 31; i += 32 * G) {
            float v[G], y[V][G];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                v[g] = stored<Round>(element<F>(w, i + 32 * g));
#pragma unroll
                for (int k = 0; k < V; ++k) y[k][g] = x[k][i + 32 * g];
            }
#pragma unroll
            for (int g = 0; g < G; ++g)
#pragma unroll
                for (int k = 0; k < V; ++k) a[k] = fmaf(v[g], y[k][g], a[k]);
        }
    };
    spans.template operator()<kLongSpan / 32>();
    spans.template operator()<kSpan / 32>();
    for (; i < cols; i += 32) {
        const float v = stored<Round>(element<F>(w, i));
#pragma unroll
        for (int k = 0; k < V; ++k) a[k] = fmaf(v, x[k][i], a[k]);
    }
#pragma unroll
    for (int k = 0; k < V; ++k)
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a[k] += __shfl_down_sync(0xFFFFFFFFu, a[k], off);
}

}  // namespace basalt::oldgpu::row
