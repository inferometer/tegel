// src/oldgpu/row_dot.cuh - the dot product of one weight row with one or a few activation rows.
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

ROW_FN uint32_t u16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
ROW_FN uint32_t u32_2(const uint8_t* p) { return u16(p) | (u16(p + 2) << 16); }   ///< a word on a 2-byte boundary
ROW_FN uint32_t u32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
ROW_FN float half(uint32_t bits) { return __half2float(__ushort_as_half(static_cast<uint16_t>(bits))); }
ROW_FN float byte_u(uint32_t w, int i) { return static_cast<float>((w >> (8 * i)) & 255u); }
ROW_FN float byte_s(uint32_t w, int i) { return static_cast<float>(static_cast<int8_t>(w >> (8 * i))); }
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

/// Before sm_70 a read takes the memory unit once per row of the warp, whatever its size, so there the formats that need
/// many small reads take whole aligned words, a different one on each thread, and pass them on by shuffles.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
constexpr bool kWholeWords = true;
#else
constexpr bool kWholeWords = false;
#endif
/// There the read-only load is also the faster one for packed weights and what many rows share.  Only for memory that the
/// launch does not write.
template <typename T>
ROW_FN T cached(const T* p) {
    if constexpr (kWholeWords) return __ldg(p);
    else return *p;
}
ROW_FN uint32_t u32_cached(const uint8_t* p) { return cached(reinterpret_cast<const unsigned int*>(p)); }
/// v of thread `from` of the caller's row.
ROW_FN uint32_t of_thread(uint32_t v, int from) { return __shfl_sync(0xFFFFFFFFu, v, (threadIdx.x & 24) + from); }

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
    ROW_FN void read(const uint8_t* p, int t) {
        if constexpr (kWholeWords && G == 8) {
            // Two blocks are 17 words: a scale, 32 codes and a scale over words 0 to 8, 32 codes in words 9 to 16.  The odd
            // rows of a matrix with an odd number of blocks a row begin half a word late, and there the codes that
            // straddled words are whole and the others straddle.
            const bool late = (reinterpret_cast<uintptr_t>(p) & 2) != 0;
#pragma unroll
            for (int g = 0; g < G; g += 2) {
                const uint8_t* b = p + 34 * g - (late ? 2 : 0);
                const uint32_t one = u32_cached(b + 4 * t + (late ? 4 : 0)), two = u32_cached(b + 36 + 4 * t);
                const uint32_t edge = u32_cached(b + (!late ? 32 : t == 0 ? 0 : 68));
                const uint32_t split = late ? two : one, whole = late ? one : two, after = of_thread(split, (t + 1) & 7);
                const uint32_t joined = __funnelshift_rc(split, t == 7 ? edge : after, 16), low = of_thread(split, 0) & 0xffffu;
                const uint32_t high = of_thread(edge, 0) >> 16;
                q[g] = late ? whole : joined, q[g + 1] = late ? joined : whole;
                d[g] = late ? high : low, d[g + 1] = late ? low : high;
            }
        } else {
#pragma unroll
            for (int g = 0; g < G; ++g) d[g] = u16(p + 34 * g), q[g] = u32_2(p + 34 * g + 2 + 4 * t);
        }
    }
    ROW_FN void at(int g, float (&v)[4]) const {
        const float s = half(d[g]);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = stored<Round>(s * byte_s(q[g], i));
    }
};

/// Q4_K, and Q5_K with its plane of fifth bits.
template <bool Five>
struct SpanK {
    static constexpr int kBytes = Five ? 176 : 144;
    uint4 head;
    uint32_t c[4], high;
    ROW_FN void read(const uint8_t* p, int t) {
        head = *reinterpret_cast<const uint4*>(p);
        high = Five ? u32(p + 16 + 4 * t) : 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) c[i] = u32(p + (Five ? 48 : 16) + 32 * i + 4 * t);
    }
    ROW_FN void at(int g, float (&v)[4]) const {
        const float d = half(head.x), m = half(head.x >> 16);
        const int s4 = 8 * (g & 3);
        uint32_t sc, mn;
        if (g < 4) {
            sc = (head.y >> s4) & 63u, mn = (head.z >> s4) & 63u;
        } else {
            sc = ((head.w >> s4) & 15u) | (((head.y >> (s4 + 6)) & 3u) << 4);
            mn = ((head.w >> (s4 + 4)) & 15u) | (((head.z >> (s4 + 6)) & 3u) << 4);
        }
        const float scale = d * static_cast<float>(sc), minv = m * static_cast<float>(mn);
        uint32_t q = (c[g >> 1] >> (4 * (g & 1))) & 0x0f0f0f0fu;
        if constexpr (Five) q |= g < 4 ? (high << (4 - g)) & 0x10101010u : (high >> (g - 4)) & 0x10101010u;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = fmaf(scale, byte_u(q, i), -minv);
    }
};
template <> struct Span<QuantFormat::Q4_K, 8> : SpanK<false> {};
template <> struct Span<QuantFormat::Q5_K, 8> : SpanK<true> {};

template <bool Round>
struct Span<QuantFormat::Q6_K, 8, Round> {
    static constexpr int kBytes = 210;
    uint32_t low[4], top[2], sc[4], d;
    int side;
    ROW_FN void read(const uint8_t* p, int t) {
        side = (t >> 2) * 8;
        if constexpr (kWholeWords) {
            const uint8_t* b = p - (reinterpret_cast<uintptr_t>(p) & 2);
            const uint32_t shift = 8 * static_cast<uint32_t>(p - b);
            uint32_t w[7], tail[5];   // the 32-byte planes, then the scales' five words
#pragma unroll
            for (int i = 0; i < 6; ++i) w[i] = u32_cached(b + 32 * i + 4 * t);
            w[6] = u32_cached(b + 192 + 4 * min(t, 4));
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
        } else {
            d = u16(p + 208);
#pragma unroll
            for (int i = 0; i < 4; ++i) low[i] = u32_2(p + 32 * i + 4 * t), sc[i] = u32_2(p + 192 + 4 * i);
#pragma unroll
            for (int i = 0; i < 2; ++i) top[i] = u32_2(p + 128 + 32 * i + 4 * t);
        }
    }
    ROW_FN void at(int g, float (&v)[4]) const {
        const int h = g >> 2, i = g & 3;
        const uint32_t q = ((low[2 * h + (i & 1)] >> (i < 2 ? 0 : 4)) & 0x0f0f0f0fu) | (((top[h] >> (2 * i)) & 0x03030303u) << 4);
        const float s = half(d) * static_cast<float>(static_cast<int8_t>(sc[g >> 1] >> (16 * (g & 1) + side)));
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = stored<Round>(s * (byte_u(q, k) - 32.0f));
    }
};

/// The four signed levels of four 4-bit codes, one code a byte.
ROW_FN uint32_t iq4_levels(uint32_t c) {
    uint32_t sel = (c | (c >> 4)) & 0x00ff00ffu;
    sel = (sel | (sel >> 8)) & 0x7777u;
    const uint32_t up = ((c >> 3) & 0x01010101u) * 255u;
    return (__byte_perm(0xBFAD9881u, 0xF6EADDCFu, sel) & ~up) | (__byte_perm(0x26190D01u, 0x71594535u, sel) & up);
}

template <>
struct Span<QuantFormat::IQ4_XS, 8> {
    static constexpr int kBytes = 136;
    uint2 head;
    uint32_t c[8];
    int shift;
    ROW_FN void read(const uint8_t* p, int t) {
        head = *reinterpret_cast<const uint2*>(p);
        shift = t < 4 ? 0 : 4;
        if constexpr (kWholeWords) {
#pragma unroll
            for (int g = 0; g < 8; g += 2) {
                const uint32_t mine = u32(p + 8 + 16 * g + 4 * t), other = of_thread(mine, t ^ 4);
                c[g] = t < 4 ? mine : other, c[g + 1] = t < 4 ? other : mine;
            }
        } else {
#pragma unroll
            for (int g = 0; g < 8; ++g) c[g] = u32(p + 8 + 16 * g + 4 * (t & 3));
        }
    }
    ROW_FN void at(int g, float (&v)[4]) const {
        const int ls = static_cast<int>(((head.y >> (4 * g)) & 15u) | (((head.x >> (16 + 2 * g)) & 3u) << 4)) - 32;
        const float s = half(head.x) * static_cast<float>(ls);
        const uint32_t q = iq4_levels((c[g] >> shift) & 0x0f0f0f0fu);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = s * byte_s(q, i);
    }
};

template <int G>
struct Span<QuantFormat::IQ4_NL, G> {
    static constexpr int kBytes = 18 * G;
    uint32_t d[G], c[G];
    int shift;
    ROW_FN void read(const uint8_t* p, int t) {
        shift = t < 4 ? 0 : 4;
#pragma unroll
        for (int g = 0; g < G; ++g) d[g] = u16(p + 18 * g), c[g] = u32_2(p + 18 * g + 2 + 4 * (t & 3));
    }
    ROW_FN void at(int g, float (&v)[4]) const {
        const float s = half(d[g]);
        const uint32_t q = iq4_levels((c[g] >> shift) & 0x0f0f0f0fu);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = s * byte_s(q, i);
    }
};

template <int G>
struct Span<QuantFormat::Q2_0, G> {
    static constexpr int kBytes = 9 * G;
    uint32_t d[G / 2], c[G];
    ROW_FN void read(const uint8_t* p, int t) {
#pragma unroll
        for (int i = 0; i < G / 2; ++i) d[i] = u16(p + 18 * i);
#pragma unroll
        for (int g = 0; g < G; ++g) c[g] = p[18 * (g >> 1) + 2 + 8 * (g & 1) + t];
    }
    ROW_FN void at(int g, float (&v)[4]) const {
        const float s = half(d[g >> 1]);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = static_cast<float>(static_cast<int>((c[g] >> (2 * i)) & 3u) - 1) * s;
    }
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
        s.at(g, v);
#pragma unroll
        for (int k = 0; k < V; ++k) {
            a[k][0] = fmaf(v[0], xk[k][g].x, a[k][0]);
            a[k][1] = fmaf(v[1], xk[k][g].y, a[k][1]);
            a[k][2] = fmaf(v[2], xk[k][g].z, a[k][2]);
            a[k][3] = fmaf(v[3], xk[k][g].w, a[k][3]);
        }
    }
}

/// sum[k] = w . x[k] over `cols` elements, a multiple of 32 and of the format's block, on thread 0 of each group of eight.
/// The weights are read and decoded once.  `Ahead`: a span's weights load while the span before it is summed, which long
/// rows gain from.  Every thread of the warp calls it; the groups may differ in w and x.
template <QuantFormat F, bool Ahead, bool Round = false, int V>
ROW_FN void dot(const uint8_t* w, const float* const (&x)[V], int cols, float (&sum)[V]) {
    const int t = threadIdx.x & (kRowThreads - 1);
    float a[V][4] = {};
    int at = 0;
    using S = Span<F, 8, Round>;
    if constexpr (Ahead) {
        if (cols >= kSpan) {
            S s, next;
            s.read(w, t);
            for (w += S::kBytes; cols - at >= 2 * kSpan; at += kSpan, w += S::kBytes) {
                next.read(w, t);
                accumulate<S, 8>(s, x, at, t, a);
                s = next;
            }
            accumulate<S, 8>(s, x, at, t, a);
            at += kSpan;
        }
    } else {
        for (; cols - at >= kSpan; at += kSpan, w += S::kBytes) {
            S s;
            s.read(w, t);
            accumulate<S, 8>(s, x, at, t, a);
        }
    }
    if constexpr (kBlockElems<F> < kSpan) {
        constexpr int G = kBlockElems<F> <= 32 ? 1 : kBlockElems<F> / 32;
        using T = Span<F, G, Round>;
        for (; at < cols; at += 32 * G, w += T::kBytes) {
            T s;
            s.read(w, t);
            accumulate<T, G>(s, x, at, t, a);
        }
    }
#pragma unroll
    for (int k = 0; k < V; ++k) {
#pragma unroll
        for (int off = 4; off > 0; off >>= 1)
#pragma unroll
            for (int i = 0; i < 4; ++i) a[k][i] += __shfl_down_sync(0xFFFFFFFFu, a[k][i], off);
        a[k][0] += a[k][2], a[k][1] += a[k][3];
        sum[k] = a[k][0] + a[k][1];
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
