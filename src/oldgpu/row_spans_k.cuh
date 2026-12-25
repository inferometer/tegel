// src/oldgpu/row_spans_k.cuh - row_dot.cuh's Span for the K-quants Q2_K and Q3_K and for Q4_0, Q4_1, Q5_0 and Q5_1.
#pragma once

#include "oldgpu/row_dot.cuh"

#include <cstdint>

namespace basalt::oldgpu::row {

/// The 16 bytes of codes at p in each of eight blocks of `Bytes` bytes, a multiple of 4.  After `share` c[g] is word t & 3 of
/// block g's.
template <int Bytes>
struct WholeCodes {
    uint32_t c[8];
    ROW_FN void load(const uint8_t* p, int t) {
#pragma unroll
        for (int g = 0; g < 8; g += 2) c[g] = u32(p + Bytes * (g + (t >> 2)) + 4 * (t & 3));
    }
    ROW_FN void share(int t) {
#pragma unroll
        for (int g = 0; g < 8; g += 2) {
            const uint32_t mine = c[g], other = across(mine, 4);
            c[g] = t < 4 ? mine : other, c[g + 1] = t < 4 ? other : mine;
        }
    }
};
/// The words v of the eight threads.
ROW_FN void share_words(uint32_t v, uint32_t (&all)[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) all[i] = of_thread(v, i);
}
/// Thread t's word of eight nibbles for nibble t of every thread's.
ROW_FN uint32_t turn_nibbles(uint32_t w, int t) {
    uint32_t o = across(w, 4);
    w = t & 4 ? (w & 0xffff0000u) | (o >> 16) : (w & 0xffffu) | (o << 16);
    o = across(w, 2);
    w = t & 2 ? (w & 0xff00ff00u) | ((o >> 8) & 0x00ff00ffu) : (w & 0x00ff00ffu) | ((o & 0x00ff00ffu) << 8);
    o = across(w, 1);
    return t & 1 ? (w & 0xf0f0f0f0u) | ((o >> 4) & 0x0f0f0f0fu) : (w & 0x0f0f0f0fu) | ((o & 0x0f0f0f0fu) << 4);
}

// In a block of 32 values with nibbles, byte j holds values j and j + 16: threads t and t ^ 4 read one word and take a half
// of each of its bytes.
/// The thread's four nibbles of c to the upper bits of the bytes.
ROW_FN uint32_t nibbles4(uint32_t c, int t) { return ((t < 4 ? c << 3 : c >> 1) & 0x78787878u) | 0x80808080u; }
/// The same with the fifth bits from the low four bits of `fifth`.
ROW_FN uint32_t nibbles5(uint32_t c, uint32_t fifth, int t) {
    return ((t < 4 ? c << 2 : c >> 2) & 0x3c3c3c3cu) | (((fifth & 15u) * 0x08102040u) & 0x40404040u) | 0x80808080u;
}

template <int G>
struct Span<QuantFormat::Q4_0, G> : Blocks18<G> {
    ROW_FN void at(int g, float (&v)[4]) const { centred<4, 8>(nibbles4(this->word(g), threadIdx.x & 7), this->step(g), v); }
};

/// Blocks of an FP16 step, an FP16 minimum and codes.
struct SpanQ4_1 {
    ROW_FN static void values(uint32_t c, uint32_t dm, float (&v)[4]) { above<4>(nibbles4(c, threadIdx.x & 7), half(dm), half(dm >> 16), v); }
};
template <>
struct Span<QuantFormat::Q4_1, 8> : SpanQ4_1 {
    static constexpr int kBytes = 160;
    WholeCodes<20> codes;
    uint32_t dm[8];
    ROW_FN void load(const uint8_t* p, int t) { codes.load(p + 4, t), dm[0] = u32(p + 20 * t); }
    ROW_FN void share(int t) { codes.share(t), share_words(dm[0], dm); }
    ROW_FN void read(const uint8_t* p, int t) { load(p, t), share(t); }
    ROW_FN void at(int g, float (&v)[4]) const { values(codes.c[g], dm[g], v); }
};
template <>
struct Span<QuantFormat::Q4_1, 1> : SpanQ4_1 {
    static constexpr int kBytes = 20;
    uint32_t dm, c;
    ROW_FN void read(const uint8_t* p, int t) { dm = u32(p), c = u32(p + 4 + 4 * (t & 3)); }
    ROW_FN void at(int, float (&v)[4]) const { values(c, dm, v); }
};

// Q5_0 and Q5_1 keep the fifth bits of a block in a word of its own, of which nibble t is thread t's.
struct SpanQ5_0 {
    ROW_FN static void values(uint32_t c, uint32_t fifth, uint32_t d, float (&v)[4]) { centred<5, 16>(nibbles5(c, fifth, threadIdx.x & 7), half(d), v); }
};
template <>
struct Span<QuantFormat::Q5_0, 8> : SpanQ5_0 {
    static constexpr int kBytes = 176;
    SplitCodes<22, 6> codes;
    uint32_t d[4], fifth;
    ROW_FN void load(const uint8_t* p, int t) {   // each thread reads the step and the fifth bits of one block: 6 bytes in two words
        const uint8_t* b = p + 22 * t;
        const bool late = (reinterpret_cast<uintptr_t>(b) & 2) != 0;
        codes.load(p, t), d[0] = u32(b - (late ? 2 : 0)), fifth = u32(b + (late ? 2 : 4));
    }
    ROW_FN void share(int t) {   // the first block and block t begin alike when t is even
        const bool late = codes.late != ((t & 1) != 0);
        const uint32_t first = d[0];
        codes.share(t), share_halves(late ? first >> 16 : first & 0xffffu, t, d);
        fifth = turn_nibbles(late ? fifth : __funnelshift_rc(first, fifth, 16), t);
    }
    ROW_FN void read(const uint8_t* p, int t) { load(p, t), share(t); }
    ROW_FN void at(int g, float (&v)[4]) const { values(codes.c[g], fifth >> (4 * g), d[g >> 1] >> (16 * (g & 1)), v); }
};
template <>
struct Span<QuantFormat::Q5_0, 1> : SpanQ5_0 {
    static constexpr int kBytes = 22;
    uint32_t d, c, fifth;
    ROW_FN void read(const uint8_t* p, int t) { d = u16(p), fifth = p[2 + (t >> 1)] >> (4 * (t & 1)), c = u32_2(p + 6 + 4 * (t & 3)); }
    ROW_FN void at(int, float (&v)[4]) const { values(c, fifth, d, v); }
};

struct SpanQ5_1 {
    ROW_FN static void values(uint32_t c, uint32_t fifth, uint32_t dm, float (&v)[4]) {
        above<5>(nibbles5(c, fifth, threadIdx.x & 7), half(dm), half(dm >> 16), v);
    }
};
template <>
struct Span<QuantFormat::Q5_1, 8> : SpanQ5_1 {
    static constexpr int kBytes = 192;
    WholeCodes<24> codes;
    uint32_t dm[8], fifth;
    ROW_FN void load(const uint8_t* p, int t) { codes.load(p + 8, t), dm[0] = u32(p + 24 * t), fifth = u32(p + 24 * t + 4); }
    ROW_FN void share(int t) { codes.share(t), share_words(dm[0], dm), fifth = turn_nibbles(fifth, t); }
    ROW_FN void read(const uint8_t* p, int t) { load(p, t), share(t); }
    ROW_FN void at(int g, float (&v)[4]) const { values(codes.c[g], fifth >> (4 * g), dm[g], v); }
};
template <>
struct Span<QuantFormat::Q5_1, 1> : SpanQ5_1 {
    static constexpr int kBytes = 24;
    uint32_t dm, c, fifth;
    ROW_FN void read(const uint8_t* p, int t) { dm = u32(p), fifth = p[4 + (t >> 1)] >> (4 * (t & 1)), c = u32(p + 8 + 4 * (t & 3)); }
    ROW_FN void at(int, float (&v)[4]) const { values(c, fifth, dm, v); }
};

/// Q3_K: 32 bytes of third bits, 64 of two-bit codes, 12 of six-bit scales, one FP16 step.  Thread t's word of a plane
/// holds its elements of every group: bit g of the third bits, bits 2 (g & 3) of the codes' half g / 4.
template <>
struct Span<QuantFormat::Q3_K, 8> {
    static constexpr int kBytes = 110;
    uint32_t plane[3], low[2], top, d, shift;
    int side;   ///< which 16 of a group's 32 values, each with a scale
    ROW_FN void load(const uint8_t* p, int t) {   // the planes, then the four words of the scales and the step
        const uint8_t* b = p - (reinterpret_cast<uintptr_t>(p) & 2);
        side = 8 * (t >> 2), shift = 8 * static_cast<uint32_t>(p - b);
#pragma unroll
        for (int i = 0; i < 3; ++i) plane[i] = u32(b + 32 * i + 4 * t);
        d = u32(b + 96 + 4 * min(t, 3));
    }
    ROW_FN void share(int t) {
        const uint32_t w[4] = {plane[0], plane[1], plane[2], d};
        uint32_t tail[4];
#pragma unroll
        for (int i = 0; i < 3; ++i) plane[i] = __funnelshift_rc(w[i], of_thread(t == 0 ? w[i + 1] : w[i], (t + 1) & 7), shift);
#pragma unroll
        for (int i = 0; i < 4; ++i) tail[i] = of_thread(w[3], i);
        low[0] = __funnelshift_rc(tail[0], tail[1], shift), low[1] = __funnelshift_rc(tail[1], tail[2], shift);
        top = __funnelshift_rc(tail[2], tail[3], shift), d = tail[3] >> shift;
    }
    ROW_FN void read(const uint8_t* p, int t) { load(p, t), share(t); }
    ROW_FN void at(int g, float (&v)[4]) const {
        const int h = g >> 2, j = g & 3;
        // the scale's low four bits and top two to bits 1 to 6 of a byte
        const uint32_t sc = (turned(low[j >> 1] >> side, 1 - 4 * h) & 0x001e001eu) | (turned(top >> side, 5 - 4 * h - 2 * (j >> 1)) & 0x00600060u) | 0x00800080u;
        const float step = half(d), s = fmaf(64.0f * step, unit(sc, 2 * (j & 1)), -96.0f * step);
        const uint32_t q = (turned(plane[1 + h], 4 - 2 * j) & 0x30303030u) | (turned(plane[0], 6 - g) & 0x40404040u) | 0x80808080u;
        centred<3, 4>(q, s, v);
    }
};

/// Q2_K: 16 bytes of a scale and a minimum, four bits each, 64 of codes, the FP16 steps of both.
template <>
struct Span<QuantFormat::Q2_K, 8> {
    static constexpr int kBytes = 84;
    uint32_t sm[4], two[2], dm;
    int side;
    ROW_FN void load(const uint8_t* p, int t) {
        side = 8 * (t >> 2);
        two[0] = u32(p + 16 + 4 * t), two[1] = u32(p + 48 + 4 * t), dm = u32(p + (t < 4 ? 4 * t : 80));
    }
    ROW_FN void share(int) {
        const uint32_t w = dm;
#pragma unroll
        for (int i = 0; i < 4; ++i) sm[i] = of_thread(w, i);
        dm = of_thread(w, 4);
    }
    ROW_FN void read(const uint8_t* p, int t) { load(p, t), share(t); }
    ROW_FN void at(int g, float (&v)[4]) const {
        const int h = g >> 2, j = g & 3, i = 2 * (j & 1);
        const uint32_t w = sm[2 * h + (j >> 1)] >> side;
        const float sc = 16.0f * half(dm), mn = 16.0f * half(dm >> 16);
        const float s = fmaf(sc, unit((w << 3 & 0x00780078u) | 0x00800080u, i), -sc);
        const float m = fmaf(-mn, unit((w >> 1 & 0x00780078u) | 0x00800080u, i), mn);
        above<2>((turned(two[h], 5 - 2 * j) & 0x60606060u) | 0x80808080u, s, m, v);
    }
};

}  // namespace basalt::oldgpu::row
