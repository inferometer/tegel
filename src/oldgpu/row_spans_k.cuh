// src/oldgpu/row_spans_k.cuh - row_dot.cuh's Span for the K-quants Q2_K and Q3_K and for Q4_0, Q4_1, Q5_0 and Q5_1.
//
// Four codes are put into one word, each in the upper bits of its byte below a set top bit.  Under the exponent's byte
// 0x3F such a byte is the float 1 + code / 2^bits, so one byte_perm turns a code into a float.  The step to the weight
// is one FMA of exact terms, hence the weight has the one rounding of lowbit_decode.hpp's.
#pragma once

#include "oldgpu/row_dot.cuh"

#include <cstdint>

namespace basalt::oldgpu::row {

/// 1 + (b & 127) / 128 for byte i of w, b, whose top bit is set.
ROW_FN float unit(uint32_t w, int i) { return __uint_as_float(__byte_perm(w, 0x3Fu, 0x4055u | (static_cast<uint32_t>(i) << 8))); }
/// w rotated left; a rotation to the right by r is one to the left by 32 - r.
ROW_FN uint32_t turned(uint32_t w, int left) { return __funnelshift_lc(w, w, static_cast<uint32_t>(left) & 31u); }

/// v[i] = s * (code i - Zero) for the codes of `Bits` bits in w; s times 2^Bits + Zero is exact.
template <int Bits, int Zero>
ROW_FN void centred(uint32_t w, float s, float (&v)[4]) {
    const float a = s * static_cast<float>(1 << Bits), b = s * -static_cast<float>((1 << Bits) + Zero);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = fmaf(a, unit(w, i), b);
}
/// v[i] = s * code i + m, rounded once.
template <int Bits>
ROW_FN void above(uint32_t w, float s, float m, float (&v)[4]) {
    const float a = s * static_cast<float>(1 << Bits);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = fmaf(a, unit(w, i) - 1.0f, m);
}

/// What the blocks of 32 values with nibbles share: byte j holds values j and j + 16, so thread t reads the word of
/// thread t ^ 4 too and takes the other half of it.
struct Nibbles {
    int left;   ///< turns the thread's nibbles to their place
    ROW_FN static uint32_t word_at(int t) { return 4u * static_cast<uint32_t>(t & 3); }
};
struct Nibbles4 : Nibbles {
    ROW_FN void start(int t) { left = t < 4 ? 3 : 31; }
    ROW_FN uint32_t codes(uint32_t c) const { return (turned(c, left) & 0x78787878u) | 0x80808080u; }
};
/// With a plane of fifth bits, of which byte t / 2 holds the thread's four.
struct Nibbles5 : Nibbles {
    int nibble;
    ROW_FN void start(int t) { left = t < 4 ? 2 : 30, nibble = 4 * (t & 1); }
    ROW_FN uint32_t codes(uint32_t c, uint32_t high) const {
        const uint32_t fifth = ((high >> nibble) & 15u) * 0x08102040u;   // bit i to bit 6 of byte i
        return (turned(c, left) & 0x3c3c3c3cu) | (fifth & 0x40404040u) | 0x80808080u;
    }
};

template <int G>
struct Span<QuantFormat::Q4_0, G> : Nibbles4 {
    static constexpr int kBytes = 18 * G;
    uint32_t d[G], c[G];
    ROW_FN void read(const uint8_t* p, int t) {
        start(t);
#pragma unroll
        for (int g = 0; g < G; ++g) d[g] = u16(p + 18 * g), c[g] = u32_2(p + 18 * g + 2 + word_at(t));
    }
    ROW_FN void at(int g, float (&v)[4]) const { centred<4, 8>(codes(c[g]), half(d[g]), v); }
};

template <int G>
struct Span<QuantFormat::Q4_1, G> : Nibbles4 {
    static constexpr int kBytes = 20 * G;
    uint32_t dm[G], c[G];
    ROW_FN void read(const uint8_t* p, int t) {
        start(t);
#pragma unroll
        for (int g = 0; g < G; ++g) dm[g] = u32(p + 20 * g), c[g] = u32(p + 20 * g + 4 + word_at(t));
    }
    ROW_FN void at(int g, float (&v)[4]) const { above<4>(codes(c[g]), half(dm[g]), half(dm[g] >> 16), v); }
};

template <int G>
struct Span<QuantFormat::Q5_0, G> : Nibbles5 {
    static constexpr int kBytes = 22 * G;
    uint32_t d[G], h[G], c[G];
    ROW_FN void read(const uint8_t* p, int t) {
        start(t);
#pragma unroll
        for (int g = 0; g < G; ++g) d[g] = u16(p + 22 * g), h[g] = p[22 * g + 2 + (t >> 1)], c[g] = u32_2(p + 22 * g + 6 + word_at(t));
    }
    ROW_FN void at(int g, float (&v)[4]) const { centred<5, 16>(codes(c[g], h[g]), half(d[g]), v); }
};

template <int G>
struct Span<QuantFormat::Q5_1, G> : Nibbles5 {
    static constexpr int kBytes = 24 * G;
    uint32_t dm[G], h[G], c[G];
    ROW_FN void read(const uint8_t* p, int t) {
        start(t);
#pragma unroll
        for (int g = 0; g < G; ++g) dm[g] = u32(p + 24 * g), h[g] = p[24 * g + 4 + (t >> 1)], c[g] = u32(p + 24 * g + 8 + word_at(t));
    }
    ROW_FN void at(int g, float (&v)[4]) const { above<5>(codes(c[g], h[g]), half(dm[g]), half(dm[g] >> 16), v); }
};

/// Q3_K: 32 bytes of third bits, 64 of two-bit codes, 12 of six-bit scales, one FP16 step.  Thread t's word of a plane
/// holds its elements of every group: bit g of the third bits, bits 2 (g & 3) of the codes' half g / 4.
template <>
struct Span<QuantFormat::Q3_K, 8> {
    static constexpr int kBytes = 110;
    uint32_t third, two[2], low[2], top, d;
    int side;   ///< which 16 of a group's 32 values, each with a scale
    ROW_FN void read(const uint8_t* p, int t) {
        side = 8 * (t >> 2);
        third = u32_2(p + 4 * t), two[0] = u32_2(p + 32 + 4 * t), two[1] = u32_2(p + 64 + 4 * t);
        low[0] = u32_2(p + 96), low[1] = u32_2(p + 100), top = u32_2(p + 104), d = u16(p + 108);
    }
    ROW_FN void at(int g, float (&v)[4]) const {
        const int h = g >> 2, j = g & 3;
        // the scale's low four bits and top two to bits 1 to 6 of a byte
        const uint32_t sc = (turned(low[j >> 1] >> side, 1 - 4 * h) & 0x001e001eu) | (turned(top >> side, 5 - 4 * h - 2 * (j >> 1)) & 0x00600060u) | 0x00800080u;
        const float step = half(d), s = fmaf(64.0f * step, unit(sc, 2 * (j & 1)), -96.0f * step);
        const uint32_t q = (turned(two[h], 4 - 2 * j) & 0x30303030u) | (turned(third, 6 - g) & 0x40404040u) | 0x80808080u;
        centred<3, 4>(q, s, v);
    }
};

/// Q2_K: 16 bytes of a scale and a minimum, four bits each, 64 of codes, the FP16 steps of both.
template <>
struct Span<QuantFormat::Q2_K, 8> {
    static constexpr int kBytes = 84;
    uint32_t sm[4], two[2], dm;
    int side;
    ROW_FN void read(const uint8_t* p, int t) {
        side = 8 * (t >> 2);
#pragma unroll
        for (int i = 0; i < 4; ++i) sm[i] = u32(p + 4 * i);
        two[0] = u32(p + 16 + 4 * t), two[1] = u32(p + 48 + 4 * t), dm = u32(p + 80);
    }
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
