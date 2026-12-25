// src/oldgpu/row_spans_fp.cuh - row_dot.cuh's Span for the floating-point types NVFP4, MXFP4 and MXFP8 and for IQ1_S and
// IQ1_M.  A weight of any of them is a small number times a scale, exact in FP32.
#pragma once

#include "oldgpu/row_spans_k.cuh"

namespace basalt::oldgpu::row {

/// v[i] = half i * unit; even: halves 0 and 2, odd: 1 and 3.
ROW_FN void half_values(uint32_t even, uint32_t odd, float unit, float (&v)[4]) {
    const float2 a = __half22float2(reinterpret_cast<const __half2&>(even)), b = __half22float2(reinterpret_cast<const __half2&>(odd));
    v[0] = a.x * unit, v[1] = b.x * unit, v[2] = a.y * unit, v[3] = b.y * unit;
}

/// Four E2M1 codes, the low nibbles of c's bytes, times `unit`, which is 2^14 times their scale.
ROW_FN void e2m1_values(uint32_t c, float unit, float (&v)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    // these cards convert halves no faster than bytes: the values doubled are the bytes of two words
    const uint32_t m = (c | (c >> 4)) & 0x00ff00ffu, sel = (m | (m >> 8)) & 0x7777u;
    const uint32_t down = ((c >> 3) & 0x01010101u) * 255u;
    const uint32_t q = (__byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel) & down) | (__byte_perm(0x03020100u, 0x0C080604u, sel) & ~down);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = byte_s(q, i) * (unit * 0x1p-15f);
#else
    // a code's three value bits at the top of a half's exponent and mantissa are its value over 2^14
    half_values(((c << 9) & 0x0E000E00u) | ((c << 12) & 0x80008000u), ((c << 1) & 0x0E000E00u) | ((c << 4) & 0x80008000u), unit, v);
#endif
}

/// Blocks of 64 values: a scale (unsigned E4M3) each 16, then their codes, values 0 to 7 in the low nibbles of 8 bytes.
template <int G>
struct Span<QuantFormat::NVFP4, G> {
    static_assert(G % 2 == 0);
    static constexpr int kBytes = 18 * G;
    uint32_t d[G / 2], c[G];
    int nibble, side;
    ROW_FN void read(const uint8_t* p, int t) {
        nibble = 2 * (t & 2), side = 8 * (t >> 2);
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const uint8_t* b = p + 36 * (g >> 1);
            if (g % 2 == 0) d[g >> 1] = u32(b);
            c[g] = u32(b + 4 + 16 * (g & 1) + 8 * (t >> 2) + 4 * (t & 1));
        }
    }
    ROW_FN void at(int g, float (&v)[4]) const {
        // a scale's seven bits as a half are the scale over 2^8; the NaN code is 0
        const uint32_t s = (d[g >> 1] >> (16 * (g & 1) + side)) & 127u;
        e2m1_values((c[g] >> nibble) & 0x0f0f0f0fu, half(s == 127u ? 0u : s << 7) * 0x1p22f, v);
    }
};

/// Blocks of 32 values: a scale 2^(e - 127), then their codes, values 0 to 15 in the low nibbles of 16 bytes.
template <int G>
struct Span<QuantFormat::MXFP4, G> {
    static constexpr int kBytes = 17 * G;
    uint32_t e[G], c[G];
    int nibble;
    ROW_FN void read(const uint8_t* p, int t) {
        nibble = t & 4;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const uint8_t *b = p + 17 * g, *q = b + 1 + 4 * (t & 3);
            const uint32_t off = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(q)) & 3u;
            e[g] = b[0];
            // the word is part of two aligned ones; the second is read only for its bytes in the row
            const uint32_t lo = u32(q - off), hi = off != 0 ? u32(q - off + 4) : 0u;
            c[g] = __funnelshift_rc(lo, hi, 8 * off);
        }
    }
    ROW_FN void at(int g, float (&v)[4]) const {
        e2m1_values((c[g] >> nibble) & 0x0f0f0f0fu, __uint_as_float((e[g] + 14u) << 23), v);   // scales from 2^114 on do not occur
    }
};

/// Blocks of 128 values: four scales 2^(e - 127), then their E4M3 codes, 32 each.
template <int G>
struct Span<QuantFormat::MXFP8, G> {
    static_assert(G % 4 == 0);
    static constexpr int kBytes = 33 * G;
    uint32_t s[G / 4], c[G];
    ROW_FN void read(const uint8_t* p, int t) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const uint8_t* b = p + 132 * (g >> 2);
            if (g % 4 == 0) s[g >> 2] = u32(b);
            c[g] = u32(b + 4 + 32 * (g & 3) + 4 * t);
        }
    }
    ROW_FN void at(int g, float (&v)[4]) const {
        // a code's seven value bits as a half are its value over 2^8; NaN codes do not occur
        const uint32_t e = (s[g >> 2] >> (8 * (g & 3))) & 255u;
        half_values(((c[g] << 7) & 0x3F803F80u) | ((c[g] << 8) & 0x80008000u), ((c[g] >> 1) & 0x3F803F80u) | (c[g] & 0x80008000u),
                    __uint_as_float((e + 8u) << 23), v);
    }
};

/// What the IQ1 types share: eight values of -1, 0 or 1 from an 11-bit index into a grid, shifted up or down by an eighth.
struct SpanIq1 {
    static_assert(IQ1S_DELTA == 0.125f && IQ1M_DELTA == 0.125f);
    /// Values 4 h to 4 h + 3 of a grid entry (iq1s_grid_gpu: value j plus one in nibble 2 j, from j = 4 on in nibble 2 j - 7).
    ROW_FN static void values(uint32_t entry, int h, bool down, float d, float (&v)[4]) {
        const uint32_t q = (turned(entry, 5 - 4 * h) & 0x60606060u) | 0x80808080u;   // as floats 1 + code / 4
        const float a = 4.0f * d, b = d * (down ? -5.125f : -4.875f);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = fmaf(a, unit(q, i), b);
    }
};

template <>
struct Span<QuantFormat::IQ1_S, 8> : SpanIq1 {
    static constexpr int kBytes = 50;
    uint32_t d, h[8], e[8];
    int t_;
    ROW_FN void read(const uint8_t* p, int t) {
        const int l = t >> 1;
        t_ = t, d = u16(p);
#pragma unroll
        for (int g = 0; g < 8; ++g) h[g] = u16(p + 34 + 2 * g), e[g] = iq1s_grid_gpu[p[2 + 4 * g + l] | (((h[g] >> (3 * l)) & 7u) << 8)];
    }
    ROW_FN void at(int g, float (&v)[4]) const {
        values(e[g], t_ & 1, h[g] & 0x8000u, half(d) * static_cast<float>(((h[g] >> 11) & 14u) + 1u), v);
    }
};

template <>
struct Span<QuantFormat::IQ1_M, 8> : SpanIq1 {
    static constexpr int kBytes = 56;
    uint32_t sc[4], h[8], e[8];
    int t_;
    ROW_FN void read(const uint8_t* p, int t) {
        const int l = t >> 1;
        t_ = t;
#pragma unroll
        for (int i = 0; i < 4; ++i) sc[i] = u16(p + 48 + 2 * i);
#pragma unroll
        for (int g = 0; g < 8; ++g) h[g] = p[32 + 2 * g + (l >> 1)] >> (4 * (l & 1)), e[g] = iq1s_grid_gpu[p[4 * g + l] | ((h[g] & 7u) << 8)];
    }
    ROW_FN void at(int g, float (&v)[4]) const {
        const float d = half((sc[0] >> 12) | ((sc[1] >> 8) & 0xF0u) | ((sc[2] >> 4) & 0xF00u) | (sc[3] & 0xF000u));
        const uint32_t s = (sc[g >> 1] >> (6 * (g & 1) + 3 * (t_ >> 2))) & 7u;
        values(e[g], t_ & 1, h[g] & 8u, d * static_cast<float>(2u * s + 1u), v);
    }
};

}  // namespace basalt::oldgpu::row
