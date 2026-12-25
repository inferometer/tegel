// src/backend/common/lowbit_decode.hpp - scalar host/device decoders for the low-bit row-block formats the old-GPU
// dense path reads on the fly (K-quants Q2_K..Q6_K, IQ4_NL/IQ4_XS, IQ1/IQ2/IQ3 families, Q4_0/Q4_1/Q5_0/Q5_1/Q2_0,
// Q8_0, NVFP4, MXFP4 and MXFP8).
//
// Pure scalar arithmetic: compiles for host (g++ host tests) and CUDA device passes. The GGML table declarations come
// from basalt/ggml/ggml_common.h: the C++ tables for a host build, the CUDA __device__ tables for a .cu translation
// unit (the nvcc host pass never evaluates the device-table branches; those are only reached from device code).
// The formulas match src/backend/common/codec/reference.cpp's block decoders and the per-arch quant_math.hpp ones.
#pragma once

#include "basalt/backend/types.hpp"

#include "lowbit_geometry.hpp"

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

#if defined(__CUDACC__)
#define LOWBIT_HD __host__ __device__
#ifndef GGML_COMMON_DECL
#define GGML_COMMON_DECL_CUDA
#endif
#ifndef GGML_COMMON_IMPL
#define GGML_COMMON_IMPL_CUDA
#endif
#else
#define LOWBIT_HD
#ifndef GGML_COMMON_DECL
#define GGML_COMMON_DECL_CPP
#endif
#ifndef GGML_COMMON_IMPL
#define GGML_COMMON_IMPL_CPP
#endif
#endif
#include "basalt/ggml/ggml_common.h"

namespace basalt::backend::lowbit {

using QuantFormat = basalt::backend::QuantFormat;

LOWBIT_HD inline uint16_t ld16(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}
LOWBIT_HD inline uint32_t ld32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}
LOWBIT_HD inline float bits_f32(uint32_t u) {
    union {
        uint32_t u;
        float f;
    } v;
    v.u = u;
    return v.f;
}
LOWBIT_HD inline float fp16_to_f32(uint16_t h) {
#if defined(__CUDA_ARCH__)
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) {
            f = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                --exp;
            }
            man &= 0x3FFu;
            f = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (man << 13);
    } else {
        f = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    return bits_f32(f);
#endif
}
LOWBIT_HD inline float bf16_to_f32(uint16_t h) { return bits_f32(static_cast<uint32_t>(h) << 16); }
LOWBIT_HD inline float e4m3_to_f32(uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int e = (b >> 3) & 0xF;
    const int m = b & 7;
    if (e == 15 && m == 7) return 0.0f;
    float v;
    if (e == 0) {
        v = static_cast<float>(m) * 0.001953125f;  // 2^-9
    } else {
        v = static_cast<float>(8 + m) * bits_f32(static_cast<uint32_t>(e - 10 + 127) << 23);
    }
    return sign ? -v : v;
}

/// An E2M1 code: 0, 0.5, 1, 1.5, 2, 3, 4, 6 under the sign bit.
LOWBIT_HD inline float e2m1_to_f32(uint32_t c) {
    const float v = static_cast<float>((0x0C080604u >> (8 * (c & 3u))) & 0xFFu), low = static_cast<float>(c & 3u);
    const float a = ((c & 4u) ? v : low) * 0.5f;
    return (c & 8u) ? -a : a;
}
/// NVFP4's scale, unsigned E4M3: bit 7 is ignored, and the NaN code is 0.
LOWBIT_HD inline float ue4m3_to_f32(uint32_t b) { return e4m3_to_f32(static_cast<uint8_t>(b & 127u)); }
/// The MX formats' scale 2^(b - 127); the NaN code is 0.
LOWBIT_HD inline float ue8m0_to_f32(uint32_t b) { return b == 255u ? 0.0f : bits_f32(b == 0 ? 0x00400000u : b << 23); }

LOWBIT_HD inline float fma_f32(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    return fmaf(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

LOWBIT_HD inline float iq4nl_value(uint8_t code) {
    // The 16 int8 levels -127 -104 -83 -65 -49 -35 -22 -10 | 1 13 25 38 53 69 89 113, one byte each.
    const uint64_t k = (code & 8u) ? 0x7159453526190D01ull : 0xF6EADDCFBFAD9881ull;
    return static_cast<float>(static_cast<int8_t>((k >> ((code & 7u) * 8u)) & 0xFFu));
}

LOWBIT_HD inline void q4k_scale_min(int j, const uint8_t* q, int& sc, int& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

LOWBIT_HD inline int q3k_scale(uint32_t a0, uint32_t a1, uint32_t a2, int idx) {
    const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    uint32_t aux[4];
    aux[0] = a0;
    aux[1] = a1;
    aux[2] = a2;
    aux[3] = 0;
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const uint32_t word = aux[idx >> 2];
    const uint8_t b = static_cast<uint8_t>((word >> ((idx & 3) * 8)) & 0xFFu);
    return static_cast<int>(static_cast<int8_t>(b));
}

LOWBIT_HD inline float iq_sign(uint8_t signs, int j) {
#if defined(__CUDACC__) && !defined(__CUDA_ARCH__)
    return 1.0f;  // nvcc host pass: device table unavailable; never reached from host code
#else
    return (signs & kmask_iq2xs[j]) ? -1.0f : 1.0f;
#endif
}
LOWBIT_HD inline float grid_byte_u64(uint64_t grid, int j) {
    return static_cast<float>(static_cast<uint8_t>((grid >> (8 * j)) & 0xFFu));
}
LOWBIT_HD inline float grid_byte_u32(uint32_t grid, int j) {
    return static_cast<float>(static_cast<uint8_t>((grid >> (8 * j)) & 0xFFu));
}

/// Value j, -1, 0 or 1, of an entry of the IQ1 types' grid.
LOWBIT_HD inline float iq1_value(uint32_t entry, int j) {
#if defined(__CUDACC__) && !defined(__CUDA_ARCH__)
    return 0.0f;  // nvcc host pass: device table unavailable; never reached from host code
#elif defined(__CUDACC__)
    return static_cast<float>((iq1s_grid_gpu[entry] >> (8 * (j & 3) + 4 * (j >> 2))) & 3u) - 1.0f;
#else
    return static_cast<float>(static_cast<int8_t>(iq1s_grid[entry] >> (8 * j)));
#endif
}
/// IQ1_M's FP16 scale, a nibble in each of the block's last four 16-bit words.
LOWBIT_HD inline uint16_t iq1m_scale(const uint8_t* p) {
    return static_cast<uint16_t>((p[1] >> 4) | (p[3] & 0xF0u) | ((p[5] & 0xF0u) << 4) | ((p[7] & 0xF0u) << 8));
}

/// Decode element `idx` of one row block of `fmt`; returns the unscaled value (no global scale).
LOWBIT_HD inline float decode_elem(QuantFormat fmt, const uint8_t* blk, int idx) {
    switch (fmt) {
        case QuantFormat::F32:
            return bits_f32(ld32(blk + idx * 4));
        case QuantFormat::F16:
            return fp16_to_f32(ld16(blk + idx * 2));
        case QuantFormat::BF16:
            return bf16_to_f32(ld16(blk + idx * 2));
        case QuantFormat::I8:
            return static_cast<float>(static_cast<int8_t>(blk[idx]));
        case QuantFormat::F8_E4M3:
            return e4m3_to_f32(blk[idx]);
        case QuantFormat::Q4_0: {
            const float d = fp16_to_f32(ld16(blk));
            const uint8_t b = blk[2 + (idx & 15)];
            const int q = (idx < 16) ? (b & 0x0F) : (b >> 4);
            return static_cast<float>(q - 8) * d;
        }
        case QuantFormat::Q4_1: {
            const float d = fp16_to_f32(ld16(blk));
            const float m = fp16_to_f32(ld16(blk + 2));
            const uint8_t b = blk[4 + (idx & 15)];
            const int q = (idx < 16) ? (b & 0x0F) : (b >> 4);
            return static_cast<float>(q) * d + m;
        }
        case QuantFormat::Q5_0: {
            const float d = fp16_to_f32(ld16(blk));
            const uint32_t h = ld32(blk + 2);
            const uint8_t b = blk[6 + (idx & 15)];
            const int j = idx & 15;
            const int q = (idx < 16) ? (b & 0x0F) : (b >> 4);
            const int bit = (idx < 16) ? ((h >> j) & 1u) : ((h >> (j + 16)) & 1u);
            return static_cast<float>((q | (bit << 4)) - 16) * d;
        }
        case QuantFormat::Q5_1: {
            const float d = fp16_to_f32(ld16(blk));
            const float m = fp16_to_f32(ld16(blk + 2));
            const uint32_t h = ld32(blk + 4);
            const uint8_t b = blk[8 + (idx & 15)];
            const int j = idx & 15;
            const int q = (idx < 16) ? (b & 0x0F) : (b >> 4);
            const int bit = (idx < 16) ? ((h >> j) & 1u) : ((h >> (j + 16)) & 1u);
            return static_cast<float>(q | (bit << 4)) * d + m;
        }
        case QuantFormat::Q8_0: {
            const float d = fp16_to_f32(ld16(blk));
            return static_cast<float>(static_cast<int8_t>(blk[2 + idx])) * d;
        }
        case QuantFormat::Q2_0: {
            const float d = fp16_to_f32(ld16(blk));
            const int code = (blk[2 + (idx >> 2)] >> ((idx & 3) * 2)) & 3;
            return static_cast<float>(code - 1) * d;
        }
        case QuantFormat::Q2_K: {
            const float d = fp16_to_f32(ld16(blk + 80));
            const float mn = fp16_to_f32(ld16(blk + 82));
            const uint8_t* scales = blk;
            const uint8_t* qs = blk + 16;
            const int n128 = idx >> 7;
            const int rel = idx & 127;
            const int g = rel >> 4;
            const int l = rel & 15;
            const int j = g >> 1;
            const int sub = g & 1;
            const int qidx = 32 * n128 + 16 * sub + l;
            const int code = (qs[qidx] >> (2 * j)) & 3;
            const uint8_t sc = scales[8 * n128 + g];
            const float dl = d * static_cast<float>(sc & 0x0F);
            const float ml = mn * static_cast<float>(sc >> 4);
            return fma_f32(dl, static_cast<float>(code), -ml);
        }
        case QuantFormat::Q3_K: {
            const float d_all = fp16_to_f32(ld16(blk + 108));
            const uint8_t* hm = blk;
            const uint8_t* q = blk + 32;
            const int n128 = idx >> 7;
            const int rel = idx & 127;
            const int j = rel >> 5;
            const int sub = (rel >> 4) & 1;
            const int l = rel & 15;
            const int is = n128 * 8 + j * 2 + sub;
            const int sc = q3k_scale(ld32(blk + 96), ld32(blk + 100), ld32(blk + 104), is);
            const int qidx = 32 * n128 + 16 * sub + l;
            const int code = (q[qidx] >> (2 * j)) & 3;
            const uint8_t bit = static_cast<uint8_t>(1u << (n128 * 4 + j));
            const int hbit = (hm[16 * sub + l] & bit) ? 0 : 4;
            return d_all * static_cast<float>(sc - 32) * static_cast<float>(code - hbit);
        }
        case QuantFormat::Q4_K: {
            const float d = fp16_to_f32(ld16(blk));
            const float mn = fp16_to_f32(ld16(blk + 2));
            const uint8_t* scales = blk + 4;
            const uint8_t* q = blk + 16;
            const int g64 = idx >> 6;
            const int sub = idx & 63;
            const int high = sub >= 32;
            int sc = 0, m = 0;
            q4k_scale_min(2 * g64 + (high ? 1 : 0), scales, sc, m);
            const uint8_t b = q[g64 * 32 + (sub & 31)];
            const int qv = high ? (b >> 4) : (b & 0x0F);
            return fma_f32(d * static_cast<float>(sc), static_cast<float>(qv), -(mn * static_cast<float>(m)));
        }
        case QuantFormat::Q5_K: {
            const float d = fp16_to_f32(ld16(blk));
            const float mn = fp16_to_f32(ld16(blk + 2));
            const uint8_t* scales = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* ql = blk + 48;
            const int g64 = idx >> 6;
            const int sub = idx & 63;
            const int high = sub >= 32;
            const int l = sub & 31;
            int sc = 0, m = 0;
            q4k_scale_min(2 * g64 + (high ? 1 : 0), scales, sc, m);
            const uint8_t b = ql[g64 * 32 + l];
            const int qv = high ? (b >> 4) : (b & 0x0F);
            const uint8_t mask = static_cast<uint8_t>(high ? (2u << (2 * g64)) : (1u << (2 * g64)));
            const int hb = (qh[l] & mask) ? 16 : 0;
            return fma_f32(d * static_cast<float>(sc), static_cast<float>(qv + hb), -(mn * static_cast<float>(m)));
        }
        case QuantFormat::Q6_K: {
            const float d = fp16_to_f32(ld16(blk + 208));
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            const int n128 = idx >> 7;
            const int rel = idx & 127;
            const int sub = rel >> 5;
            const int l = rel & 31;
            const int qlb = n128 * 64;
            const int qhb = n128 * 32;
            const int is = l >> 4;
            int qv;
            if (sub == 0)
                qv = (ql[qlb + l] & 0x0F) | (((qh[qhb + l] >> 0) & 3) << 4);
            else if (sub == 1)
                qv = (ql[qlb + l + 32] & 0x0F) | (((qh[qhb + l] >> 2) & 3) << 4);
            else if (sub == 2)
                qv = (ql[qlb + l] >> 4) | (((qh[qhb + l] >> 4) & 3) << 4);
            else
                qv = (ql[qlb + l + 32] >> 4) | (((qh[qhb + l] >> 6) & 3) << 4);
            qv -= 32;
            const int sci = n128 * 8 + is + 2 * sub;
            return d * static_cast<float>(sc[sci]) * static_cast<float>(qv);
        }
        case QuantFormat::IQ4_NL: {
            const float d = fp16_to_f32(ld16(blk));
            const uint8_t b = blk[2 + (idx & 15)];
            const uint8_t code = (idx < 16) ? (b & 0x0F) : (b >> 4);
            return d * iq4nl_value(code);
        }
        case QuantFormat::IQ4_XS: {
            const float d = fp16_to_f32(ld16(blk));
            const uint16_t scales_h = ld16(blk + 2);
            const uint8_t* scales_l = blk + 4;
            const uint8_t* qs = blk + 8;
            const int ib = idx >> 5;
            const int within = idx & 31;
            const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                           (((scales_h >> (2 * ib)) & 3) << 4);
            const uint8_t b = qs[ib * 16 + (within & 15)];
            const uint8_t code = (within < 16) ? (b & 0x0F) : (b >> 4);
            return d * static_cast<float>(ls - 32) * iq4nl_value(code);
        }
        case QuantFormat::MXFP4: {
            const uint32_t b = blk[1 + (idx & 15)];
            const uint32_t e = blk[0];   // 2^(e - 128) beside twice the value, so that no byte overflows
            return 2.0f * e2m1_to_f32(idx < 16 ? b & 15u : b >> 4) * bits_f32(e < 2 ? 0x00200000u << e : (e - 1) << 23);
        }
        case QuantFormat::NVFP4: {
            const int s = idx >> 4, j = idx & 15;
            const uint32_t b = blk[4 + 8 * s + (j & 7)];
            return e2m1_to_f32(j < 8 ? b & 15u : b >> 4) * ue4m3_to_f32(blk[s]);
        }
        case QuantFormat::MXFP8:
            return e4m3_to_f32(blk[4 + idx]) * ue8m0_to_f32(blk[idx >> 5]);
        case QuantFormat::IQ1_S: {
            const int g = idx >> 5, l = (idx >> 3) & 3;
            const uint32_t h = ld16(blk + 34 + 2 * g);
            const float d = fp16_to_f32(ld16(blk)) * static_cast<float>(2 * ((h >> 12) & 7u) + 1);
            return d * (iq1_value(blk[2 + 4 * g + l] | (((h >> (3 * l)) & 7u) << 8), idx & 7) + ((h & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA));
        }
        case QuantFormat::IQ1_M: {
            const int g = idx >> 5, l = (idx >> 3) & 3;
            const uint32_t h = blk[32 + 2 * g + (l >> 1)] >> (4 * (l & 1));
            const uint32_t sc = ld16(blk + 48 + 2 * (g >> 1)) >> (6 * (g & 1) + 3 * (l >> 1));
            const float d = fp16_to_f32(iq1m_scale(blk + 48)) * static_cast<float>(2 * (sc & 7u) + 1);
            return d * (iq1_value(blk[4 * g + l] | ((h & 7u) << 8), idx & 7) + ((h & 8u) ? -IQ1M_DELTA : IQ1M_DELTA));
        }
        case QuantFormat::IQ2_XXS:
        case QuantFormat::IQ2_XS:
        case QuantFormat::IQ2_S:
        case QuantFormat::IQ3_XXS:
        case QuantFormat::IQ3_S: {
#if defined(__CUDACC__) && !defined(__CUDA_ARCH__)
            return 0.0f;  // nvcc host pass: device tables unavailable; never called from host code
#else
            if (fmt == QuantFormat::IQ2_XXS) {
                const float d = fp16_to_f32(ld16(blk));
                const uint8_t* qs = blk + 2;
                const int ib32 = idx >> 5, within = idx & 31, l = within >> 3, j = within & 7;
                const uint8_t* p = qs + 8 * ib32;
                const uint32_t aux0 = ld32(p), aux1 = ld32(p + 4);
                const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
                const uint64_t grid = iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
                const uint8_t signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                return db * grid_byte_u64(grid, j) * iq_sign(signs, j);
            }
            if (fmt == QuantFormat::IQ2_XS) {
                const float d = fp16_to_f32(ld16(blk));
                const uint8_t* qs = blk + 2;
                const uint8_t* scales = blk + 66;
                const int ib32 = idx >> 5, within = idx & 31, l = within >> 3, j = within & 7;
                const uint16_t q = ld16(qs + 8 * ib32 + 2 * l);
                const uint64_t grid = iq2xs_grid[q & 511u];
                const uint8_t signs = ksigns_iq2xs[q >> 9];
                const int sc = l < 2 ? (scales[ib32] & 0x0F) : (scales[ib32] >> 4);
                const float dl = d * (0.5f + static_cast<float>(sc)) * 0.25f;
                return dl * grid_byte_u64(grid, j) * iq_sign(signs, j);
            }
            if (fmt == QuantFormat::IQ2_S) {
                const float d = fp16_to_f32(ld16(blk));
                const uint8_t* qs = blk + 2;
                const uint8_t* qh = blk + 66;
                const uint8_t* scales = blk + 74;
                const int ib32 = idx >> 5, within = idx & 31, l = within >> 3, j = within & 7;
                const uint32_t qidx = static_cast<uint32_t>(qs[4 * ib32 + l]) |
                                      (static_cast<uint32_t>(qh[ib32] << (8 - 2 * l)) & 0x300u);
                const uint64_t grid = iq2s_grid[qidx];
                const int sc = l < 2 ? (scales[ib32] & 0x0F) : (scales[ib32] >> 4);
                const float dl = d * (0.5f + static_cast<float>(sc)) * 0.25f;
                const uint8_t signs = qs[32 + 4 * ib32 + l];
                return dl * grid_byte_u64(grid, j) * iq_sign(signs, j);
            }
            if (fmt == QuantFormat::IQ3_XXS) {
                const float d = fp16_to_f32(ld16(blk));
                const uint8_t* qs = blk + 2;
                const uint8_t* scales_and_signs = qs + 64;
                const int ib32 = idx >> 5, within = idx & 31, l = within >> 3, j = within & 7;
                const uint32_t aux = ld32(scales_and_signs + 4 * ib32);
                const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
                const uint8_t* q = qs + 8 * ib32;
                const uint32_t grid = iq3xxs_grid[q[2 * l + (j < 4 ? 0 : 1)]];
                const uint8_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                return db * grid_byte_u32(grid, j & 3) * iq_sign(signs, j);
            }
            // IQ3_S
            {
                const float d = fp16_to_f32(ld16(blk));
                const uint8_t* qs = blk + 2;
                const uint8_t* qh = blk + 66;
                const uint8_t* signs = blk + 74;
                const uint8_t* scales = blk + 106;
                const int ib32 = idx >> 5, within = idx & 31, l = within >> 3, j = within & 7;
                const int sc_idx = ib32 >> 1, half = ib32 & 1;
                const int sc = half == 0 ? (scales[sc_idx] & 0x0F) : (scales[sc_idx] >> 4);
                const float db = d * static_cast<float>(1 + 2 * sc);
                const uint8_t* q = qs + 16 * sc_idx + 8 * half;
                const uint8_t* sg = signs + 8 * sc_idx + 4 * half;
                const uint8_t qhv = qh[2 * sc_idx + half];
                const uint32_t idx1 = static_cast<uint32_t>(q[2 * l + 0]) |
                                      (static_cast<uint32_t>(qhv << (8 - 2 * l)) & 256u);
                const uint32_t idx2 = static_cast<uint32_t>(q[2 * l + 1]) |
                                      (static_cast<uint32_t>(qhv << (7 - 2 * l)) & 256u);
                const uint32_t grid = j < 4 ? iq3s_grid[idx1] : iq3s_grid[idx2];
                return db * grid_byte_u32(grid, j & 3) * iq_sign(sg[l], j);
            }
#endif
        }
        default:
            return 0.0f;
    }
}

}  // namespace basalt::backend::lowbit
