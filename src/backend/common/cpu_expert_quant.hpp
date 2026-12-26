// src/backend/common/cpu_expert_quant.hpp - shared host scalar format geometry/decoders and activations for the CPU
// expert path (OpTable::cpu / CpuExpertPlan). Fork-owned common code: all four old-GPU backends call the same
// implementation instead of carrying four copies of the scalar bridge.
//
// The decoder formulas follow the canonical scalar oracle include/basalt/artifact/dequant.hpp (MIT, Basalt) and the
// ggml reference dequantizers in src/kernels/cpu/ggml/ggml_quants.c (MIT, llama.cpp commit 3cf03257f2, Copyright
// (c) 2023-2026 The ggml authors). They mirror the per-arch quant_math.hpp format support exactly so behavior does
// not change with the backend family.  The AVX2 rows (cpu_expert_avx2.cpp, cpu_expert_rows_*.cpp) give the same bits; the
// formats without one, and rows that are not whole blocks, stay on this scalar path.
#pragma once

#include "basalt/backend/types.hpp"
#include "backend/common/expert_math.hpp"
#include "backend/common/lowbit_decode.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace basalt::backend::common::cpu_detail {

inline uint16_t rd16(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

inline uint32_t rd32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline float bits_f32(uint32_t u) {
    float f;
    static_assert(sizeof(f) == sizeof(u), "fp32 size");
    std::memcpy(&f, &u, sizeof f);
    return f;
}

inline float pow2i(int e) {
    return bits_f32(static_cast<uint32_t>(e + 127) << 23);
}

// fp16 -> fp32 including subnormals/inf/nan.
inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) & 1u;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) {
            f = sign << 31;
        } else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) {
                man <<= 1;
                --exp;
            }
            man &= 0x3FFu;
            f = (sign << 31) | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        f = (sign << 31) | 0x7F800000u | (man << 13);
    } else {
        f = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
    }
    return bits_f32(f);
}

inline float bf16_to_f32(uint16_t h) { return bits_f32(static_cast<uint32_t>(h) << 16); }

inline float e4m3_to_f32(uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int e = (b >> 3) & 0xF;
    const int m = b & 7;
    if (e == 15 && m == 7) return 0.0f;  // NaN code treated as 0 by the scalar oracle
    float v;
    if (e == 0) {
        v = static_cast<float>(m) * pow2i(-9);
    } else {
        v = static_cast<float>(8 + m) * pow2i(e - 10);
    }
    return sign ? -v : v;
}

inline float ue4m3_to_f32_half(uint8_t x) {
    x &= 0x7Fu;
    if (x == 0 || x == 0x7F) return 0.0f;
    const int e = (x >> 3) & 0xF;
    const int m = x & 7;
    float raw;
    if (e == 0) {
        raw = static_cast<float>(m) * pow2i(-9);
    } else {
        raw = static_cast<float>(8 + m) * pow2i(e - 10);
    }
    return raw * 0.5f;
}

inline float e2m1_doubled(uint8_t nibble) {
    const float kMag[8] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f};
    const float v = kMag[nibble & 7u];
    return (nibble & 8u) ? -v : v;
}

inline float e8m0_half(uint8_t x) {
    const uint32_t bits = x < 2u ? (0x00200000u << x) : (static_cast<uint32_t>(x - 1u) << 23);
    return bits_f32(bits);
}

inline float ue8m0_to_f32(uint8_t x) {
    if (x == 0xFFu) return 0.0f;
    const uint32_t bits = x == 0u ? 0x00400000u : (static_cast<uint32_t>(x) << 23);
    return bits_f32(bits);
}

inline float iq4nl_value(uint8_t code) {
    static constexpr int8_t kValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                            1,    13,   25,  38,  53,  69,  89,  113};
    return static_cast<float>(kValues[code & 15u]);
}

// ---- format geometry / support ----------------------------------------------------------------------------------

inline bool format_geometry(QuantFormat fmt, int& elems, int& bytes) {
    switch (fmt) {
        case QuantFormat::F32: elems = 1; bytes = 4; return true;
        case QuantFormat::F16:
        case QuantFormat::BF16: elems = 1; bytes = 2; return true;
        case QuantFormat::F8_E4M3:
        case QuantFormat::I8: elems = 1; bytes = 1; return true;
        case QuantFormat::Q4_0: elems = 32; bytes = 18; return true;
        case QuantFormat::Q4_1: elems = 32; bytes = 20; return true;
        case QuantFormat::Q5_0: elems = 32; bytes = 22; return true;
        case QuantFormat::Q5_1: elems = 32; bytes = 24; return true;
        case QuantFormat::Q8_0: elems = 32; bytes = 34; return true;
        case QuantFormat::Q8_1: elems = 32; bytes = 36; return true;
        case QuantFormat::Q2_K: elems = 256; bytes = 84; return true;
        case QuantFormat::Q3_K: elems = 256; bytes = 110; return true;
        case QuantFormat::Q4_K: elems = 256; bytes = 144; return true;
        case QuantFormat::Q5_K: elems = 256; bytes = 176; return true;
        case QuantFormat::Q6_K: elems = 256; bytes = 210; return true;
        case QuantFormat::Q8_K: elems = 256; bytes = 292; return true;
        case QuantFormat::IQ4_NL: elems = 32; bytes = 18; return true;
        case QuantFormat::IQ4_XS: elems = 256; bytes = 136; return true;
        case QuantFormat::IQ1_S: elems = 256; bytes = 50; return true;
        case QuantFormat::IQ1_M: elems = 256; bytes = 56; return true;
        case QuantFormat::IQ2_XXS: elems = 256; bytes = 66; return true;
        case QuantFormat::IQ2_XS: elems = 256; bytes = 74; return true;
        case QuantFormat::IQ2_S: elems = 256; bytes = 82; return true;
        case QuantFormat::IQ3_XXS: elems = 256; bytes = 98; return true;
        case QuantFormat::IQ3_S: elems = 256; bytes = 110; return true;
        case QuantFormat::MXFP4: elems = 32; bytes = 17; return true;
        case QuantFormat::NVFP4: elems = 64; bytes = 36; return true;
        case QuantFormat::MXFP8: elems = 128; bytes = 132; return true;
        case QuantFormat::Q2_0: elems = 64; bytes = 18; return true;
        default: return false;
    }
}

inline bool format_supported(QuantFormat fmt) {
    int elems = 0, bytes = 0;
    return format_geometry(fmt, elems, bytes);
}

inline bool format_is_element(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::F32:
        case QuantFormat::F16:
        case QuantFormat::BF16:
        case QuantFormat::I8:
        case QuantFormat::F8_E4M3:
            return true;
        default:
            return false;
    }
}

inline int element_bytes(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::F32: return 4;
        case QuantFormat::F16:
        case QuantFormat::BF16: return 2;
        case QuantFormat::I8:
        case QuantFormat::F8_E4M3: return 1;
        default: return 0;
    }
}

inline int64_t format_row_bytes(QuantFormat fmt, int64_t cols) {
    int elems = 0, bytes = 0;
    if (!format_geometry(fmt, elems, bytes)) return 0;
    const int64_t blocks = (cols + elems - 1) / elems;
    return blocks * bytes;
}

// ---- scalar element decode --------------------------------------------------------------------------------------

inline void q4k_scale_min(int j, const uint8_t* q, int& sc, int& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

inline int q3k_scale(uint32_t a0, uint32_t a1, uint32_t a2, int idx) {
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
    const int wi = idx >> 2;
    const uint32_t word = aux[wi];
    const uint8_t b = static_cast<uint8_t>((word >> ((idx & 3) * 8)) & 0xFFu);
    return static_cast<int>(static_cast<int8_t>(b));
}

inline float decode_elem(QuantFormat fmt, const uint8_t* blk, int idx) {
    switch (fmt) {
        case QuantFormat::F32:
            return bits_f32(rd32(blk + idx * 4));
        case QuantFormat::F16:
            return fp16_to_f32(rd16(blk + idx * 2));
        case QuantFormat::BF16:
            return bf16_to_f32(rd16(blk + idx * 2));
        case QuantFormat::I8:
            return static_cast<float>(static_cast<int8_t>(blk[idx]));
        case QuantFormat::F8_E4M3:
            return e4m3_to_f32(blk[idx]);
        case QuantFormat::Q4_0: {
            const float d = fp16_to_f32(rd16(blk));
            const uint8_t b = blk[2 + (idx & 15)];
            const int q = (idx < 16) ? (b & 0x0F) : (b >> 4);
            return static_cast<float>(q - 8) * d;
        }
        case QuantFormat::Q4_1: {
            const float d = fp16_to_f32(rd16(blk));
            const float m = fp16_to_f32(rd16(blk + 2));
            const uint8_t b = blk[4 + (idx & 15)];
            const int q = (idx < 16) ? (b & 0x0F) : (b >> 4);
            return static_cast<float>(q) * d + m;
        }
        case QuantFormat::Q5_0: {
            const float d = fp16_to_f32(rd16(blk));
            const uint32_t h = rd32(blk + 2);
            const uint8_t b = blk[6 + (idx & 15)];
            const int j = idx & 15;
            const int q = (idx < 16) ? (b & 0x0F) : (b >> 4);
            const int bit = (idx < 16) ? ((h >> j) & 1u) : ((h >> (j + 16)) & 1u);
            return static_cast<float>((q | (bit << 4)) - 16) * d;
        }
        case QuantFormat::Q5_1: {
            const float d = fp16_to_f32(rd16(blk));
            const float m = fp16_to_f32(rd16(blk + 2));
            const uint32_t h = rd32(blk + 4);
            const uint8_t b = blk[8 + (idx & 15)];
            const int j = idx & 15;
            const int q = (idx < 16) ? (b & 0x0F) : (b >> 4);
            const int bit = (idx < 16) ? ((h >> j) & 1u) : ((h >> (j + 16)) & 1u);
            return static_cast<float>(q | (bit << 4)) * d + m;
        }
        case QuantFormat::Q8_0: {
            const float d = fp16_to_f32(rd16(blk));
            return static_cast<float>(static_cast<int8_t>(blk[2 + idx])) * d;
        }
        case QuantFormat::Q8_1: {
            const float d = fp16_to_f32(rd16(blk));
            return static_cast<float>(static_cast<int8_t>(blk[4 + idx])) * d;
        }
        case QuantFormat::Q8_K: {
            const float d = bits_f32(rd32(blk));
            return static_cast<float>(static_cast<int8_t>(blk[4 + idx])) * d;
        }
        case QuantFormat::Q2_0: {
            const float d = fp16_to_f32(rd16(blk));
            const int code = (blk[2 + (idx >> 2)] >> ((idx & 3) * 2)) & 3;
            return static_cast<float>(code - 1) * d;
        }
        case QuantFormat::Q2_K: {
            const float d = fp16_to_f32(rd16(blk + 80));
            const float mn = fp16_to_f32(rd16(blk + 82));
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
            return std::fma(dl, static_cast<float>(code), -ml);
        }
        case QuantFormat::Q3_K: {
            const float d_all = fp16_to_f32(rd16(blk + 108));
            const uint8_t* hm = blk;
            const uint8_t* q = blk + 32;
            const int n128 = idx >> 7;
            const int rel = idx & 127;
            const int j = rel >> 5;
            const int sub = (rel >> 4) & 1;
            const int l = rel & 15;
            const int is = n128 * 8 + j * 2 + sub;
            const int sc = q3k_scale(rd32(blk + 96), rd32(blk + 100), rd32(blk + 104), is);
            const int qidx = 32 * n128 + 16 * sub + l;
            const int code = (q[qidx] >> (2 * j)) & 3;
            const uint8_t bit = static_cast<uint8_t>(1u << (n128 * 4 + j));
            const int hbit = (hm[16 * sub + l] & bit) ? 0 : 4;
            return d_all * static_cast<float>(sc - 32) * static_cast<float>(code - hbit);
        }
        case QuantFormat::Q4_K: {
            const float d = fp16_to_f32(rd16(blk));
            const float mn = fp16_to_f32(rd16(blk + 2));
            const uint8_t* scales = blk + 4;
            const uint8_t* q = blk + 16;
            const int g64 = idx >> 6;
            const int sub = idx & 63;
            const int high = sub >= 32;
            int sc = 0, m = 0;
            q4k_scale_min(2 * g64 + (high ? 1 : 0), scales, sc, m);
            const uint8_t b = q[g64 * 32 + (sub & 31)];
            const int qv = high ? (b >> 4) : (b & 0x0F);
            return std::fma(d * static_cast<float>(sc), static_cast<float>(qv), -(mn * static_cast<float>(m)));
        }
        case QuantFormat::Q5_K: {
            const float d = fp16_to_f32(rd16(blk));
            const float mn = fp16_to_f32(rd16(blk + 2));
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
            return std::fma(d * static_cast<float>(sc), static_cast<float>(qv + hb), -(mn * static_cast<float>(m)));
        }
        case QuantFormat::Q6_K: {
            const float d = fp16_to_f32(rd16(blk + 208));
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
            const float d = fp16_to_f32(rd16(blk));
            const uint8_t b = blk[2 + (idx & 15)];
            const uint8_t code = (idx < 16) ? (b & 0x0F) : (b >> 4);
            return d * iq4nl_value(code);
        }
        case QuantFormat::IQ4_XS: {
            const float d = fp16_to_f32(rd16(blk));
            const uint16_t scales_h = rd16(blk + 2);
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
        case QuantFormat::IQ1_S:
        case QuantFormat::IQ1_M:
        case QuantFormat::IQ2_XXS:
        case QuantFormat::IQ2_XS:
        case QuantFormat::IQ2_S:
        case QuantFormat::IQ3_XXS:
        case QuantFormat::IQ3_S:
            return basalt::backend::lowbit::decode_elem(fmt, blk, idx);
        case QuantFormat::NVFP4: {
            const int s = idx >> 4;
            const int within = idx & 15;
            const uint8_t b = blk[4 + 8 * s + (within & 7)];
            const uint8_t code = (within < 8) ? (b & 0x0F) : (b >> 4);
            return e2m1_doubled(code) * ue4m3_to_f32_half(blk[s]);
        }
        case QuantFormat::MXFP4: {
            const float d = e8m0_half(blk[0]);
            const uint8_t b = blk[1 + (idx & 15)];
            const uint8_t code = (idx < 16) ? (b & 0x0F) : (b >> 4);
            return e2m1_doubled(code) * d;
        }
        case QuantFormat::MXFP8: {
            const int s = idx >> 5;
            const int j = idx & 31;
            return e4m3_to_f32(blk[4 + 32 * s + j]) * ue8m0_to_f32(blk[s]);
        }
        default:
            return 0.0f;
    }
}

// Scalar row dot product (the correctness reference and fallback for non-SIMD formats), in the lane and reduction order
// of expert_math.hpp.
template <typename Weight>
inline float dot_weights(const Weight& weight, int64_t cols, const float* x) {
    float lane[expert_math::kLanes] = {};
    for (int64_t j = 0; j < cols; ++j)
        lane[j % expert_math::kLanes] = std::fma(weight(j), x[j], lane[j % expert_math::kLanes]);
    for (int off = expert_math::kLanes / 2; off > 0; off /= 2)
        for (int l = 0; l < off; ++l) lane[l] += lane[l + off];
    return lane[0];
}

inline float dot_row(QuantFormat fmt, const uint8_t* row, int64_t cols, const float* x) {
    int elems = 0, bytes = 0;
    if (!format_geometry(fmt, elems, bytes)) return 0.0f;
    return dot_weights([&](int64_t j) { return decode_elem(fmt, row + (j / elems) * bytes, static_cast<int>(j % elems)); },
                       cols, x);
}

/// Bytes of a scale in a matrix of this type stored by column (expert_math::ByColumn); 0: the type has no such order.
inline int by_column_scale_bytes(QuantFormat fmt) { return fmt == QuantFormat::MXFP4 ? 1 : fmt == QuantFormat::Q4_0 ? 2 : 0; }

/// Row r of an MXFP4 or Q4_0 matrix stored by column; at.scale_bytes is by_column_scale_bytes(fmt).
inline float dot_by_column(QuantFormat fmt, const uint8_t* m, const expert_math::ByColumn& at, int r, const float* x) {
    return dot_weights([&](int64_t j) {
        const int c = static_cast<int>(j);
        const uint8_t code = static_cast<uint8_t>((m[at.code(r, c)] >> at.shift(r)) & 0x0F);
        if (fmt == QuantFormat::Q4_0) return static_cast<float>(code - 8) * fp16_to_f32(rd16(m + at.scale(r, c)));
        return e2m1_doubled(code) * e8m0_half(m[at.scale(r, c)]);
    }, at.cols, x);
}

// ---- activations (no clamp/softcap fields exist in CpuExpertPlan) ------------------------------------------------

using expert_math::silu;

inline float gelu(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752440f)); }

inline float gelu_approx(float x) {
    const float c = 0.7978845608028654f;
    return 0.5f * x * (1.0f + std::tanh(c * (x + 0.044715f * x * x * x)));
}

inline float activation_gated(ActivationKind act, float g, float u) {
    switch (act) {
        case ActivationKind::SwiGLU:
        case ActivationKind::SiLU:
            return silu(g) * u;
        case ActivationKind::GELU:
            return gelu(g) * u;
        case ActivationKind::GELUApprox:
            return gelu_approx(g) * u;
        case ActivationKind::ReLU2: {
            const float r = g > 0.0f ? g : 0.0f;
            return r * r * u;
        }
        case ActivationKind::Identity:
            return g * u;
    }
    return silu(g) * u;
}

inline bool activation_ungated_supported(ActivationKind act) {
    return act == ActivationKind::ReLU2 || act == ActivationKind::GELU || act == ActivationKind::GELUApprox ||
           act == ActivationKind::SiLU || act == ActivationKind::Identity;
}

inline float activation_ungated(ActivationKind act, float u) {
    switch (act) {
        case ActivationKind::ReLU2: {
            const float r = u > 0.0f ? u : 0.0f;
            return r * r;
        }
        case ActivationKind::GELU:
            return gelu(u);
        case ActivationKind::GELUApprox:
            return gelu_approx(u);
        case ActivationKind::SiLU:
            return silu(u);
        case ActivationKind::Identity:
            return u;
        default:
            return 0.0f;
    }
}

}  // namespace basalt::backend::common::cpu_detail
