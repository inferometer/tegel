// src/backend/arch/pascal/quant_math.hpp - scalar quant codec math shared by the Pascal device kernels and the host
// CPU path/tests.
//
// Pure C++ (no CUDA headers) so the same formulas compile on the host (g++) and inside nvcc device code. The scalar
// decoders follow the canonical oracle in include/basalt/artifact/dequant.hpp (MIT, Basalt) and the ggml reference
// dequantizers in src/kernels/cpu/ggml/ggml_quants.c (MIT, llama.cpp commit 3cf03257f2, Copyright (c) 2023-2026 The
// ggml authors). Software E2M1/E4M3/BF16 conversion helpers follow the Inferrum Ampere backend's quant_math.hpp
// (T4, fork-owned; itself adapted from 2TimesMeta/basalt-sm86-port's sm86 patch, MIT, and dunkman/Basalt-Ampere,
// MIT); see THIRD_PARTY_LICENSES. Copied for the Pascal backend because Pascal has no hardware BF16/FP8/FP4
// conversion either (and no tensor cores), so every non-element format is decoded in software inside the generic
// warp-dot kernels. sm_60/sm_61 have no hardware FP8/FP4/INT8-tensor-core instructions; the only native dot
// instruction is `__dp4a` (sm_61 only) used by kernels/gemm_kernels.cu for Q8_0/I8.
//
// Supported natural formats on the Pascal backend are the ones decoded here (software on-the-fly decode in kernels;
// NVFP4/MXFP8 are additionally repackable to Q8_0 through the shared T3 codec for Pascal's Repack policy; scalar-only
// IQ1/IQ2/IQ3 formats are load-time Repack to Q8_0). Formats not implemented here (TQ, EXL3, STQ, Q8P planes,
// NVFP4_PLANES whole-matrix planes) report SupportLevel::None / Repack from the backend codec; see codec_pascal.cpp.
#pragma once

#include "basalt/backend/stages/moe.hpp"
#include "basalt/backend/types.hpp"

#include "../../common/lowbit_decode.hpp"

#include <cmath>
#include <cstdint>
#include <string>

#if defined(__CUDACC__)
#define BASALT_PAS_HD __host__ __device__
#else
#define BASALT_PAS_HD
#endif

namespace basalt::backend::arch::pascal {

// ---- raw bit helpers -----------------------------------------------------------------------------------------

BASALT_PAS_HD inline uint16_t pas_rd16(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

BASALT_PAS_HD inline uint32_t pas_rd32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

BASALT_PAS_HD inline float pas_bits_f32(uint32_t u) {
    union {
        uint32_t u;
        float f;
    } v;
    v.u = u;
    return v.f;
}

BASALT_PAS_HD inline uint32_t pas_f32_bits(float f) {
    union {
        uint32_t u;
        float f;
    } v;
    v.f = f;
    return v.u;
}

BASALT_PAS_HD inline float pas_pow2i(int e) {
    // Normal floats only (exponent range [-126, 127]); all E4M3/E2M1 scales are in range.
    return pas_bits_f32(static_cast<uint32_t>(e + 127) << 23);
}

// fp16 -> fp32, subnormals/inf/nan included (transcribed from include/basalt/artifact/dequant.hpp, MIT Basalt).
BASALT_PAS_HD inline float pas_fp16_to_f32(uint16_t h) {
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
    return pas_bits_f32(f);
}

BASALT_PAS_HD inline float pas_bf16_to_f32(uint16_t h) {
    return pas_bits_f32(static_cast<uint32_t>(h) << 16);
}

// Round-to-nearest-even fp32 -> bf16 (for BF16 outputs).
BASALT_PAS_HD inline uint16_t pas_f32_to_bf16(float f) {
    const uint32_t u = pas_f32_bits(f);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) return static_cast<uint16_t>(u >> 16);
    const uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding) >> 16);
}

// ---- E4M3 / E2M1 software conversions (Pascal has no hardware FP8/FP4 cvt) -----------------------------------
//
// E4M3 (FN) finite table: 0x7F/0xFF are NaN and decode to 0 (matches include/basalt/artifact/dequant.hpp). Every
// finite E4M3 value is exact in fp16/bf16, so the software path is bit-identical to the sm89 instruction.

BASALT_PAS_HD inline float pas_e4m3_to_f32(uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int e = (b >> 3) & 0xF;
    const int m = b & 7;
    if (e == 15 && m == 7) return 0.0f;  // ggml/dequant.hpp treat the E4M3 NaN code as 0
    float v;
    if (e == 0) {
        v = static_cast<float>(m) * pas_pow2i(-9);
    } else {
        v = static_cast<float>(8 + m) * pas_pow2i(e - 10);
    }
    return sign ? -v : v;
}

// UE4M3 scale byte of one NVFP4 block as half the E4M3 magnitude (the doubled E2M1 code table in dequant.hpp is
// multiplied by this). Bit 7 is ignored and 0x7F is 0 (matches dequant.hpp ue4m3_to_fp32_half).
BASALT_PAS_HD inline float pas_ue4m3_to_f32_half(uint8_t x) {
    x &= 0x7Fu;
    if (x == 0 || x == 0x7F) return 0.0f;
    const int e = (x >> 3) & 0xF;
    const int m = x & 7;
    float raw;
    if (e == 0) {
        raw = static_cast<float>(m) * pas_pow2i(-9);
    } else {
        raw = static_cast<float>(8 + m) * pas_pow2i(e - 10);
    }
    return raw * 0.5f;
}

// E2M1 (FP4) nibble as its true value: magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6}, bit 3 is the sign.
BASALT_PAS_HD inline float pas_e2m1_to_f32(uint8_t nibble) {
    const float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[nibble & 7u];
    return (nibble & 8u) ? -v : v;
}

// E2M1 magnitudes doubled (matches dequant.hpp kvalues_fp4, used with pas_ue4m3_to_f32_half / pas_e8m0_half).
BASALT_PAS_HD inline float pas_e2m1_doubled(uint8_t nibble) {
    const float kMag[8] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f};
    const float v = kMag[nibble & 7u];
    return (nibble & 8u) ? -v : v;
}

// The eight E2M1 magnitudes as FP16 bit patterns (low 16 bits), from 2TimesMeta/basalt-sm86-port (MIT).
BASALT_PAS_HD inline uint16_t pas_e2m1_f16_bits(uint8_t nibble) {
    const uint16_t kMag[8] = {0x0000u, 0x3800u, 0x3C00u, 0x3E00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u};
    return static_cast<uint16_t>(kMag[nibble & 7u] | ((nibble & 8u) ? 0x8000u : 0u));
}

// E8M0 half scale for MXFP4 (exact bit construction from dequant.hpp e8m0_to_fp32_half).
BASALT_PAS_HD inline float pas_e8m0_half(uint8_t x) {
    const uint32_t bits = x < 2u ? (0x00200000u << x) : (static_cast<uint32_t>(x - 1u) << 23);
    return pas_bits_f32(bits);
}

// E8M0 scale for MXFP8 (from dequant.hpp ue8m0_to_fp32; 0xFF -> 0).
BASALT_PAS_HD inline float pas_ue8m0_to_f32(uint8_t x) {
    if (x == 0xFFu) return 0.0f;
    const uint32_t bits = x == 0u ? 0x00400000u : (static_cast<uint32_t>(x) << 23);
    return pas_bits_f32(bits);
}

// The IQ4_NL codebook (verbatim from ggml-common.h kvalues_iq4nl via artifact/dequant.hpp).
BASALT_PAS_HD inline float pas_iq4nl_value(uint8_t code) {
    const int8_t kValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                       1,    13,   25,  38,  53,  69,  89,  113};
    return static_cast<float>(kValues[code & 15u]);
}

// ---- format support / block geometry -------------------------------------------------------------------------

BASALT_PAS_HD inline bool pas_format_is_supported(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::F32:
        case QuantFormat::F16:
        case QuantFormat::BF16:
        case QuantFormat::Q8_0:
        case QuantFormat::Q8_1:
        case QuantFormat::Q8_K:
        case QuantFormat::Q4_0:
        case QuantFormat::Q4_1:
        case QuantFormat::Q5_0:
        case QuantFormat::Q5_1:
        case QuantFormat::Q2_0:
        case QuantFormat::Q2_K:
        case QuantFormat::Q3_K:
        case QuantFormat::Q4_K:
        case QuantFormat::Q5_K:
        case QuantFormat::Q6_K:
        case QuantFormat::IQ4_NL:
        case QuantFormat::IQ4_XS:
        case QuantFormat::IQ2_XXS:
        case QuantFormat::IQ2_XS:
        case QuantFormat::IQ2_S:
        case QuantFormat::IQ3_XXS:
        case QuantFormat::IQ3_S:
        case QuantFormat::NVFP4:
        case QuantFormat::MXFP4:
        case QuantFormat::MXFP8:
        case QuantFormat::I8:
        case QuantFormat::F8_E4M3:
            return true;
        default:
            return false;
    }
}

/// True for raw element formats (no block header); false for block-quantized formats.
BASALT_PAS_HD inline bool pas_format_is_element(QuantFormat fmt) {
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

/// Raw element byte size (element formats only).
BASALT_PAS_HD inline int pas_element_bytes(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::F32: return 4;
        case QuantFormat::F16:
        case QuantFormat::BF16: return 2;
        case QuantFormat::I8:
        case QuantFormat::F8_E4M3: return 1;
        default: return 0;
    }
}

/// Formats whose `scales` pointer is an array of per-row fp32 scales (rows entries). All other quantized formats use
/// `scales` (when present) as one global fp32 scale.
BASALT_PAS_HD inline bool pas_format_uses_row_scales(QuantFormat fmt) {
    return fmt == QuantFormat::I8 || fmt == QuantFormat::F8_E4M3;
}

/// Block geometry for the formats decoded in this header. Mirrors backend::quant_block_geometry (T0).
BASALT_PAS_HD inline bool pas_format_geometry(QuantFormat fmt, int& elems, int& bytes) {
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

/// Bytes occupied by `cols` elements of one row of `fmt` (block formats round cols up to whole blocks).
BASALT_PAS_HD inline int64_t pas_format_row_bytes(QuantFormat fmt, int64_t cols) {
    int elems = 0, bytes = 0;
    if (!pas_format_geometry(fmt, elems, bytes)) return 0;
    const int64_t blocks = (cols + elems - 1) / elems;
    return blocks * bytes;
}

// ---- scalar element decode -----------------------------------------------------------------------------------

BASALT_PAS_HD inline void pas_q4k_scale_min(int j, const uint8_t* q, int& sc, int& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

/// Signed 6-bit scale from the packed Q3_K scales bytes, index 0..15 (same aux repack as dequantize_q3_K).
BASALT_PAS_HD inline int pas_q3k_scale(uint32_t a0, uint32_t a1, uint32_t a2, int idx) {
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

/// Decode one element `idx` (0 .. block_elems-1) from a block of `fmt`.
/// Returns the unscaled value: callers apply the per-row/global scale for I8/F8_E4M3 and optional global scale for
/// quantized block formats.
BASALT_PAS_HD inline float pas_decode_elem(QuantFormat fmt, const uint8_t* blk, int idx) {
    switch (fmt) {
        case QuantFormat::F32:
            return pas_bits_f32(pas_rd32(blk + idx * 4));
        case QuantFormat::F16:
            return pas_fp16_to_f32(pas_rd16(blk + idx * 2));
        case QuantFormat::BF16:
            return pas_bf16_to_f32(pas_rd16(blk + idx * 2));
        case QuantFormat::I8:
            return static_cast<float>(static_cast<int8_t>(blk[idx]));
        case QuantFormat::F8_E4M3:
            return pas_e4m3_to_f32(blk[idx]);
        case QuantFormat::Q4_0: {
            const float d = pas_fp16_to_f32(pas_rd16(blk));
            const uint8_t b = blk[2 + (idx & 15)];
            const int q = (idx < 16) ? (b & 0x0F) : (b >> 4);
            return static_cast<float>(q - 8) * d;
        }
        case QuantFormat::Q4_1: {
            const float d = pas_fp16_to_f32(pas_rd16(blk));
            const float m = pas_fp16_to_f32(pas_rd16(blk + 2));
            const uint8_t b = blk[4 + (idx & 15)];
            const int q = (idx < 16) ? (b & 0x0F) : (b >> 4);
            return static_cast<float>(q) * d + m;
        }
        case QuantFormat::Q5_0: {
            const float d = pas_fp16_to_f32(pas_rd16(blk));
            const uint32_t h = pas_rd32(blk + 2);
            const uint8_t b = blk[6 + (idx & 15)];
            const int j = idx & 15;
            const int q = (idx < 16) ? (b & 0x0F) : (b >> 4);
            const int bit = (idx < 16) ? ((h >> j) & 1u) : ((h >> (j + 16)) & 1u);
            return static_cast<float>((q | (bit << 4)) - 16) * d;
        }
        case QuantFormat::Q5_1: {
            const float d = pas_fp16_to_f32(pas_rd16(blk));
            const float m = pas_fp16_to_f32(pas_rd16(blk + 2));
            const uint32_t h = pas_rd32(blk + 4);
            const uint8_t b = blk[8 + (idx & 15)];
            const int j = idx & 15;
            const int q = (idx < 16) ? (b & 0x0F) : (b >> 4);
            const int bit = (idx < 16) ? ((h >> j) & 1u) : ((h >> (j + 16)) & 1u);
            return static_cast<float>(q | (bit << 4)) * d + m;
        }
        case QuantFormat::Q8_0: {
            const float d = pas_fp16_to_f32(pas_rd16(blk));
            return static_cast<float>(static_cast<int8_t>(blk[2 + idx])) * d;
        }
        case QuantFormat::Q8_1: {
            const float d = pas_fp16_to_f32(pas_rd16(blk));
            return static_cast<float>(static_cast<int8_t>(blk[4 + idx])) * d;
        }
        case QuantFormat::Q8_K: {
            const float d = pas_bits_f32(pas_rd32(blk));
            return static_cast<float>(static_cast<int8_t>(blk[4 + idx])) * d;
        }
        case QuantFormat::Q2_0: {
            const float d = pas_fp16_to_f32(pas_rd16(blk));
            const int code = (blk[2 + (idx >> 2)] >> ((idx & 3) * 2)) & 3;
            return static_cast<float>(code - 1) * d;
        }
        case QuantFormat::Q2_K: {
            const float d = pas_fp16_to_f32(pas_rd16(blk + 80));
            const float mn = pas_fp16_to_f32(pas_rd16(blk + 82));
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
            return dl * static_cast<float>(code) - ml;
        }
        case QuantFormat::Q3_K: {
            const float d_all = pas_fp16_to_f32(pas_rd16(blk + 108));
            const uint8_t* hm = blk;
            const uint8_t* q = blk + 32;
            const int n128 = idx >> 7;
            const int rel = idx & 127;
            const int j = rel >> 5;
            const int sub = (rel >> 4) & 1;
            const int l = rel & 15;
            const int is = n128 * 8 + j * 2 + sub;
            const int sc = pas_q3k_scale(pas_rd32(blk + 96), pas_rd32(blk + 100), pas_rd32(blk + 104), is);
            const int qidx = 32 * n128 + 16 * sub + l;
            const int code = (q[qidx] >> (2 * j)) & 3;
            const uint8_t bit = static_cast<uint8_t>(1u << (n128 * 4 + j));
            const int hbit = (hm[16 * sub + l] & bit) ? 0 : 4;
            return d_all * static_cast<float>(sc - 32) * static_cast<float>(code - hbit);
        }
        case QuantFormat::Q4_K: {
            const float d = pas_fp16_to_f32(pas_rd16(blk));
            const float mn = pas_fp16_to_f32(pas_rd16(blk + 2));
            const uint8_t* scales = blk + 4;
            const uint8_t* q = blk + 16;
            const int g64 = idx >> 6;
            const int sub = idx & 63;
            const int high = sub >= 32;
            int sc = 0, m = 0;
            pas_q4k_scale_min(2 * g64 + (high ? 1 : 0), scales, sc, m);
            const uint8_t b = q[g64 * 32 + (sub & 31)];
            const int qv = high ? (b >> 4) : (b & 0x0F);
            return d * static_cast<float>(sc) * static_cast<float>(qv) - mn * static_cast<float>(m);
        }
        case QuantFormat::Q5_K: {
            const float d = pas_fp16_to_f32(pas_rd16(blk));
            const float mn = pas_fp16_to_f32(pas_rd16(blk + 2));
            const uint8_t* scales = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* ql = blk + 48;
            const int g64 = idx >> 6;
            const int sub = idx & 63;
            const int high = sub >= 32;
            const int l = sub & 31;
            int sc = 0, m = 0;
            pas_q4k_scale_min(2 * g64 + (high ? 1 : 0), scales, sc, m);
            const uint8_t b = ql[g64 * 32 + l];
            const int qv = high ? (b >> 4) : (b & 0x0F);
            const uint8_t mask = static_cast<uint8_t>(high ? (2u << (2 * g64)) : (1u << (2 * g64)));
            const int hb = (qh[l] & mask) ? 16 : 0;
            return d * static_cast<float>(sc) * static_cast<float>(qv + hb) - mn * static_cast<float>(m);
        }
        case QuantFormat::Q6_K: {
            const float d = pas_fp16_to_f32(pas_rd16(blk + 208));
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
            const float d = pas_fp16_to_f32(pas_rd16(blk));
            const uint8_t b = blk[2 + (idx & 15)];
            const uint8_t code = (idx < 16) ? (b & 0x0F) : (b >> 4);
            return d * pas_iq4nl_value(code);
        }
        case QuantFormat::IQ4_XS: {
            const float d = pas_fp16_to_f32(pas_rd16(blk));
            const uint16_t scales_h = pas_rd16(blk + 2);
            const uint8_t* scales_l = blk + 4;
            const uint8_t* qs = blk + 8;
            const int ib = idx >> 5;
            const int within = idx & 31;
            const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                           (((scales_h >> (2 * ib)) & 3) << 4);
            const uint8_t b = qs[ib * 16 + (within & 15)];
            const uint8_t code = (within < 16) ? (b & 0x0F) : (b >> 4);
            return d * static_cast<float>(ls - 32) * pas_iq4nl_value(code);
        }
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
            return pas_e2m1_doubled(code) * pas_ue4m3_to_f32_half(blk[s]);
        }
        case QuantFormat::MXFP4: {
            const float d = pas_e8m0_half(blk[0]);
            const uint8_t b = blk[1 + (idx & 15)];
            const uint8_t code = (idx < 16) ? (b & 0x0F) : (b >> 4);
            return pas_e2m1_doubled(code) * d;
        }
        case QuantFormat::MXFP8: {
            const int s = idx >> 5;
            const int j = idx & 31;
            return pas_e4m3_to_f32(blk[4 + 32 * s + j]) * pas_ue8m0_to_f32(blk[s]);
        }
        default:
            return 0.0f;
    }
}

/// Decode a whole block (or element row chunk) to FP32. `out` needs at least the geometry element count.
BASALT_PAS_HD inline void pas_dequant_block(QuantFormat fmt, const uint8_t* blk, float* out) {
    int elems = 0, bytes = 0;
    if (!pas_format_geometry(fmt, elems, bytes)) return;
    if (pas_format_is_element(fmt)) {
        out[0] = pas_decode_elem(fmt, blk, 0);
        return;
    }
    for (int i = 0; i < elems; ++i) out[i] = pas_decode_elem(fmt, blk, i);
}

/// Decode one row of `cols` elements from `row_ptr` into `out` (host or device), applying `row_scale` for I8/F8 and
/// `global_scale` (may be null) for block formats. Returns the number of elements written.
BASALT_PAS_HD inline int64_t pas_dequant_row(QuantFormat fmt, const uint8_t* row_ptr, int64_t cols, float row_scale,
                                            float global_scale, float* out) {
    int elems = 0, bytes = 0;
    if (!pas_format_geometry(fmt, elems, bytes)) return 0;
    if (pas_format_is_element(fmt)) {
        const int eb = bytes;
        const float s = row_scale;
        for (int64_t j = 0; j < cols; ++j) {
            float v = pas_decode_elem(fmt, row_ptr + j * eb, 0);
            if (pas_format_uses_row_scales(fmt)) v *= s;
            out[j] = v;
        }
        return cols;
    }
    const int64_t nb = (cols + elems - 1) / elems;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* bp = row_ptr + b * bytes;
        const int64_t base = b * elems;
        for (int i = 0; i < elems && base + i < cols; ++i) out[base + i] = pas_decode_elem(fmt, bp, i);
    }
    if (global_scale != 1.0f && global_scale != 0.0f) {
        for (int64_t j = 0; j < cols; ++j) out[j] *= global_scale;
    }
    return cols;
}

// ---- activation / routing / rope helpers --------------------------------------------------------------------

BASALT_PAS_HD inline float pas_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

BASALT_PAS_HD inline float pas_silu(float x) { return x / (1.0f + expf(-x)); }

BASALT_PAS_HD inline float pas_softplus(float x) {
    // Stable softplus: log1p(exp(x)) for x <= 20, linear above (matches upstream gdn gate expression).
    return x > 20.0f ? x : log1pf(expf(x));
}

BASALT_PAS_HD inline float pas_gelu(float x) {
    return 0.5f * x * (1.0f + ::erff(x * 0.70710678118654752440f));
}

BASALT_PAS_HD inline float pas_gelu_approx(float x) {
    const float c = 0.7978845608028654f;  // sqrt(2/pi)
    return 0.5f * x * (1.0f + ::tanhf(c * (x + 0.044715f * x * x * x)));
}

BASALT_PAS_HD inline float pas_activation(ActivationKind act, float g, float u, float clamp) {
    if (clamp > 0.0f) {
        if (g > clamp) g = clamp;
        if (u > clamp) u = clamp;
        if (u < -clamp) u = -clamp;
    }
    switch (act) {
        case ActivationKind::SwiGLU:
        case ActivationKind::SiLU:
            return pas_silu(g) * u;
        case ActivationKind::GELU:
            return pas_gelu(g) * u;
        case ActivationKind::GELUApprox:
            return pas_gelu_approx(g) * u;
        case ActivationKind::ReLU2: {
            const float r = g > 0.0f ? g : 0.0f;
            return r * r * u;
        }
        case ActivationKind::Identity:
            return g * u;
    }
    return pas_silu(g) * u;
}

/// True when `act` can be applied to a single ungated input (rejects SwiGLU, which needs a gate). GELU/GELUApprox/
/// SiLU/Identity apply their single-input form; ReLU2 is relu(u)^2.
BASALT_PAS_HD inline bool pas_activation_ungated_supported(ActivationKind act) {
    return act == ActivationKind::ReLU2 || act == ActivationKind::GELU || act == ActivationKind::GELUApprox ||
           act == ActivationKind::SiLU || act == ActivationKind::Identity;
}

/// Single-input activation for ungated experts and shared experts. SwiGLU/gated forms are refused by prepare/launch;
/// this helper returns 0.0f for them rather than silently inventing a second operand.
BASALT_PAS_HD inline float pas_activation_ungated(ActivationKind act, float u, float clamp) {
    if (clamp > 0.0f) {
        if (u > clamp) u = clamp;
        if (u < -clamp) u = -clamp;
    }
    switch (act) {
        case ActivationKind::ReLU2: {
            const float r = u > 0.0f ? u : 0.0f;
            return r * r;
        }
        case ActivationKind::GELU:
            return pas_gelu(u);
        case ActivationKind::GELUApprox:
            return pas_gelu_approx(u);
        case ActivationKind::SiLU:
            return pas_silu(u);
        case ActivationKind::Identity:
            return u;
        default:
            return 0.0f;
    }
}

/// Mamba-2 time step: softplus(dt_raw + dt_bias) with NO lower clamp (dt < 0.001 and < 1e-6 are preserved; a
/// time_step_min clamp breaks long-context recall). Matches kernel mamba_kernels.cu.
BASALT_PAS_HD inline float pas_mamba2_dt(float dt_raw, float dt_bias) {
    return pas_softplus(dt_raw + dt_bias);
}

/// Mamba-2 selective scan single state update for one (head,p,n) element and one token:
/// s' = s * dA + (dt * x[p]) * B[g,n]. Matches kernel mamba_kernels.cu and the host reference oracle.
BASALT_PAS_HD inline float pas_mamba2_step(float s, float dA, float dtx, float b) {
    return fmaf(s, dA, dtx * b);
}

BASALT_PAS_HD inline float pas_router_score(RouterScore score, float x) {
    switch (score) {
        case RouterScore::Softmax:
            return x;
        case RouterScore::Sigmoid:
            return pas_sigmoid(x);
        case RouterScore::SqrtSoftplus:
            return sqrtf(pas_softplus(x));
    }
    return x;
}

/// Softmax over `scores[0..n-1]` (in place). Not used for RouterScore::Softmax softcap handling beyond simple max
/// subtraction; deterministic and shared by host test and device kernel.
BASALT_PAS_HD inline void pas_softmax_inplace(float* scores, int n) {
    float mx = scores[0];
    for (int i = 1; i < n; ++i)
        if (scores[i] > mx) mx = scores[i];
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        scores[i] = expf(scores[i] - mx);
        sum += scores[i];
    }
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (int i = 0; i < n; ++i) scores[i] *= inv;
}

/// RoPE pair frequency for pair i in [0, rot_dim/2): theta^(-2i/rot_dim), with the simple Linear/Dynamic/YaRN
/// adjustments the Pascal generic attention stage uses. `pos` is the logical position; returns {cos, sin}.
BASALT_PAS_HD inline void pas_rope_cos_sin(const RopeDesc& rope, int pair, int head_dim, float pos, float& c,
                                          float& s) {
    const int rot = rope.rot_dim > 0 ? rope.rot_dim : (rope.theta > 0.0f ? head_dim : 0);
    if (pair >= rot / 2 || rope.theta <= 0.0f) {
        c = 1.0f;
        s = 0.0f;
        return;
    }
    float freq = expf(-(2.0f * static_cast<float>(pair) / static_cast<float>(rot)) * logf(rope.theta));
    float pos_eff = pos;
    float mscale = 1.0f;
    if (rope.scaling == RopeDesc::Scaling::Linear || rope.scaling == RopeDesc::Scaling::Dynamic) {
        if (rope.scale > 0.0f) pos_eff = pos / rope.scale;
    } else if (rope.scaling == RopeDesc::Scaling::YaRN) {
        // YaRN dim ramp: interpolate between original and extrapolated frequency using beta_fast/beta_slow.
        const float factor = rope.factor > 0.0f ? rope.factor : 1.0f;
        if (factor > 1.0f) {
            const float orig = rope.original_context > 0 ? static_cast<float>(rope.original_context) : 2048.0f;
            const float bf = rope.beta_fast > 0.0f ? rope.beta_fast : 32.0f;
            const float bs = rope.beta_slow > 0.0f ? rope.beta_slow : 1.0f;
            // wavelength in tokens = 2*pi / freq; ramp 1 (extrapolated) for short wavelength, 0 (interpolated) for long
            const float wl = 6.28318530717958647692f / freq;
            float ramp = (wl > 0.0f) ? (orig / wl) : 0.0f;
            // beta_fast/slow are cycle counts over the original context; map to a frequency ramp.
            const float hi = bf;
            const float lo = bs;
            ramp = (ramp - lo) / (hi - lo > 1e-6f ? (hi - lo) : 1.0f);
            if (ramp < 0.0f) ramp = 0.0f;
            if (ramp > 1.0f) ramp = 1.0f;
            freq = freq * ((1.0f - ramp) / factor + (1.0f - (1.0f - ramp)) * 1.0f);
            mscale = rope.mscale > 0.0f ? rope.mscale : 1.0f;
        }
    }
    const float angle = pos_eff * freq;
    c = cosf(angle) * mscale;
    s = sinf(angle) * mscale;
}

// ---- router top-k host/device pageable helper ---------------------------------------------------------------

/// Non-finite test using the raw IEEE-754 exponent bits (NaN and +/-Inf are non-finite; host and device agree
/// without relying on compiler math macros).
BASALT_PAS_HD inline bool pas_f32_finite(float v) {
    return (pas_f32_bits(v) & 0x7F800000u) != 0x7F800000u;
}

/// Default per-expert byte stride for an ExpertMatLaunch whose expert_stride was left <= 0: the whole
/// [rows][row_bytes] matrix (never a single row). Returns 0 when either factor is non-positive (invalid geometry).
BASALT_PAS_HD inline int64_t pas_expert_default_stride(int64_t row_bytes, int64_t rows) {
    return row_bytes > 0 && rows > 0 ? row_bytes * rows : 0;
}

/// Scalar router top-k oracle matching the pascal device kernel.
///
/// Computes gate scores from `logits[0..n_expert-1]`, applies softcap and the score function / softmax, then picks
/// top_k ids/weights with deterministic lowest-index tie-breaking, optional normalize and routed_scale.
///
/// `bias` (optional [n_expert]) and `route_flags` select the semantics:
///   * default (bit clear, legacy): bias is added to the logits before softcap/score and affects both selection and
///     weights (the same work[] value drives both).
///   * kRouteBiasSelectionOnly set: ids = top-k of (unbiased gate score + bias) (Softmax: capped unbiased logit +
///     bias), while weights are the unbiased gate scores / unbiased softmax probabilities of the chosen experts,
///     normalized over the chosen unbiased weights when `normalize` is set, times `routed_scale`. Matches upstream
///     Basalt kernels::router_select semantics.
///
/// Deterministic degenerate handling: if any expert's logit/bias/score/key is non-finite, fewer than top_k finite
/// candidates exist, normalize is set with a non-finite/non-positive weight sum (zero or underflow), or a normalized/
/// scaled output weight is non-finite, all ids_out[k] are set to -1 and all weights_out[k] to 0.0f, *status_out (when
/// given) is kRouterStatusDegenerate, and the function returns false. normalize=false with zero weights remains a
/// defined Ok row. A valid row sets kRouterStatusOk and returns true.
/// Deliberate upstream difference: Basalt kernels::router_select masks an individual NaN expert (key -inf, score 0)
/// and divides normalised weights by sum + 1e-20; here any non-finite logit/bias/key poisons the whole row (strict
/// visibility) and zero/underflow normalised sums are degenerate, so callers cannot rely on -inf/NaN expert masks.
BASALT_PAS_HD inline bool pas_route_topk(const float* logits, int n_expert, int top_k, RouterScore score, bool normalize,
                          float routed_scale, float softcap, float* scores_work, int32_t* ids_out, float* weights_out,
                          const float* bias = nullptr, uint32_t route_flags = 0, uint32_t* status_out = nullptr) {
    const bool selection_only = (route_flags & kRouteBiasSelectionOnly) != 0;
    bool bad = (route_flags & ~kRouteBiasSelectionOnly) != 0;
    for (int e = 0; e < n_expert; ++e) {
        if (selection_only) {
            const float raw = logits[e];
            if (!pas_f32_finite(raw)) bad = true;
            float v = raw;
            if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
            if (!pas_f32_finite(v)) bad = true;
            if (bias != nullptr && !pas_f32_finite(bias[e])) bad = true;
            if (score == RouterScore::Softmax) {
                scores_work[e] = v;
            } else {
                scores_work[e] = pas_router_score(score, v);
                if (!pas_f32_finite(scores_work[e])) bad = true;
            }
        } else {
            float v = logits[e];
            if (bias != nullptr) v += bias[e];
            if (!pas_f32_finite(v)) bad = true;
            if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
            if (!pas_f32_finite(v)) bad = true;
            scores_work[e] = v;
        }
    }
    if (score == RouterScore::Softmax) {
        pas_softmax_inplace(scores_work, n_expert);
        for (int e = 0; e < n_expert; ++e)
            if (!pas_f32_finite(scores_work[e])) bad = true;
    } else if (!selection_only) {
        for (int e = 0; e < n_expert; ++e) {
            scores_work[e] = pas_router_score(score, scores_work[e]);
            if (!pas_f32_finite(scores_work[e])) bad = true;
        }
    }
    if (bad) {
        for (int k = 0; k < top_k; ++k) {
            ids_out[k] = -1;
            weights_out[k] = 0.0f;
        }
        if (status_out != nullptr) *status_out = kRouterStatusDegenerate;
        return false;
    }
    // Repeated argmax with lowest-index tie break; selected ids are skipped on later rounds.
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int best = -1;
        float best_v = 0.0f;
        float best_w = 0.0f;
        for (int e = 0; e < n_expert; ++e) {
            bool taken = false;
            for (int j = 0; j < k; ++j)
                if (ids_out[j] == e) {
                    taken = true;
                    break;
                }
            if (taken) continue;
            float key;
            if (!selection_only) {
                key = scores_work[e];
            } else if (score == RouterScore::Softmax) {
                float v = logits[e];
                if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
                key = v + (bias != nullptr ? bias[e] : 0.0f);
            } else {
                key = scores_work[e] + (bias != nullptr ? bias[e] : 0.0f);
            }
            if (!pas_f32_finite(key)) bad = true;
            if (best < 0 || key > best_v) {
                best_v = key;
                best = e;
                best_w = scores_work[e];
            }
        }
        if (bad || best < 0 || !pas_f32_finite(best_w)) {
            bad = true;
            break;
        }
        ids_out[k] = best;
        weights_out[k] = best_w;
        sum += best_w;
    }
    if (bad || (normalize && (!pas_f32_finite(sum) || !(sum > 0.0f)))) {
        for (int k = 0; k < top_k; ++k) {
            ids_out[k] = -1;
            weights_out[k] = 0.0f;
        }
        if (status_out != nullptr) *status_out = kRouterStatusDegenerate;
        return false;
    }
    if (normalize) {
        for (int k = 0; k < top_k; ++k) weights_out[k] /= sum;
    }
    for (int k = 0; k < top_k; ++k) {
        weights_out[k] *= routed_scale;
        if (!pas_f32_finite(weights_out[k])) bad = true;
    }
    if (bad) {
        for (int k = 0; k < top_k; ++k) {
            ids_out[k] = -1;
            weights_out[k] = 0.0f;
        }
        if (status_out != nullptr) *status_out = kRouterStatusDegenerate;
        return false;
    }
    if (status_out != nullptr) *status_out = kRouterStatusOk;
    return true;
}


// ---- router status helpers (host) and expert I8/F8_E4M3 scale guard --------------------------------------------

/// Device bytes needed for the [rows] router status words (caller aligns the scratch offset as needed).
inline uint64_t pas_router_status_bytes(int rows) {
    return rows > 0 ? static_cast<uint64_t>(rows) * sizeof(uint32_t) : 0;
}

/// RouterOut::status binding: keeps a caller-supplied device status buffer, otherwise points it into scratch at
/// `offset` (stored back into out.status so callers can inspect the persisted per-row words; lifetime = scratch).
inline uint32_t* pas_router_status_bind(RouterOut& out, void* scratch_base, uint64_t offset, int rows) {
    if (out.status == nullptr && scratch_base != nullptr && rows > 0) {
        out.status = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(scratch_base) + offset);
    }
    return out.status;
}

/// Counts host status words that are not kRouterStatusOk; optionally reports the first offending row index.
inline int pas_router_status_bad_rows(const uint32_t* host_status, int rows, int* first_bad = nullptr) {
    if (first_bad != nullptr) *first_bad = -1;
    if (host_status == nullptr || rows <= 0) return 0;
    int bad = 0;
    for (int i = 0; i < rows; ++i) {
        if (host_status[i] != kRouterStatusOk) {
            if (first_bad != nullptr && *first_bad < 0) *first_bad = i;
            ++bad;
        }
    }
    return bad;
}

/// Converts host-readable RouterOut.status words into a Result: Error (actionable message with row count/index) if
/// any row is kRouterStatusDegenerate, Ok otherwise.
inline Result pas_router_status_result(const uint32_t* host_status, int rows, const char* what) {
    int first = -1;
    const int bad = pas_router_status_bad_rows(host_status, rows, &first);
    if (bad == 0) return {};
    return error(std::string(what != nullptr ? what : "router") + ": degenerate router status in " +
                 std::to_string(bad) + " of " + std::to_string(rows) + " row(s) (first row " +
                 std::to_string(first) +
                 "); ids=-1 and weights=0 were written for degenerate rows (see RouterOut.status)");
}

}  // namespace basalt::backend::arch::pascal
