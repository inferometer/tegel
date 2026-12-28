// src/models/qwen4exp/backend_ext_math.cuh - host/device scalar math shared by the Qwen4 extension host reference
// (backend_ext_host.cpp) and its portable CUDA kernels (backend_ext_kernels.cu).
//
// Supported weight formats for matrix ops: linear_format_supported() (backend_ext.hpp).  The K-quant decoders below
// are transcribed from ggml (llama.cpp 3cf03257f219, MIT) via the fork's exact scalar codec
// (src/backend/common/codec/reference.cpp); the low-bit blocks reuse backend/common/lowbit_decode.hpp, the same
// shared decoders the old-GPU codec stages and host tests verify against that reference.  Unsupported formats are
// refused by the callers before decoding (never silently skipped).
#pragma once

#include "basalt/backend/types.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "backend/common/lowbit_decode.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define Q4_HD __host__ __device__
#define Q4_INLINE __device__ __forceinline__
#else
#define Q4_HD
#define Q4_INLINE inline
#endif

namespace basalt::models::qwen4exp::backend_ext::math {

using backend::QuantFormat;

Q4_HD inline uint16_t rd16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

Q4_HD inline uint32_t rd32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

Q4_HD inline float bits_to_f32(uint32_t bits) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float f;
    std::memcpy(&f, &bits, sizeof bits);
    return f;
#endif
}

Q4_HD inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                --exp;
            }
            man &= 0x3FFu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    return bits_to_f32(bits);
}

Q4_HD inline float bf16_to_f32(uint16_t h) {
    return bits_to_f32(static_cast<uint32_t>(h) << 16);
}

Q4_HD inline float exp_f32(float x) {
#if defined(__CUDA_ARCH__)
    return expf(x);
#else
    return std::exp(x);
#endif
}

Q4_HD inline float log1p_f32(float x) {
#if defined(__CUDA_ARCH__)
    return log1pf(x);
#else
    return std::log1p(x);
#endif
}

Q4_HD inline float sqrt_f32(float x) {
#if defined(__CUDA_ARCH__)
    return sqrtf(x);
#else
    return std::sqrt(x);
#endif
}

Q4_HD inline float rsqrt_f32(float x) {
#if defined(__CUDA_ARCH__)
    return rsqrtf(x);
#else
    return 1.0f / std::sqrt(x);
#endif
}

Q4_HD inline float sigmoid(float x) { return 1.0f / (1.0f + exp_f32(-x)); }
Q4_HD inline float silu(float x) { return x / (1.0f + exp_f32(-x)); }
Q4_HD inline float softplus(float x) { return x > 20.0f ? x : log1p_f32(exp_f32(x)); }

// ---- QSA shared scalar helpers ---------------------------------------------------------------------------------

Q4_HD inline uint32_t f32_to_bits(float f) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#else
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
#endif
}

/// The nearest BF16 value, ties to even.
Q4_HD inline float round_bf16(float v) {
    const uint32_t u = f32_to_bits(v);
    return bits_to_f32((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
}

/// IEEE round-to-nearest-even f32 -> fp16 bits (the fork's single converter, include/basalt/kernels/f16_bits.hpp).
Q4_HD inline uint16_t f32_to_fp16(float f) { return basalt::kernels::f16_from_f32(f); }
Q4_HD inline float fp16_bits_to_f32(uint16_t h) { return basalt::kernels::f32_from_f16(h); }

Q4_HD inline float abs_f32(float x) {
#if defined(__CUDA_ARCH__)
    return fabsf(x);
#else
    return std::fabs(x);
#endif
}
Q4_HD inline float min_f32(float a, float b) {
#if defined(__CUDA_ARCH__)
    return fminf(a, b);
#else
    return a < b ? a : b;
#endif
}
Q4_HD inline float max_f32(float a, float b) {
#if defined(__CUDA_ARCH__)
    return fmaxf(a, b);
#else
    return a > b ? a : b;
#endif
}
Q4_HD inline float floor_f32(float x) {
#if defined(__CUDA_ARCH__)
    return floorf(x);
#else
    return std::floor(x);
#endif
}
Q4_HD inline float copysign_f32(float mag, float sgn) {
#if defined(__CUDA_ARCH__)
    return copysignf(mag, sgn);
#else
    return std::copysign(mag, sgn);
#endif
}
Q4_HD inline bool finite_f32(float x) {
#if defined(__CUDA_ARCH__)
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}
Q4_HD inline int round_nearest_even_i32(float x) {
#if defined(__CUDA_ARCH__)
    return __float2int_rn(x);
#else
    return static_cast<int>(std::nearbyint(x));
#endif
}

/// The q8_1 finite clamp (basalt/kernels/q8_1_finite.hpp): values past fp16's max are held to +-65504, NaN stays
/// NaN.  Shared by F16 KV append (f16_from_f32(q8_1_finite(x))) and INT8 KV group quantization.
Q4_HD inline float clamp_half_finite(float v) {
    return abs_f32(v) > 65504.0f ? copysign_f32(65504.0f, v) : v;
}

/// INT8 KV group (KV_Q8_GROUP = 64 values) quantization parameters, transcribed from
/// basalt/kernels/q8_1_finite.hpp::q8_group_quant: scale = fp16(min(amax / 127, 65504)), codes are rounded to
/// nearest-even against the stored fp16 scale and clamped to qcap so code*scale stays finite.
struct Q8Group {
    uint16_t sbits = 0;
    float sf = 0.0f;
    int qcap = 0;
};

Q4_HD inline Q8Group q8_group_quant(float amax) {
    const uint16_t sbits = amax > 0.0f ? f32_to_fp16(min_f32(amax / 127.0f, 65504.0f)) : 0;
    const float sf = fp16_bits_to_f32(sbits);
    const int qcap = sf > 0.0f ? static_cast<int>(min_f32(127.0f, floor_f32(65504.0f / sf))) : 0;
    return {sbits, sf, qcap};
}

Q4_HD inline int8_t q8_group_code(float x, const Q8Group& g) {
    if (!(g.sf > 0.0f)) return 0;
    int q = round_nearest_even_i32(x / g.sf);
    if (q > g.qcap) q = g.qcap;
    if (q < -g.qcap) q = -g.qcap;
    return static_cast<int8_t>(q);
}

/// Total-order key over f32 for the QSA top-k rule (numpy sort order): +0.0 equals -0.0, NaN maps to 0 (below all
/// finite/infinite keys).  Matches upstream qsa_select_common.cuh::order_key / qsa.cu::order_key.
Q4_HD inline uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = f32_to_bits(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

/// One partial NEOX rope pair: (a, b) -> (a*c - b*s, a*s + b*c).
Q4_HD inline void rope_neox_pair(float a, float b, float c, float s, float& oa, float& ob) {
    oa = a * c - b * s;
    ob = a * s + b * c;
}

/// Elements and bytes per block, or 0 for formats that linear_format_supported() does not name / element formats (elems=1 for element formats).
Q4_HD inline constexpr int64_t block_elems(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::F32:
        case QuantFormat::F16:
        case QuantFormat::BF16: return 1;
        case QuantFormat::Q8_0:
        case QuantFormat::Q4_0:
        case QuantFormat::Q4_1:
        case QuantFormat::Q5_0:
        case QuantFormat::Q5_1:
        case QuantFormat::IQ4_NL: return 32;
        case QuantFormat::Q2_0: return 64;
        case QuantFormat::Q3_K:
        case QuantFormat::Q4_K:
        case QuantFormat::Q5_K:
        case QuantFormat::Q6_K:
        case QuantFormat::IQ2_XXS:
        case QuantFormat::IQ2_XS:
        case QuantFormat::IQ2_S:
        case QuantFormat::IQ3_XXS:
        case QuantFormat::IQ3_S:
        case QuantFormat::IQ4_XS: return 256;
        default: return 0;
    }
}

Q4_HD inline constexpr int64_t block_bytes(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::F32: return 4;
        case QuantFormat::F16:
        case QuantFormat::BF16: return 2;
        case QuantFormat::Q8_0: return 34;
        case QuantFormat::IQ4_NL:
        case QuantFormat::Q4_0:
        case QuantFormat::Q2_0: return 18;
        case QuantFormat::Q4_1: return 20;
        case QuantFormat::Q5_0: return 22;
        case QuantFormat::Q5_1: return 24;
        case QuantFormat::Q3_K: return 110;
        case QuantFormat::Q4_K: return 144;
        case QuantFormat::Q5_K: return 176;
        case QuantFormat::Q6_K: return 210;
        case QuantFormat::IQ2_XXS: return 66;
        case QuantFormat::IQ2_XS: return 74;
        case QuantFormat::IQ2_S: return 82;
        case QuantFormat::IQ3_XXS: return 98;
        case QuantFormat::IQ3_S: return 110;
        case QuantFormat::IQ4_XS: return 136;
        default: return 0;
    }
}

/// Row byte stride for `cols` columns, or -1 when the format is unsupported or cols is not a whole number of
/// blocks (element formats require cols > 0; block formats require cols % block_elems == 0).
Q4_HD inline int64_t row_bytes(QuantFormat fmt, int64_t cols) {
    if (cols <= 0) return -1;
    const int64_t elems = block_elems(fmt);
    const int64_t bytes = block_bytes(fmt);
    if (elems <= 0 || bytes <= 0) return -1;
    if (elems == 1) return cols * bytes;
    if (cols % elems != 0) return -1;
    return (cols / elems) * bytes;
}

Q4_HD inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = static_cast<uint8_t>(q[j] & 63);
        m = static_cast<uint8_t>(q[j + 4] & 63);
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

/// One element `k` of a row (row points at row start).  `k` must be in [0, cols) and fmt supported.
Q4_HD inline float load_elem(const uint8_t* row, QuantFormat fmt, int64_t k) {
    switch (fmt) {
        case QuantFormat::F32: return bits_to_f32(rd32(row + 4 * k));
        case QuantFormat::F16: return fp16_to_f32(rd16(row + 2 * k));
        case QuantFormat::BF16: return bf16_to_f32(rd16(row + 2 * k));
        case QuantFormat::Q8_0: {
            const int64_t b = k / 32;
            const int64_t j = k - b * 32;
            const uint8_t* blk = row + b * 34;
            return fp16_to_f32(rd16(blk)) * static_cast<float>(static_cast<int8_t>(blk[2 + j]));
        }
        case QuantFormat::Q4_K: {
            // block_q4_K: f16 d(0..1), f16 dmin(2..3), scales[12](4..15), qs[128](16..143)
            const int64_t blk_i = k / 256;
            const int64_t idx = k - blk_i * 256;
            const uint8_t* blk = row + blk_i * 144;
            const float d = fp16_to_f32(rd16(blk));
            const float mn = fp16_to_f32(rd16(blk + 2));
            const int64_t sub = idx / 32;      // 0..7
            const int64_t l = idx % 32;
            uint8_t sc = 0, m = 0;
            get_scale_min_k4(static_cast<int>(sub), blk + 4, sc, m);
            const uint8_t q = blk[16 + (sub / 2) * 32 + l];
            const int nib = (sub % 2 == 0) ? (q & 0x0F) : (q >> 4);
            return d * static_cast<float>(sc) * static_cast<float>(nib) - mn * static_cast<float>(m);
        }
        case QuantFormat::Q5_K: {
            // block_q5_K: f16 d(0..1), f16 dmin(2..3), scales[12](4..15), qh[32](16..47), ql[128](48..175)
            const int64_t blk_i = k / 256;
            const int64_t idx = k - blk_i * 256;
            const uint8_t* blk = row + blk_i * 176;
            const float d = fp16_to_f32(rd16(blk));
            const float mn = fp16_to_f32(rd16(blk + 2));
            const int64_t sub = idx / 32;      // 0..7
            const int64_t l = idx % 32;
            const int64_t pair = sub / 2;      // 0..3
            uint8_t sc = 0, m = 0;
            get_scale_min_k4(static_cast<int>(sub), blk + 4, sc, m);
            const uint8_t ql = blk[48 + pair * 32 + l];
            const uint8_t qh = blk[16 + l];
            const int nib = (sub % 2 == 0) ? (ql & 0x0F) : (ql >> 4);
            const uint8_t mask = static_cast<uint8_t>((sub % 2 == 0 ? 1u : 2u) << (2 * pair));
            const int hi = (qh & mask) ? 16 : 0;
            return d * static_cast<float>(sc) * static_cast<float>(nib + hi) - mn * static_cast<float>(m);
        }
        case QuantFormat::Q6_K: {
            // block_q6_K: ql[128](0..127), qh[64](128..191), int8 scales[16](192..207), f16 d(208..209)
            const int64_t blk_i = k / 256;
            const int64_t idx = k - blk_i * 256;
            const uint8_t* blk = row + blk_i * 210;
            const float d = fp16_to_f32(rd16(blk + 208));
            const int64_t half = idx / 128;    // 0,1
            const int64_t r = idx - half * 128;
            const int64_t qgroup = r / 32;     // 0..3
            const int64_t pos = r % 32;
            const uint8_t* ql = blk + half * 64;
            const uint8_t* qh = blk + 128 + half * 32;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
            int nib;
            int shift;
            if (qgroup == 0) {
                nib = ql[pos] & 0x0F;
                shift = 0;
            } else if (qgroup == 1) {
                nib = ql[pos + 32] & 0x0F;
                shift = 2;
            } else if (qgroup == 2) {
                nib = ql[pos] >> 4;
                shift = 4;
            } else {
                nib = ql[pos + 32] >> 4;
                shift = 6;
            }
            const int q = (nib | (((qh[pos] >> shift) & 3) << 4)) - 32;
            const int is = static_cast<int>(pos / 16) + static_cast<int>(qgroup) * 2;
            return d * static_cast<float>(sc[is]) * static_cast<float>(q);
        }
        case QuantFormat::Q3_K:
        case QuantFormat::Q4_0:
        case QuantFormat::Q4_1:
        case QuantFormat::Q5_0:
        case QuantFormat::Q5_1:
        case QuantFormat::IQ2_XXS:
        case QuantFormat::IQ2_XS:
        case QuantFormat::IQ2_S:
        case QuantFormat::IQ3_XXS:
        case QuantFormat::IQ3_S:
        case QuantFormat::IQ4_NL:
        case QuantFormat::IQ4_XS:
        case QuantFormat::Q2_0: {
            const int64_t elems = block_elems(fmt);
            const int64_t bytes = block_bytes(fmt);
            const int64_t blk_i = k / elems;
            const int64_t idx = k - blk_i * elems;
            return backend::lowbit::decode_elem(fmt, row + blk_i * bytes, static_cast<int>(idx));
        }
        default: return 0.0f;
    }
}

/// Dot product of one matrix row [cols] with x [cols], accumulating in FP32 in ascending k order.
Q4_INLINE float dot_row(const uint8_t* row, QuantFormat fmt, int64_t cols, const float* x) {
    float acc = 0.0f;
    for (int64_t k = 0; k < cols; ++k) acc = fmaf(load_elem(row, fmt, k), x[k], acc);
    return acc;
}

/// Element access to a matrix given a validated row stride.
Q4_HD inline float mat_elem(const uint8_t* data, QuantFormat fmt, int64_t row_bytes, int64_t cols, int64_t r,
                            int64_t c) {
    (void) cols;
    const uint8_t* row = data + r * row_bytes;
    return load_elem(row, fmt, c);
}

#if defined(__CUDACC__)
/// A router's exponential on the card: of a logit less the row's highest, in FP64.  The kernel test holds it to two ulp of the
/// host library's, which the routes' margins rest on.
__device__ __forceinline__ double route_exp(float logit, float top) { return exp(static_cast<double>(logit) - static_cast<double>(top)); }
#endif

}  // namespace basalt::models::qwen4exp::backend_ext::math
