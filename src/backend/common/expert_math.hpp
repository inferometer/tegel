// src/backend/common/expert_math.hpp - the arithmetic a routed expert runs with on every processor.
//
// A routed expert may run on the CPU or on a card.  Both compute the same bits, so where an expert sits never changes
// the output:
//   * a row dot keeps 32 FP32 lanes (lane l takes elements l, l + 32, ... with one FMA each) and adds them pairwise at
//     distance 16, 8, 4, 2, 1;
//   * a weight is rounded as in lowbit_decode.hpp (K-quants with a minimum use one FMA);
//   * SiLU, the capped squared ReLU and the soft-capped SwiGLU are the polynomials below, built from FMAs only.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define EXPERT_HD __host__ __device__
#else
#define EXPERT_HD
#endif

namespace basalt::backend::expert_math {

inline constexpr int kLanes = 32;

inline constexpr float kExpLo = -87.0f, kExpHi = 88.0f;
inline constexpr float kTanhHi = 40.0f;   ///< twice tanh's argument, past which tanh is 1
inline constexpr float kLog2e = 1.44269504088896341f;
inline constexpr float kLn2Hi = 0.693359375f, kLn2Lo = -2.12194440e-4f;
inline constexpr float kExpC[7] = {1.9875691500e-4f, 1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f,
                                   1.6666665459e-1f, 5.0000001201e-1f, 1.0f};

EXPERT_HD inline float fma32(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    return fmaf(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

/// (exp(r) - 1) / r.
EXPERT_HD inline float exp_slope(float r) {
    float p = 1.9875691500e-4f;
    p = fma32(p, r, 1.3981999507e-3f);
    p = fma32(p, r, 8.3334519073e-3f);
    p = fma32(p, r, 4.1665795894e-2f);
    p = fma32(p, r, 1.6666665459e-1f);
    p = fma32(p, r, 5.0000001201e-1f);
    return fma32(p, r, 1.0f);
}
EXPERT_HD inline float exp_poly(float r) { return fma32(exp_slope(r), r, 1.0f); }

/// 2^n for a normal result.
EXPERT_HD inline float pow2(int32_t n) {
    const uint32_t bits = static_cast<uint32_t>(n + 127) << 23;
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
#endif
}

/// 1 + exp(-x), the exponent clamped to the normal range.
EXPERT_HD inline float one_plus_exp_neg(float x) {
    float y = -x;
    y = y < kExpLo ? kExpLo : y;
    y = y > kExpHi ? kExpHi : y;
#if defined(__CUDA_ARCH__)
    const float n = rintf(y * kLog2e);
#else
    const float n = std::nearbyint(y * kLog2e);
#endif
    float r = fma32(n, -kLn2Hi, y);
    r = fma32(n, -kLn2Lo, r);
    return fma32(exp_poly(r), pow2(static_cast<int32_t>(n)), 1.0f);
}
/// x / (1 + exp(-x)).
EXPERT_HD inline float silu(float x) { return x / one_plus_exp_neg(x); }

/// cap * tanh(x / cap) for x >= 0.  tanh(y) = m / (m + 2) with m = exp(2y) - 1, which keeps small y exact.
EXPERT_HD inline float softcap_positive(float x, float cap) {
    float y = 2.0f * (x / cap);
    y = y > kTanhHi ? kTanhHi : y;
#if defined(__CUDA_ARCH__)
    const float n = rintf(y * kLog2e);
#else
    const float n = std::nearbyint(y * kLog2e);
#endif
    float r = fma32(n, -kLn2Hi, y);
    r = fma32(n, -kLn2Lo, r);
    const float scale = pow2(static_cast<int32_t>(n));
    const float m = fma32(exp_slope(r) * r, scale, scale - 1.0f);
    return cap * (m / (m + 2.0f));
}
/// max(cap * tanh(x / cap), 0)^2.
EXPERT_HD inline float relu2_capped(float x, float cap) {
    if (!(x > 0.0f)) return 0.0f;
    const float v = softcap_positive(x, cap);
    return v * v;
}
/// cap * tanh(x / cap).
EXPERT_HD inline float softcap(float x, float cap) { return x < 0.0f ? -softcap_positive(-x, cap) : softcap_positive(x, cap); }
/// softcap(g) / (1 + exp(-g)) * softcap(u): SwiGLU with a cap on each factor.
EXPERT_HD inline float swiglu_softcapped(float g, float u, float gate_cap, float up_cap) {
    return softcap(g, gate_cap) / one_plus_exp_neg(g) * softcap(u, up_cap);
}

/// Where a matrix stored by column has its bytes, as many as by row; rows and cols are multiples of 32.  Its type has
/// four bits a value and one scale for 32 values of a row: MXFP4 (an exponent byte) or Q4_0 (an FP16).  The scales come
/// first, a run of all rows for each 32 columns.  Then every lane has its columns one after another, l, l + 32, ...: a
/// column's codes, 16 bytes for 32 rows, the first 16 rows in the low nibbles.
struct ByColumn {
    int rows = 0, cols = 0;
    int scale_bytes = 1;   ///< 1: MXFP4, 2: Q4_0
    EXPERT_HD int64_t scale(int r, int c) const { return (static_cast<int64_t>(c / 32) * rows + r) * scale_bytes; }
    EXPERT_HD int64_t code(int r, int c) const {
        const int64_t blocks = cols / 32;
        return blocks * rows * scale_bytes + (c % 32 * blocks + c / 32) * (rows / 2) + r / 32 * 16 + r % 16;
    }
    EXPERT_HD static int shift(int r) { return (r & 16) >> 2; }   ///< of the nibble in its byte
};

}  // namespace basalt::backend::expert_math
