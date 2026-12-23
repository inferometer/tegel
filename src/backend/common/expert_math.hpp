// src/backend/common/expert_math.hpp - the arithmetic a routed expert runs with on every processor.
//
// A routed expert may run on the CPU or on a card.  Both compute the same bits, so where an expert sits never changes
// the output:
//   * a row dot keeps 32 FP32 lanes (lane l takes elements l, l + 32, ... with one FMA each) and adds them pairwise at
//     distance 16, 8, 4, 2, 1;
//   * a weight is rounded as in lowbit_decode.hpp (K-quants with a minimum use one FMA);
//   * SiLU is the polynomial below, built from FMAs only.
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

EXPERT_HD inline float exp_poly(float r) {
    float p = 1.9875691500e-4f;
    p = fma32(p, r, 1.3981999507e-3f);
    p = fma32(p, r, 8.3334519073e-3f);
    p = fma32(p, r, 4.1665795894e-2f);
    p = fma32(p, r, 1.6666665459e-1f);
    p = fma32(p, r, 5.0000001201e-1f);
    p = fma32(p, r, 1.0f);
    return fma32(p, r, 1.0f);
}

/// x / (1 + exp(-x)), the exponent clamped to the normal range.
EXPERT_HD inline float silu(float x) {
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
    const uint32_t bits = static_cast<uint32_t>(static_cast<int32_t>(n) + 127) << 23;
    float scale;
#if defined(__CUDA_ARCH__)
    scale = __uint_as_float(bits);
#else
    std::memcpy(&scale, &bits, sizeof scale);
#endif
    return x / fma32(exp_poly(r), scale, 1.0f);
}

}  // namespace basalt::backend::expert_math
