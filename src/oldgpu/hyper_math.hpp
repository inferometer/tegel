// src/oldgpu/hyper_math.hpp - a row's hyper-connection coefficients from its projections, the same code on card and host
// (hyper.hpp). Formulas after llama.cpp's build_hc_mixes and build_hc_sinkhorn by way of Basalt's src/kernels/cuda/mhc.cu
// (MIT, The ggml authors); sums of four add the first two and the last two, then those.
#pragma once

#include "backend/common/expert_math.hpp"

namespace basalt::oldgpu::hyper {

inline constexpr int kLanes = 256, kWarps = 8;   ///< a projection's lanes: element i adds to lane i % 256 with one FMA

EXPERT_HD inline float sum4(float a, float b, float c, float d) { return (a + b) + (c + d); }
EXPERT_HD inline float max4(float a, float b, float c, float d) {
    const float x = a > b ? a : b, y = c > d ? c : d;
    return x > y ? x : y;
}
EXPERT_HD inline float sigmoid(float v) { return 1.0f / backend::expert_math::one_plus_exp_neg(v); }

/// `part`: the `mixes` projections, then the sum of squares, of `flat` values. Writes 24 floats, or 4 for the identity
/// form's head.
EXPERT_HD inline void coefficients(const float* part, int mixes, int flat, float rms_eps, float eps, int sinkhorn, float magnitude, const float* scale, const float* base,
                                   float* coef) {
    namespace em = backend::expert_math;
#if defined(__CUDA_ARCH__)
    const float rs = 1.0f / sqrtf(part[mixes] / static_cast<float>(flat) + rms_eps);
#else
    const float rs = 1.0f / std::sqrt(part[mixes] / static_cast<float>(flat) + rms_eps);
#endif
    for (int i = 0; i < 4; ++i) coef[i] = sigmoid(em::fma32(part[i] * rs, scale[0], base[i])) + eps;
    if (mixes == 4) return;
    if (sinkhorn == 0) {
        for (int i = 4; i < 8; ++i) coef[i] = em::fma32(magnitude, sigmoid(em::fma32(part[i] * rs, scale[1], base[i])), eps);
        for (int e = 0; e < 16; ++e) coef[8 + e] = e / 4 == e % 4 ? 1.0f : 0.0f;
        return;
    }
    for (int i = 4; i < 8; ++i) coef[i] = 2.0f * sigmoid(em::fma32(part[i] * rs, scale[1], base[i]));
    float v[16];
    for (int e = 0; e < 16; ++e) v[e] = em::fma32(part[8 + e] * rs, scale[2], base[8 + e]);
    for (int s = 0; s < 4; ++s) {   // softmax over dst
        float* r = v + 4 * s;
        const float top = max4(r[0], r[1], r[2], r[3]);
        for (int d = 0; d < 4; ++d) r[d] = em::exp_any(r[d] - top);
        const float sum = sum4(r[0], r[1], r[2], r[3]);
        for (int d = 0; d < 4; ++d) r[d] = r[d] / sum + eps;
    }
    for (int it = 0; it < sinkhorn; ++it) {
        if (it > 0)
            for (int s = 0; s < 4; ++s) {
                float* r = v + 4 * s;
                const float sum = sum4(r[0], r[1], r[2], r[3]) + eps;
                for (int d = 0; d < 4; ++d) r[d] = r[d] / sum;
            }
        for (int d = 0; d < 4; ++d) {
            const float sum = sum4(v[d], v[4 + d], v[8 + d], v[12 + d]) + eps;
            for (int s = 0; s < 4; ++s) v[4 * s + d] = v[4 * s + d] / sum;
        }
    }
    for (int e = 0; e < 16; ++e) coef[8 + e] = v[e];
}

}  // namespace basalt::oldgpu::hyper
