// src/oldgpu/hyper_host.cpp - hyper.hpp on the host: the card kernels' sums in the card's order. No CUDA.
#include "oldgpu/hyper.hpp"
#include "oldgpu/hyper_math.hpp"

#include <stdexcept>

namespace basalt::oldgpu::hyper {
namespace em = backend::expert_math;
namespace {

/// A block's sum as the card adds it: each warp's 32 lanes pairwise at distance 16, 8, 4, 2, 1, then the warps in order.
float block_sum(float* lane) {
    float r = 0.0f;
    for (int w = 0; w < kWarps; ++w) {
        float* v = lane + 32 * w;
        for (int m = 16; m; m >>= 1)
            for (int l = 0; l < m; ++l) v[l] = v[l] + v[l + m];
        r += v[0];
    }
    return r;
}

void check(const Shape& s) {
    const bool plain = s.sinkhorn == 0;
    if (s.n < 4 || s.n % 4 != 0 || s.sinkhorn < 0 || (plain ? s.mixes != 8 && s.mixes != 4 : s.mixes != kCoef))
        throw std::invalid_argument("hyper: a width that is a multiple of 4, and 24 mixes with Sinkhorn or 8 or 4 without");
}

}  // namespace

void mixes_host(const Shape& s, const float* x, const float* fn, const float* scale, const float* base, int rows, float* coef) {
    check(s);
    const int flat = kStreams * s.n, stride = coef_stride(s);
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * flat;
        float part[kCoef + 1], lane[kLanes];
        for (int m = 0; m <= s.mixes; ++m) {
            const float* w = m < s.mixes ? fn + static_cast<size_t>(m) * flat : xr;   // the last pass: the sum of squares
            for (float& v : lane) v = 0.0f;
            for (int i = 0; i < flat; ++i) lane[i % kLanes] = em::fma32(xr[i], w[i], lane[i % kLanes]);
            part[m] = block_sum(lane);
        }
        coefficients(part, s.mixes, flat, s.rms_eps, s.eps, s.sinkhorn, s.magnitude, scale, base, coef + static_cast<size_t>(r) * stride);
    }
}

void collapse_host(const float* x, const float* coef, int stride, int rows, int n, float* out) {
    for (int r = 0; r < rows; ++r) {
        const float* pre = coef + static_cast<size_t>(r) * stride;
        const float* xr = x + static_cast<size_t>(r) * kStreams * n;
        for (int i = 0; i < n; ++i) {
            float acc = xr[i] * pre[0];
            for (int s = 1; s < kStreams; ++s) acc = em::fma32(xr[static_cast<size_t>(s) * n + i], pre[s], acc);
            out[static_cast<size_t>(r) * n + i] = acc;
        }
    }
}

void expand_host(const float* f, const float* x, const float* coef, int rows, int n, float* x_out) {
    for (int r = 0; r < rows; ++r) {
        const float* c = coef + static_cast<size_t>(r) * kCoef;
        const float* xr = x + static_cast<size_t>(r) * kStreams * n;
        float* o = x_out + static_cast<size_t>(r) * kStreams * n;
        for (int i = 0; i < n; ++i) {
            float old[kStreams], now[kStreams];
            for (int s = 0; s < kStreams; ++s) old[s] = xr[static_cast<size_t>(s) * n + i];
            const float fv = f[static_cast<size_t>(r) * n + i];
            for (int d = 0; d < kStreams; ++d) {
                float v = fv * c[4 + d];
                for (int s = 0; s < kStreams; ++s) v = em::fma32(old[s], c[8 + s * 4 + d], v);
                now[d] = v;
            }
            for (int d = 0; d < kStreams; ++d) o[static_cast<size_t>(d) * n + i] = now[d];
        }
    }
}

}  // namespace basalt::oldgpu::hyper
