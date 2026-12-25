// src/models/qwen4exp/backend_ext_hc_open.cuh - the first step of a hyper-connection read, for a block of 256 threads.
#pragma once

#include "basalt/models/qwen4exp/backend_ext.hpp"
#include "models/qwen4exp/backend_ext_math.cuh"
#include "models/qwen4exp/backend_ext_reduce.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::qwen4exp::backend_ext::cuda {

/// Stream c of a token: the write that waits goes into R, and the normed stream into xn (null: the write alone).
__device__ __forceinline__ void hc_open_stream(const RowHcOpenArgs& a, int c) {
    const int N = a.n_embd;
    float* R = a.R + static_cast<int64_t>(c) * N;
    const float gw = a.inj != nullptr ? 2.0f * math::sigmoid(a.inj[c] / static_cast<float>(a.hc)) : 0.0f;
    const float sg = a.shared != nullptr ? math::sigmoid(a.shared_gate[0]) : 0.0f;
    constexpr int U = 8, kStep = 256;   // elements of a thread read at once, and their distance
    float part = 0.0f;
    for (int d0 = threadIdx.x; d0 < N; d0 += U * kStep) {
        float v[U], bo[U], in[U];
        const auto load = [&](float (&to)[U], const float* from) {
#pragma unroll
            for (int u = 0; u < U; ++u) to[u] = d0 + u * kStep < N ? from[d0 + u * kStep] : 0.0f;
        };
        load(v, R);
        if (a.inj != nullptr) {
#pragma unroll
            for (int u = 0; u < U; ++u) bo[u] = 0.0f;
            if (a.bo != nullptr) load(bo, a.bo);
            for (int k = 0; k < a.n_slots; ++k) {
                load(in, a.slots[k]);
#pragma unroll
                for (int u = 0; u < U; ++u) bo[u] = fmaf(a.weights[k], in[u], bo[u]);
            }
            if (a.shared != nullptr) {
                load(in, a.shared);
#pragma unroll
                for (int u = 0; u < U; ++u) bo[u] = __fadd_rn(bo[u], __fmul_rn(in[u], sg));
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                v[u] = fmaf(bo[u], gw, v[u]);
                if (d0 + u * kStep < N) R[d0 + u * kStep] = v[u];
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) part = fmaf(v[u], v[u], part);
    }
    if (a.xn == nullptr) return;
    const float ss = block_sum_256(part);
    const float rs = math::rsqrt_f32(ss / static_cast<float>(N) + a.eps);
    const float* norm = a.norm + static_cast<int64_t>(c) * N;
    float* xn = a.xn + static_cast<int64_t>(c) * N;
    for (int d = threadIdx.x; d < N; d += blockDim.x) xn[d] = R[d] * norm[d] * rs;
}

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
