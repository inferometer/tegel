// src/models/qwen4exp/backend_ext_row_post.cuh - what the products of one to four tokens do with a row's sums.
#pragma once

#include "basalt/models/qwen4exp/backend_ext.hpp"
#include "models/qwen4exp/backend_ext_math.cuh"
#include "oldgpu/row_dot.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::qwen4exp::backend_ext::cuda {

constexpr int kProductThreads = 128;
constexpr int kProductRows = kProductThreads / oldgpu::row::kRowThreads;   ///< rows of a block
constexpr int kConvTaps = 4;

/// Row `i` of a product's blocks: its place among them is `i`, its row in the matrix the result.  Posts that join rows give a
/// warp all the rows they join.
__device__ __forceinline__ int product_row(const RowProduct& p, int i) {
    return p.post == RowPost::HcMix ? i / 4 + (i & 3) * (p.rows / 4) : i;
}

/// Row r of product p from its sums s, by the row's threads together; `live`: the matrix has the row.
template <int V>
__device__ __forceinline__ void finish_row(const RowProduct& p, const float (&s)[V], int r, bool live) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const bool lead = live && (tid & (oldgpu::row::kRowThreads - 1)) == 0;
    if (p.post == RowPost::GdnConv) {
        if (!lead) return;
        const float* w = p.aux + r * kConvTaps;
        const float* h = p.state + r * (kConvTaps - 1);
        float h0 = h[0], h1 = h[1], h2 = h[2];
#pragma unroll
        for (int k = 0; k < V; ++k) {
            float sum = fmaf(h0, w[0], 0.0f);
            sum = fmaf(h1, w[1], sum);
            sum = fmaf(h2, w[2], sum);
            sum = fmaf(s[k], w[3], sum);
            h0 = h1, h1 = h2, h2 = s[k];
            p.out[k * p.out_stride + r] = math::silu(sum);
            if (p.raw != nullptr) p.raw[k * p.out_stride + r] = s[k];
        }
        float* to = (p.state_out != nullptr ? p.state_out : p.state) + r * (kConvTaps - 1);
        to[0] = h0, to[1] = h1, to[2] = h2;
        return;
    }
#pragma unroll
    for (int k = 0; k < V; ++k) {
        float* out = p.out + k * p.out_stride;
        switch (p.post) {
            case RowPost::Plain:
                if (lead) out[r] = s[k];
                break;
            case RowPost::ScaledSilu:
                if (lead) out[r] = math::silu(s[k] * p.scale);
                break;
            case RowPost::HcMix: {
                const float v = lead ? p.aux[k * p.aux_stride + r] : 0.0f, g = math::sigmoid(s[k]);
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    sum = fmaf(__shfl_down_sync(0xFFFFFFFFu, v, 8 * c), __shfl_down_sync(0xFFFFFFFFu, g, 8 * c), sum);
                if (live && lane == 0) out[r] = sum * p.scale;
                break;
            }
            default: break;
        }
    }
}

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
