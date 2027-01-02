// src/oldgpu/mla_weights.cuh - a head's softmax weights in place of its scores, for the kernels of mla.hpp (mla.cu,
// mla_cores.cu, mla_few.cu): one order of the sum for all of them.
#pragma once

#include "oldgpu/latent.cuh"

#include <cuda_runtime.h>

#include <cmath>

namespace basalt::oldgpu::mla {

/// The n scores at `s` become exp(score - largest), the sink among the candidates for the largest; gives 1 / (their sum, cell
/// j added to lane j % threads, then the sink's own). A whole block calls it; `red` is shared memory of a float a warp.
__device__ __forceinline__ float weigh(float* s, int n, float sink, float* red, int threads) {
    const int t = threadIdx.x;
    float top = -INFINITY;
    for (int j = t; j < n; j += threads) top = fmaxf(top, s[j]);
    top = fmaxf(latent::block_max(top, red, threads / 32), sink);
    float sum = 0.0f;
    for (int j = t; j < n; j += threads) {
        const float p = expf(s[j] - top);
        s[j] = p;
        sum += p;
    }
    return 1.0f / (latent::block_sum(sum, red, threads / 32) + expf(sink - top));
}

}  // namespace basalt::oldgpu::mla
