// src/models/qwen4exp/backend_ext_reduce.cuh - the block-wide sum the Qwen4 extension kernels share.
#pragma once

#include <cuda_runtime.h>

namespace basalt::models::qwen4exp::backend_ext::cuda {

/// The sum over a 256-thread block, on every thread: lanes at distance 16, 8, 4, 2, 1, then the eight warps in order.
__device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float s[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    if (lane == 0) s[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += s[w];
        s[0] = total;
    }
    __syncthreads();
    const float total = s[0];
    __syncthreads();
    return total;
}

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
