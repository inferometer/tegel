// src/models/nemotronh/oldgpu/launch.hpp - what the .cu files here share.
#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::nemotronh::oldgpu {

inline void launched(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("nemotronh ") + what + ": " + cudaGetErrorString(e));
}

#ifdef __CUDACC__
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
/// The sum over the block's warps, in their order; `sums` is shared memory, one value a warp.
__device__ __forceinline__ float block_sum(float v, float* sums) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) sums[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.0f;
    for (int i = 0; i < static_cast<int>(blockDim.x) / 32; ++i) s += sums[i];
    return s;
}
#endif

}  // namespace basalt::models::nemotronh::oldgpu
