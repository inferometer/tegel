// src/oldgpu/latent.cuh - what the kernel files of the latent attention share (mla.cu, pooled_index.cu, and the kernels
// of a model with it): a block's sum in one stated order, and the positions a rotated pair turns by.
#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace basalt::oldgpu::latent {

/// A warp's sum of every lane's `v`, pairwise at 16, 8, 4, 2, 1. Lane 0 has it.
__device__ __forceinline__ float warp_tree(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
/// The sum of every thread's `v` in a block of `warps` whole warps: the lanes of a warp by warp_tree, the warps in
/// order. Every thread gets it. `red` is shared memory of `warps` floats.
__device__ __forceinline__ float block_sum(float v, float* red, int warps) {
    v = warp_tree(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.0f;
    for (int i = 0; i < warps; ++i) r += red[i];
    __syncthreads();
    return r;
}

/// The largest of every thread's `v`, likewise.
__device__ __forceinline__ float block_max(float v, float* red, int warps) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = red[0];
    for (int i = 1; i < warps; ++i) r = fmaxf(r, red[i]);
    __syncthreads();
    return r;
}

inline constexpr int kMostPairs = 32;   ///< rotated pairs of a row

/// How a row's pairs turn: pair i by position * inv[i]; a picture's cell by its t, h or w.
struct Turn {
    float inv[kMostPairs];   ///< base^(-2i / rot)
    const int32_t* cell_pos;
    int sec_h, sec_w;
};
/// The position pair i of the cell at `pos` turns by: [cell][3] = t, h, w where the cells are a picture's, else `pos`.
__device__ __forceinline__ int axis_pos(const Turn& t, int pos, int i) {
    if (t.cell_pos == nullptr) return pos;
    const int32_t* p = t.cell_pos + static_cast<size_t>(pos) * 3;
    if (i % 3 == 1 && i < 3 * t.sec_h) return p[1];
    if (i % 3 == 2 && i < 3 * t.sec_w) return p[2];
    return p[0];
}
/// From a Shape with rot, base, cell_pos, sec_h and sec_w (mla::Shape, index::Shape); rot is even and at most 64.
template <class S>
Turn turn_of(const S& s) {
    Turn t{};
    for (int i = 0; i < s.rot / 2; ++i) t.inv[i] = std::pow(s.base, -static_cast<float>(2 * i) / static_cast<float>(s.rot));
    t.cell_pos = s.cell_pos, t.sec_h = s.sec_h, t.sec_w = s.sec_w;
    return t;
}

}  // namespace basalt::oldgpu::latent
