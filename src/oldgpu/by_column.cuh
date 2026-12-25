// src/oldgpu/by_column.cuh - what the products of matrices by columns share. A warp is one of the 32 lanes in which the
// products by rows add a row up, for many rows at once, so that it passes over a zero input as a whole.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::oldgpu::by_column {

constexpr int kLanes = 8;   ///< of a block, a warp each

__device__ __forceinline__ bool some(float v) { return v != 0.0f; }
__device__ __forceinline__ bool some(const float4& v) { return v.x != 0.0f || v.y != 0.0f || v.z != 0.0f || v.w != 0.0f; }

/// A lane's inputs of type T, the zeros left out.
template <class T, int kMost>
struct Found {
    T x[kMost];
    int at[kMost];   ///< which of the lane's inputs each was
};
/// Takes a warp's inputs x[0], x[32], ... of `count` into `f`; returns how many are not zero.
template <class T, int kMost>
__device__ __forceinline__ int find(const T* x, int count, Found<T, kMost>& f) {
    const int t = threadIdx.x & 31;
    int n = 0;
    for (int b = t; b - t < count; b += 32) {
        T v{};
        if (b < count) v = x[32 * b];
        const bool is = some(v);
        const uint32_t all = __ballot_sync(0xffffffffu, is);
        if (is) {
            const int to = n + __popc(all & ((1u << t) - 1u));
            f.x[to] = v, f.at[to] = b;
        }
        n += __popc(all);
    }
    __syncwarp();
    return n;
}

/// The sum over 32 lanes of row sums, `n_out` floats apart, in the order of a warp's sum: lanes 16 apart, then 8, 4, 2 and 1.
__device__ __forceinline__ float4 add_lanes(const float4* sums, int n_out) {
    const auto sum = [](const float4& a, const float4& b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); };
    const auto lane = [&](int l) { return sums[static_cast<size_t>(l) * (n_out / 4)]; };
    float4 a[8];
#pragma unroll
    for (int l = 0; l < 8; ++l) a[l] = sum(sum(lane(l), lane(l + 16)), sum(lane(l + 8), lane(l + 24)));
#pragma unroll
    for (int l = 0; l < 4; ++l) a[l] = sum(a[l], a[l + 4]);
    return sum(sum(a[0], a[2]), sum(a[1], a[3]));
}

}  // namespace basalt::oldgpu::by_column
