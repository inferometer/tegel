// src/oldgpu/warp_sums.cuh - several sums over a warp's lanes at once.
#pragma once

namespace basalt::oldgpu {
namespace {

/// Sums N values (a power of two, at most 32) over the warp, each into its own lanes: lane l ends with the sum of value
/// l * N / 32 in v[0].
template <int N, int O = 16>
__device__ __forceinline__ void warp_scatter_sum(float* v, int lane) {
    if constexpr (N > 1) {
        constexpr int H = N / 2;
        const bool up = lane & O;
#pragma unroll
        for (int i = 0; i < H; ++i) {
            const float mine = up ? v[i + H] : v[i], theirs = up ? v[i] : v[i + H];
            v[i] = mine + __shfl_xor_sync(0xffffffffu, theirs, O);
        }
        warp_scatter_sum<H, O / 2>(v, lane);
    } else if constexpr (O > 0) {
        v[0] += __shfl_xor_sync(0xffffffffu, v[0], O);
        warp_scatter_sum<1, O / 2>(v, lane);
    }
}

}  // namespace
}  // namespace basalt::oldgpu
