// src/oldgpu/by_column.cu - see by_column.hpp.
#include "oldgpu/by_column.hpp"

#include "oldgpu/by_column.cuh"

namespace basalt::oldgpu {
namespace {

/// A block an item.
__global__ void lanes_kernel(const backend::mx::Item* __restrict__ items, const float* __restrict__ sums, int n_out, float* __restrict__ out) {
    const float4* in = reinterpret_cast<const float4*>(sums + static_cast<size_t>(blockIdx.x) * 32 * n_out);
    float4* to = reinterpret_cast<float4*>(out + static_cast<size_t>(items[blockIdx.x].dst) * n_out);
    for (int i = threadIdx.x; i < n_out / 4; i += blockDim.x) to[i] = by_column::add_lanes(in + i, n_out);
}

}  // namespace

size_t by_column_sums(int n_out) { return static_cast<size_t>(kByColumnItems) * 32 * static_cast<size_t>(n_out); }

void by_column_lanes(cudaStream_t s, const backend::mx::Item* items, unsigned count, const float* sums, int n_out, float* out) {
    lanes_kernel<<<count, 192, 0, s>>>(items, sums, n_out, out);
}

}  // namespace basalt::oldgpu
