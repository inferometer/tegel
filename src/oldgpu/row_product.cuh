// src/oldgpu/row_product.cuh - the kernel behind row_product.hpp and its launch, for one weight type.  A family of types is
// a translation unit that calls launch_rows for each of its own.
#pragma once

#include "oldgpu/row_product.hpp"
#include "oldgpu/row_tile.cuh"
#include "oldgpu/row_window.cuh"

namespace basalt::oldgpu::row {

/// The oldest card that this build has kernels for, as __CUDA_ARCH__.
constexpr int kOldestArch = [] {
    constexpr int archs[] = {__CUDA_ARCH_LIST__};   // in rising order
    return archs[0];
}();

/// Block (b, r) of T threads: T / 8 * M weight rows with the activation rows V r to V r + V - 1.
template <QuantFormat F, int M, int V, int T>
__global__ void product_kernel(const uint8_t* __restrict__ w, int64_t row_bytes, int n_out, int n_in, const float* __restrict__ x,
                               float* __restrict__ out, int64_t ld_out) {
    const int o = (blockIdx.x * (T / kRowThreads) + threadIdx.x / kRowThreads) * M;
    const uint8_t* wm[M];
    const float* xk[V];
#pragma unroll
    for (int m = 0; m < M; ++m) wm[m] = w + min(o + m, n_out - 1) * row_bytes;
#pragma unroll
    for (int k = 0; k < V; ++k) xk[k] = x + (static_cast<int64_t>(blockIdx.y) * V + k) * n_in;
    float sum[M][V];
    dot_tile<F, M, V>(wm, xk, n_in, sum);
    if (threadIdx.x % kRowThreads != 0) return;
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int k = 0; k < V; ++k)
            if (o + m < n_out) out[(static_cast<int64_t>(blockIdx.y) * V + k) * ld_out + o + m] = sum[m][k];
}

/// The groups of V rows from row `from` on; returns the first row not taken.
template <QuantFormat F, int M, int V, int T>
int launch_groups(const RowCall& c, int from) {
    const int groups = (c.rows - from) / V;
    if (groups <= 0) return from;
    constexpr int kRows = T / kRowThreads * M;
    product_kernel<F, M, V, T><<<dim3(static_cast<unsigned>((c.n_out + kRows - 1) / kRows), static_cast<unsigned>(groups)), T, 0, c.stream>>>(
        c.w, c.row_bytes, c.n_out, c.n_in, c.x + static_cast<int64_t>(from) * c.n_in, c.out + from * c.ld_out, c.ld_out);
    return from + groups * V;
}

/// Windows by eights, the rest by fours and less, two weight rows a thread.  With a single activation row a thread takes
/// `One`, and `Old` on cards before sm_70, where a second weight row costs more threads than it saves in reads.
template <QuantFormat F, int One = 2, int Old = 1>
void launch_rows(const RowCall& c) {
    int at = launch_window<F, 3, 8, 128>(c);
    at = launch_groups<F, 2, 4, 64>(c, at);
    at = c.rows - at == 3 ? launch_groups<F, 2, 3, 64>(c, at) : launch_groups<F, 2, 2, 64>(c, at);
    if constexpr (kOldestArch < 700 && Old != One)
        if (c.arch < 700) at = launch_groups<F, Old, 1, 128 / Old>(c, at);
    launch_groups<F, One, 1, 128 / One>(c, at);
}

}  // namespace basalt::oldgpu::row
