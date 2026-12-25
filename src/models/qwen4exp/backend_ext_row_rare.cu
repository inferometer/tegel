// src/models/qwen4exp/backend_ext_row_rare.cu - backend_ext_row.cu's products for the types of QWEN4_RARE_DENSE_FORMATS.
#include "models/qwen4exp/backend_ext_internal.hpp"
#include "models/qwen4exp/backend_ext_row_post.cuh"
#include "oldgpu/row_spans_k.cuh"
#include "oldgpu/row_tile.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace basalt::models::qwen4exp::backend_ext::cuda {
namespace row = basalt::oldgpu::row;
namespace {

using backend::QuantFormat;

constexpr int kMost = 8;   ///< products of a launch

struct RareArgs {
    RowProduct p[kMost];
    int end[kMost];   ///< one past each product's last block
};

template <int V>
__device__ __forceinline__ void run_rare(const RowProduct& p, int block) {
    const float* x[V];
#pragma unroll
    for (int k = 0; k < V; ++k) x[k] = p.x + p.token[k] * static_cast<int64_t>(p.x_stride);
    const int i = block * kProductRows + static_cast<int>(threadIdx.x) / row::kRowThreads;
    const int r = product_row(p, i);
    const bool live = i < p.rows;
    const uint8_t* w = static_cast<const uint8_t*>(p.data) + (live ? r : 0) * p.row_bytes;
    float s[V];
    switch (p.fmt) {
#define RARE(F) \
    case QuantFormat::F: row::dot<QuantFormat::F, true>(w, x, p.cols, s); break;
        QWEN4_RARE_DENSE_FORMATS(RARE)
#undef RARE
        default: return;
    }
    finish_row(p, s, r, live);
}

/// Products of up to V tokens each.
template <int V>
__global__ void row_rare_kernel(RareArgs a) {
    int k = 0, first = 0;
    while (static_cast<int>(blockIdx.x) >= a.end[k]) first = a.end[k++];
    const RowProduct& p = a.p[k];
    const int block = static_cast<int>(blockIdx.x) - first;
    if constexpr (V > 1) {
        if (p.tokens == 4) return run_rare<4>(p, block);
        if (p.tokens == 3) return run_rare<3>(p, block);
        if (p.tokens == 2) return run_rare<2>(p, block);
    }
    run_rare<1>(p, block);
}

}  // namespace

void launch_rare_products(const RowProductsArgs& args) {
    const auto stream = static_cast<cudaStream_t>(args.stream.handle);
    RareArgs a;
    int n = 0, blocks = 0, most = 1;
    const auto launch = [&] {
        if (n == 0) return;
        if (most == 1) row_rare_kernel<1><<<static_cast<unsigned>(blocks), kProductThreads, 0, stream>>>(a);
        else row_rare_kernel<kRowTokens><<<static_cast<unsigned>(blocks), kProductThreads, 0, stream>>>(a);
        n = blocks = 0, most = 1;
    };
    for (int i = 0; i < args.count; ++i) {
        const RowProduct& p = args.products[i];
        if (!rare_dense_format(p.fmt)) continue;   // the products without weights have no format
        a.p[n] = p, a.end[n++] = blocks += (p.rows + kProductRows - 1) / kProductRows;
        most = std::max(most, p.tokens);
        if (n == kMost) launch();
    }
    launch();
}

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
