// src/models/qwen4exp/backend_ext_row_products_of.cu - row_products' kernels with one decoder, before sm_70.
#include "models/qwen4exp/backend_ext_row_products.cuh"
#include "oldgpu/row_lanes_q8.cuh"

namespace basalt::models::qwen4exp::backend_ext::cuda {
namespace {

/// The product of a block; `block` counts from the product's first.
__device__ __forceinline__ const RowProduct& product_of(const ProductsKernelArgs<kFewProducts>& a, int& block) {
    int k = 0, before = 0;
    while (static_cast<int>(blockIdx.x) >= a.end[k]) before = a.end[k++];
    block = static_cast<int>(blockIdx.x) - before;
    return a.p[k];
}

/// The rows of block `block` of a Q8_0 product of V tokens, one lane to a thread.
template <int V>
__device__ __forceinline__ void run_lanes_q8(const RowProduct& p, int block) {
    const int r = block * kLaneRows + (threadIdx.x >> 5);
    if (r >= p.rows) return;
    const uint8_t* w = static_cast<const uint8_t*>(p.data) + r * p.row_bytes;
    const float* x[V];
#pragma unroll
    for (int k = 0; k < V; ++k) x[k] = p.x + p.token[k] * static_cast<int64_t>(p.x_stride);
    float s[V];
    p.as_bf16 ? row::dot_lanes_q8<true>(w, x, p.cols, s) : row::dot_lanes_q8<false>(w, x, p.cols, s);
    if ((threadIdx.x & 31) != 0) return;
#pragma unroll
    for (int k = 0; k < V; ++k) p.out[k * p.out_stride + r] = p.post == RowPost::ScaledSilu ? math::silu(s[k] * p.scale) : s[k];
}

/// Q8_0 rows of up to V tokens, one lane to a thread.
template <int V>
__global__ void row_lanes_q8_kernel(ProductsKernelArgs<kFewProducts> a) {
    if constexpr (row::kBeforeSm70) {
        int block;
        const RowProduct& p = product_of(a, block);
        if constexpr (V >= 4)
            if (p.tokens == 4) return run_lanes_q8<4>(p, block);
        if constexpr (V >= 3)
            if (p.tokens == 3) return run_lanes_q8<3>(p, block);
        if constexpr (V >= 2)
            if (p.tokens == 2) return run_lanes_q8<2>(p, block);
        run_lanes_q8<1>(p, block);
    }
}

/// Q6_K rows of an output matrix.
__global__ void row_long_q6_kernel(ProductsKernelArgs<kFewProducts> a) {
    if constexpr (row::kBeforeSm70) {
        int block;
        const RowProduct& p = product_of(a, block);
        run_product<1, true, false, QuantFormat::Q6_K>(p, block, false);
    }
}

}  // namespace

ProductsKernel<kFewProducts> row_products_fn_lanes_q8(int tokens) {
    return tokens == 1 ? row_lanes_q8_kernel<1> : tokens == 2 ? row_lanes_q8_kernel<2> : row_lanes_q8_kernel<4>;
}
ProductsKernel<kFewProducts> row_products_fn_long_q6() { return row_long_q6_kernel; }

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
