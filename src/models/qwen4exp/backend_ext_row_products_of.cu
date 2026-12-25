// src/models/qwen4exp/backend_ext_row_products_of.cu - row_products' kernels with one decoder, for one token before sm_70.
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

/// Q8_0 rows, one lane to a thread.
__global__ void row_lanes_q8_kernel(ProductsKernelArgs<kFewProducts> a) {
    if constexpr (row::kBeforeSm70) {
        int block;
        const RowProduct& p = product_of(a, block);
        const int r = block * kLaneRows + (threadIdx.x >> 5);
        if (r >= p.rows) return;
        const uint8_t* w = static_cast<const uint8_t*>(p.data) + r * p.row_bytes;
        const float* x = p.x + p.token[0] * static_cast<int64_t>(p.x_stride);
        const float s = p.as_bf16 ? row::dot_lanes_q8<true>(w, x, p.cols) : row::dot_lanes_q8<false>(w, x, p.cols);
        if ((threadIdx.x & 31) == 0) p.out[r] = p.post == RowPost::ScaledSilu ? math::silu(s * p.scale) : s;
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

ProductsKernel<kFewProducts> row_products_fn_lanes_q8() { return row_lanes_q8_kernel; }
ProductsKernel<kFewProducts> row_products_fn_long_q6() { return row_long_q6_kernel; }

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
