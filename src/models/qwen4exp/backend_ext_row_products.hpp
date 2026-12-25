// src/models/qwen4exp/backend_ext_row_products.hpp - row_products' kernels, one file each (backend_ext_row_products_*.cu)
// so that they compile side by side: each returns its kernel's address for backend_ext_row.cu to launch.
#pragma once

#include "basalt/models/qwen4exp/backend_ext.hpp"
#include "oldgpu/row_dot.cuh"

namespace basalt::models::qwen4exp::backend_ext::cuda {

constexpr int kProductThreads = 128;
constexpr int kProductRows = kProductThreads / oldgpu::row::kRowThreads;   ///< rows of a block
constexpr int kLaneRows = kProductThreads / 32;   ///< the same with one lane to a thread
constexpr int kConvTaps = 4;
constexpr int kFewProducts = 20;   ///< what one token's layer needs at most

/// What a launch hands its kernel: up to P products.
template <int P>
struct ProductsKernelArgs {
    RowProduct p[P];
    int end[P];      ///< one past each product's last block
    bool lanes[P];   ///< by_lanes
};

/// A kernel for up to P products.
template <int P>
using ProductsKernel = void (*)(ProductsKernelArgs<P>);

// The name carries the most tokens a product may have (v1, v2, v4) and whether the kernel reads the weights ahead. The rare ones
// (QWEN4_RARE_DENSE_FORMATS) always do.
ProductsKernel<kFewProducts> row_products_fn_v1();
ProductsKernel<kFewProducts> row_products_fn_v1_ahead();
ProductsKernel<kRowProducts> row_products_fn_v2();
ProductsKernel<kRowProducts> row_products_fn_v2_ahead();
ProductsKernel<kRowProducts> row_products_fn_v4();
ProductsKernel<kRowProducts> row_products_fn_v4_ahead();
ProductsKernel<kFewProducts> row_products_fn_v1_rare();
ProductsKernel<kRowProducts> row_products_fn_v4_rare();

/// Before sm_70: long Q8_0 rows by lanes for products of up to `tokens` tokens, and one token's Q6_K rows of an output matrix.
ProductsKernel<kFewProducts> row_products_fn_lanes_q8(int tokens);
ProductsKernel<kFewProducts> row_products_fn_long_q6();

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
