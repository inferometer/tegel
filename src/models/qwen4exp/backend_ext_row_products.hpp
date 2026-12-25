// src/models/qwen4exp/backend_ext_row_products.hpp - the launch of row_products' kernel.  Each kernel is one instance of
// backend_ext_row_products.cuh in a file of its own (backend_ext_row_products_*.cu), so that they compile side by side.
#pragma once

#include "basalt/models/qwen4exp/backend_ext.hpp"
#include "oldgpu/row_dot.cuh"

namespace basalt::models::qwen4exp::backend_ext::cuda {

constexpr int kProductThreads = 128;
constexpr int kProductRows = kProductThreads / oldgpu::row::kRowThreads;   ///< rows of a block
constexpr int kLaneRows = kProductThreads / 32;   ///< the same with one lane to a thread
constexpr int kConvTaps = 4;
constexpr int kFewProducts = 20;   ///< what one token's layer needs at most

/// Enqueues the kernel for products of up to V tokens each, P of them at most, which reads the weights ahead or not.
template <int V, int P, bool Ahead>
void launch_products(const RowProductsArgs& args, const int* end, const bool* lanes);

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
