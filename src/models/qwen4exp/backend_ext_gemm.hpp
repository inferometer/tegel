// src/models/qwen4exp/backend_ext_gemm.hpp - the one matrix product every Qwen4 old-GPU extension op uses.
#pragma once

#include "basalt/backend/result.hpp"
#include "basalt/models/qwen4exp/backend_ext.hpp"
#include "models/qwen4exp/backend_ext_matrix.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::qwen4exp::backend_ext::cuda {

/// out[rows][w.rows] = x[rows][w.cols] * W^T in FP32 for every format math::format_supported() lists.
/// A pure enqueue on `stream`.  A row's result does not depend on its place in the batch, nor on `rows`; in the prompt
/// arithmetic the product may be a prompt product (backend_ext_prompt.hpp).  `before`: the matrix of the gemm() just before,
/// when it took the same x and rows; what that product made of x is used again where it can be.
backend::Result gemm(cudaStream_t stream, const detail::MatView& w, const float* x, float* out, int64_t rows,
                     const char* what, const detail::MatView* before = nullptr);

/// One matrix per item, `offset` bytes into its blob, over one row each:
///   out[i][rows] = x[by_row ? items[i].row : i][cols] * W_i^T.
/// `in_runs` as RoutedExpertsArgs: a run's weights are decoded once.
struct ItemMatrix {
    backend::QuantFormat fmt = backend::QuantFormat::Unknown;
    int64_t offset = 0;
    int64_t rows = 0;
    int64_t cols = 0;
};
backend::Result gemm_items(cudaStream_t stream, const ItemMatrix& m, const ExpertItem* items, int64_t n_items,
                           const int (&in_runs)[3], const float* x, bool by_row, float* out, const char* what);

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
