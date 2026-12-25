// src/models/qwen4exp/backend_ext_gemm.hpp - the one matrix product every Qwen4 old-GPU extension op uses.
#pragma once

#include "basalt/backend/result.hpp"
#include "basalt/models/qwen4exp/backend_ext.hpp"
#include "models/qwen4exp/backend_ext_matrix.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::qwen4exp::backend_ext::cuda {

/// out[rows][w.rows] = x[rows][w.cols] * W^T in FP32 for every format linear_format_supported() names.
/// A pure enqueue on `stream`.  A row's result does not depend on its place in the batch, nor on `rows`; in the prompt
/// arithmetic the product may be a prompt product (backend_ext_prompt.hpp).  `before`: the matrix of the gemm() just before,
/// when it took the same x and rows; what that product made of x is used again where it can be.
backend::Result gemm(cudaStream_t stream, const detail::MatView& w, const float* x, float* out, int64_t rows,
                     const char* what, const detail::MatView* before = nullptr);

/// Loads the kernels of gemm() for `fmt`, prompt products aside.
void load_gemm(backend::QuantFormat fmt);

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
