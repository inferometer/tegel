// src/models/qwen4exp/backend_ext_gemm.hpp - the one matrix product every Qwen4 old-GPU extension op uses.
#pragma once

#include "basalt/backend/result.hpp"
#include "models/qwen4exp/backend_ext_matrix.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::qwen4exp::backend_ext::cuda {

/// out[rows][w.rows] = x[rows][w.cols] * W^T in FP32 for every format math::format_supported() lists.
/// A pure enqueue on `stream`.  A row's result does not depend on `rows` or on its place in the batch.
backend::Result gemm(cudaStream_t stream, const detail::MatView& w, const float* x, float* out, int64_t rows,
                     const char* what);

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
