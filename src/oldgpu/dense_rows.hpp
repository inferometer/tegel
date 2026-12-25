// src/oldgpu/dense_rows.hpp - a few activation rows by a dense matrix of any type in FP32: the products of a decoded window.
//
// The arithmetic is backend/common/expert_math.hpp's: 32 lanes of one FMA an element, added pairwise. So a row has the same
// bits on every card and beside any other rows. Types come in families, one translation unit each; a family's kernels are
// dense_rows.cuh over the type's row::Span, or over the scalar decoder for a type without one.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace basalt::oldgpu {

struct Matrix;

/// The bytes of one packed row of `n_in` values; 0 where rows_run does not take the type or the width.
uint64_t rows_bytes(int type, int64_t n_in);
/// out [rows][n_out] = x [rows][n_in] W^T, a pure enqueue. x is 16-byte aligned.
bool rows_run(cudaStream_t s, const Matrix& m, const float* x, float* out, int64_t ld_out, int rows, std::string& err);

/// A family's launch: false when `type` is not one of its own.
using RowsLaunch = bool (*)(cudaStream_t s, const Matrix& m, const float* x, float* out, int64_t ld_out, int rows);
bool rows_launch_k(cudaStream_t s, const Matrix& m, const float* x, float* out, int64_t ld_out, int rows);    ///< Q2_K to Q6_K, Q4_0 to Q8_0
bool rows_launch_iq(cudaStream_t s, const Matrix& m, const float* x, float* out, int64_t ld_out, int rows);   ///< IQ2 to IQ4, Q2_0

}  // namespace basalt::oldgpu
