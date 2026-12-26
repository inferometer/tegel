// src/oldgpu/q4_columns.hpp - a Q4_0 matrix by columns instead of rows, in the same bytes, as mxfp4_columns.hpp has an MXFP4
// one: after a squared ReLU most of an expert's hidden values are zero (Nemotron Cascade 3: 88 %), and a product with the
// down matrix by columns reads only the others.
//
// [n_out rows][n_in columns], n_out a multiple of 32 and n_in of 64, lies as
//   scales [n_in / 32 blocks][n_out], an FP16 each, then
//   codes  [32 lanes][n_in / 32 blocks][n_out / 2 bytes]: lane l of block b is column 32 b + l, and each 16 of its bytes hold
//   32 rows as a Q4_0 block holds values: byte j has row r + j in its low half and row r + 16 + j in the high one.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::oldgpu {

struct Q4Shape {
    int n_out = 0, n_in = 0;
    size_t bytes() const { return static_cast<size_t>(n_out) * static_cast<size_t>(n_in / 32) * 18; }
    bool has_columns() const { return n_out > 0 && n_in > 0 && n_out % 32 == 0 && n_in % 64 == 0; }
};

/// Host memory, not in place.
void q4_0_to_columns(const Q4Shape& m, const uint8_t* rows, uint8_t* columns);

/// On the current card, a pure enqueue: `n` matrices, one every `stride` bytes, aligned to 8 bytes, not in place.
cudaError_t q4_0_to_columns(cudaStream_t s, const Q4Shape& m, const uint8_t* rows, size_t rows_stride, uint8_t* columns, size_t columns_stride, int n);
cudaError_t q4_0_to_rows(cudaStream_t s, const Q4Shape& m, const uint8_t* columns, size_t columns_stride, uint8_t* rows, size_t rows_stride, int n);

}  // namespace basalt::oldgpu
