// src/oldgpu/q8_columns.hpp - a Q8_0 matrix by columns instead of rows, in the same bytes, for the products of inputs that are
// mostly zero, as an MLP's hidden values are after a squared ReLU: only the columns of the others are read.
//
// [n_out rows][n_in columns], n_out a multiple of 32 and n_in of 128 up to 16384, lies as
//   scales [n_in / 32 blocks][n_out], an FP16 each, then
//   codes  [n_in][n_out], a byte each.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::oldgpu {

struct Q8Shape {
    static constexpr int kMostInputs = 16384;
    int n_out = 0, n_in = 0;
    size_t bytes() const { return static_cast<size_t>(n_out) * static_cast<size_t>(n_in / 32) * 34; }
    bool has_columns() const { return n_out > 0 && n_in > 0 && n_out % 32 == 0 && n_in % 128 == 0 && n_in <= kMostInputs; }
};

/// On the current card, a pure enqueue; matrices on 16 bytes, not in place.
cudaError_t q8_to_columns(cudaStream_t s, const Q8Shape& m, const uint8_t* rows, uint8_t* columns);
cudaError_t q8_to_rows(cudaStream_t s, const Q8Shape& m, const uint8_t* columns, uint8_t* rows);

/// x [n_in] times the matrix into out [n_out], with the bits of mx::q8_rows. `sums`: room for 32 n_out floats.
cudaError_t q8_by_column(cudaStream_t s, const Q8Shape& m, const uint8_t* columns, const float* x, float* out, float* sums);

}  // namespace basalt::oldgpu
