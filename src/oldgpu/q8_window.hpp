// src/oldgpu/q8_window.hpp - a Q8_0 or MXFP8 matrix times a few activation rows over one read of its weights: a decoded
// window's product. Each row's sums are those of mx::q8_rows or mx::mxfp8_rows, operation for operation, so its bits are a
// single row's.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::oldgpu {

/// x [rows][n_in] times w [n_out][n_in / 32 blocks of 34 bytes] into out [rows][ld_out]; n_in a multiple of 128, rows from 2.
/// On the current card, a pure enqueue.
cudaError_t q8_window(cudaStream_t s, const uint8_t* w, int n_out, int n_in, const float* x, float* out, int ld_out, int rows);
/// The same for w [n_out][n_in / 128 blocks of 132 bytes]: 4 scales, 128 codes.
cudaError_t mxfp8_window(cudaStream_t s, const uint8_t* w, int n_out, int n_in, const float* x, float* out, int ld_out, int rows);

}  // namespace basalt::oldgpu
