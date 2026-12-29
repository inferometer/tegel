// src/oldgpu/blocks.hpp - what joins a dense layer's products, in FP32. Everything is device memory and a pure enqueue; a
// failed launch throws std::runtime_error.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace basalt::oldgpu {

/// x [rows][n] += update (null: nothing), then out = x / sqrt(mean of x^2 + eps) * weight [n], its rows `ld_out` apart (0: n).
/// n is a multiple of 256, at most 8192. A row of x with infinity or NaN sets `invalid` (InvalidFlag; null: nothing) to 1.
void add_norm(float* x, const float* update, const float* weight, int rows, int n, float eps, float* out, cudaStream_t st, int ld_out = 0,
              int32_t* invalid = nullptr);
void add(float* x, const float* update, int64_t count, cudaStream_t st);
/// x [rows][n] *= by * of_each [n] (null: by alone), its rows `ld` apart.
void scale_rows(float* x, int rows, int n, int64_t ld, float by, const float* of_each, cudaStream_t st);
/// up *= silu(gate).
void swiglu(const float* gate, float* up, int64_t count, cudaStream_t st);
/// out [rows][n] = silu(gate) * up of rows that hold n gates and behind them n ups.
void swiglu_rows(const float* gate_up, int rows, int n, float* out, cudaStream_t st);
/// Of `parts` parts of `rows` rows each: ids[part * rows + r] = part * part_step + r * row_step, bounds[part] = part * rows,
/// one more bound than parts.
void part_rows(int32_t* ids, int32_t* bounds, int parts, int rows, int part_step, int row_step, cudaStream_t st);
/// out [rows][n] = the sum of x [parts][rows][n], each part times its scale.
constexpr int kMostParts = 8;
void sum_parts(const float* x, const float* scales, int parts, int rows, int n, float* out, cudaStream_t st);
/// Per row of n logits the place of the largest, the lowest among equals, and the logarithm of its softmax value.
/// A row with infinity or NaN has the place -1.
void likeliest(const float* logits, int rows, int n, int32_t* best, float* log_chance, cudaStream_t st);

/// The architectures this build has the kernels of these runtimes for, as the compiler lists them (61 for sm_61).
std::vector<int> kernel_archs();

}  // namespace basalt::oldgpu
