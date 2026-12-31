// src/models/qwen4exp/backend_ext_bf16_cores.hpp - a long prompt's products with BF16 matrices on the FP16 tensor cores.
//
// out[r] = W x[r], W [n_out][n_in] BF16.  Rows and weights are rounded to FP16 (a weight under 6e-5 keeps 3e-8 of
// absolute precision), the sums are FP32.  A matrix of few outputs has its inputs divided among blocks, so that it fills
// the card; the blocks leave their sums in `work` and a second kernel adds them in order.  A row's result does not
// depend on the rows beside it.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace basalt::models::qwen4exp::backend_ext::cuda {

inline constexpr int kBf16WorkFloats = 2048;   ///< of `work`, for each row

struct Bf16CoresArgs {
    const uint16_t* w;   ///< [n_out][n_in] BF16, 16-byte aligned
    const float* x;      ///< [rows][n_in], 16-byte aligned
    float* out;          ///< [rows][n_out]
    float* work;         ///< rows * kBf16WorkFloats floats
    int rows, n_out, n_in;
    const uint16_t* w2 = nullptr;   ///< optional: another matrix of this size for the same rows, where bf16_cores_two_fit()
    float* out2 = nullptr;
};

/// Into how many parts the inputs are divided: parts of 256 or more that `work` holds, one where it holds no two.
constexpr int bf16_cores_segments(int64_t n_out, int64_t n_in) {
    const int64_t width = (n_out + 63) / 64 * 64;
    int64_t s = n_in / 256;
    while (s > 1 && s * width > kBf16WorkFloats) s = s % 2 == 0 ? s / 2 : 1;
    return static_cast<int>(s);
}
constexpr bool bf16_cores_covers(int64_t n_out, int64_t n_in) { return n_out > 0 && n_in > 0 && n_in % 256 == 0; }
/// Whether one launch takes two such matrices: each fills half a tile, and the parts are those of one alone, as are the bits.
constexpr bool bf16_cores_two_fit(int64_t n_out, int64_t n_in) { return bf16_cores_covers(n_out, n_in) && n_out <= 32 && bf16_cores_segments(n_out, n_in) > 1; }
/// Enqueues the product on `stream`.  Only on a card with FP16 tensor cores.
void bf16_cores_product(cudaStream_t stream, const Bf16CoresArgs& args);
/// Loads the kernels now.
void load_bf16_cores();

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
