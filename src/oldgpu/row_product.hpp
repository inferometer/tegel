// src/oldgpu/row_product.hpp - a few rows times a quantized matrix as its pack stores it, in FP32.
//
// The arithmetic is expert_math.hpp's, so the bits are the CPU rows' of the same type, whatever the number of rows and
// a row's place among them, except for scales that no converter writes: NVFP4's NaN, and MXFP4's 0 and 2^122 or more.
#pragma once

#include "basalt/backend/types.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace basalt::oldgpu {

/// Whether row_product takes the type with rows of n_in values: whole blocks, whole 32s.
bool row_product_takes(backend::QuantFormat fmt, int64_t n_in);

/// out [rows][n_out] = x [rows][n_in] W^T, W [n_out][n_in] in packed rows; a row of out begins ld_out values after the
/// one before. w and x lie on 16-byte boundaries. A pure enqueue on the stream; false with `err` on a refused launch.
bool row_product(cudaStream_t s, backend::QuantFormat fmt, const uint8_t* w, int n_out, int n_in, const float* x, float* out,
                 int64_t ld_out, int rows, std::string& err);

/// One call, for the families of types, which are a translation unit each. A family returns false for a type of another.
struct RowCall {
    cudaStream_t stream;
    const uint8_t* w;
    int64_t row_bytes;
    int n_out, n_in;
    const float* x;
    float* out;
    int64_t ld_out;
    int rows;
    int arch;   ///< the current card's, as __CUDA_ARCH__ names it
};
bool row_product_k(backend::QuantFormat fmt, const RowCall& c);    ///< Q2_K to Q6_K, Q4_0 to Q5_1, Q8_0
bool row_product_iq(backend::QuantFormat fmt, const RowCall& c);   ///< IQ4, Q2_0
bool row_product_block(backend::QuantFormat fmt, const RowCall& c);   ///< IQ1 to IQ3, NVFP4, MXFP4
bool row_product_fp(backend::QuantFormat fmt, const RowCall& c);   ///< MXFP8

}  // namespace basalt::oldgpu
