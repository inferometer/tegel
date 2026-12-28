// src/oldgpu/int_rows.hpp - a few rows of activations in 16 bits, and their products in integers with weights of the types IQ1 to
// IQ3 (int_block.cuh): decoding those to floats is most of an FP32 product's time (row_block.cuh).
//
// value = scale * code, a scale every 256 values, a span. A span adds scale * (unit * S), S the exact sum of weights times
// codes, rounded to FP32 once; the spans add up in their order by FMAs. So a row has the same bits alone and in a window.
#pragma once

#include "basalt/backend/types.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::oldgpu {

/// Rows [rows][n_in] in device memory; a code is 256 high + low. Within a span byte 64 l + 8 g + i has the value 32 g + 8 l + i.
struct IntCodes {
    int8_t* high = nullptr;
    int8_t* low = nullptr;
    float* scales = nullptr;   ///< [rows][n_in / 256]
};

/// Whether int_product has this type at this width.
bool int_rows_take(backend::QuantFormat f, int64_t n_in);
/// The room for codes, and the codes in it.
uint64_t int_codes_bytes(int rows, int64_t n_in);
IntCodes int_codes_at(void* p, int rows, int64_t n_in);
cudaError_t int_codes(cudaStream_t s, const float* x, int rows, int n_in, const IntCodes& to);
/// out [rows][n_out] = x W^T. The card needs byte dot products (sm_75).
/// A window of 5 rows or more runs on the int8 tensor cores, 16 rows a pass over the weights, with the same bits.
cudaError_t int_product(cudaStream_t s, backend::QuantFormat f, const uint8_t* w, int n_out, int n_in, const IntCodes& x, int rows, float* out, int64_t ld_out);
/// The same by one way, for tests and timings: the rows' byte dot products (0), or the tensor cores' tiles (1, sm_75 and later).
cudaError_t int_product_by(cudaStream_t s, backend::QuantFormat f, const uint8_t* w, int n_out, int n_in, const IntCodes& x, int rows, float* out, int64_t ld_out, int tile);

}  // namespace basalt::oldgpu
