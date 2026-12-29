// src/oldgpu/q8_rows.hpp - a few rows of activations as 8-bit codes with a scale every 32 values, and their products with
// packed weights by byte dot products, the weights read where they lie (q8_block.cuh). The form is llama.cpp's for one row
// (ggml-cuda/mmvq.cu, q8_1 activations; MIT); the order of the sums is fixed here, so that a row has the same bits alone, in
// a window and on any card:
//
//   code = rint(value * 127 / most), d = most / 127, most the largest magnitude of the group of 32 values;
//   I = the exact integer sum of a group's weights, in steps of its unit, times its codes;
//   group g of span s (256 values) joins chain (s mod 16, g): c = fma(unit * d, float(I), c), the spans ascending; a type with
//   minima then takes them off, c = fma(-(unit_min * d), float(M), c), M the minima's steps times the codes;
//   the 32 chains of each quarter (s mod 16 in 4 q to 4 q + 3; the chain 8 (s mod 4) + g of the quarter) add up in pairs of
//   neighbours, five times; the result is (quarter 0 + quarter 1) + (quarter 2 + quarter 3).
#pragma once

#include "basalt/backend/types.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::oldgpu {

/// Rows in device memory: codes [rows][n_in] as the values lie, d [rows][n_in / 32]; quarters [rows][n_in], the codes once more
/// as a thread of the tensor cores' product takes them: of a span of 256 values, the four values 4 w to 4 w + 3 of group g at
/// byte 4 (16 (w mod 4) + 2 g + w / 4).
struct Q8Codes {
    int8_t* codes = nullptr;
    float* d = nullptr;
    int8_t* quarters = nullptr;
};

/// Whether q8_product has this type at this width.
bool q8_rows_take(backend::QuantFormat f, int64_t n_in);
/// The bytes a matrix's address is a multiple of: Q4_K and Q5_K are read 16 at a time.
constexpr int q8_rows_align(backend::QuantFormat f) { return f == backend::QuantFormat::Q4_K || f == backend::QuantFormat::Q5_K ? 16 : 2; }
/// The room for codes, and the codes in it.
uint64_t q8_codes_bytes(int rows, int64_t n_in);
Q8Codes q8_codes_at(void* p, int rows, int64_t n_in);
cudaError_t q8_codes(cudaStream_t s, const float* x, int rows, int n_in, const Q8Codes& to);
/// out [rows][n_out] = x W^T: up to 8 rows a pass over the weights; on the int8 tensor cores 16 a pass, on RTX 30 from 3 rows
/// on and on RTX 20 from 8 or 9, with the same bits. The card needs byte dot products (sm_61). `w` is a multiple of
/// q8_rows_align(), else cudaErrorInvalidValue; up to 2 bytes behind the matrix are read with it, for whole words, and not used.
cudaError_t q8_product(cudaStream_t s, backend::QuantFormat f, const uint8_t* w, int n_out, int n_in, const Q8Codes& x, int rows, float* out, int64_t ld_out);
/// The same by one way, for tests and timings: 0 without the tensor cores, 1 with them from there on (RTX 20 and RTX 30), 2 with
/// them from 3 rows on (RTX 30), -1 as q8_product.
cudaError_t q8_product_by(cudaStream_t s, backend::QuantFormat f, const uint8_t* w, int n_out, int n_in, const Q8Codes& x, int rows, float* out, int64_t ld_out, int tile);

/// What the kernels of a type read beside the weights on a card (IQ1_S, IQ1_M), made at its first use there; the other types get a
/// place never read.  nullptr: no memory.
const uint16_t* q8_table(backend::QuantFormat f, int device);

}  // namespace basalt::oldgpu
