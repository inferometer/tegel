// src/oldgpu/q16_rows.hpp - q8_rows.hpp with activations in 16 bits: the same products of written rows with packed weights, for a
// relative error of about 5e-5 instead of 5e-3.  A code is 256 h + l with h and l signed bytes, so a group's exact sum is two byte
// dot products.  The order of the sums is q8_rows.hpp's, and a row has the same bits alone, in a window and on any card:
//
//   code = rint(value * 32639 / most), d = most / 32639, most the largest magnitude of the group of 32 values;
//   I = the exact integer sum of a group's weights without their factor f, times its codes;
//   c = fma(unit * d, float(f) * float(I), c), or with a factor f0, f1 for each 16 values fma(float(f1), float(I1), float(f0) * float(I0))
//   in place of the product; minima as there, with M in 16 bits.
#pragma once

#include "basalt/backend/types.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string_view>

namespace basalt::oldgpu {

/// Rows in device memory.  groups: for the one-pass kernel, a group of 32 values in kWords words of 16 bytes: h, h, l, l, {d, the
/// codes' sums of its first and last 16 values, 0}.  quarters and d: for the tensor cores, a span's 256 bytes h and then its 256
/// bytes l, each in the order of Q8Codes::quarters, and the groups' d.
struct Q16Codes {
    static constexpr int kWords = 5;
    uint4* groups = nullptr;
    int8_t* quarters = nullptr;
    float* d = nullptr;
};

/// Whether a run reads its rows' inputs in 16 bits, for all of its cards and the CPU alike: the bits are then the same wherever a product
/// is computed. `setting` (--row-inputs): int16, fp32 or auto. auto is by what was measured (docs/oldgpu/TECHNIQUES.md, 46): with every card
/// an RTX 30. least_cc_major: the oldest card's compute capability.
constexpr bool rows_in_int16(std::string_view setting, int least_cc_major) {
    return setting == "int16" || (setting == "auto" && least_cc_major >= 8);
}

/// Whether q16_product has this type at this width: the types of q8_rows.hpp.
bool q16_rows_take(backend::QuantFormat f, int64_t n_in);
/// The room for codes, a multiple of 16 bytes, and the codes in it.
uint64_t q16_codes_bytes(int rows, int64_t n_in);
Q16Codes q16_codes_at(void* p, int rows, int64_t n_in);
cudaError_t q16_codes(cudaStream_t s, const float* x, int rows, int n_in, const Q16Codes& to);
/// out [rows][n_out] = x W^T, W's rows at a multiple of 16 bytes; 16 rows a pass over the weights.
cudaError_t q16_product(cudaStream_t s, backend::QuantFormat f, const uint8_t* w, int n_out, int n_in, const Q16Codes& x, int rows, float* out, int64_t ld_out);
/// The same by one way, for tests and timings: 0 the one-pass kernel alone, 2 the tensor cores from 1 row on, -1 as q16_product.
cudaError_t q16_product_by(cudaStream_t s, backend::QuantFormat f, const uint8_t* w, int n_out, int n_in, const Q16Codes& x, int rows, float* out, int64_t ld_out, int way);

}  // namespace basalt::oldgpu
