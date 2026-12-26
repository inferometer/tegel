// src/oldgpu/prompt_host.hpp - a long feed's products of packed weights (prefill::mmq: integer dots of 32 values with rows the
// card rounded to 8 bits) repeated on the CPU with the card's bits, for experts that too few rows use to be worth an upload.
// The rounding itself stays on the card: its scales come from the card's fast division.
#pragma once

#include "basalt/backend/types.hpp"

#include <cstdint>

namespace basalt::oldgpu::prompt_host {

inline constexpr int64_t kBlockBytes = 144;   ///< 128 values of a row as the card keeps it: 16 bytes of scales, then the codes

/// out[w_rows] = W x for IQ4_XS rows of `cols` values (a multiple of 256). `codes`: the row as mmq::quantize rounded it for
/// this type, `scales`: its scale per 32 values.
void product_iq4_xs(const uint8_t* w, int64_t w_rows, int64_t cols, const int8_t* codes, const float* scales, float* out);

/// The same for Q4_K rows. `scale_sums`: per 32 values the row's scale and its sum, the two halves mmq::quantize keeps.
void product_q4_k(const uint8_t* w, int64_t w_rows, int64_t cols, const int8_t* codes, const uint16_t* scale_sums, float* out);

/// The same products for `n` rows of the feed in one pass over the weights. rows[i]: the row as the card keeps it after
/// mmq::quantize, its 128-value blocks `stride` bytes apart, each 16 bytes of scales and then the codes. out[i][w_rows].
void products_iq4_xs(const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out);
void products_q4_k(const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out);

/// product_iq4_xs for the types whose 32 values share one scale: Q4_0, IQ4_NL and MXFP4, rows of `cols` values, a multiple
/// of 32. `scales`: the row's scale per 32 values. False, with nothing written: another type.
bool product_scaled(backend::QuantFormat f, const uint8_t* w, int64_t w_rows, int64_t cols, const int8_t* codes, const float* scales, float* out);

/// The same for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S, `cols` a multiple of 256, and Q2_0, a multiple of 64.
bool product_low_bit(backend::QuantFormat f, const uint8_t* w, int64_t w_rows, int64_t cols, const int8_t* codes, const float* scales, float* out);

/// products_* by the weights' type; false, with nothing written, for a type without vector code here.
bool products(backend::QuantFormat f, const uint8_t* w, int64_t w_rows, int64_t cols, const uint8_t* const* rows, int64_t stride, int n,
              float* const* out);

/// product_scaled and products() for an MXFP4 or Q4_0 matrix that lies by columns (mxfp4_columns.hpp, q4_columns.hpp),
/// [n_out][cols], both multiples of 32: the same bits, and of the matrix only the columns are read whose value of a row is
/// not zero. False, with nothing written: another type, or for the second no vector code here.
/// Not an entry of products(): the order of a matrix in memory is not a type, and covers() answers for the type alone.
bool product_columns(backend::QuantFormat f, const uint8_t* w, int64_t n_out, int64_t cols, const int8_t* codes, const float* scales, float* out);
bool products_columns(backend::QuantFormat f, const uint8_t* w, int64_t n_out, int64_t cols, const uint8_t* const* rows, int64_t stride, int n, float* const* out);

/// Whether products() takes matrices of this type on this CPU.
bool covers(backend::QuantFormat f);

}  // namespace basalt::oldgpu::prompt_host
