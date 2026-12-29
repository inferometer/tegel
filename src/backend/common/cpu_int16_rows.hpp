// src/backend/common/cpu_int16_rows.hpp - rows of packed weights times activations in 16 bits, the experts' arithmetic with
// inputs in 16 bits on every processor: a group of 32 values has one step, its product with the weights is one exact integer,
// 64 chains take the groups in turn (chain c takes c, c + 64, ...), and the chains are added by neighbours six times.
#pragma once

#include "basalt/backend/types.hpp"

#include <cstdint>

namespace basalt::backend::common {

/// A row of activations: `codes` [cols], and by group the step `d` and the codes' sums of its first and last 16 values.
struct Int16Row {
    int16_t* codes = nullptr;
    float* d = nullptr;
    int32_t* sums = nullptr;
};
/// The bytes of a row, a multiple of 64, and the row in them; `p` on 64 bytes.
int64_t int16_row_bytes(int cols);
Int16Row int16_row_at(void* p, int cols);

/// Whether this processor has the rows (AVX2, FMA, F16C) in the type at this width: whole spans, or whole groups for IQ4_NL and Q8_0.
bool int16_rows_take(QuantFormat fmt, int cols);
/// x's codes.
void int16_codes(const float* x, int cols, const Int16Row& to);
/// out[t][r] = row r of `w` times row t, for t in [0, nt) and r in [0, rows); where int16_rows_take().
void int16_rows(QuantFormat fmt, const uint8_t* w, int64_t row_bytes, int cols, const Int16Row* x, int nt, float* const* out, int rows);

}  // namespace basalt::backend::common
