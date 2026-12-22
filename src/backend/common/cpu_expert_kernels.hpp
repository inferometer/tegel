// src/backend/common/cpu_expert_kernels.hpp - internal AVX2 row kernels for the shared CPU expert engine.
//
// Each kernel computes out[t][r] = row r of `w` dot act[t] for t in [0, nt), r in [0, rows). Weight rows are
// FP32-dequantized on the fly and multiplied against FP32 activations (no activation quantization), so the results
// stay close to the scalar CpuExpertPlan oracle in cpu_expert_quant.hpp while decoding weights once per 1-2 tokens
// and using a row-major order that keeps one weight row in L1 across token chunks.
#pragma once

#include "basalt/backend/types.hpp"

#include <cstdint>

namespace basalt::backend::common {

// These require cols to be a multiple of the format's block size (32 for Q4_0/Q8_0, 256 for Q4_K/IQ4_XS) and
// row_bytes == format_row_bytes(fmt, cols); the shared engine checks that before dispatching.
void cpu_expert_rows_q4_0_avx2(const uint8_t* w, int64_t row_bytes, int cols, const float* const* act, int nt,
                               float* const* out, int rows);
void cpu_expert_rows_q8_0_avx2(const uint8_t* w, int64_t row_bytes, int cols, const float* const* act, int nt,
                               float* const* out, int rows);
void cpu_expert_rows_q4_k_avx2(const uint8_t* w, int64_t row_bytes, int cols, const float* const* act, int nt,
                               float* const* out, int rows);
void cpu_expert_rows_iq4_xs_avx2(const uint8_t* w, int64_t row_bytes, int cols, const float* const* act, int nt,
                                 float* const* out, int rows);

}  // namespace basalt::backend::common
