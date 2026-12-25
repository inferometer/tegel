// src/backend/common/cpu_expert_kernels.hpp - internal AVX2 row kernels for the shared CPU expert engine.
//
// Weight rows are FP32-dequantized on the fly and multiplied against FP32 activations (no activation quantization), with
// the arithmetic of expert_math.hpp: the same bits as the scalar oracle in cpu_expert_quant.hpp.
#pragma once

#include "basalt/backend/types.hpp"

#include <cstdint>

namespace basalt::backend::common {

/// out[t][r] = row r of `w` dot act[t] for t in [0, nt), r in [0, rows).  False, with nothing written, when `fmt` has no
/// AVX2 decoder or `cols` is not whole blocks.  row_bytes == format_row_bytes(fmt, cols).
bool cpu_expert_rows_avx2(QuantFormat fmt, const uint8_t* w, int64_t row_bytes, int cols, const float* const* act,
                          int nt, float* const* out, int rows);

/// out[i] = silu(g[i]) * u[i].
void cpu_expert_swiglu_avx2(const float* g, const float* u, float* out, int n);

/// out[i] = swiglu_softcapped(g[i], u[i], gate_cap, up_cap) of expert_math.hpp.
void cpu_expert_swiglu_softcapped_avx2(const float* g, const float* u, float* out, float gate_cap, float up_cap, int n);

/// x[i] = relu2_capped(x[i], cap) of expert_math.hpp.
void cpu_expert_relu2_capped_avx2(float* x, float cap, int n);

}  // namespace basalt::backend::common
