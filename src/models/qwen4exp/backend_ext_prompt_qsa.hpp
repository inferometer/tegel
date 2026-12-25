// src/models/qwen4exp/backend_ext_prompt_qsa.hpp - the attention of a long prompt chunk.
#pragma once

#include "basalt/models/qwen4exp/backend_ext.hpp"

#include <cstdint>

namespace basalt::models::qwen4exp::backend_ext::cuda {

/// The first compute capability whose tensor cores prompt_qsa uses.
inline constexpr int kTensorCoreCc = 75;

/// Whether prompt_qsa serves this shape.
bool prompt_qsa_covers(const QsaShape& s);
uint64_t prompt_qsa_scratch_bytes(int64_t rows, int64_t cap);

/// The attention of qsa_prompt_attn over the pools as they are; the caller has appended the rows and checked the
/// arguments.  A row's bits depend on its place in the call.
backend::Result prompt_qsa(const QsaAttnPlan& plan, const QsaAttnArgs& args);
/// Loads its kernels for these K/V; `cores`: with tensor cores.
void load_prompt_qsa(QsaKvMode mode, bool cores);

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
