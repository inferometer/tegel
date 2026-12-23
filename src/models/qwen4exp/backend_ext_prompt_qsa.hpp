// src/models/qwen4exp/backend_ext_prompt_qsa.hpp - the attention of a long prompt chunk on tensor cores.
#pragma once

#include "basalt/models/qwen4exp/backend_ext.hpp"

#include <cstdint>

namespace basalt::models::qwen4exp::backend_ext::cuda {

/// Whether prompt_qsa serves this shape and row count on the current device.
bool prompt_qsa_ready(const QsaShape& s, int64_t rows);
uint64_t prompt_qsa_scratch_bytes(int64_t rows, int64_t cap);

/// The attention of qsa_prompt_attn over the pools as they are; the caller has appended the rows and checked the
/// arguments.  Queries and weights are rounded to FP16; a row's bits depend on its place in the call.
backend::Result prompt_qsa(const QsaAttnPlan& plan, const QsaAttnArgs& args);

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
