// src/models/qwen4exp/backend_ext_prompt_qsa.hpp - the attention of a long prompt chunk.
#pragma once

#include "basalt/models/qwen4exp/backend_ext.hpp"

#include <cstdint>

namespace basalt::models::qwen4exp::backend_ext::cuda {

inline constexpr int kPromptQsaRows = 8;   ///< adjacent rows of a call that walk their blocks together

/// Whether prompt_qsa serves this shape: any with 256-wide heads, so every model this runtime runs (Qwen4-35B-A3B and
/// Flash-Next).  A change of its arithmetic changes the long-prompt bits of each of them and is checked on each, at depth
/// too: with one rounding Flash-Next passed short conversations and lost best tokens at 32,000, Qwen4 passed to 32,000
/// and failed at 60,000.
bool prompt_qsa_covers(const QsaShape& s);
uint64_t prompt_qsa_scratch_bytes(int64_t rows, int64_t cap);

/// The attention of qsa_prompt_attn over the pools as they are; the caller has appended the rows and checked the
/// arguments.  On tensor cores queries and softmax weights are FP16, rounded once or two halves each as the plan asks
/// (QsaAttnPlan::one_rounding), the second halves' products in FP16 sums where it asks for that
/// (QsaAttnPlan::half_sums).  A row's bits depend on which rows share its tile of kPromptQsaRows: on its place in
/// the call.
backend::Result prompt_qsa(const QsaAttnPlan& plan, const QsaAttnArgs& args);
/// Loads its kernels for these K/V; `cores`: with tensor cores, `one_rounding` and `half_sums`: QsaAttnPlan's.
void load_prompt_qsa(QsaKvMode mode, bool cores, bool one_rounding, bool half_sums);

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
