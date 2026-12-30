// SPDX-License-Identifier: MIT
// --prompt-weights: how long prompt parts read the Q2_K, IQ2_XS and IQ2_S matrices (prefill/moe_mmq.hpp takes it, the
// status line reports it).
#pragma once

#include <atomic>

namespace basalt::core::prompt_weights {

/// --prompt-weights bytes: those matrices' tiles hold weights rounded to bytes. Set before a model loads.
inline std::atomic<bool>& bytes() { static std::atomic<bool> f{false}; return f; }
/// A matrix of this run took such a tile, so its output is not the exact weights' (rounding=prompt-weights).
inline std::atomic<bool>& taken() { static std::atomic<bool> f{false}; return f; }

}  // namespace basalt::core::prompt_weights
