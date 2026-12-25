// src/models/qwen4exp/host_routing.hpp - which experts a row's router scores choose, and their weights.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp {

/// For rows [row0, row0 + rows) of `logits` [..][n_expert], into the same rows of ids and weights [..][top_k], what
/// kernels/router_top10.cu gives:
///   softmax over all experts (float64 exponentials added in order, inv = float(1 / sum), p[e] = float(exp[e] * inv)),
///   the top_k highest p in order, the lower expert first among equals,
///   with `renorm` divided by their sum, which is at least ggml's 2^-14.
/// False with `err` for a logit that is not finite.
bool router_topk_rows(const float* logits, int row0, int rows, int n_expert, int top_k, bool renorm, std::vector<int32_t>& ids,
                      std::vector<float>& weights, std::string& err);

}  // namespace basalt::models::qwen4exp
