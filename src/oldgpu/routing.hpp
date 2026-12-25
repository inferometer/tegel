// src/oldgpu/routing.hpp - which experts a row takes, and the sum of what they return. Device pointers unless noted; a call
// enqueues on the stream, a row has the same bits in any call, and a failed launch throws std::runtime_error.
#pragma once

#include <cstdint>

namespace basalt::oldgpu {

/// The router from its logits [rows][n_expert]: the k experts of largest sigmoid(logit) + bias (the lower index wins a
/// tie), largest first, and their sigmoids over their sum, times scale. k at most 16, n_expert at most 512.
void route(const float* logits, const float* bias, int rows, int n_expert, int k, float scale, int32_t* ids, float* weights,
           void* stream);
/// out[r] = sum_j w[r][j] pair[r * k + j] over rows of n values, j in order. A pair is on the card (e) or, where `off` is
/// set, in mapped host memory (host), at the same index. k at most 16.
void combine_pairs(const float* e, const float* host, const uint8_t* off, const float* w, int rows, int k, int n, float* out,
                   void* stream);

}  // namespace basalt::oldgpu
