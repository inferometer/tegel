// src/model/host_sampler.hpp - draws a token from one row of logits on the host.
#pragma once

#include "basalt/kernels/sampler.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::model {

/// What a draw takes besides its parameters, all host memory and all optional.
struct HostDraw {
    const float* bias = nullptr;            ///< [n_vocab], added to the logits; -inf bans
    const uint32_t* allow_mask = nullptr;   ///< [(n_vocab + 31) / 32], a clear bit bans
    const int32_t* history = nullptr;       ///< the tokens before the pick, for the penalties (negative: none)
    int history_len = 0;
};

/// Names the request field in `p` that sample_host() does not implement; empty: none. A greedy draw reads none of them.
std::string host_sampler_refusal(const kernels::SamplerParams& p);

/// Greedy, or temperature / top-k / top-p / min-p with the repetition, frequency and presence penalties. The draw
/// depends on (seed, counter) only. False with `err` for a sampler option outside that list or a row with no token left.
/// The device pointers in `p` are not read.
bool sample_host(const float* logits, int n_vocab, const kernels::SamplerParams& p, const HostDraw& d, int32_t& token,
                 std::string& err);

/// The pick's log probability and the row's `top` likeliest tokens, kLogprobStride floats (basalt/kernels/logprobs.hpp).
void logprobs_host(const float* logits, int n_vocab, int32_t pick, int top, float* out);

}  // namespace basalt::model
