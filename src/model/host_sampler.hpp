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
    /// lowered_by() of `bias`: without it a draw with a bias takes the whole row.
    const std::vector<int32_t>* lowered = nullptr;
    const uint32_t* allow_mask = nullptr;   ///< [(n_vocab + 31) / 32], a clear bit bans
    const int32_t* history = nullptr;       ///< the tokens before the pick, for the penalties (negative: none)
    int history_len = 0;
};

/// Names the request field in `p` that sample_host() does not implement; empty: none. A greedy draw reads none of them.
std::string host_sampler_refusal(const kernels::SamplerParams& p);
/// All of those fields, as a word of the engine's INFO line: the server leaves its defaults for them out.
inline constexpr const char* kHostSamplerLacks =
    " undrawn=thinking_temperature,tfs,typical,top_a,xtc_probability,dynatemp_min,dynatemp_max,smoothing_factor";

/// Greedy, or temperature / top-k / top-p / min-p with the repetition, frequency and presence penalties. The draw
/// depends on (seed, counter) only. False with `err` for a sampler option outside that list or a row with no token left.
/// The device pointers in `p` are not read.
bool sample_host(const float* logits, int n_vocab, const kernels::SamplerParams& p, const HostDraw& d, int32_t& token,
                 std::string& err);

/// The ids whose logit `bias` lowers, ascending; false when it may raise one.
bool lowered_by(const float* bias, int n_vocab, std::vector<int32_t>& ids);

/// The pick's log probability and the row's `top` likeliest tokens, kLogprobStride floats (basalt/kernels/logprobs.hpp).
void logprobs_host(const float* logits, int n_vocab, int32_t pick, int top, float* out);

/// Some of a row's likeliest tokens with their logits, by ascending id: no token left out is above one of them.
struct ShortList {
    std::vector<int32_t> ids;
    std::vector<float> logits;
    /// exp((logit - base) / temperature) added up over a share of the row's tokens, listed or not.
    struct Sum {
        double weight = 0.0;
        float base = 0.0f;
    };
    std::vector<Sum> sums;   ///< of all shares, where needs_sums()
};

/// Joins the list of the row's next share of tokens, on another card, to that of the shares before.  Below its own lowest
/// logit either share may have left tokens out, so what lies below the higher of the two goes.
void join_share(ShortList& l, const ShortList& next);

/// How many of a row's likeliest tokens (ties to the lower id) decide sample_host's pick, or most likely do; 0: it takes
/// the whole row.
int short_list_len(const kernels::SamplerParams& p, const HostDraw& d, int n_vocab);

/// Whether such a list is to come with the sums at p's temperature: it takes them to know a share of all tokens.
bool needs_sums(const kernels::SamplerParams& p);

/// sample_host's pick from a list of short_list_len() tokens or more.  -1 where only the whole row can tell: without a
/// top_k, when tokens beyond the list may be among those the draw is from.
bool sample_short(const ShortList& l, const kernels::SamplerParams& p, const HostDraw& d, int32_t& token, std::string& err);

/// The sum over `n` values of exp((l[i] - top) / temperature), none above `top`, in vector code.  At temperature 1 and up to
/// 4096 values it is within kSoftmaxSumError of the exact sum, relatively.
double softmax_sum(const float* l, int n, double top, double temperature);
inline constexpr double kSoftmaxSumError = 5e-13;

}  // namespace basalt::model
