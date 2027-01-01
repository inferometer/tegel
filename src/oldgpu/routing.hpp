// src/oldgpu/routing.hpp - which experts a row takes, and the sum of what they return. Device pointers unless noted; a call
// enqueues on the stream, a row has the same bits in any call, and a failed launch throws std::runtime_error.
#pragma once

#include <cstdint>

namespace basalt::oldgpu {

/// The router from its logits [rows][n_expert]: the k experts of largest sigmoid(logit) + bias (the lower index wins a
/// tie), largest first, and their sigmoids over their sum, times scale. k at most 16, n_expert at most 512.
/// Here and in route_rows a row with infinity or NaN among its logits has the ids -1.
void route(const float* logits, const float* bias, int rows, int n_expert, int k, float scale, int32_t* ids, float* weights,
           void* stream);
/// out[r] = sum_j w[r][j] pair[r * k + j] over rows of n values, j in order. A pair is on the card (e) or, where `off` is
/// set, in mapped host memory (host), at the same index. k at most 16, n a multiple of 4, rows at 16-byte addresses.
/// A router by its rule, for the models whose gate is not sigmoid + bias alone, and for a host that guesses routes ahead of
/// the card (experts to read from the file): route_rows on the card and route_rows_host give the same bits, built from
/// backend/common/expert_math.hpp. route() above keeps its own arithmetic for the runtimes that have it.
///   score:  sigmoid(l), sqrt(softplus(l)), or for softmax the logit itself
///   choice: the k largest score + bias + prior (each only where given), the lower index among equals, largest first
///   weight: sigmoid, sqrt_softplus: the score; softmax: exp(l - the row's largest logit). With `norm` over the sum of the
///           chosen ones in their order (+ 1e-20); without it softmax divides by the sum over all experts in index order and
///           the others stay as they are. Then times scale, then times expert_scale[id] where given.
struct RouteRule {
    enum class Gate : uint8_t { sigmoid, softmax, sqrt_softplus };
    Gate gate = Gate::sigmoid;
    int n_expert = 0, k = 0;              ///< at most 512 and 16, k <= n_expert
    int stride = 0;                       ///< floats from one row's logits to the next; 0: n_expert. More where the router's product carries other rows (a shared expert's gate)
    float scale = 1.0f;
    bool norm = true;
    const float* bias = nullptr;          ///< [n_expert], for the choice only
    const float* prior = nullptr;         ///< [n_expert], for the choice only: a flag that changes output (--route-prior)
    const float* expert_scale = nullptr;  ///< [n_expert]
};
/// ids and weights [rows][k]. Device pointers, the rule's too.
void route_rows(const RouteRule& rule, const float* logits, int rows, int32_t* ids, float* weights, void* stream);
/// The same on the host, host pointers.
void route_rows_host(const RouteRule& rule, const float* logits, int rows, int32_t* ids, float* weights);

/// `off_written`: `off` is host memory and has its values by now, so that up to 64 pairs' travel with the launch and no block
/// waits for the link before it knows what to read.
void combine_pairs(const float* e, const float* host, const uint8_t* off, const float* w, int rows, int k, int n, float* out,
                   void* stream, bool off_written = false);

/// combine_pairs for a layer with a shared expert whose share a gate decides: out[r] = the sum above, then one more
/// FMA, + sigmoid(gate[r * gate_stride]) * extra[r], with extra [rows][n] on the card; `out` may be `extra`. The gate's logit
/// is a float of each row of the router's product (RouteRule::stride). The sigmoid is expert_math's 1 / one_plus_exp_neg, so
/// combine_pairs_gated_host, with every pair in host memory at `pairs`, gives the card's bits.
void combine_pairs_gated(const float* e, const float* host, const uint8_t* off, const float* w, const float* gate, int gate_stride, const float* extra,
                         int rows, int k, int n, float* out, void* stream);
void combine_pairs_gated_host(const float* pairs, const float* w, const float* gate, int gate_stride, const float* extra, int rows, int k, int n, float* out);

}  // namespace basalt::oldgpu
