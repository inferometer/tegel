// include/basalt/backend/stages/head.hpp - output projection (logits head) and sampling stages.
//
// HeadOps::logits applies the final norm, output projection and optional softcap/logit scale. SampleOps::draw applies
// the sampler chain to logits rows; a backend may also offer a fused logits_and_sample decode path.
#pragma once

#include "basalt/backend/op_info.hpp"
#include "basalt/backend/result.hpp"
#include "basalt/backend/types.hpp"

#include <cstdint>

namespace basalt::backend {

class Device;
struct HeadOps;
struct SampleOps;

struct HeadPlan {
    int n_embd = 0;
    int n_vocab = 0;
    WeightPlan weight;                ///< output projection [n_vocab][n_embd]
    const float* norm_w = nullptr;    ///< optional final norm device weight [n_embd]
    const float* bias = nullptr;      ///< optional device [n_vocab] logit bias
    float norm_eps = 0.0f;
    float softcap = 0.0f;             ///< 0: off; else softcap * tanh(logit / softcap)
    float logit_scale = 1.0f;
    bool output_bf16 = false;
    uint32_t flags = 0;
    const HeadOps* ops = nullptr;
    uint32_t backend_tag = 0;
};

struct HeadArgs {
    const float* x = nullptr;         ///< [rows][n_embd]
    float* logits = nullptr;          ///< [rows][n_vocab]
    int rows = 1;
    Scratch scratch;
    Stream stream;
};

/// Sampler configuration. A backend that batches sampling reads these fields; penalties/history/grammar masks are
/// passed through device pointers in SampleArgs (optional, null when unused).
struct SamplePlan {
    int n_vocab = 0;
    bool greedy = true;
    int top_k = 0;                    ///< 0: all
    float top_p = 1.0f;
    float min_p = 0.0f;
    float temperature = 0.0f;         ///< <= 0: greedy
    float repetition_penalty = 1.0f;
    int penalty_last_n = 0;
    uint64_t seed = 0;
    const float* logit_bias = nullptr;    ///< optional device [n_vocab]; -inf bans
    const uint32_t* allow_mask = nullptr; ///< optional device [(n_vocab+31)/32] bit 0 bans
    const char* const* grammar = nullptr; ///< reserved for grammar-constrained sampling (backend-specific handle)
    uint32_t flags = 0;
    const SampleOps* ops = nullptr;
    uint32_t backend_tag = 0;
};

struct SampleArgs {
    const float* logits = nullptr;    ///< [rows][n_vocab]
    int32_t* tokens = nullptr;        ///< [rows] drawn tokens
    int rows = 1;
    const int32_t* history = nullptr; ///< optional device recent tokens for penalties
    int history_len = 0;
    const uint64_t* row_seeds = nullptr;    ///< optional per-row Philox seeds (captured/batched draws)
    const uint64_t* row_counters = nullptr; ///< optional per-row draw counters
    int* top_ids = nullptr;           ///< optional device [rows][n_top] kept ids
    int n_top = 0;
    Scratch scratch;
    Stream stream;
};

struct HeadOps {
    OpInfo info;
    Result (*logits)(Device& device, const HeadPlan& plan, const HeadArgs& args) = nullptr;
    Result (*logits_and_sample)(Device& device, const HeadPlan& plan, const SamplePlan& sample,
                                const HeadArgs& head_args, const SampleArgs& sample_args) = nullptr;
};

struct SampleOps {
    OpInfo info;
    Result (*draw)(Device& device, const SamplePlan& plan, const SampleArgs& args) = nullptr;
};

}  // namespace basalt::backend
