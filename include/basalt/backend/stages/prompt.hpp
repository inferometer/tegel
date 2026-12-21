// include/basalt/backend/stages/prompt.hpp - whole-layer-loop prompt/prefill stage for models that do not drive
// per-stage loops from the host.
//
// Models with an explicit host layer loop call AttentionOps/MoeOps/FfnOps/MixerOps directly per chunk; models whose
// prompt path is a single fused loop expose their device loop through PromptOps. `plan_chunk` picks a chunk size and
// scratch from DeviceCaps; `run_chunk` executes one chunk.
#pragma once

#include "basalt/backend/op_info.hpp"
#include "basalt/backend/result.hpp"
#include "basalt/backend/types.hpp"

#include <cstdint>

namespace basalt::backend {

class Device;
struct PromptOps;

struct PromptShape {
    int n_embd = 0;
    int n_head = 0;
    int n_kv = 0;
    int head_dim = 0;
    int n_layers = 0;
    int64_t max_context = 0;
    int slots = 1;
};

struct PromptPlan {
    PromptShape shape;
    int chunk_rows = 0;               ///< rows per prompt chunk chosen by plan_chunk
    Scratch scratch;                  ///< pre-planned scratch for one chunk
    uint64_t scratch_bytes = 0;
    const PromptOps* ops = nullptr;
    uint32_t backend_tag = 0;
};

struct PromptArgs {
    const int32_t* tokens = nullptr;  ///< device token ids for this chunk (optional for activation-only loops)
    const float* x = nullptr;         ///< optional input activation rows [rows][n_embd]
    float* out = nullptr;             ///< optional output [rows][n_embd] or logits
    int rows = 0;
    int64_t pos0 = 0;
    void* model_state = nullptr;      ///< opaque model-session state consumed by this model's prompt loop
    Scratch scratch;
    Stream stream;
};

struct PromptOps {
    OpInfo info;
    Result (*plan_chunk)(Device& device, const PromptShape& shape, PromptPlan& out) = nullptr;
    Result (*run_chunk)(Device& device, const PromptPlan& plan, const PromptArgs& args) = nullptr;
};

}  // namespace basalt::backend
