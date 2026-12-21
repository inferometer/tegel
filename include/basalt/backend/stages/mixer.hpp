// include/basalt/backend/stages/mixer.hpp - recurrent/linear-attention mixer stage (GDN, Mamba-style, etc.).
//
// The mixer owns an opaque recurrent state region (device memory) per slot. `step` processes decode rows, `chunk`
// processes a prompt chunk and updates the state; both must be rollback-safe when the caller commits only accepted
// verify rows (the model extension/verify stage handles snapshot/restore, or backends expose commit via VerifyOps).
#pragma once

#include "basalt/backend/op_info.hpp"
#include "basalt/backend/result.hpp"
#include "basalt/backend/types.hpp"

namespace basalt::backend {

class Device;
struct MixerOps;

enum class MixerKind : uint8_t { Gdn = 0, Mamba, LinearAttention, Custom };

struct MixerShape {
    MixerKind kind = MixerKind::Gdn;
    int n_embd = 0;
    int n_head = 0;
    int head_dim = 0;
    int conv_width = 0;
    int state_size = 0;
    int inner_size = 0;
    bool gated = true;
};

/// Weight slots are generic: a backend consumes the ones its `kind` needs and leaves the rest default. `state` is
/// pre-planned device memory of `state_bytes` (owned by the session/model, not the plan).
struct MixerPlan {
    MixerShape shape;
    WeightPlan qkv;
    WeightPlan gate;
    WeightPlan z;
    WeightPlan a;
    WeightPlan b;
    WeightPlan conv;
    WeightPlan norm;
    WeightPlan out;
    const float* dt_bias = nullptr;
    const float* a_log = nullptr;
    const float* norm_w = nullptr;
    void* state = nullptr;
    int64_t state_bytes = 0;
    uint32_t flags = 0;
    const MixerOps* ops = nullptr;
    uint32_t backend_tag = 0;
};

struct MixerArgs {
    const float* x = nullptr;         ///< [rows][n_embd]
    float* out = nullptr;             ///< [rows][n_embd]
    int rows = 1;
    int64_t pos0 = 0;
    void* state = nullptr;            ///< overrides plan.state when non-null (multi-slot sessions)
    Scratch scratch;
    Stream stream;
};

struct MixerOps {
    OpInfo info;
    Result (*step)(Device& device, const MixerPlan& plan, const MixerArgs& args) = nullptr;
    Result (*chunk)(Device& device, const MixerPlan& plan, const MixerArgs& args) = nullptr;
};

}  // namespace basalt::backend
