// include/basalt/backend/stages/drafter.hpp - speculative drafter stage (MTP / DFlash2 / DSpark / lookup).
//
// `plan` prepares scratch and per-window state; `step` drafts `n_draft` tokens for one row/window; `batch_step` drafts
// for several rows; `commit` keeps `n` accepted draft rows and rolls the drafter state back to that point.
#pragma once

#include "basalt/backend/op_info.hpp"
#include "basalt/backend/result.hpp"
#include "basalt/backend/types.hpp"

#include <cstdint>

namespace basalt::backend {

class Device;
struct DrafterOps;

enum class DrafterKind : uint8_t { Mtp = 0, DFlash2, DSpark, Lookup, Custom };

struct DrafterPlan {
    DrafterKind kind = DrafterKind::Mtp;
    int n_embd = 0;
    int n_vocab = 0;
    int max_window = 0;
    int layer = -1;                   ///< model layer whose weights the drafter shares (-1: standalone)
    WeightPlan proj;
    WeightPlan head;
    void* state = nullptr;            ///< optional device drafter state
    int64_t state_bytes = 0;
    uint32_t flags = 0;
    const DrafterOps* ops = nullptr;
    uint32_t backend_tag = 0;
};

struct DrafterArgs {
    const float* x = nullptr;         ///< [rows][n_embd] anchor/hidden rows
    int32_t* draft_tokens = nullptr;  ///< [rows][n_draft] proposed tokens
    float* chance = nullptr;          ///< optional [rows][n_draft] acceptance probabilities
    int rows = 1;
    int n_draft = 0;
    int64_t pos0 = 0;
    void* state = nullptr;            ///< overrides plan.state when non-null
    Scratch scratch;
    Stream stream;
};

struct DrafterOps {
    OpInfo info;
    Result (*plan)(Device& device, const DrafterPlan& plan, Scratch& scratch) = nullptr;
    Result (*step)(Device& device, const DrafterPlan& plan, const DrafterArgs& args) = nullptr;
    Result (*batch_step)(Device& device, const DrafterPlan& plan, const DrafterArgs& args) = nullptr;
    Result (*commit)(Device& device, const DrafterPlan& plan, int kept, Stream stream) = nullptr;
};

}  // namespace basalt::backend
