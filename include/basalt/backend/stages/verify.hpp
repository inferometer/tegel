// include/basalt/backend/stages/verify.hpp - multi-row verify window stage (speculative decoding / tree verify).
//
// `prepare` runs before capture for each window shape class (rows, tree mask, logits rows): it sizes scratch, warms
// kernel attributes and records the resolved variant in plan.backend_tag. `run` executes one window and leaves the
// accepted path update to the model (or model extension).
#pragma once

#include "basalt/backend/op_info.hpp"
#include "basalt/backend/result.hpp"
#include "basalt/backend/types.hpp"

#include <cstdint>

namespace basalt::backend {

class Device;
struct VerifyOps;

struct VerifyDesc {
    int max_rows = 0;
    int max_window = 0;
    bool tree_mask = false;
    bool logits_rows = false;
    uint32_t flags = 0;
};

struct VerifyPlan {
    VerifyDesc desc;
    int window_rows = 0;              ///< resolved row class (largest window shape prepared)
    Scratch scratch;
    uint64_t scratch_bytes = 0;
    const VerifyOps* ops = nullptr;
    uint32_t backend_tag = 0;
};

struct VerifyArgs {
    const float* x = nullptr;         ///< [rows][n_embd]
    float* out = nullptr;             ///< [rows][n_embd] (optional)
    float* logits = nullptr;          ///< optional [logit_rows][n_vocab]
    int rows = 0;
    int logit_rows = 0;
    int64_t pos0 = 0;
    const int32_t* pos = nullptr;     ///< optional device [rows] explicit positions
    const uint32_t* tree_mask = nullptr; ///< optional device [rows] ancestor bitmask
    int32_t* accepted = nullptr;      ///< optional device [1] accepted draft count output
    Scratch scratch;
    Stream stream;
};

struct VerifyOps {
    OpInfo info;
    Result (*prepare)(Device& device, const VerifyDesc& desc, VerifyPlan& out) = nullptr;
    Result (*run)(Device& device, const VerifyPlan& plan, const VerifyArgs& args) = nullptr;
};

}  // namespace basalt::backend
