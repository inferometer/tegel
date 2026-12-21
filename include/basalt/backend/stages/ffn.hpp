// include/basalt/backend/stages/ffn.hpp - dense FFN block (fused or separate pre-norm, gate/up/activation/down/residual).
//
// The block is semantic: normalization, activation, residual add and optional clamp are fused by the backend into the
// decode/prompt call. `gate_up` can hold a packed gate+up weight when the pack/backend prefers a fused projection.
#pragma once

#include "basalt/backend/op_info.hpp"
#include "basalt/backend/result.hpp"
#include "basalt/backend/types.hpp"

namespace basalt::backend {

class Device;
struct FfnOps;

struct FfnPlan {
    int n_embd = 0;
    int n_ff = 0;
    WeightPlan gate;
    WeightPlan up;
    WeightPlan down;
    WeightPlan gate_up;               ///< optional fused [gate | up] projection (used when backend_tag selects it)
    const float* norm_w = nullptr;    ///< optional pre-norm device weight [n_embd]
    const float* gate_bias = nullptr;
    const float* up_bias = nullptr;
    const float* down_bias = nullptr;
    float eps = 0.0f;
    ActivationKind act = ActivationKind::SwiGLU;
    float swiglu_clamp = 0.0f;
    bool add_residual = true;
    bool output_bf16 = false;
    uint32_t flags = 0;
    const FfnOps* ops = nullptr;
    uint32_t backend_tag = 0;
};

struct FfnDecodeArgs {
    const float* x = nullptr;         ///< [rows][n_embd]
    float* out = nullptr;             ///< [rows][n_embd]
    const float* residual = nullptr;  ///< optional separate residual input (null: residual is `x` or baked)
    int rows = 1;
    Scratch scratch;
    Stream stream;
};

struct FfnPromptArgs {
    const float* x = nullptr;         ///< [rows][n_embd]
    float* out = nullptr;             ///< [rows][n_embd]
    const float* residual = nullptr;
    int rows = 0;
    int64_t pos0 = 0;
    Scratch scratch;
    Stream stream;
};

struct FfnOps {
    OpInfo info;
    Result (*decode)(Device& device, const FfnPlan& plan, const FfnDecodeArgs& args) = nullptr;
    Result (*prompt)(Device& device, const FfnPlan& plan, const FfnPromptArgs& args) = nullptr;
};

}  // namespace basalt::backend
