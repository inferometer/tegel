// include/basalt/backend/stages/moe.hpp - router, routed MoE experts and shared expert stage.
//
// The backend owns expert layout, streaming/residency and CPU-share scheduling; plans hold resolved weight handles and
// the fused op table. ExpertTierHooks is the optional shared tier/peer/CPU callback surface (for boards where the shared
// placement driver decides which experts are resident). All buffers are device pointers.
#pragma once

#include "basalt/backend/op_info.hpp"
#include "basalt/backend/result.hpp"
#include "basalt/backend/types.hpp"

namespace basalt::backend {

class Device;
struct RouterOps;
struct MoeOps;

enum class RouterScore : uint8_t { Softmax = 0, Sigmoid, SqrtSoftplus };

/// RouterPlan.route_flags bits.
///
/// kRouteBiasSelectionOnly (bit 0): RouterPlan::bias affects only the top-k expert choice, matching upstream Basalt
/// kernels::router / router_select semantics ("a bias for the choice, the unbiased scores of the chosen normalised"):
///   * ids = top-k of (gate_score + bias), lowest index on ties. For Softmax the selection key is the capped unbiased
///     logit + bias; for Sigmoid/SqrtSoftplus it is the unbiased gate score + bias.
///   * weights = the unbiased gate score (Softmax: the unbiased softmax probability) of the chosen experts, divided
///     by the sum of those unbiased weights when normalize is set, times routed_scale.
///   * RouterOut::logits stores the unbiased raw logits (no bias).
/// With the bit clear (default, legacy backend behavior preserved) bias is added to the logits before softcap/score and
/// is stored in RouterOut::logits and reflected in the routing weights.
constexpr uint32_t kRouteBiasSelectionOnly = 1u << 0;

/// RouterOut::status per-row word (optional device [rows]; the router op overwrites one word per row):
///   kRouterStatusOk (0)         - ids/weights are valid finite selections.
///   kRouterStatusDegenerate (1) - the row had a non-finite logit/bias/score/selection key or fewer than top_k finite
///                                 candidates; its ids are all -1 and its weights are all 0.0f (deterministic poison,
///                                 never a repeated expert 0 with bogus weights).
constexpr uint32_t kRouterStatusOk = 0;
constexpr uint32_t kRouterStatusDegenerate = 1u << 0;

struct RouterPlan {
    WeightPlan router;                 ///< [n_expert][n_embd] gate matrix
    const float* bias = nullptr;       ///< optional device [n_expert] routing bias (semantics: route_flags above)
    int n_embd = 0;
    int n_expert = 0;
    int top_k = 0;
    RouterScore score = RouterScore::Softmax;
    bool normalize = true;
    float routed_scale = 1.0f;
    float softcap = 0.0f;
    uint32_t route_flags = 0;          ///< kRouteBiasSelectionOnly etc.; see above
    const RouterOps* ops = nullptr;
    uint32_t backend_tag = 0;
};

/// Outputs of the router stage. `logits` is optional (workspace or requested output); ids/weights are [rows][top_k].
struct RouterOut {
    int32_t* ids = nullptr;
    float* weights = nullptr;
    float* logits = nullptr;
    uint32_t* status = nullptr;        ///< optional device [rows]: kRouterStatusOk / kRouterStatusDegenerate
};

struct RouterOps {
    OpInfo info;
    Result (*topk)(Device& device, const RouterPlan& plan, const float* x, int rows, RouterOut& out, Scratch scratch,
                   Stream stream) = nullptr;
};

/// Describes one layer's routed expert blobs. Upstream packs store experts either as per-expert matrices or one blob
/// with per-expert stride and optional per-expert type overrides (STQ/EXL3); the backend resolves the layout into its
/// own plan form in prepare. `gate_up` may be fused ([2*n_ff][n_embd]) or split into `gate`/`up`.
struct ExpertLayerView {
    WeightView gate_up;
    WeightView gate;
    WeightView up;
    WeightView down;
    int n_expert = 0;
    int n_ff = 0;
    int n_embd = 0;
    int top_k = 0;
    QuantFormat gate_up_fmt = QuantFormat::Unknown;
    QuantFormat down_fmt = QuantFormat::Unknown;
    const uint32_t* per_expert_gate_up_type = nullptr; ///< optional pack type id per expert (STQ/EXL3 rows)
    const uint32_t* per_expert_down_type = nullptr;
    int64_t gate_up_expert_stride = 0; ///< bytes between experts in a single blob (0: WeightView row_bytes layout)
    int64_t down_expert_stride = 0;
    uint32_t flags = 0;
};

/// Optional dense shared expert (gated SwiGLU or plain FFN).
struct SharedExpertPlan {
    WeightPlan gate;
    WeightPlan up;
    WeightPlan down;
    const float* gate_bias = nullptr;
    const float* up_bias = nullptr;
    const float* down_bias = nullptr;
    ActivationKind act = ActivationKind::SwiGLU;
    bool gated = true;
    float swiglu_clamp = 0.0f;
};

/// Optional shared tier/peer/CPU scheduling hooks. `user` is the shared driver's state; null hooks mean the backend's
/// own default policy. `run_missed` computes the rows of experts not resident on this device (shared CPU pool or peer).
struct ExpertTierHooks {
    void* user = nullptr;
    /// Called before a MoE stage runs for this layer (prepare placement for the window).
    Result (*prepare_layer)(void* user, const ExpertLayerView& layer, Stream stream) = nullptr;
    /// Called for experts the device did not compute locally; writes their weighted contribution into `out`.
    Result (*run_missed)(void* user, const ExpertLayerView& layer, const float* x, float* out, int rows,
                         const int32_t* ids, const float* weights, int top_k, Stream stream) = nullptr;
};

struct MoePlan {
    int n_embd = 0;
    int n_ff = 0;
    int n_expert = 0;
    int top_k = 0;
    RouterPlan router;
    ExpertLayerView experts;
    SharedExpertPlan shared;
    bool has_shared = false;
    ActivationKind act = ActivationKind::SwiGLU;
    float swiglu_clamp = 0.0f;
    float gate_softcap = 0.0f;
    float up_softcap = 0.0f;
    bool gelu = false;
    bool relu2 = false;
    const MoeOps* ops = nullptr;
    uint32_t backend_tag = 0;
};

struct MoeDecodeArgs {
    const float* x = nullptr;         ///< [rows][n_embd]
    float* out = nullptr;             ///< [rows][n_embd]
    int rows = 1;
    RouterOut* router_out = nullptr;  ///< optional: expose ids/weights for host/peer/CPU overlap
    ExpertTierHooks* tier = nullptr;  ///< optional shared tier/CPU/peer scheduling hook
    Scratch scratch;
    Stream stream;
};

struct MoePromptArgs {
    const float* x = nullptr;         ///< [rows][n_embd]
    float* out = nullptr;             ///< [rows][n_embd]
    int rows = 0;
    int64_t pos0 = 0;
    const RouterOut* router_out = nullptr; ///< grouped prompt routing input when precomputed
    ExpertTierHooks* tier = nullptr;
    Scratch scratch;
    Stream stream;
};

struct MoeOps {
    OpInfo info;
    Result (*decode)(Device& device, const MoePlan& plan, const MoeDecodeArgs& args) = nullptr;
    Result (*prompt)(Device& device, const MoePlan& plan, const MoePromptArgs& args) = nullptr;
};

}  // namespace basalt::backend
