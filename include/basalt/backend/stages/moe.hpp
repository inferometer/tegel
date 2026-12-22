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
///   kRouterStatusDegenerate (1) - the row had a non-finite logit/bias/score/selection key, fewer than top_k finite
///                                 candidates, or normalize with a non-finite/non-positive weight sum (zero or
///                                 underflowed weights); its ids are all -1 and its weights are all 0.0f (deterministic
///                                 poison, never a repeated expert 0 with bogus weights).
/// Deliberate upstream difference: Basalt kernels::router_select masks an individual NaN expert (key -inf, score 0)
/// and divides normalized weights by sum + 1e-20, whereas the old-GPU backends validate every logit/bias/score/key as
/// finite, poison the whole row on any non-finite value, and treat a zero/underflowed normalized sum as degenerate
/// instead of writing silent all-zero weights.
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
/// `status` is optional on input: when null, router_topk_op/moe_run bind it into their caller-provided scratch and
/// store the pointer back here (lifetime is the scratch buffer; the stage op always writes and checks one word per
/// row). In eager mode the stage op copies status back, synchronises the stream and returns Error if any row is
/// degenerate; inside stream capture the host check is skipped (capture-safe) and the device status persists for
/// post-replay inspection.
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

/// ExpertLayerView.flags bits. Low bits are generic T0 semantics; high bits (16+) are backend-private (e.g. the
/// shared kExpertLayerFlagDeviceResident = 1 << 16 used by the old-GPU backends).
///
/// kExpertLayerFlagHostBacked: the routed expert blobs are host pack memory (mmap/RAM tier), not device memory.
///   prepare_moe validates geometry/formats/quant tables but MUST NOT upload or require device residency. At run time
///   the MoE stage runs them through ExpertTierHooks (see MoePlan::tier / MoeDecodeArgs::tier) or the backend's default
///   CPU expert fallback (OpTable::cpu over the same host blobs). This is the all-host placement mode; there is no
///   per-expert residency map in the T0 ExpertLayerView yet (an API gap for mixed VRAM+host+peer tiers; such drivers
///   use ExpertTierHooks::run_missed or a model extension until a table is added).
constexpr uint32_t kExpertLayerFlagHostBacked = 1u << 0;

/// Describes one layer's routed expert blobs. Upstream packs store experts either as per-expert matrices or one blob
/// with per-expert stride and optional per-expert type overrides (STQ/EXL3); the backend resolves the layout into its
/// own plan form in prepare.
///
/// I8/F8_E4M3 expert blobs need unit row scales: old-GPU MoE/CPU kernels do not apply separate per-expert scales, so
/// a non-null `scales` (or `tensor_scale`) on any expert role is refused at prepare/upload/run time. Null scales are
/// accepted only with an explicit kWeightFlagUnitScale (bit 20) on the role WeightView::flags or on this layer's
/// `flags`, declaring unit row scales; missing scales without that flag are refused with an actionable error.
///
/// Gating/layout modes:
///   * gated = true (default, legacy): `gate_up` fused ([2*n_ff][n_embd]) or split `gate` + `up`
///     ([n_ff][n_embd] each), plus `down` ([n_embd][n_ff]); h = activation(gate, up) e.g. SwiGLU or ReLU2
///     (relu(gate)^2 * up).
///   * gated = false (ungated, e.g. Nemotron-H / Mistral 5 ReLU2 experts): only `up` ([n_ff][n_embd]) + `down`
///     ([n_embd][n_ff]); no gate matrix may be populated. h = activation_single(up) (ReLU2: relu(up)^2; also
///     GELU/GELUApprox/SiLU/Identity; SwiGLU is gated-only and refused). The activation comes from MoePlan::act.
/// Per-role expert strides (bytes between consecutive experts in a concatenated per-expert blob) default to
/// role_rows * row_bytes when <= 0. `up`/`down` for a `[up | down]` per-expert blob usually point into one blob with
/// `up_expert_stride = down_expert_stride = blob_bytes` (and `down.data` offset by the up bytes), or the model adapter
/// passes split views with zero strides.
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
    int64_t gate_expert_stride = 0;    ///< bytes between experts for split gate (0: rows*row_bytes)
    int64_t up_expert_stride = 0;      ///< bytes between experts for up (0: rows*row_bytes; also used ungated)
    int64_t down_expert_stride = 0;
    bool gated = true;                 ///< true: gate_up or gate+up + down; false: ungated up + down
    uint32_t flags = 0;
};

/// Optional dense shared expert (gated SwiGLU/ReLU2 or ungated FFN).
///
/// gated = true (default): gate + up + down; activation(gate, up) (SwiGLU default, ReLU2 => relu(gate)^2 * up).
/// gated = false: up + down only (gate must be left empty); activation_single(up) (ReLU2 => relu(up)^2; GELU/
///   GELUApprox/SiLU/Identity also accepted; SwiGLU is gated-only and refused). Used by Nemotron-H's shared expert.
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
    /// gated = true (default): routed experts gated (gate_up or gate+up). gated = false: ungated up+down. prepare
    /// synchronises MoePlan::gated and ExpertLayerView::gated (either set false selects ungated); gate blobs must be
    /// empty when ungated and the activation must be a single-argument kind (ReLU2/GELU/GELUApprox/SiLU/Identity).
    bool gated = true;
    ActivationKind act = ActivationKind::SwiGLU; ///< routed+shared activation; ReLU2 for Nemotron-H
    float swiglu_clamp = 0.0f;
    float gate_softcap = 0.0f;
    float up_softcap = 0.0f;
    bool gelu = false;  ///< legacy convenience: when act is left SwiGLU and gelu is set, prepare selects GELU
    bool relu2 = false; ///< legacy convenience: when act is left SwiGLU and relu2 is set, prepare selects ReLU2
    /// Optional plan-level expert tier/CPU/peer hooks. Per-call args.tier overrides this pointer at run time, but only
    /// plan-level hooks are visible to prepare_stage_plan: to keep experts host-backed a session MUST set this pointer
    /// with a non-null run_missed (or set kExpertLayerFlagHostBacked on experts.flags) BEFORE prepare; a per-call
    /// args.tier alone still lets prepare upload every expert blob to the device.
    /// When tier is non-null and tier->run_missed is set (or experts.flags has kExpertLayerFlagHostBacked), prepare_moe
    /// validates the expert views but does not upload/require them device-resident; the MoE stage computes
    /// router+shared on the device then delegates routed experts to run_missed (or the default CPU expert fallback
    /// over OpTable::cpu when no hooks are given). API gap: ExpertLayerView has no per-expert device pointer/residency
    /// map, so partial VRAM+host+peer placement inside one layer is expressed by a model/ExpertTier hook owning the
    /// routed expert execution rather than by generic backend kernels; no core::ExpertTier wiring lives in this
    /// generic layer (model loaders/sessions own that).
    ExpertTierHooks* tier = nullptr;
    const MoeOps* ops = nullptr;
    uint32_t backend_tag = 0;
};

struct MoeDecodeArgs {
    const float* x = nullptr;         ///< [rows][n_embd]
    float* out = nullptr;             ///< [rows][n_embd]
    int rows = 1;
    RouterOut* router_out = nullptr;  ///< optional: expose ids/weights/status for host/peer/CPU overlap. Missing
                                      ///< ids/weights fall back to scratch; a null status is bound into scratch (the
                                      ///< pointer is stored here; lifetime = scratch). Degenerate rows return Error in
                                      ///< eager mode; under capture the status device buffer persists for inspection.
    ExpertTierHooks* tier = nullptr;  ///< optional shared tier/CPU/peer scheduling hook
    Scratch scratch;
    Stream stream;
};

struct MoePromptArgs {
    const float* x = nullptr;         ///< [rows][n_embd]
    float* out = nullptr;             ///< [rows][n_embd]
    int rows = 0;
    int64_t pos0 = 0;
    const RouterOut* router_out = nullptr; ///< grouped prompt routing input when precomputed (ids+weights non-null; its
                                           ///< status, when non-null, is checked for degenerate rows); for internally
                                           ///< routed prompts a non-null status pointer is used as the output status
                                           ///< buffer (device [rows]); otherwise status is allocated/checked in scratch
                                           ///< and degenerate rows return Error eagerly.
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
