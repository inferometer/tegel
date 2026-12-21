// include/basalt/backend/plan.hpp - plan/prepare, form resolution, capture policy and mixed-arch planning helpers.
//
// Plans are built once at load/attach: each stage plan holds resolved weights, shape and the ops pointer of the device
// it will run on. Before graph capture, prepare_stage_plan validates every used op (available + capturable) and calls
// the backend's warmup hook. Form resolution picks a device form per weight from the codec's support levels; it never
// runs per token. Multi-device helpers check that every card's backend provides the required stage set and record
// whether the set is homogeneous (safe for bitwise/tensor modes).
#pragma once

#include "basalt/backend/backend.hpp"
#include "basalt/backend/device.hpp"
#include "basalt/backend/op_info.hpp"
#include "basalt/backend/ops.hpp"
#include "basalt/backend/result.hpp"
#include "basalt/backend/types.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace basalt::backend {

/// Whether a plan will be executed eagerly or inside stream capture.
enum class RunMode : uint8_t { Eager = 0, Captured = 1 };

/// Capture rule checked by validate_stage_plan/prepare_stage_plan. In Captured mode with strict=true every op used by
/// the plan must declare OpInfo::capturable; strict=false is for diagnostics only.
struct CapturePolicy {
    RunMode mode = RunMode::Eager;
    bool strict = true;
};

/// True when `info` may be used under `policy`: available, and capturable when the plan is captured (strict).
inline bool op_allowed(const OpInfo& info, const CapturePolicy& policy) {
    if (!info.available) return false;
    if (policy.mode == RunMode::Captured && policy.strict && !info.capturable) return false;
    return true;
}

/// Stage identifiers as a bitmask for requirements/diagnostics.
enum class StageId : uint32_t {
    Attention = 1u << 0,
    Router = 1u << 1,
    Moe = 1u << 2,
    Ffn = 1u << 3,
    Mixer = 1u << 4,
    Prompt = 1u << 5,
    Verify = 1u << 6,
    Head = 1u << 7,
    Sample = 1u << 8,
    Drafter = 1u << 9,
    Codec = 1u << 10,
    CpuExpert = 1u << 11,
    Vision = 1u << 12,
    Extension = 1u << 13,
};

using StageMask = uint32_t;
constexpr StageMask stage_bit(StageId id) { return static_cast<StageMask>(id); }
constexpr StageMask operator|(StageId a, StageId b) { return stage_bit(a) | stage_bit(b); }
constexpr StageMask operator|(StageMask a, StageId b) { return a | stage_bit(b); }
constexpr bool has_stage(StageMask mask, StageId id) { return (mask & stage_bit(id)) != 0; }
const char* stage_name(StageId id);

/// Aggregate plan passed to Backend::prepare and validation. Pointers are owned by the model/session's plan storage;
/// fields left null are not used by this model. Each non-null stage's `ops` must point into the same device's OpTable.
struct StagePlan {
    AttentionPlan* attention = nullptr;
    RouterPlan* router = nullptr;
    MoePlan* moe = nullptr;
    FfnPlan* ffn = nullptr;
    MixerPlan* mixer = nullptr;
    PromptPlan* prompt = nullptr;
    VerifyPlan* verify = nullptr;
    HeadPlan* head = nullptr;
    SamplePlan* sample = nullptr;
    DrafterPlan* drafter = nullptr;
    VisionPlan* vision = nullptr;
};

/// Bitmask of stages populated in `plan`.
StageMask populated_stages(const StagePlan& plan);

/// Stages for which `ops` has available callbacks (info.available and required callback pointers non-null).
StageMask available_stages(const OpTable& ops);
/// Same, restricted to ops that also declare capturable.
StageMask capturable_stages(const OpTable& ops);

/// Resolves one weight using the device's CodecOps support levels and the request policy:
///   1. source Native -> Native
///   2. policy.allow_alternative && alternative Native -> Alternative
///   3. policy.allow_decode && source Decode -> Decode
///   4. policy.allow_repack && source Repack -> Repack (or alternative Repack)
///   5. otherwise Refuse with a message naming role, formats and policy.
/// Calls codec.resolve_weight (when provided) to refine the plan; a Repack choice requires resolve_weight or
/// repack_weight to exist. On refusal returns Status::Refused (or NotImplemented when the codec itself is absent) and
/// fills out.action=Refuse/out.reason.
Result resolve_weight(Device& device, const FormRequest& request, FormChoice& out);

/// Format/KV support queries that null-check the codec ops (for seams and model adapters negotiating formats).
/// device_support_level returns SupportLevel::None when the codec stage is unavailable.
SupportLevel device_support_level(Device& device, QuantFormat fmt, TensorRole role);
/// True when the codec stage is available and supports_kv reports `fmt`; false when absent/null.
bool device_supports_kv(Device& device, KvFormat fmt);

/// Explicit KV formats advertised by the device's codec (queried through CodecOps::supports_kv). A missing codec or
/// null callback yields empty caps (default refusal). Zha is present only if the backend explicitly returns true.
KvFormatCaps device_kv_format_caps(Device& device);

/// Drafter capability descriptor queried through DrafterOps::caps (plan-time host query; never per token).
/// Returns default (no supported kinds, max_window=0) caps when the drafter stage is unavailable or no caps callback
/// is installed (legacy backends/tests). Out-of-range kind bits are masked off.
DrafterCaps device_drafter_caps(Device& device);

/// Calls CodecOps::release_weight (when provided) and clears the plan's repacked pointers.
void release_weight(Device& device, WeightPlan& plan);

/// Checks `ops` can run every stage in `stages` under `policy`; on failure writes an actionable message naming the
/// first missing/uncapturable stage and returns Refused (missing capability or capture policy). Invalid Ops API
/// version returns Error.
Result check_stage_support(const OpTable& ops, StageMask stages, const CapturePolicy& policy, std::string& err);
inline Result check_stage_support(const OpTable& ops, StageId stage, const CapturePolicy& policy, std::string& err) {
    return check_stage_support(ops, stage_bit(stage), policy, err);
}

/// Validates a StagePlan against a device and policy: every populated stage has non-null ops belonging to `device`,
/// available callbacks, and capturable metadata when captured strictly. Does not run backend warmup.
Result validate_stage_plan(const Device& device, const StagePlan& plan, const CapturePolicy& policy);

/// Runs validate_stage_plan and then the backend's optional prepare hook (kernel attributes/warmup, device plan
/// tables). Must complete before stream capture begins; safe to call eagerly as well.
Result prepare_stage_plan(Device& device, StagePlan& plan, const CapturePolicy& policy, Stream stream);

/// Requirements for a device (model-level capability check / mixed-arch planning).
struct Requirements {
    StageMask stages = 0;
    CapturePolicy capture;
};

/// One device's entry in a multi-device plan (per-card backend pointers for mixed arch: sm86 main + sm75 peer).
struct MultiDevicePlan {
    struct Card {
        Device* device = nullptr;
        const OpTable* ops = nullptr;
    };
    std::vector<Card> cards;
    /// True when every card uses the same Backend object (same arch backend family): bitwise-eligible modes and
    /// tensor/TP paths require this; mixed-arch split/peer paths explicitly allow false.
    bool homogeneous = false;
    std::string summary;              ///< "RTX 3070 [cuda-ampere], RTX 2070 SUPER [cuda-turing]"
};

/// Validates every device provides `req` (cards indexed by order; refusal names the failing card and stage) and fills
/// `out`. Empty device list is Refused. `homogeneous` is true only when all cards share the same Backend object.
Result plan_multi_device(std::span<Device* const> devices, const Requirements& req, MultiDevicePlan& out);

}  // namespace basalt::backend
