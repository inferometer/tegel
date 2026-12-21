// include/basalt/backend/stages/drafter.hpp - speculative drafter stage (MTP / DFlash2 / DSpark / lookup).
//
// `plan` prepares scratch and per-window state; `step` drafts `n_draft` tokens for one row/window; `batch_step` drafts
// for several rows; `commit` keeps `n` accepted draft rows and rolls the drafter state back to that point.
//
// D0 T0 boundary (capability/arm descriptors; no kernels or model config wiring here):
//   * DrafterKind names every upstream drafter arm (MTP, DFlash2, DMTp, DSpark, DFly2, UBTree, Assistant, NextN,
//     Lookup, Custom, Composite). Existing numeric values are frozen; new arms append after Custom (value 4).
//   * DrafterOps/DrafterPlan/DrafterArgs remain the small generic plan/step/commit contract for simple arms. The
//     optional `DrafterOps::caps` callback lets a device/backend advertise its drafter capabilities at plan time.
//   * DrafterCaps/DrafterArmDesc/DrafterSelectPolicy/DrafterSelection describe arm capabilities and selection
//     requirements, and drafter_select_arm() refuses unsupported, unavailable or lossy arms by default.
//
// Ownership boundary: complex drafters stay model-owned extensions, not generic T0 implementations. The model owns
// its weight sections, target hidden taps, per-layer rings/conv/selector/head weights, draft vocabulary maps, tree
// state, capture-safe prepare/warmup, checkpoint/save/restore and verify-window/rollback semantics in a versioned
// `include/basalt/models/<arch>/backend_ext.hpp` POD ops struct registered through OpTable::extension (see ext.hpp).
// T0 contributes only the shared enum/name/bit helpers, capability and arm descriptors, generic selection/refusal
// policy, and the legacy generic DrafterOps callbacks. Host suffix lookup is the only host-owned arm
// (DrafterKind::Lookup, host_only=true) and needs no GPU kernel.
#pragma once

#include "basalt/backend/op_info.hpp"
#include "basalt/backend/result.hpp"
#include "basalt/backend/types.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace basalt::backend {

class Device;
struct DrafterOps;

enum class DrafterKind : uint8_t {
    Mtp = 0,
    DFlash2 = 1,
    DSpark = 2,
    Lookup = 3,
    Custom = 4,
    // Appended by D0 (existing numeric values above are preserved).
    DMTp = 5,
    DFly2 = 6,
    UBTree = 7,
    Assistant = 8,
    NextN = 9,
    Composite = 10,
};

/// Number of DrafterKind values (and the number of valid bits in a kind mask).
inline constexpr uint32_t kDrafterKindCount = 11;

inline constexpr bool drafter_kind_valid(DrafterKind kind) {
    return static_cast<uint8_t>(kind) < kDrafterKindCount;
}

/// One-hot bit for a kind; 0 for an out-of-range value.
inline constexpr uint32_t drafter_kind_bit(DrafterKind kind) {
    return drafter_kind_valid(kind) ? (uint32_t{1} << static_cast<uint8_t>(kind)) : 0u;
}

/// Stable lowercase selection name ("mtp", "dflash2", "dmtp", "dspark", "dfly2", "ubtree", "assistant", "nextn",
/// "lookup", "custom", "composite"); "?" for an out-of-range value.
const char* drafter_kind_name(DrafterKind kind);

/// Parses the canonical lowercase arm name; nullopt for unknown/case-mismatched names.
std::optional<DrafterKind> drafter_kind_from_name(std::string_view name);

/// Verification requirements a drafter arm can place on the target verify contract. In a device DrafterCaps these
/// bits are features the backend/model verify path provides; in a DrafterArmDesc they are features the arm requires.
enum class DrafterVerifyReq : uint32_t {
    None = 0,
    TargetWindow = 1u << 0,   ///< target verify window over the draft rows
    TreeMask = 1u << 1,       ///< branching tree-mask verify / ancestry positions
    TargetTaps = 1u << 2,     ///< target hidden-state taps at DrafterCaps::tap_layers
    Rollback = 1u << 3,       ///< target/drafter state rollback on rejected drafts
    RowPositions = 1u << 4,   ///< explicit per-row positions (pos_dev / pos array)
};

inline constexpr uint32_t drafter_verify_bit(DrafterVerifyReq req) {
    return static_cast<uint32_t>(req);
}
inline constexpr bool drafter_verify_has(uint32_t mask, DrafterVerifyReq req) {
    return (mask & drafter_verify_bit(req)) != 0;
}

/// Capabilities of one drafter arm / backend. A default-constructed DrafterCaps advertises no supported kinds and no
/// window (refusal by default). `tap_layers` uses bit L for target layer L (0 = none; layers 0..63 representable).
/// `exact_greedy` means target-verified drafting preserves greedy output token-for-token; arms with documented
/// lossy exceptions (e.g. UBTree, NextN unless a model extension proves otherwise) leave this false and selection
/// refuses them unless DrafterSelectPolicy::allow_lossy is set.
struct DrafterCaps {
    uint32_t supported_kinds = 0;     ///< bitmask of drafter_kind_bit(DrafterKind)
    int max_window = 0;               ///< largest verify window in rows (0: none)
    int max_draft = 0;                ///< largest draft count per round (0: none/unadvertised; arms >0 require device >=)
    uint64_t tap_layers = 0;          ///< bit L: target layer L hidden tap exposed/required
    uint32_t verify_req = 0;          ///< DrafterVerifyReq bits (see above direction note)
    bool exact_greedy = false;        ///< greedy identity against plain decoding when target verifies drafts
    bool exact_sampled = false;       ///< exact speculative-sampling distribution support
    bool multi_layer = false;         ///< multi-layer drafter stack/block (vs single MTP layer)
    bool multi_slot = false;          ///< drafts for multiple concurrent slots/windows
    bool tree_verify = false;         ///< uses/accepts branching tree verify (tree_mask)
    bool draft_vocab = false;         ///< supports a draft-vocabulary shortlist/map
    bool host_only = false;           ///< no device weights or kernels (e.g. Lookup suffix drafter)
    bool deterministic = false;       ///< identical inputs/state produce identical proposals
};

/// True when `caps` explicitly advertises `kind`.
inline constexpr bool drafter_caps_supports(const DrafterCaps& caps, DrafterKind kind) {
    return (caps.supported_kinds & drafter_kind_bit(kind)) != 0;
}

/// True when `caps` exposes target layer `layer` as a hidden tap.
inline constexpr bool drafter_caps_has_tap(const DrafterCaps& caps, int layer) {
    return layer >= 0 && layer < 64 && ((caps.tap_layers >> layer) & uint64_t{1}) != 0;
}

/// One drafter arm offered/described by a model or pack. `name`/`pack_section` are borrowed static strings (null
/// name falls back to drafter_kind_name(kind); null pack_section means embedded/host arm). `caps` describes this
/// arm; its supported_kinds must include its own kind. `available` is set by the model/pack inspection (D2).
struct DrafterArmDesc {
    DrafterKind kind = DrafterKind::Custom;
    const char* name = nullptr;
    const char* pack_section = nullptr;
    DrafterCaps caps;
    bool available = false;
    bool is_default = false;
    uint32_t flags = 0;
};

/// Effective selector name of an arm (arm.name when non-empty, else canonical kind name).
inline const char* drafter_arm_name(const DrafterArmDesc& arm) {
    return (arm.name != nullptr && arm.name[0] != '\0') ? arm.name : drafter_kind_name(arm.kind);
}

/// Policy for arm selection. Lossy arms (caps.exact_greedy == false) are refused by default; models with a
/// documented lossy arm must be opted in explicitly.
struct DrafterSelectPolicy {
    bool allow_lossy = false;
    bool require_multi_slot = false;
};

struct DrafterSelection {
    const DrafterArmDesc* arm = nullptr;
    DrafterKind kind = DrafterKind::Custom;
    bool lossy = false;
};

/// Validates one arm against a backend/device capability descriptor and selection policy. Does not check
/// arm.available (see drafter_select_arm). Returns Refused with an actionable message on any mismatch.
Result drafter_arm_check(const DrafterCaps& device_caps, const DrafterArmDesc& arm,
                         const DrafterSelectPolicy& policy = {});

/// Selects one arm from `arms`:
///   * requested non-empty: exact match on arm name or canonical kind name; must be available and compatible.
///   * requested empty (auto): first compatible available arm marked is_default, else first compatible available
///     arm in list order. Arms failing capability/policy checks are skipped with their reasons reported if none
///     qualifies.
/// Refusals leave `out` default-initialized (arm == nullptr).
Result drafter_select_arm(const DrafterCaps& device_caps, std::span<const DrafterArmDesc> arms,
                          std::string_view requested, const DrafterSelectPolicy& policy,
                          DrafterSelection& out);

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
    /// Optional plan-time capability query (host only, not per token). Null on legacy/unavailable backends; an
    /// unavailable drafter stage or null callback yields a default (no-kind) DrafterCaps from device_drafter_caps().
    DrafterCaps (*caps)(Device& device) = nullptr;
};

// ---- inline helper implementations ---------------------------------------------------------------------------

inline const char* drafter_kind_name(DrafterKind kind) {
    switch (kind) {
        case DrafterKind::Mtp: return "mtp";
        case DrafterKind::DFlash2: return "dflash2";
        case DrafterKind::DSpark: return "dspark";
        case DrafterKind::Lookup: return "lookup";
        case DrafterKind::Custom: return "custom";
        case DrafterKind::DMTp: return "dmtp";
        case DrafterKind::DFly2: return "dfly2";
        case DrafterKind::UBTree: return "ubtree";
        case DrafterKind::Assistant: return "assistant";
        case DrafterKind::NextN: return "nextn";
        case DrafterKind::Composite: return "composite";
    }
    return "?";
}

inline std::optional<DrafterKind> drafter_kind_from_name(std::string_view name) {
    for (uint8_t i = 0; i < kDrafterKindCount; ++i) {
        const DrafterKind kind = static_cast<DrafterKind>(i);
        if (name == drafter_kind_name(kind)) return kind;
    }
    return std::nullopt;
}

inline Result drafter_arm_check(const DrafterCaps& device_caps, const DrafterArmDesc& arm,
                                const DrafterSelectPolicy& policy) {
    if (!drafter_kind_valid(arm.kind) || !drafter_caps_supports(arm.caps, arm.kind)) {
        return refused(std::string("drafter arm '") + drafter_arm_name(arm) +
                       "' does not declare support for its own kind");
    }
    const std::string name = drafter_arm_name(arm);
    if (!drafter_caps_supports(device_caps, arm.kind)) {
        return refused("drafter kind '" + name + "' is not supported by this backend");
    }
    if (arm.caps.max_window <= 0 || device_caps.max_window <= 0) {
        return refused("drafter arm '" + name + "' offers no draft window");
    }
    if (arm.caps.max_window > device_caps.max_window) {
        return refused("drafter arm '" + name + "' window " + std::to_string(arm.caps.max_window) +
                       " exceeds backend max window " + std::to_string(device_caps.max_window));
    }
    if (arm.caps.max_draft > 0 && arm.caps.max_draft > device_caps.max_draft) {
        return refused("drafter arm '" + name + "' draft count " + std::to_string(arm.caps.max_draft) +
                       " exceeds backend max draft " + std::to_string(device_caps.max_draft));
    }
    if ((arm.caps.tap_layers & ~device_caps.tap_layers) != 0) {
        return refused("drafter arm '" + name + "' requires target taps this backend does not expose");
    }
    if ((arm.caps.verify_req & ~device_caps.verify_req) != 0) {
        return refused("drafter arm '" + name + "' requires verification features unavailable on this backend");
    }
    if (arm.caps.tree_verify && !device_caps.tree_verify) {
        return refused("drafter arm '" + name + "' requires tree verify support");
    }
    if (arm.caps.multi_slot && !device_caps.multi_slot) {
        return refused("drafter arm '" + name + "' requires multi-slot drafting support");
    }
    if (arm.caps.draft_vocab && !device_caps.draft_vocab) {
        return refused("drafter arm '" + name + "' requires draft-vocabulary support");
    }
    if (policy.require_multi_slot && !(arm.caps.multi_slot && device_caps.multi_slot)) {
        return refused("drafter arm '" + name + "' does not support multi-slot drafting required by policy");
    }
    if (!arm.caps.exact_greedy && !policy.allow_lossy) {
        return refused("drafter arm '" + name + "' is lossy (not greedy-exact); allow_lossy is required");
    }
    return {};
}

inline Result drafter_select_arm(const DrafterCaps& device_caps, std::span<const DrafterArmDesc> arms,
                                 std::string_view requested, const DrafterSelectPolicy& policy,
                                 DrafterSelection& out) {
    out = {};
    auto matches = [&](const DrafterArmDesc& arm) {
        if (requested.empty()) return false;
        if (std::string_view(drafter_arm_name(arm)) == requested) return true;
        return drafter_kind_valid(arm.kind) && std::string_view(drafter_kind_name(arm.kind)) == requested;
    };
    const DrafterArmDesc* chosen = nullptr;
    if (!requested.empty()) {
        const DrafterArmDesc* found = nullptr;
        for (const DrafterArmDesc& arm : arms) {
            if (matches(arm)) {
                found = &arm;
                break;
            }
        }
        if (found == nullptr) {
            return refused("drafter arm '" + std::string(requested) + "' is not offered by this model/pack");
        }
        if (!found->available) {
            return refused("drafter arm '" + std::string(requested) + "' is not available in this pack");
        }
        Result r = drafter_arm_check(device_caps, *found, policy);
        if (!r.ok()) return r;
        chosen = found;
    } else {
        if (arms.empty()) return refused("no drafter arms are offered by this model/pack");
        std::string reasons;
        auto try_arm = [&](const DrafterArmDesc& arm) {
            if (!arm.available) return false;
            Result r = drafter_arm_check(device_caps, arm, policy);
            if (r.ok()) return true;
            if (!reasons.empty()) reasons += "; ";
            reasons += std::string(drafter_arm_name(arm)) + ": " + r.message;
            return false;
        };
        // Pass 1: default arms in list order. Pass 2: remaining arms in list order.
        for (const DrafterArmDesc& arm : arms) {
            if (arm.is_default && try_arm(arm)) {
                chosen = &arm;
                break;
            }
        }
        if (chosen == nullptr) {
            for (const DrafterArmDesc& arm : arms) {
                if (!arm.is_default && try_arm(arm)) {
                    chosen = &arm;
                    break;
                }
            }
        }
        if (chosen == nullptr) {
            return refused("no selectable drafter arm (" + (reasons.empty() ? std::string("none available") : reasons) +
                           ")");
        }
    }
    out.arm = chosen;
    out.kind = chosen->kind;
    out.lossy = !chosen->caps.exact_greedy;
    return {};
}

}  // namespace basalt::backend
