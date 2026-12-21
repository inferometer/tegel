// include/basalt/backend/stages/quant.hpp - codec stage: format support queries, weight form resolution and
// activation/KV conversion.
//
// Format support is queried per TensorRole, never per token. The host-side form resolver (src/backend/plan.cpp)
// implements the policy order Native -> pack Alternative -> on-the-fly Decode -> load-time Repack -> Refuse using the
// SupportLevel returned by supports_format; a backend's optional resolve_weight/repack_weight refines the chosen form
// and records its variant in WeightPlan. T3 implements the codec concrete under src/backend/common/codec/.
// KV support (CodecOps::supports_kv) is opt-in capability based: legacy old-GPU codecs advertise only F32/F16/INT8
// and refuse KvFormat::Zha unless a model/backend explicitly advertises it via KvFormatCaps (no generic path).
#pragma once

#include "basalt/backend/op_info.hpp"
#include "basalt/backend/result.hpp"
#include "basalt/backend/types.hpp"

#include <cstdint>

namespace basalt::backend {

class Device;

/// How a backend consumes a format for a role. Ordering mirrors resolution preference.
enum class SupportLevel : uint8_t {
    None = 0,
    Decode = 1,   ///< consumes the format via on-the-fly decode in kernels (policy: allow_decode)
    Repack = 2,   ///< only usable after a load-time repack into another device form (policy: allow_repack)
    Native = 3,   ///< consumed directly by native kernels for this role
};

enum class FormAction : uint8_t { Native = 0, Alternative = 1, Decode = 2, Repack = 3, Refuse = 4 };

inline const char* support_level_name(SupportLevel level) {
    switch (level) {
        case SupportLevel::None: return "none";
        case SupportLevel::Decode: return "decode";
        case SupportLevel::Repack: return "repack";
        case SupportLevel::Native: return "native";
    }
    return "?";
}

inline const char* form_action_name(FormAction action) {
    switch (action) {
        case FormAction::Native: return "native";
        case FormAction::Alternative: return "alternative";
        case FormAction::Decode: return "decode";
        case FormAction::Repack: return "repack";
        case FormAction::Refuse: return "refuse";
    }
    return "?";
}

/// Policy knobs for form resolution during load. Defaults allow native/alternative/on-the-fly decode and refuse
/// repack unless explicitly enabled (repack changes numerics and memory footprint).
struct FormPolicy {
    bool allow_alternative = true;
    bool allow_decode = true;
    bool allow_repack = false;
};

/// One weight tensor to resolve. `alternative` optionally points at a pack-carried alternate section for the same
/// tensor (e.g. dense_i8 / hc_fp8). Both WeightViews are host-accessible pack views.
struct FormRequest {
    WeightView source;
    TensorRole role = TensorRole::Dense;
    FormPolicy policy;
    const WeightView* alternative = nullptr;
};

/// Resolved form. For Repack, `plan.repacked` is set by the backend (or left null until attach/repack runs).
struct FormChoice {
    FormAction action = FormAction::Refuse;
    WeightPlan plan;
    std::string reason;               ///< non-empty when action == Refuse (also usable as diagnostics)
};

struct QuantizeArgs {
    const float* x = nullptr;         ///< device [rows][cols] activations
    void* out = nullptr;              ///< device quantized blocks
    int64_t rows = 0;
    int64_t cols = 0;
    QuantFormat dst_fmt = QuantFormat::Q8_0;
    float* row_scales = nullptr;      ///< optional device per-row scales output
    Stream stream;
};

struct DequantizeArgs {
    const void* src = nullptr;        ///< device quantized blocks (or host blocks when supported by backend)
    QuantFormat src_fmt = QuantFormat::Unknown;
    float* out = nullptr;             ///< device [rows][cols] FP32 output
    int64_t rows = 0;
    int64_t cols = 0;
    Stream stream;
};

struct RepackArgs {
    WeightView source;
    QuantFormat dst_fmt = QuantFormat::Unknown;
    void* dst = nullptr;              ///< optional pre-allocated destination; null: backend allocates
    uint64_t dst_bytes = 0;
    WeightPlan* out = nullptr;        ///< filled with the repacked device form
    Stream stream;
};

struct CodecOps {
    OpInfo info;
    /// Support level for `fmt` in `role`. Required when the codec stage is available; null means no format support.
    SupportLevel (*supports_format)(Device& device, QuantFormat fmt, TensorRole role) = nullptr;
    /// True when the backend consumes KV cache format `fmt` in its attention stage (null: none). Supports is opt-in:
    /// legacy old-GPU codecs advertise only F32/F16/INT8; KvFormat::Zha requires an explicit backend override /
    /// KvFormatCaps advertisement (never accepted by generic codec policy or by name parsing alone).
    bool (*supports_kv)(Device& device, KvFormat fmt) = nullptr;
    /// Optional refinement after the host resolver selects an action: fills plan.device_fmt/repacked/backend_tag and
    /// returns an error when the chosen form cannot be realized on this device.
    Result (*resolve_weight)(Device& device, const FormRequest& req, FormAction action, WeightPlan& plan) = nullptr;
    /// Activation quantization (e.g. Q8_0/Q8_1/int8 blocks for MMQ-like paths).
    Result (*quantize_act)(Device& device, const QuantizeArgs& args) = nullptr;
    /// Weight rows -> FP32 (parity oracle and preprocessing).
    Result (*dequantize_rows)(Device& device, const DequantizeArgs& args) = nullptr;
    /// Load-time repack (only chosen when FormPolicy::allow_repack is set).
    Result (*repack_weight)(Device& device, const RepackArgs& args) = nullptr;
    /// Optional KV cell encode/decode helpers (attention ops may own their KV path directly).
    Result (*kv_encode)(Device& device, const KvCacheView& kv, const float* src, int64_t cells, Stream stream) = nullptr;
    Result (*kv_decode)(Device& device, const KvCacheView& kv, float* dst, int64_t cells, Stream stream) = nullptr;
    /// Releases a repacked buffer allocated by resolve_weight/repack_weight; null: backend owns plan lifetimes.
    void (*release_weight)(Device& device, WeightPlan& plan) = nullptr;
};

}  // namespace basalt::backend
