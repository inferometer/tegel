// src/backend/arch/turing/codec_turing.cpp - Turing codec stage: format support, weight upload/resolve, release.
//
// Implements the T0 CodecOps interface for the Turing backend over quant_math.hpp's scalar decoders and the shared
// T3 scalar reference codec (src/backend/common/codec/**) for load-time repack. T3's shared codec policy
// (src/backend/common/codec/profile.cpp) matches this backend's matrix exactly for every format/role/KV (asserted by
// the Turing host test); this backend-local implementation is the canonical device-upload path and answers
// supports_format / supports_kv for its own kernels. The activation/KV conversion callbacks live in
// kernels/quant_kernels.cu and are launched through the wrappers in stage_ops.cpp.
//
// Format support policy (honest levels; no hardware BF16/FP8/FP4 tensor cores on sm_75):
//   * Native: F32/F16/BF16; Q8_0 and I8 (lowered IMMA GEMM / dp4a GEMV).
//   * Decode: software on-the-fly block decode (Q4_*/Q5_*/Q2_*/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS/NVFP4/MXFP4/MXFP8/
//     F8_E4M3).
//   * Repack: scalar-only IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S -> Q8_0 at load time through the shared T3
//     scalar codec (explicit FormPolicy::allow_repack required; never Native/Decode on device).
//   * None: TQ, Q1_0, Q8P, NVFP4_PLANES, EXL3*/STQ*, Q8_1/Q8_K, Unknown; all quantized Norm/Vision roles.
// KV: F32/F16/INT8 only (no FP8/NVFP4/K8V4/K8V5).
#include "turing.hpp"

#include "backend/common/codec/codec.hpp"
#include "backend/common/weight_memory.hpp"

#include <cuda_runtime_api.h>

#include <cstring>
#include <string>
#include <vector>

namespace basalt::backend::arch::turing {
namespace {

const char* cuda_err(cudaError_t e) {
    const char* s = cudaGetErrorString(e);
    return s != nullptr ? s : "unknown CUDA error";
}

/// Saves/restores the current CUDA device around load-time allocations (device carries the ordinal from caps).
struct DeviceGuard {
    int prev = -1;
    bool changed = false;
    cudaError_t err = cudaSuccess;
    explicit DeviceGuard(const Device& device) {
        const int idx = device.caps().device_index;
        if (idx < 0) return;
        const cudaError_t g = cudaGetDevice(&prev);
        if (g != cudaSuccess) {
            prev = -1;
            err = g;
            return;
        }
        if (prev != idx) {
            const cudaError_t s = cudaSetDevice(idx);
            if (s != cudaSuccess) {
                err = s;
                return;
            }
            changed = true;
        }
    }
    ~DeviceGuard() {
        if (changed && prev >= 0) cudaSetDevice(prev);
    }
};

bool host_scale_is_per_row(QuantFormat fmt) { return tur_format_uses_row_scales(fmt); }

uint64_t plan_resulting_bytes(const WeightView& view, int64_t& row_bytes_out) {
    int64_t rb = view.row_bytes;
    if (rb <= 0) rb = tur_format_row_bytes(view.fmt, view.cols);
    row_bytes_out = rb;
    if (rb <= 0 || view.rows <= 0) return 0;
    return static_cast<uint64_t>(rb) * static_cast<uint64_t>(view.rows);
}

Result upload_view(Device& device, const WeightView& view, WeightPlan& plan, bool already_resident) {
    if (!tur_format_is_supported(view.fmt)) {
        return refused("turing backend cannot consume format " + std::string(quant_format_name(view.fmt)));
    }
    if (view.data == nullptr || view.rows <= 0 || view.cols <= 0) {
        return error("turing weight resolve: missing data/rows/cols for format " +
                     std::string(quant_format_name(view.fmt)));
    }
    int64_t row_bytes = view.row_bytes;
    const uint64_t data_bytes = plan_resulting_bytes(view, row_bytes);
    if (row_bytes <= 0 || data_bytes == 0) {
        return error("turing weight resolve: invalid row_bytes/geometry for " +
                     std::string(quant_format_name(view.fmt)));
    }
    plan.source_fmt = view.fmt;
    plan.device_fmt = view.fmt;
    plan.rows = view.rows;
    plan.cols = view.cols;
    plan.row_bytes = row_bytes;
    plan.data = view.data;
    plan.scales = nullptr;
    plan.aux = view.aux;
    plan.repacked = nullptr;
    plan.repacked_bytes = 0;
    plan.flags = view.flags;
    plan.backend_tag = 0;

    const uint32_t scale_dtype = view.flags & 0x3u;  // shared T3 convention: 0 FP32, 1 BF16, 2 FP16
    if (already_resident) {
        if (view.scales != nullptr && host_scale_is_per_row(view.fmt) && scale_dtype != 0) {
            return refused("turing weight resolve: device-resident BF16/FP16 row scales are not supported; "
                           "resolve from host or pass FP32 row scales");
        }
        plan.scales = view.scales;
        plan.backend_tag = kWeightFlagDeviceResident | (view.flags & kWeightFlagUnitScale);
        if (view.scales != nullptr) {
            if (host_scale_is_per_row(view.fmt)) {
                plan.backend_tag |= kWeightFlagHasRowScales;
            } else {
                plan.backend_tag |= kWeightFlagHasGlobalScale;
            }
        } else if (view.tensor_scale != nullptr && !host_scale_is_per_row(view.fmt)) {
            // Caller marks the view device-resident; tensor_scale is a device pointer in that case.
            plan.scales = view.tensor_scale;
            plan.backend_tag |= kWeightFlagHasGlobalScale;
        }
        return {};
    }

    // Host pack bytes -> device allocation: [data][optional scales] in one piece of WeightMemory.
    uint64_t scales_bytes = 0;
    const bool row_scales = host_scale_is_per_row(view.fmt) && view.scales != nullptr;
    const bool global_scale =
        !row_scales && (view.tensor_scale != nullptr || (!host_scale_is_per_row(view.fmt) && view.scales != nullptr));
    if (row_scales) {
        scales_bytes = static_cast<uint64_t>(view.rows) * sizeof(float);
    } else if (global_scale) {
        scales_bytes = sizeof(float);
    }
    const uint64_t data_aligned = (data_bytes + 15u) & ~uint64_t(15u);
    const uint64_t total = data_aligned + scales_bytes;
    DeviceGuard guard(device);
    if (guard.err != cudaSuccess) {
        return error(std::string("turing weight upload: cudaGetDevice/SetDevice failed: ") + cuda_err(guard.err));
    }
    void* dev = nullptr;
    const cudaError_t m = WeightMemory::instance().alloc(&dev, static_cast<size_t>(total));
    if (m != cudaSuccess || dev == nullptr) {
        return error(std::string("turing weight upload: cudaMalloc ") + std::to_string(total) + " bytes failed: " +
                     cuda_err(m));
    }
    cudaError_t cp = cudaMemcpy(dev, view.data, static_cast<size_t>(data_bytes), cudaMemcpyHostToDevice);
    std::vector<float> converted_scales;
    if (cp == cudaSuccess && scales_bytes > 0) {
        uint8_t* dst = static_cast<uint8_t*>(dev) + data_aligned;
        if (row_scales && scale_dtype != 0) {
            converted_scales.resize(static_cast<size_t>(view.rows));
            const uint16_t* src16 = static_cast<const uint16_t*>(view.scales);
            for (int64_t i = 0; i < view.rows; ++i) {
                converted_scales[static_cast<size_t>(i)] =
                    scale_dtype == 1 ? tur_bf16_to_f32(src16[i]) : tur_fp16_to_f32(src16[i]);
            }
            cp = cudaMemcpy(dst, converted_scales.data(), static_cast<size_t>(scales_bytes),
                            cudaMemcpyHostToDevice);
        } else {
            const void* src = row_scales
                                  ? static_cast<const void*>(view.scales)
                                  : static_cast<const void*>(view.tensor_scale != nullptr ? view.tensor_scale
                                                                                          : view.scales);
            cp = cudaMemcpy(dst, src, static_cast<size_t>(scales_bytes), cudaMemcpyHostToDevice);
        }
    }
    if (cp != cudaSuccess) {
        WeightMemory::instance().free(dev);
        return error(std::string("turing weight upload: cudaMemcpy failed: ") + cuda_err(cp));
    }
    plan.data = dev;
    plan.repacked = dev;
    plan.repacked_bytes = total;
    plan.backend_tag = kWeightFlagUploaded | kWeightFlagDeviceResident | (view.flags & kWeightFlagUnitScale);
    if (scales_bytes > 0) {
        plan.scales = static_cast<uint8_t*>(dev) + data_aligned;
        plan.backend_tag |= row_scales ? kWeightFlagHasRowScales : kWeightFlagHasGlobalScale;
    }
    return {};
}

uint64_t expert_view_bytes(int n_expert, const WeightView& view, int64_t role_rows, int64_t role_cols,
                           int64_t& row_bytes_out, int64_t& stride_out, int64_t explicit_stride) {
    int64_t rb = view.row_bytes;
    if (rb <= 0) rb = tur_format_row_bytes(view.fmt, view.cols > 0 ? view.cols : role_cols);
    row_bytes_out = rb;
    const int64_t rows = view.rows > 0 ? view.rows : role_rows;
    int64_t stride = explicit_stride;
    if (stride <= 0) stride = rb * rows;
    stride_out = stride;
    if (stride <= 0 || n_expert <= 0) return 0;
    return static_cast<uint64_t>(n_expert) * static_cast<uint64_t>(stride);
}

Result upload_expert_blob(Device& device, TuringDeviceState* st, const MoePlan* owner, WeightView& view,
                          int n_expert, int64_t role_rows, int64_t role_cols, int64_t explicit_stride,
                          uint32_t layer_flags, const char* what) {
    if (view.data == nullptr) return {};
    if (!tur_format_is_supported(view.fmt)) {
        return refused(std::string("turing MoE ") + what + ": unsupported format " +
                       quant_format_name(view.fmt));
    }
    int64_t row_bytes = 0, stride = 0;
    const uint64_t total = expert_view_bytes(n_expert, view, role_rows, role_cols, row_bytes, stride,
                                             explicit_stride);
    if (total == 0) return error(std::string("turing MoE ") + what + ": invalid geometry");
    Result sg = tur_expert_scale_guard(view, layer_flags, what, "turing");
    if (!sg.ok()) return sg;
    DeviceGuard guard(device);
    if (guard.err != cudaSuccess) return error(std::string("turing MoE upload: ") + cuda_err(guard.err));
    void* dev = nullptr;
    const cudaError_t m = cudaMalloc(&dev, static_cast<size_t>(total));
    if (m != cudaSuccess || dev == nullptr) {
        return error(std::string("turing MoE upload: cudaMalloc failed: ") + cuda_err(m));
    }
    const uint64_t copy_bytes = view.bytes > 0 ? (static_cast<uint64_t>(view.bytes) < total ? view.bytes : total)
                                               : total;
    const cudaError_t cp = cudaMemcpy(dev, view.data, static_cast<size_t>(copy_bytes), cudaMemcpyHostToDevice);
    if (cp != cudaSuccess) {
        cudaFree(dev);
        return error(std::string("turing MoE upload: cudaMemcpy failed: ") + cuda_err(cp));
    }
    if (st != nullptr) st->expert_uploads.push_back(ExpertUpload{dev, owner});
    view.data = dev;
    view.scales = nullptr;
    view.row_bytes = row_bytes;
    view.bytes = static_cast<int64_t>(total);
    view.flags |= kWeightFlagDeviceResident;
    (void)n_expert;
    return {};
}

}  // namespace

void release_device_allocations(Device& device, TuringDeviceState* st) {
    if (st == nullptr || st->expert_uploads.empty()) return;
    DeviceGuard guard(device);
    for (const ExpertUpload& e : st->expert_uploads) {
        if (e.ptr != nullptr) cudaFree(e.ptr);
    }
    st->expert_uploads.clear();
}

void release_moe_uploads(Device& device, MoePlan& plan) {
    TuringDeviceState* st = device_state(device);
    if (st == nullptr) return;
    const bool uploaded_here = (plan.backend_tag & kMoePlanUploaded) != 0;
    if (!uploaded_here) return;  // externally device-resident plan: nothing owned by this backend
    DeviceGuard guard(device);
    for (size_t i = 0; i < st->expert_uploads.size();) {
        if (st->expert_uploads[i].owner == &plan) {
            if (st->expert_uploads[i].ptr != nullptr) cudaFree(st->expert_uploads[i].ptr);
            st->expert_uploads.erase(st->expert_uploads.begin() + static_cast<std::ptrdiff_t>(i));
        } else {
            ++i;
        }
    }
    // The host WeightView pointers were overwritten by the device upload; clear them so accidental reuse after
    // release fails cleanly instead of treating a freed device address as host pack bytes.
    plan.experts.gate_up.data = nullptr;
    plan.experts.gate.data = nullptr;
    plan.experts.up.data = nullptr;
    plan.experts.down.data = nullptr;
    plan.experts.flags &= ~kExpertLayerFlagDeviceResident;
    plan.backend_tag &= ~(kMoePlanPrepared | kMoePlanUploaded);
}

void release_stage_plan_uploads(Device& device, StagePlan& plan) {
    if (plan.moe != nullptr) release_moe_uploads(device, *plan.moe);
}

TuringDeviceState* device_state(Device& device) { return static_cast<TuringDeviceState*>(device.state()); }

SupportLevel supports_format(Device&, QuantFormat fmt, TensorRole role) {
    if (fmt == QuantFormat::Unknown) return SupportLevel::None;
    // Activation-only helper formats are not weight formats (matches the shared T3 codec policy).
    if (fmt == QuantFormat::Q8_1 || fmt == QuantFormat::Q8_K) return SupportLevel::None;
    switch (role) {
        case TensorRole::Norm:
            return (fmt == QuantFormat::F32 || fmt == QuantFormat::F16 || fmt == QuantFormat::BF16)
                       ? SupportLevel::Native
                       : SupportLevel::None;
        case TensorRole::Vision:
            return SupportLevel::None;
        default:
            break;
    }
    // Truthful level split on Turing (sm_75):
    //   Native  - element types read directly (F32/F16/BF16; F16 also has the HMMA m16n8k8 GEMM path) and the two
    //             formats with dedicated Turing tensor-core/dp4a kernel paths (Q8_0 and I8: lowered IMMA m8n8k16
    //             GEMM for rows >= 8, dp4a GEMV for rows < 8).
    //   Decode  - every other quantized format is consumed by the generic on-the-fly software decoder inside
    //             the warp-dot GEMM/MoE/attention fallback kernels. Turing has no hardware FP4/FP8 conversion or
    //             tensor cores and no BF16 tensor cores; NVFP4/MXFP4/MXFP8/F8_E4M3 (and the GGUF K-quants/IQ4
    //             blocks until a tuned kernel is ported) are software decode fallbacks, never hardware-native.
    //             Policy allow_decode=false refuses them.
    //   Repack  - scalar-only IQ1/IQ2/IQ3 families: load-time repack to Q8_0 through the shared T3 scalar decoder
    //             (explicit allow_repack); no device decoder, never Native/Decode.
    if (fmt == QuantFormat::F32 || fmt == QuantFormat::F16 || fmt == QuantFormat::BF16) return SupportLevel::Native;
    if (codec::scalar_repack_fallback_format(fmt)) return SupportLevel::Repack;
    if (!tur_format_is_supported(fmt)) return SupportLevel::None;
    if (fmt == QuantFormat::Q8_0 || fmt == QuantFormat::I8) return SupportLevel::Native;
    return SupportLevel::Decode;
}

bool supports_kv(Device&, KvFormat fmt) {
    // Matches the shared T3 old-GPU KV policy: F32/F16/INT8 on every target; no fp8/nvfp4/k8v4 hardware path.
    // k8v5 (Ampere-only donor streaming format) is not implemented in this backend either.
    switch (fmt) {
        case KvFormat::F32:
        case KvFormat::F16:
        case KvFormat::INT8:
            return true;
        default:
            return false;
    }
}

Result resolve_weight(Device& device, const FormRequest& req, FormAction action, WeightPlan& plan) {
    if (action == FormAction::Refuse) return refused("turing resolve_weight called with Refuse action");
    if (action == FormAction::Repack) {
        if (req.role == TensorRole::Norm || req.role == TensorRole::Vision) {
            return refused("turing resolve_weight: role cannot repack weights");
        }
        if ((req.source.flags & kWeightFlagDeviceResident) != 0) {
            return refused("turing resolve_weight: load-time Repack needs host-accessible pack bytes, not a "
                           "device-resident weight view");
        }
        if (device.caps().device_index < 0) {
            return error("turing resolve_weight: Repack needs a CUDA device to upload the repacked Q8_0 form");
        }
        void* allocated = nullptr;
        uint64_t bytes = 0;
        WeightPlan rp;
        Result r = codec::repack_to_host(req.source, QuantFormat::Q8_0, nullptr, 0, &allocated, &bytes, &rp);
        if (!r.ok()) return r;
        WeightView host_view;
        host_view.data = rp.data;
        host_view.fmt = rp.device_fmt;
        host_view.rows = rp.rows;
        host_view.cols = rp.cols;
        host_view.row_bytes = rp.row_bytes;
        host_view.flags = 0;
        Result u = upload_view(device, host_view, plan, false);
        codec::free_repacked(allocated);
        if (!u.ok()) return u;
        plan.source_fmt = req.source.fmt;  // keep the original pack format for diagnostics
        plan.flags = req.source.flags | codec::kWeightFlagRepacked;
        return {};
    }
    if (!tur_format_is_supported(req.source.fmt)) {
        return refused("turing backend cannot consume format " + std::string(quant_format_name(req.source.fmt)));
    }
    const bool resident = (req.source.flags & kWeightFlagDeviceResident) != 0;
    return upload_view(device, req.source, plan, resident);
}

Result repack_weight(Device&, const RepackArgs& args) {
    const QuantFormat dst_fmt = args.dst_fmt == QuantFormat::Unknown ? QuantFormat::Q8_0 : args.dst_fmt;
    if (args.dst == nullptr && args.out == nullptr) {
        return error("turing repack_weight: out is required when dst is null (the caller needs the allocated buffer)");
    }
    void* allocated = nullptr;
    uint64_t bytes = 0;
    WeightPlan plan;
    Result r = codec::repack_to_host(args.source, dst_fmt, args.dst, args.dst_bytes, &allocated, &bytes,
                                     args.out != nullptr ? &plan : nullptr);
    if (!r.ok()) return r;
    if (args.out != nullptr) *args.out = plan;
    return {};
}

void release_weight(Device& device, WeightPlan& plan) {
    if (plan.repacked != nullptr) {
        if ((plan.backend_tag & kWeightFlagUploaded) != 0) {
            DeviceGuard guard(device);
            WeightMemory::instance().free(plan.repacked);
        } else if (plan.backend_tag == codec::kWeightTagRepack) {
            codec::free_repacked(plan.repacked);
        }
    }
    plan.data = nullptr;
    plan.scales = nullptr;
    plan.repacked = nullptr;
    plan.repacked_bytes = 0;
    plan.backend_tag = 0;
}

Result ensure_weight_device(Device& device, WeightPlan& plan) {
    if (plan.backend_tag & kWeightFlagDeviceResident) return {};
    if (plan.data == nullptr && plan.rows == 0 && plan.cols == 0) {
        return error("turing plan: weight is empty/not populated");
    }
    if (plan.data == nullptr) return error("turing plan: weight has null data");
    if (plan.backend_tag & kWeightFlagUploaded) {
        plan.backend_tag |= kWeightFlagDeviceResident;
        return {};
    }
    const bool common_host_repack = plan.backend_tag == codec::kWeightTagRepack;
    void* old_host_repacked = (common_host_repack && plan.repacked != nullptr) ? plan.repacked : nullptr;
    const QuantFormat original_source_fmt = plan.source_fmt;
    const uint32_t original_flags = plan.flags;
    const WeightPlan saved = plan;
    WeightView view;
    view.data = plan.data;
    view.scales = plan.scales;
    view.aux = plan.aux;
    view.fmt = plan.device_fmt != QuantFormat::Unknown ? plan.device_fmt : plan.source_fmt;
    view.rows = plan.rows;
    view.cols = plan.cols;
    view.row_bytes = plan.row_bytes;
    view.flags = plan.flags | (plan.backend_tag & kWeightFlagUnitScale);
    Result r = upload_view(device, view, plan, false);
    if (!r.ok()) {
        plan = saved;
        return r;
    }
    if (common_host_repack) {
        if (original_source_fmt != QuantFormat::Unknown) plan.source_fmt = original_source_fmt;
        plan.flags = original_flags | codec::kWeightFlagRepacked;
        if (old_host_repacked != nullptr) codec::free_repacked(old_host_repacked);
    }
    return {};
}

Result ensure_expert_layer_device(Device& device, MoePlan& plan) {
    ExpertLayerView& layer = plan.experts;
    // Expert I8/F8_E4M3 scale guard before any residency early-return (device-resident, host-backed/upload paths).
    Result sg = tur_expert_scale_guard(layer.gate_up, layer.flags, "gate_up", "turing");
    if (!sg.ok()) return sg;
    sg = tur_expert_scale_guard(layer.gate, layer.flags, "gate", "turing");
    if (!sg.ok()) return sg;
    sg = tur_expert_scale_guard(layer.up, layer.flags, "up", "turing");
    if (!sg.ok()) return sg;
    sg = tur_expert_scale_guard(layer.down, layer.flags, "down", "turing");
    if (!sg.ok()) return sg;
    if (layer.flags & kExpertLayerFlagDeviceResident) {
        plan.backend_tag |= kMoePlanPrepared;
        return {};
    }
    if (layer.n_expert <= 0 || layer.n_embd <= 0 || layer.n_ff <= 0) {
        return error("turing MoE plan: expert layer geometry is not populated");
    }
    if (layer.per_expert_gate_up_type != nullptr || layer.per_expert_down_type != nullptr) {
        const int n = layer.n_expert;
        auto uniform = [&](const uint32_t* table) -> bool {
            if (table == nullptr) return true;
            for (int i = 1; i < n; ++i)
                if (table[i] != table[0]) return false;
            return true;
        };
        if (!uniform(layer.per_expert_gate_up_type) || !uniform(layer.per_expert_down_type)) {
            return refused("turing MoE: per-expert mixed quant type tables (STQ/EXL3 rows) are not supported; "
                           "use a uniform-format pack");
        }
    }
    if (layer.gated) {
        if (layer.gate_up.data == nullptr && (layer.gate.data == nullptr || layer.up.data == nullptr)) {
            return error("turing MoE plan: gated layer needs fused gate_up or both split gate/up expert blobs");
        }
    } else {
        if (layer.gate_up.data != nullptr || layer.gate.data != nullptr) {
            return error("turing MoE plan: ungated layer must not carry gate/gate_up expert blobs");
        }
        if (layer.up.data == nullptr) return error("turing MoE plan: ungated layer missing up expert blob");
    }
    if (layer.down.data == nullptr) return error("turing MoE plan: missing down expert blob");
    // Host-backed expert memory or a plan-level tier with run_missed: keep the blobs in host memory (no upload, no
    // VRAM requirement). The MoE stage delegates them to ExpertTierHooks or the default CPU expert fallback.
    const bool host_backed = (layer.flags & kExpertLayerFlagHostBacked) != 0 ||
                             (plan.tier != nullptr && plan.tier->run_missed != nullptr);
    if (host_backed) {
        plan.backend_tag |= kMoePlanPrepared | kMoePlanHostBacked;
        return {};
    }
    TuringDeviceState* st = device_state(device);
    // Fused gate_up blob is [2*n_ff][n_embd] per expert; split gate/up [n_ff][n_embd]; down [n_embd][n_ff].
    Result r = upload_expert_blob(device, st, &plan, layer.gate_up, layer.n_expert, 2 * layer.n_ff, layer.n_embd,
                                  layer.gate_up_expert_stride, layer.flags, "gate_up");
    if (!r.ok()) return r;
    if (layer.gate_up_expert_stride <= 0 && layer.gate_up.data != nullptr) {
        layer.gate_up_expert_stride = layer.gate_up.row_bytes * 2 * layer.n_ff;
    }
    r = upload_expert_blob(device, st, &plan, layer.gate, layer.n_expert, layer.n_ff, layer.n_embd,
                           layer.gate_expert_stride, layer.flags, "gate");
    if (!r.ok()) return r;
    if (layer.gate_expert_stride <= 0 && layer.gate.data != nullptr) {
        layer.gate_expert_stride = layer.gate.row_bytes * layer.n_ff;
    }
    r = upload_expert_blob(device, st, &plan, layer.up, layer.n_expert, layer.n_ff, layer.n_embd,
                           layer.up_expert_stride, layer.flags, "up");
    if (!r.ok()) return r;
    if (layer.up_expert_stride <= 0 && layer.up.data != nullptr) {
        layer.up_expert_stride = layer.up.row_bytes * layer.n_ff;
    }
    r = upload_expert_blob(device, st, &plan, layer.down, layer.n_expert, layer.n_embd, layer.n_ff,
                           layer.down_expert_stride, layer.flags, "down");
    if (!r.ok()) return r;
    if (layer.down_expert_stride <= 0 && layer.down.data != nullptr) {
        layer.down_expert_stride = layer.down.row_bytes * layer.n_embd;
    }
    layer.flags |= kExpertLayerFlagDeviceResident;
    plan.backend_tag |= kMoePlanPrepared | kMoePlanUploaded;
    return {};
}

}  // namespace basalt::backend::arch::turing
