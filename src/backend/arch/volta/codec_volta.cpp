// src/backend/arch/volta/codec_volta.cpp - Volta codec stage: format support, weight upload/resolve, release.
//
// Implements the T0 CodecOps interface for the Volta backend over quant_math.hpp's scalar decoders and the shared
// T3 scalar reference codec (src/backend/common/codec/**) for load-time repack. T3's policy is not modified; this
// backend-local implementation answers supports_format / supports_kv for its own kernels and performs the device
// upload in resolve_weight so stage plans hold device-ready weights. The activation/KV conversion callbacks are
// launched through the wrappers in stage_ops.cpp / kernels/quant_kernels.cu.
//
// Format support policy on Volta (honest levels; no hardware BF16/FP8/FP4 conversion; FP16 tensor cores are not
// used by these generic kernels):
//   * Native: F32/F16/BF16 element formats; Q8_0 and I8 (dedicated __dp4a warp GEMV/GEMM path on sm_70/sm_72).
//   * Decode: software on-the-fly block decode in the generic kernels (FFN/attention/router/MoE/head reader/sample):
//     Q4_0/Q4_1/Q5_0/Q5_1/Q2_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS/MXFP4/F8_E4M3/NVFP4/MXFP8.
//   * Repack: NVFP4_PLANES and the scalar-only IQ families IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S (matches
//     the shared T3 Volta profile): they require explicit FormPolicy::allow_repack and are repacked at load time to
//     Q8_0 through the shared T3 scalar reference decoder, then uploaded as Q8_0.
//     NOTE: T3's codec.hpp documents NVFP4/NVFP4_PLANES/MXFP8 as Decode on Volta (and T3's Pascal profile lists
//     Pascal NVFP4_PLANES as Repack); NVFP4/MXFP8 are Decode here, but NVFP4_PLANES is honestly Repack because these
//     kernels cannot decode the whole-matrix plane layout in place, and IQ1/IQ2/IQ3 have no device decoder.
//   * None: TQ, Q1_0, Q8_1/Q8_K/Q8P, EXL3*/STQ*, Unknown; all quantized Norm/Vision roles.
// KV: F32/F16/INT8 only (no FP8/NVFP4/K8V4/K8V5).
#include "volta.hpp"

#include "backend/common/codec/codec.hpp"
#include "backend/common/weight_memory.hpp"

#include <cuda_runtime_api.h>

#include <cstring>
#include <string>
#include <vector>

namespace basalt::backend::arch::volta {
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

bool host_scale_is_per_row(QuantFormat fmt) { return vol_format_uses_row_scales(fmt); }

uint64_t plan_resulting_bytes(const WeightView& view, int64_t& row_bytes_out) {
    int64_t rb = view.row_bytes;
    if (rb <= 0) rb = vol_format_row_bytes(view.fmt, view.cols);
    row_bytes_out = rb;
    if (rb <= 0 || view.rows <= 0) return 0;
    return static_cast<uint64_t>(rb) * static_cast<uint64_t>(view.rows);
}

Result upload_view(Device& device, const WeightView& view, WeightPlan& plan, bool already_resident) {
    if (!vol_format_is_supported(view.fmt)) {
        return refused("volta backend cannot consume format " + std::string(quant_format_name(view.fmt)));
    }
    if (view.data == nullptr || view.rows <= 0 || view.cols <= 0) {
        return error("volta weight resolve: missing data/rows/cols for format " +
                     std::string(quant_format_name(view.fmt)));
    }
    int64_t row_bytes = view.row_bytes;
    const uint64_t data_bytes = plan_resulting_bytes(view, row_bytes);
    if (row_bytes <= 0 || data_bytes == 0) {
        return error("volta weight resolve: invalid row_bytes/geometry for " +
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
            return refused("volta weight resolve: device-resident BF16/FP16 row scales are not supported; "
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
        return error(std::string("volta weight upload: cudaGetDevice/SetDevice failed: ") + cuda_err(guard.err));
    }
    void* dev = nullptr;
    const cudaError_t m = WeightMemory::instance().alloc(&dev, static_cast<size_t>(total));
    if (m != cudaSuccess || dev == nullptr) {
        return error(std::string("volta weight upload: cudaMalloc ") + std::to_string(total) + " bytes failed: " +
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
                    scale_dtype == 1 ? vol_bf16_to_f32(src16[i]) : vol_fp16_to_f32(src16[i]);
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
        return error(std::string("volta weight upload: cudaMemcpy failed: ") + cuda_err(cp));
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
    if (rb <= 0) rb = vol_format_row_bytes(view.fmt, view.cols > 0 ? view.cols : role_cols);
    row_bytes_out = rb;
    const int64_t rows = view.rows > 0 ? view.rows : role_rows;
    int64_t stride = explicit_stride;
    if (stride <= 0) stride = rb * rows;
    stride_out = stride;
    if (stride <= 0 || n_expert <= 0) return 0;
    return static_cast<uint64_t>(n_expert) * static_cast<uint64_t>(stride);
}

Result upload_expert_blob(Device& device, VoltaDeviceState* st, WeightView& view, int n_expert, int64_t role_rows,
                          int64_t role_cols, int64_t explicit_stride, uint32_t layer_flags, const char* what) {
    if (view.data == nullptr) return {};
    if (!vol_format_is_supported(view.fmt)) {
        return refused(std::string("volta MoE ") + what + ": unsupported format " +
                       quant_format_name(view.fmt));
    }
    int64_t row_bytes = 0, stride = 0;
    const uint64_t total = expert_view_bytes(n_expert, view, role_rows, role_cols, row_bytes, stride,
                                             explicit_stride);
    if (total == 0) return error(std::string("volta MoE ") + what + ": invalid geometry");
    Result sg = vol_expert_scale_guard(view, layer_flags, what, "volta");
    if (!sg.ok()) return sg;
    DeviceGuard guard(device);
    if (guard.err != cudaSuccess) return error(std::string("volta MoE upload: ") + cuda_err(guard.err));
    void* dev = nullptr;
    const cudaError_t m = cudaMalloc(&dev, static_cast<size_t>(total));
    if (m != cudaSuccess || dev == nullptr) {
        return error(std::string("volta MoE upload: cudaMalloc failed: ") + cuda_err(m));
    }
    const uint64_t copy_bytes = view.bytes > 0 ? (static_cast<uint64_t>(view.bytes) < total ? view.bytes : total)
                                               : total;
    const cudaError_t cp = cudaMemcpy(dev, view.data, static_cast<size_t>(copy_bytes), cudaMemcpyHostToDevice);
    if (cp != cudaSuccess) {
        cudaFree(dev);
        return error(std::string("volta MoE upload: cudaMemcpy failed: ") + cuda_err(cp));
    }
    if (st != nullptr) st->expert_uploads.push_back(dev);
    view.data = dev;
    view.scales = nullptr;
    view.row_bytes = row_bytes;
    view.bytes = static_cast<int64_t>(total);
    view.flags |= kWeightFlagDeviceResident;
    (void)n_expert;
    return {};
}

}  // namespace

void release_device_allocations(Device& device, VoltaDeviceState* st) {
    if (st == nullptr || st->expert_uploads.empty()) return;
    DeviceGuard guard(device);
    for (void* p : st->expert_uploads) {
        if (p != nullptr) cudaFree(p);
    }
    st->expert_uploads.clear();
}

VoltaDeviceState* device_state(Device& device) { return static_cast<VoltaDeviceState*>(device.state()); }

SupportLevel supports_format(Device& device, QuantFormat fmt, TensorRole role) {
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
    if (fmt == QuantFormat::F32 || fmt == QuantFormat::F16 || fmt == QuantFormat::BF16) return SupportLevel::Native;
    // Whole-matrix NVFP4 planes have no row-block decoder here: load-time Repack to Q8_0 only (explicit allow_repack).
    // Scalar-only IQ1/IQ2/IQ3 families use the same Repack tier (no device decoder).
    if (codec::scalar_repack_fallback_format(fmt) || fmt == QuantFormat::NVFP4_PLANES) return SupportLevel::Repack;
    if (fmt == QuantFormat::NVFP4 || fmt == QuantFormat::MXFP8) {
        return vol_format_is_supported(fmt) ? SupportLevel::Decode : SupportLevel::None;
    }
    // Q8_0/I8 have a dedicated int8 warp-dot kernel using __dp4a (present on sm_70/sm_72; guarded fallback below).
    if (fmt == QuantFormat::Q8_0 || fmt == QuantFormat::I8) {
        return dp4a_supported(device.caps()) ? SupportLevel::Native : SupportLevel::Decode;
    }
    if (!vol_format_is_supported(fmt)) return SupportLevel::None;
    // Every other supported quantized format is decoded on the fly by the generic scalar/table kernels.
    return SupportLevel::Decode;
}

bool supports_kv(Device&, KvFormat fmt) {
    // Matches the shared T3 old-GPU KV policy: F32/F16/INT8 on every target; no fp8/nvfp4/k8v4 hardware path.
    // k8v5 (Ampere-only donor streaming format) is not implemented in this backend.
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
    if (action == FormAction::Refuse) return refused("volta resolve_weight called with Refuse action");
    if (action == FormAction::Repack) {
        if (req.role == TensorRole::Norm || req.role == TensorRole::Vision) {
            return refused("volta resolve_weight: role cannot repack weights");
        }
        if ((req.source.flags & kWeightFlagDeviceResident) != 0) {
            return refused("volta resolve_weight: load-time Repack needs host-accessible pack bytes, not a "
                           "device-resident weight view");
        }
        if (device.caps().device_index < 0) {
            return error("volta resolve_weight: Repack needs a CUDA device to upload the repacked Q8_0 form");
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
    if (!vol_format_is_supported(req.source.fmt)) {
        return refused("volta backend cannot consume format " + std::string(quant_format_name(req.source.fmt)));
    }
    const bool resident = (req.source.flags & kWeightFlagDeviceResident) != 0;
    return upload_view(device, req.source, plan, resident);
}

Result repack_weight(Device&, const RepackArgs& args) {
    const QuantFormat dst_fmt = args.dst_fmt == QuantFormat::Unknown ? QuantFormat::Q8_0 : args.dst_fmt;
    if (args.dst == nullptr && args.out == nullptr) {
        return error("volta repack_weight: out is required when dst is null (the caller needs the allocated buffer)");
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
        return error("volta plan: weight is empty/not populated");
    }
    if (plan.data == nullptr) return error("volta plan: weight has null data");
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
    Result sg = vol_expert_scale_guard(layer.gate_up, layer.flags, "gate_up", "volta");
    if (!sg.ok()) return sg;
    sg = vol_expert_scale_guard(layer.gate, layer.flags, "gate", "volta");
    if (!sg.ok()) return sg;
    sg = vol_expert_scale_guard(layer.up, layer.flags, "up", "volta");
    if (!sg.ok()) return sg;
    sg = vol_expert_scale_guard(layer.down, layer.flags, "down", "volta");
    if (!sg.ok()) return sg;
    if (layer.flags & kExpertLayerFlagDeviceResident) {
        plan.backend_tag |= kMoePlanPrepared;
        return {};
    }
    if (layer.n_expert <= 0 || layer.n_embd <= 0 || layer.n_ff <= 0) {
        return error("volta MoE plan: expert layer geometry is not populated");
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
            return refused("volta MoE: per-expert mixed quant type tables (STQ/EXL3 rows) are not supported; "
                           "use a uniform-format pack");
        }
    }
    if (layer.gated) {
        if (layer.gate_up.data == nullptr && (layer.gate.data == nullptr || layer.up.data == nullptr)) {
            return error("volta MoE plan: gated layer needs fused gate_up or both split gate/up expert blobs");
        }
    } else {
        if (layer.gate_up.data != nullptr || layer.gate.data != nullptr) {
            return error("volta MoE plan: ungated layer must not carry gate/gate_up expert blobs");
        }
        if (layer.up.data == nullptr) return error("volta MoE plan: ungated layer missing up expert blob");
    }
    if (layer.down.data == nullptr) return error("volta MoE plan: missing down expert blob");
    // Host-backed expert memory or a plan-level tier with run_missed: keep the blobs in host memory (no upload, no
    // VRAM requirement). The MoE stage delegates them to ExpertTierHooks or the default CPU expert fallback.
    const bool host_backed = (layer.flags & kExpertLayerFlagHostBacked) != 0 ||
                             (plan.tier != nullptr && plan.tier->run_missed != nullptr);
    if (host_backed) {
        plan.backend_tag |= kMoePlanPrepared | kMoePlanHostBacked;
        return {};
    }
    VoltaDeviceState* st = device_state(device);
    // Fused gate_up blob is [2*n_ff][n_embd] per expert; split gate/up [n_ff][n_embd]; down [n_embd][n_ff].
    Result r = upload_expert_blob(device, st, layer.gate_up, layer.n_expert, 2 * layer.n_ff, layer.n_embd,
                                  layer.gate_up_expert_stride, layer.flags, "gate_up");
    if (!r.ok()) return r;
    if (layer.gate_up_expert_stride <= 0 && layer.gate_up.data != nullptr) {
        layer.gate_up_expert_stride = layer.gate_up.row_bytes * 2 * layer.n_ff;
    }
    r = upload_expert_blob(device, st, layer.gate, layer.n_expert, layer.n_ff, layer.n_embd,
                           layer.gate_expert_stride, layer.flags, "gate");
    if (!r.ok()) return r;
    if (layer.gate_expert_stride <= 0 && layer.gate.data != nullptr) {
        layer.gate_expert_stride = layer.gate.row_bytes * layer.n_ff;
    }
    r = upload_expert_blob(device, st, layer.up, layer.n_expert, layer.n_ff, layer.n_embd,
                           layer.up_expert_stride, layer.flags, "up");
    if (!r.ok()) return r;
    if (layer.up_expert_stride <= 0 && layer.up.data != nullptr) {
        layer.up_expert_stride = layer.up.row_bytes * layer.n_ff;
    }
    r = upload_expert_blob(device, st, layer.down, layer.n_expert, layer.n_embd, layer.n_ff,
                           layer.down_expert_stride, layer.flags, "down");
    if (!r.ok()) return r;
    if (layer.down_expert_stride <= 0 && layer.down.data != nullptr) {
        layer.down_expert_stride = layer.down.row_bytes * layer.n_embd;
    }
    layer.flags |= kExpertLayerFlagDeviceResident;
    plan.backend_tag |= kMoePlanPrepared;
    return {};
}

}  // namespace basalt::backend::arch::volta
