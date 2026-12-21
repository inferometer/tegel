// src/backend/common/codec/codec_ops.cpp - CodecOps callbacks shared by old-GPU arch backends and host tests.
#include "backend/common/codec/codec.hpp"

#include "basalt/backend/plan.hpp"

#include <cmath>
#include <cstring>
#include <string>

namespace basalt::backend::codec {

namespace {

Result validate_plan_view(const WeightView& v, int64_t& row_bytes) {
    if (v.data == nullptr) return error("resolve_weight: weight data pointer is null");
    if (v.rows <= 0 || v.cols <= 0)
        return error(std::string("resolve_weight: invalid weight shape ") + std::to_string(v.rows) + "x" +
                     std::to_string(v.cols));
    return weight_row_bytes(v, row_bytes);
}

SupportLevel codec_supports_format(Device& device, QuantFormat fmt, TensorRole role) {
    return support_level(profile_from_caps(device.caps()), fmt, role);
}

bool codec_supports_kv(Device& device, KvFormat fmt) {
    return supports_kv(profile_from_caps(device.caps()), fmt);
}

const char* role_label(TensorRole role) {
    switch (role) {
        case TensorRole::Dense: return "dense";
        case TensorRole::ExpertGateUp: return "expert-gate-up";
        case TensorRole::ExpertDown: return "expert-down";
        case TensorRole::Router: return "router";
        case TensorRole::Head: return "head";
        case TensorRole::Embedding: return "embedding";
        case TensorRole::Norm: return "norm";
        case TensorRole::SideTable: return "side-table";
        case TensorRole::Vision: return "vision";
    }
    return "?";
}

bool repack_target_supported(QuantFormat fmt) {
    switch (fmt) {
        case QuantFormat::Q8_0:
        case QuantFormat::F16:
        case QuantFormat::BF16:
        case QuantFormat::F32:
            return true;
        default:
            return false;
    }
}

Result codec_resolve_weight(Device& device, const FormRequest& req, FormAction action, WeightPlan& plan) {
    const CodecProfile profile = profile_from_caps(device.caps());
    const WeightView& src = req.source;
    if (action == FormAction::Refuse) return refused("resolve_weight: no form action selected");
    if (src.fmt == QuantFormat::Unknown)
        return refused(std::string("resolve_weight: weight format is Unknown for role ") +
                       std::to_string(static_cast<int>(req.role)));

    const SupportLevel level = support_level(profile, src.fmt, req.role);

    if (action == FormAction::Native || action == FormAction::Alternative) {
        if (level != SupportLevel::Native) {
            return refused(std::string("resolve_weight: ") + quant_format_name(src.fmt) + " is not Native on " +
                           arch_family_name(profile.family) + " (support " + support_level_name(level) + ")");
        }
        int64_t row_bytes = 0;
        Result r = validate_plan_view(src, row_bytes);
        if (!r.ok()) return r;
        plan = WeightPlan{};
        plan.source_fmt = src.fmt;
        plan.device_fmt = src.fmt;
        plan.data = src.data;
        plan.scales = src.scales;
        plan.aux = src.aux;
        plan.rows = src.rows;
        plan.cols = src.cols;
        plan.row_bytes = row_bytes;
        plan.backend_tag = action == FormAction::Alternative ? kWeightTagAlternative : kWeightTagNative;
        plan.flags = src.flags;
        return {};
    }

    if (action == FormAction::Decode) {
        if (level != SupportLevel::Decode && level != SupportLevel::Native) {
            return refused(std::string("resolve_weight: ") + quant_format_name(src.fmt) +
                           " cannot be consumed via on-the-fly decode on " + arch_family_name(profile.family) +
                           " (support " + support_level_name(level) + ")");
        }
        int64_t row_bytes = 0;
        Result r = validate_plan_view(src, row_bytes);
        if (!r.ok()) return r;
        plan = WeightPlan{};
        plan.source_fmt = src.fmt;
        plan.device_fmt = src.fmt;
        plan.data = src.data;
        plan.scales = src.scales;
        plan.aux = src.aux;
        plan.rows = src.rows;
        plan.cols = src.cols;
        plan.row_bytes = row_bytes;
        plan.backend_tag = kWeightTagDecode;
        plan.flags = src.flags;
        return {};
    }

    if (action == FormAction::Repack) {
        if (req.role == TensorRole::Norm || req.role == TensorRole::Vision) {
            return refused(std::string("resolve_weight: role ") +
                           std::to_string(static_cast<int>(req.role)) + " cannot repack weights");
        }
        if (level == SupportLevel::None && !scalar_repack_fallback_format(src.fmt)) {
            return refused(std::string("resolve_weight: ") + quant_format_name(src.fmt) +
                           " is not supported for repack on " + arch_family_name(profile.family));
        }
        void* allocated = nullptr;
        uint64_t bytes = 0;
        WeightPlan repacked;
        Result r = repack_to_host(src, profile.repack_target, nullptr, 0, &allocated, &bytes, &repacked);
        if (!r.ok()) return r;
        plan = repacked;
        plan.source_fmt = src.fmt;
        plan.backend_tag = kWeightTagRepack;
        return {};
    }

    return error("resolve_weight: unknown form action");
}

Result codec_repack_weight(Device&, const RepackArgs& args) {
    const QuantFormat dst_fmt = args.dst_fmt == QuantFormat::Unknown ? QuantFormat::Q8_0 : args.dst_fmt;
    if (args.out == nullptr && args.dst == nullptr)
        return error("repack_weight: out is required when dst is null (the caller needs the allocated buffer)");
    void* allocated = nullptr;
    uint64_t bytes = 0;
    WeightPlan plan;
    Result r = repack_to_host(args.source, dst_fmt, args.dst, args.dst_bytes, &allocated, &bytes,
                              args.out != nullptr ? &plan : nullptr);
    if (!r.ok()) return r;
    if (args.out != nullptr) *args.out = plan;
    return {};
}

void codec_release_weight(Device&, WeightPlan& plan) {
    if (plan.repacked != nullptr && plan.backend_tag == kWeightTagRepack) {
        if (plan.data == plan.repacked) plan.data = nullptr;
        if (plan.scales == plan.repacked) plan.scales = nullptr;
        free_repacked(plan.repacked);
    }
    plan.repacked = nullptr;
    plan.repacked_bytes = 0;
}

Result codec_quantize_act(Device&, const QuantizeArgs& args) {
    if (args.x == nullptr || args.out == nullptr) return error("quantize_act: null x/out pointer");
    if (args.rows <= 0 || args.cols <= 0) return error("quantize_act: invalid rows/cols");
    const int64_t rows = args.rows, cols = args.cols;
    uint8_t* out = static_cast<uint8_t*>(args.out);
    switch (args.dst_fmt) {
        case QuantFormat::Q8_0: {
            if (cols % 32 != 0) return error("quantize_act: Q8_0 requires cols % 32 == 0");
            const int64_t row_bytes = (cols / 32) * 34;
            for (int64_t r = 0; r < rows; ++r)
                quantize_q8_0_row(args.x + r * cols, out + r * row_bytes, cols);
            return {};
        }
        case QuantFormat::Q8_1: {
            if (cols % 32 != 0) return error("quantize_act: Q8_1 requires cols % 32 == 0");
            const int64_t row_bytes = (cols / 32) * 36;
            for (int64_t r = 0; r < rows; ++r)
                quantize_q8_1_row(args.x + r * cols, out + r * row_bytes, cols);
            return {};
        }
        case QuantFormat::Q8_K: {
            if (cols % 256 != 0) return error("quantize_act: Q8_K requires cols % 256 == 0");
            const int64_t row_bytes = (cols / 256) * 292;
            for (int64_t r = 0; r < rows; ++r)
                quantize_q8_K_row(args.x + r * cols, out + r * row_bytes, cols);
            return {};
        }
        case QuantFormat::I8: {
            if (args.row_scales == nullptr)
                return error("quantize_act: I8 activation quantization requires row_scales");
            int8_t* dst = static_cast<int8_t*>(args.out);
            for (int64_t r = 0; r < rows; ++r) {
                const float* xr = args.x + r * cols;
                float amax = 0.0f;
                for (int64_t c = 0; c < cols; ++c) amax = std::fmax(amax, std::fabs(xr[c]));
                const float scale = amax / 127.0f;
                args.row_scales[r] = scale;
                for (int64_t c = 0; c < cols; ++c) {
                    long q = scale > 0.0f ? std::lroundf(xr[c] / scale) : 0;
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                    dst[r * cols + c] = static_cast<int8_t>(q);
                }
            }
            return {};
        }
        case QuantFormat::F32:
            std::memcpy(out, args.x, static_cast<size_t>(rows * cols) * 4);
            return {};
        case QuantFormat::F16:
            for (int64_t i = 0; i < rows * cols; ++i) {
                uint16_t h = f32_to_fp16(args.x[i]);
                std::memcpy(out + i * 2, &h, 2);
            }
            return {};
        case QuantFormat::BF16:
            for (int64_t i = 0; i < rows * cols; ++i) {
                uint16_t h = f32_to_bf16(args.x[i]);
                std::memcpy(out + i * 2, &h, 2);
            }
            return {};
        default:
            return refused(std::string("quantize_act: common scalar reference does not support ") +
                           quant_format_name(args.dst_fmt));
    }
}

Result codec_dequantize_rows(Device&, const DequantizeArgs& args) {
    if (args.src == nullptr || args.out == nullptr) return error("dequantize_rows: null src/out pointer");
    if (args.rows <= 0 || args.cols <= 0) return error("dequantize_rows: invalid rows/cols");
    if (!scalar_decoder_available(args.src_fmt))
        return refused(std::string("dequantize_rows: no scalar decoder for ") + quant_format_name(args.src_fmt));
    if (args.src_fmt == QuantFormat::I8 || args.src_fmt == QuantFormat::F8_E4M3)
        return refused(std::string("dequantize_rows: ") + quant_format_name(args.src_fmt) +
                       " needs row/tensor scales, which DequantizeArgs does not carry; use the WeightView helper "
                       "dequantize_weight_rows instead");
    WeightView view;
    view.data = args.src;
    view.fmt = args.src_fmt;
    view.rows = args.rows;
    view.cols = args.cols;
    return dequantize_weight_rows(view, args.out);
}

Result codec_kv_encode(Device&, const KvCacheView& kv, const float* src, int64_t cells, Stream) {
    if (src == nullptr) return error("kv_encode: null source pointer");
    if (cells < 0) return error("kv_encode: negative cells");
    if (cells == 0) return kv_encode_pair_host(kv, src, src, 0);
    if (kv.n_kv <= 0 || kv.head_dim <= 0) return error("kv_encode: invalid n_kv/head_dim");
    const int64_t half = cells * kv.n_kv * kv.head_dim;
    return kv_encode_pair_host(kv, src, src + half, cells);
}

Result codec_kv_decode(Device&, const KvCacheView& kv, float* dst, int64_t cells, Stream) {
    if (dst == nullptr) return error("kv_decode: null destination pointer");
    if (cells < 0) return error("kv_decode: negative cells");
    if (cells == 0) return kv_decode_pair_host(kv, dst, dst, 0);
    if (kv.n_kv <= 0 || kv.head_dim <= 0) return error("kv_decode: invalid n_kv/head_dim");
    const int64_t half = cells * kv.n_kv * kv.head_dim;
    return kv_decode_pair_host(kv, dst, dst + half, cells);
}

}  // namespace

CodecOps make_codec_ops() {
    CodecOps ops;
    ops.info.version = static_cast<uint16_t>(kStageApiVersion);
    ops.info.available = true;
    ops.info.capturable = false;  // host/plan-time form resolution + scalar host references; device backends override
    ops.info.deterministic = true;
    ops.supports_format = &codec_supports_format;
    ops.supports_kv = &codec_supports_kv;
    ops.resolve_weight = &codec_resolve_weight;
    ops.quantize_act = &codec_quantize_act;
    ops.dequantize_rows = &codec_dequantize_rows;
    ops.repack_weight = &codec_repack_weight;
    ops.kv_encode = &codec_kv_encode;
    ops.kv_decode = &codec_kv_decode;
    ops.release_weight = &codec_release_weight;
    return ops;
}

void install_codec(OpTable& ops) { ops.codec = make_codec_ops(); }

void release_weight_ex(Device& device, WeightPlan& plan) {
    if (plan.backend_tag == kWeightTagRepack && plan.repacked != nullptr &&
        (plan.flags & kWeightFlagRepacked) != 0) {
        if (plan.data == plan.repacked) plan.data = nullptr;
        if (plan.scales == plan.repacked) plan.scales = nullptr;
        free_repacked(plan.repacked);
        plan.repacked = nullptr;
        plan.repacked_bytes = 0;
        plan.backend_tag = kWeightTagNone;
        return;
    }
    basalt::backend::release_weight(device, plan);
}

Result resolve_weight_ex(Device& device, const FormRequestEx& request, FormChoice& out) {
    out = FormChoice{};
    out.action = FormAction::Refuse;
    const FormRequest& req = request.request;
    const CodecOps& codec = device.ops().codec;
    const std::string backend = "backend '" + std::string(device.backend_name() != nullptr ? device.backend_name() : "?") + "'";
    if (!codec.info.available || codec.supports_format == nullptr) {
        out.reason = backend + " has no codec format support";
        return not_implemented(out.reason);
    }
    if (req.source.fmt == QuantFormat::Unknown) {
        out.reason = "weight source format is Unknown for role " + std::string(role_label(req.role));
        return refused(out.reason);
    }

    const CodecProfile profile = profile_from_caps(device.caps());
    const SupportLevel src_level = codec.supports_format(device, req.source.fmt, req.role);
    SupportLevel alt_level = SupportLevel::None;
    if (req.alternative != nullptr)
        alt_level = codec.supports_format(device, req.alternative->fmt, req.role);

    // The T0 resolver already implements Native -> Alternative Native -> Decode and calls the device resolve hook.
    if (src_level == SupportLevel::Native ||
        (req.policy.allow_alternative && req.alternative != nullptr && alt_level == SupportLevel::Native) ||
        (req.policy.allow_decode && src_level == SupportLevel::Decode)) {
        return basalt::backend::resolve_weight(device, req, out);
    }

    // C7: repack is a separate fallback from decode. A Decode-level format with allow_decode=false and
    // allow_repack=true is repacked here instead of refused by the single-level T0 resolver.
    const QuantFormat requested_target =
        request.repack_target == QuantFormat::Unknown ? profile.repack_target : request.repack_target;
    const bool target_ok = repack_target_supported(requested_target);
    auto repackable = [&](const WeightView& v, SupportLevel level) -> bool {
        if (v.fmt == QuantFormat::Unknown) return false;
        if (req.role == TensorRole::Norm || req.role == TensorRole::Vision) return false;
        if (!scalar_weight_decoder_available(v.fmt)) return false;
        if (level == SupportLevel::None && !scalar_repack_fallback_format(v.fmt)) return false;
        return target_ok;
    };
    const bool can_src = req.policy.allow_repack && repackable(req.source, src_level);
    const bool can_alt =
        req.policy.allow_repack && req.alternative != nullptr && repackable(*req.alternative, alt_level);
    const WeightView* chosen = nullptr;
    if (can_src) chosen = &req.source;
    else if (can_alt) chosen = req.alternative;
    if (chosen == nullptr) {
        const FormCapabilities caps = form_capabilities(profile, req.source.fmt, req.role);
        std::string reason = "cannot resolve " + std::string(quant_format_name(req.source.fmt)) + " for role " +
                             role_label(req.role);
        if (req.alternative != nullptr)
            reason += " (alternative " + std::string(quant_format_name(req.alternative->fmt)) + " support " +
                      support_level_name(alt_level) + ")";
        reason += " on " + backend + ": source support " + support_level_name(src_level) +
                  ", decode=" + (caps.decode ? "true" : "false") + ", repack=" + (caps.repack ? "true" : "false") +
                  ", allow_decode=" + (req.policy.allow_decode ? "true" : "false") +
                  ", allow_repack=" + (req.policy.allow_repack ? "true" : "false") +
                  ", repack_target=" + std::string(quant_format_name(requested_target));
        if (!target_ok) reason += " (unsupported repack target)";
        out.reason = std::move(reason);
        return refused(out.reason);
    }

    const bool override_target = requested_target != profile.repack_target;
    if (!override_target && codec.resolve_weight != nullptr) {
        // Let a device-owning codec (T7 device upload, common codec host repack, T4/T6 truthful NotImplemented)
        // realize the profile-default repack.
        FormRequest effective = req;
        effective.source = *chosen;
        effective.alternative = nullptr;
        WeightPlan base;
        base.source_fmt = chosen->fmt;
        base.device_fmt = QuantFormat::Unknown;
        base.data = chosen->data;
        base.scales = chosen->scales;
        base.aux = chosen->aux;
        base.rows = chosen->rows;
        base.cols = chosen->cols;
        base.row_bytes = chosen->row_bytes;
        base.flags = chosen->flags;
        Result r = codec.resolve_weight(device, effective, FormAction::Repack, base);
        if (!r.ok()) {
            out.action = FormAction::Refuse;
            out.reason = r.message.empty() ? "resolve_weight_ex: backend repack resolve failed" : r.message;
            return r;
        }
        if (base.source_fmt == QuantFormat::Unknown) base.source_fmt = chosen->fmt;
        if (base.device_fmt == QuantFormat::Unknown) {
            out.reason = backend + " chose repack but produced no device form";
            return refused(out.reason);
        }
        out.action = FormAction::Repack;
        out.plan = base;
        out.reason.clear();
        return {};
    }

    // Explicit repack_target override (or no backend resolve hook): common scalar host repack. The resulting
    // WeightPlan owns a host buffer (kWeightTagRepack) and the caller/backend uploads it if the device needs one.
    void* allocated = nullptr;
    uint64_t bytes = 0;
    WeightPlan rp;
    Result r = repack_to_host(*chosen, requested_target, nullptr, 0, &allocated, &bytes, &rp);
    if (!r.ok()) {
        out.reason = r.message;
        return r;
    }
    rp.source_fmt = chosen->fmt;
    rp.backend_tag = kWeightTagRepack;
    out.action = FormAction::Repack;
    out.plan = rp;
    out.reason.clear();
    return {};
}

}  // namespace basalt::backend::codec
