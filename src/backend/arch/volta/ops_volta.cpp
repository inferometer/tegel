// src/backend/arch/volta/ops_volta.cpp - Volta backend descriptor, op table, device open/close and prepare hook.
//
// Backend family: CUDA compute capability 7.0 / 7.2 only (D1/D3; V100 sm_70 and Xavier sm_72 family compile
// coverage; no local Volta hardware on this box). Pascal/Turing/Ampere have their own backend families; Ada and
// Blackwell are unsupported targets; supports_device refuses them. All stage kernels are compiled into
// basalt_backend_volta with CUDA_ARCHITECTURES 70-real;72-real by cmake/backend_targets.cmake (CUDA 12.9 only:
// CUDA 13 cannot compile sm_70/72).
//
// Op table: generic stage kernels are provided for codec, attention, router, MoE, FFN, mixer (GDN), head, sample and
// the CPU expert bridge. Whole-loop PromptOps, VerifyOps, DrafterOps and VisionOps stay unavailable (null callbacks,
// OpInfo::available=false) and are refused clearly; model-specific extensions are not registered here.
#include "volta.hpp"

#include "ext_volta.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <string>

namespace basalt::backend::arch::volta {
namespace {

Result stage_err(const char* stage, const std::string& msg) {
    return error(std::string("volta ") + stage + ": " + msg);
}

Result validate_weight(Device& device, WeightPlan& w, QuantFormat expected_fmt, int64_t exp_rows, int64_t exp_cols,
                       const char* role, const char* stage) {
    const QuantFormat fmt = w.device_fmt != QuantFormat::Unknown ? w.device_fmt : w.source_fmt;
    if (fmt == QuantFormat::Unknown || !vol_format_is_supported(fmt)) {
        return refused(std::string("volta ") + stage + ": " + role + " format " +
                       quant_format_name(fmt) + " is not supported on sm_70/sm_72 (convert/repack the weight)");
    }
    if (expected_fmt != QuantFormat::Unknown && fmt != expected_fmt) {
        return refused(std::string("volta ") + stage + ": " + role + " format " +
                       quant_format_name(fmt) + " does not match plan format " +
                       quant_format_name(expected_fmt));
    }
    if (w.rows <= 0 || w.cols <= 0) {
        return stage_err(stage, std::string(role) + " has invalid rows/cols");
    }
    if ((exp_rows > 0 && w.rows != exp_rows) || (exp_cols > 0 && w.cols != exp_cols)) {
        return stage_err(stage, std::string(role) + " shape [" + std::to_string(w.rows) + " x " +
                                   std::to_string(w.cols) + "] does not match expected [" +
                                   std::to_string(exp_rows) + " x " + std::to_string(exp_cols) + "]");
    }
    if (w.row_bytes <= 0) w.row_bytes = vol_format_row_bytes(fmt, w.cols);
    if (w.row_bytes <= 0) return stage_err(stage, std::string(role) + " has no block geometry");
    if (vol_format_uses_row_scales(fmt) && w.scales == nullptr &&
        ((w.flags | w.backend_tag) & kWeightFlagUnitScale) == 0) {
        return refused(std::string("volta ") + stage + ": " + role + " " + quant_format_name(fmt) +
                       " requires per-row scales (set kWeightFlagUnitScale for an explicit unit scale)");
    }
    Result r = ensure_weight_device(device, w);
    if (!r.ok()) return stage_err(stage, std::string(role) + ": " + r.message);
    if ((w.backend_tag & kWeightFlagDeviceResident) == 0) {
        return stage_err(stage, std::string(role) + ": weight was not resolved to device memory");
    }
    return {};
}

Result prepare_attention(Device& device, AttentionPlan& p) {
    const AttentionShape& s = p.shape;
    if (s.n_embd <= 0 || s.n_head <= 0 || s.n_kv <= 0 || s.head_dim <= 0) {
        return stage_err("attention", "shape (n_embd/n_head/n_kv/head_dim) is not populated");
    }
    const int64_t q_rows = static_cast<int64_t>(s.n_head) * s.head_dim * (s.gated_output ? 2 : 1);
    Result r = validate_weight(device, p.q, p.q.device_fmt != QuantFormat::Unknown ? p.q.device_fmt : p.q.source_fmt,
                               q_rows, s.n_embd, "q weight", "attention");
    if (!r.ok()) return r;
    r = validate_weight(device, p.k, p.k.device_fmt != QuantFormat::Unknown ? p.k.device_fmt : p.k.source_fmt,
                        static_cast<int64_t>(s.n_kv) * s.head_dim, s.n_embd, "k weight", "attention");
    if (!r.ok()) return r;
    r = validate_weight(device, p.v, p.v.device_fmt != QuantFormat::Unknown ? p.v.device_fmt : p.v.source_fmt,
                        static_cast<int64_t>(s.n_kv) * s.head_dim, s.n_embd, "v weight", "attention");
    if (!r.ok()) return r;
    r = validate_weight(device, p.o, p.o.device_fmt != QuantFormat::Unknown ? p.o.device_fmt : p.o.source_fmt,
                        s.n_embd, static_cast<int64_t>(s.n_head) * s.head_dim, "o weight", "attention");
    if (!r.ok()) return r;
    if (s.gated_output) p.flags |= kAttentionQHasGate;
    // RoPE sanity: rot_dim must be even and <= head_dim when set.
    if (s.rope.rot_dim > s.head_dim || (s.rope.rot_dim & 1) != 0) {
        return stage_err("attention", "rope.rot_dim must be even and <= head_dim");
    }
    p.backend_tag = static_cast<uint32_t>(q_rows / (s.head_dim * std::max(1, s.n_head)));  // 1 or 2 (gate halves)
    if (s.scale == 0.0f) p.shape.scale = 1.0f / sqrtf(static_cast<float>(s.head_dim));
    return {};
}

Result prepare_ffn(Device& device, FfnPlan& p) {
    if (p.n_embd <= 0 || p.n_ff <= 0) return stage_err("ffn", "n_embd/n_ff not populated");
    const bool ungated = p.gate_up.data == nullptr && p.gate.data == nullptr && p.up.data != nullptr &&
                         vol_activation_ungated_supported(p.act);
    if (ungated) {
        Result r = validate_weight(device, p.up,
                                   p.up.device_fmt != QuantFormat::Unknown ? p.up.device_fmt : p.up.source_fmt,
                                   p.n_ff, p.n_embd, "up weight", "ffn");
        if (!r.ok()) return r;
        p.backend_tag = 2;  // ungated up+down: single-input activation(up)
    } else {
        const bool fused = p.gate_up.data != nullptr && (p.gate.data == nullptr || p.up.data == nullptr);
        if (fused) {
            const QuantFormat fmt = p.gate_up.device_fmt != QuantFormat::Unknown ? p.gate_up.device_fmt
                                                                                 : p.gate_up.source_fmt;
            Result r = validate_weight(device, p.gate_up, fmt, static_cast<int64_t>(2) * p.n_ff, p.n_embd,
                                       "gate_up weight", "ffn");
            if (!r.ok()) return r;
            p.backend_tag = 1;  // fused gate_up layout: gate rows [0,n_ff), up rows [n_ff,2*n_ff)
        } else {
            if (p.gate.data == nullptr || p.up.data == nullptr) {
                return stage_err("ffn", "need gate+up weights, an ungated up weight with an ungated activation, or "
                                        "a fused gate_up weight");
            }
            Result r = validate_weight(device, p.gate,
                                       p.gate.device_fmt != QuantFormat::Unknown ? p.gate.device_fmt
                                                                                 : p.gate.source_fmt,
                                       p.n_ff, p.n_embd, "gate weight", "ffn");
            if (!r.ok()) return r;
            r = validate_weight(device, p.up,
                                p.up.device_fmt != QuantFormat::Unknown ? p.up.device_fmt : p.up.source_fmt,
                                p.n_ff, p.n_embd, "up weight", "ffn");
            if (!r.ok()) return r;
            p.backend_tag = 0;
        }
    }
    Result r = validate_weight(device, p.down,
                               p.down.device_fmt != QuantFormat::Unknown ? p.down.device_fmt : p.down.source_fmt,
                               p.n_embd, p.n_ff, "down weight", "ffn");
    if (!r.ok()) return r;
    if (p.norm_w != nullptr && p.eps <= 0.0f) p.eps = 1e-6f;
    return {};
}

Result prepare_router(Device& device, RouterPlan& p) {
    if (p.n_embd <= 0 || p.n_expert <= 0 || p.top_k <= 0 || p.top_k > p.n_expert) {
        return stage_err("router", "n_embd/n_expert/top_k invalid");
    }
    if ((p.route_flags & ~kRouteBiasSelectionOnly) != 0) {
        return stage_err("router", "unknown route_flags bits");
    }
    return validate_weight(device, p.router,
                           p.router.device_fmt != QuantFormat::Unknown ? p.router.device_fmt
                                                                       : p.router.source_fmt,
                           p.n_expert, p.n_embd, "router weight", "router");
}

Result prepare_shared(Device& device, SharedExpertPlan& s, int n_embd, const char* where) {
    if (!s.gated) {
        if (s.gate.data != nullptr) {
            return stage_err(where, "ungated shared expert must not provide a gate weight");
        }
        if (s.up.data == nullptr || s.down.data == nullptr) {
            return stage_err(where, "ungated shared expert needs up and down weights");
        }
        if (!vol_activation_ungated_supported(s.act)) {
            return refused(std::string("volta ") + where +
                           ": ungated shared expert requires ReLU2/GELU/GELUApprox/SiLU/Identity activation, "
                           "not SwiGLU");
        }
        const int n_ff_sh = static_cast<int>(s.up.rows);
        if (n_ff_sh <= 0) return stage_err(where, "shared expert up.rows must be n_ff");
        Result r = validate_weight(device, s.up,
                                   s.up.device_fmt != QuantFormat::Unknown ? s.up.device_fmt : s.up.source_fmt,
                                   n_ff_sh, n_embd, "shared up", where);
        if (!r.ok()) return r;
        return validate_weight(device, s.down,
                               s.down.device_fmt != QuantFormat::Unknown ? s.down.device_fmt : s.down.source_fmt,
                               n_embd, n_ff_sh, "shared down", where);
    }
    if (s.gate.data == nullptr || s.up.data == nullptr || s.down.data == nullptr) {
        return stage_err(where, "shared expert needs gate, up and down weights");
    }
    const int n_ff_sh = static_cast<int>(s.gate.rows);
    if (n_ff_sh <= 0) return stage_err(where, "shared expert gate.rows must be n_ff");
    Result r = validate_weight(device, s.gate,
                               s.gate.device_fmt != QuantFormat::Unknown ? s.gate.device_fmt : s.gate.source_fmt,
                               n_ff_sh, n_embd, "shared gate", where);
    if (!r.ok()) return r;
    r = validate_weight(device, s.up, s.up.device_fmt != QuantFormat::Unknown ? s.up.device_fmt : s.up.source_fmt,
                        n_ff_sh, n_embd, "shared up", where);
    if (!r.ok()) return r;
    r = validate_weight(device, s.down,
                        s.down.device_fmt != QuantFormat::Unknown ? s.down.device_fmt : s.down.source_fmt, n_embd,
                        n_ff_sh, "shared down", where);
    return r;
}

Result prepare_moe(Device& device, MoePlan& p) {
    if (p.n_embd <= 0 || p.n_ff <= 0 || p.n_expert <= 0 || p.top_k <= 0) {
        return stage_err("moe", "n_embd/n_ff/n_expert/top_k invalid");
    }
    if (p.router.n_embd == 0) p.router.n_embd = p.n_embd;
    if (p.router.n_expert == 0) p.router.n_expert = p.n_expert;
    if (p.router.top_k == 0) p.router.top_k = p.top_k;
    Result r = prepare_router(device, p.router);
    if (!r.ok()) return r;
    if (p.relu2 && p.gelu) return stage_err("moe", "relu2 and gelu activation flags conflict");
    if (p.act == ActivationKind::SwiGLU) {
        if (p.relu2) p.act = ActivationKind::ReLU2;
        else if (p.gelu) p.act = ActivationKind::GELU;
    }
    // Either gated flag false selects ungated experts (up+down). Also infer ungated when no gate/gate_up blob is
    // present, up+down are populated and the activation is an ungated-capable kind (ReLU2/GELU/...); legacy gated
    // plans always carry a gate blob or default SwiGLU and still refuse a missing gate. Synchronise both flags.
    bool ungated = !p.gated || !p.experts.gated;
    if (!ungated && p.experts.gate_up.data == nullptr && p.experts.gate.data == nullptr &&
        p.experts.up.data != nullptr && vol_activation_ungated_supported(p.act)) {
        ungated = true;
    }
    p.gated = !ungated;
    p.experts.gated = !ungated;
    if (ungated && !vol_activation_ungated_supported(p.act)) {
        return refused("volta moe: ungated experts require ReLU2/GELU/GELUApprox/SiLU/Identity activation, "
                       "not SwiGLU");
    }
    if (ungated && p.gate_softcap != 0.0f) {
        return stage_err("moe", "gate_softcap is invalid for ungated experts");
    }
    p.experts.n_embd = p.experts.n_embd > 0 ? p.experts.n_embd : p.n_embd;
    p.experts.n_ff = p.experts.n_ff > 0 ? p.experts.n_ff : p.n_ff;
    p.experts.n_expert = p.experts.n_expert > 0 ? p.experts.n_expert : p.n_expert;
    p.experts.top_k = p.experts.top_k > 0 ? p.experts.top_k : p.top_k;
    if (p.experts.gate_up_fmt == QuantFormat::Unknown && p.experts.gate_up.fmt != QuantFormat::Unknown) {
        p.experts.gate_up_fmt = p.experts.gate_up.fmt;
    }
    if (p.experts.down_fmt == QuantFormat::Unknown && p.experts.down.fmt != QuantFormat::Unknown) {
        p.experts.down_fmt = p.experts.down.fmt;
    }
    // Validate expert blob formats even when the layer is already marked device-resident/host-backed (idempotent).
    auto check_expert_view = [&](const WeightView& v, const char* what, bool required) -> Result {
        if (v.data == nullptr) {
            if (required) return stage_err("moe", std::string("missing ") + what + " expert blob");
            return {};
        }
        if (!vol_format_is_supported(v.fmt)) {
            return refused(std::string("volta moe: ") + what + " format " + quant_format_name(v.fmt) +
                           " is not supported on sm_70/sm_72 (convert/repack the weight)");
        }
        if (v.rows <= 0 || v.cols <= 0) {
            return stage_err("moe", std::string(what) + " expert view has invalid rows/cols");
        }
        Result sr = vol_expert_scale_guard(v, p.experts.flags, what, "volta");
        if (!sr.ok()) return sr;
        return {};
    };
    if (ungated) {
        if (p.experts.gate_up.data != nullptr || p.experts.gate.data != nullptr) {
            return stage_err("moe", "ungated expert layer must not provide gate_up or gate blobs");
        }
        r = check_expert_view(p.experts.up, "up", true);
        if (!r.ok()) return r;
        if (p.experts.up.rows != p.experts.n_ff || p.experts.up.cols != p.experts.n_embd) {
            return stage_err("moe", "ungated up expert blob must be [n_ff x n_embd] per expert");
        }
    } else {
        const bool fused_gu = p.experts.gate_up.data != nullptr &&
                              (p.experts.gate.data == nullptr || p.experts.up.data == nullptr);
        if (fused_gu) {
            r = check_expert_view(p.experts.gate_up, "gate_up", true);
            if (!r.ok()) return r;
            if (p.experts.gate_up.rows != static_cast<int64_t>(2) * p.experts.n_ff ||
                p.experts.gate_up.cols != p.experts.n_embd) {
                return stage_err("moe", "fused gate_up expert blob must be [2*n_ff x n_embd] per expert");
            }
        } else {
            r = check_expert_view(p.experts.gate, "gate", true);
            if (!r.ok()) return r;
            r = check_expert_view(p.experts.up, "up", true);
            if (!r.ok()) return r;
            if ((p.experts.gate.rows != p.experts.n_ff || p.experts.gate.cols != p.experts.n_embd) ||
                (p.experts.up.rows != p.experts.n_ff || p.experts.up.cols != p.experts.n_embd)) {
                return stage_err("moe", "split gate/up expert blobs must be [n_ff x n_embd] per expert");
            }
        }
    }
    r = check_expert_view(p.experts.down, "down", true);
    if (!r.ok()) return r;
    if (p.experts.down.rows != p.experts.n_embd || p.experts.down.cols != p.experts.n_ff) {
        return stage_err("moe", "down expert blob must be [n_embd x n_ff] per expert");
    }
    r = ensure_expert_layer_device(device, p);
    if (!r.ok()) return stage_err("moe", r.message);
    if (p.has_shared) {
        r = prepare_shared(device, p.shared, p.n_embd, "moe");
        if (!r.ok()) return r;
    }
    return {};
}

Result prepare_mixer(Device& device, MixerPlan& p) {
    const MixerShape& s = p.shape;
    if (s.kind == MixerKind::Mamba) {
        if (s.n_embd <= 0 || s.head_dim <= 0 || s.n_head <= 0) {
            return stage_err("mixer", "Mamba shape n_embd/n_head/head_dim not populated");
        }
        if (s.inner_size <= 0 || s.state_size <= 0 || s.group_count <= 0) {
            return stage_err("mixer", "Mamba shape inner_size/state_size/group_count not populated");
        }
        if (s.inner_size != s.n_head * s.head_dim) {
            return stage_err("mixer", "Mamba inner_size must equal n_head * head_dim");
        }
        if (s.n_head % s.group_count != 0) {
            return stage_err("mixer", "Mamba n_head must be divisible by group_count");
        }
        if (s.time_step_rank > 0 && s.time_step_rank != s.n_head) {
            return refused("volta mixer: Mamba-2 requires per-head dt (time_step_rank must equal n_head)");
        }
        if (s.conv_width < 1 || s.conv_width > 8) {
            return refused("volta mixer: Mamba conv_width " + std::to_string(s.conv_width) +
                           " unsupported (portable kernel supports 1..8)");
        }
        if (s.state_size > 256) {
            return refused("volta mixer: Mamba state_size > 256 unsupported by portable kernel");
        }
        if ((p.flags & ~kMixerFlagNoDtClamp) != 0) {
            return refused("volta mixer: unknown Mamba plan flags");
        }
        if (p.dt_bias == nullptr || p.ssm_a == nullptr || p.ssm_d == nullptr) {
            return stage_err("mixer", "Mamba requires dt_bias, ssm_a and ssm_d device vectors");
        }
        if (p.norm_eps <= 0.0f) {
            return stage_err("mixer", "Mamba requires norm_eps > 0");
        }
        const int64_t inner = s.inner_size;
        const int64_t groups = s.group_count;
        const int64_t state = s.state_size;
        const int64_t dt_width = s.n_head;
        const int64_t conv_dim = inner + 2 * groups * state;
        const int64_t in_proj_width = inner + conv_dim + dt_width;
        if (in_proj_width > (1LL << 30) || conv_dim > (1LL << 30)) {
            return stage_err("mixer", "Mamba geometry overflow");
        }
        p.backend_tag = static_cast<uint32_t>(conv_dim);
        Result r = validate_weight(device, p.qkv,
                                   p.qkv.device_fmt != QuantFormat::Unknown ? p.qkv.device_fmt : p.qkv.source_fmt,
                                   in_proj_width, s.n_embd, "ssm_in(in_proj) weight", "mixer");
        if (!r.ok()) return r;
        r = validate_weight(device, p.conv,
                            p.conv.device_fmt != QuantFormat::Unknown ? p.conv.device_fmt : p.conv.source_fmt,
                            conv_dim, s.conv_width, "conv1d weight", "mixer");
        if (!r.ok()) return r;
        r = validate_weight(device, p.out,
                            p.out.device_fmt != QuantFormat::Unknown ? p.out.device_fmt : p.out.source_fmt,
                            s.n_embd, inner, "ssm_out weight", "mixer");
        if (!r.ok()) return r;
        if (p.ssm_norm == nullptr) {
            if (p.norm.data == nullptr) {
                return stage_err("mixer", "Mamba requires ssm_norm or a norm WeightPlan");
            }
            const QuantFormat nfmt = p.norm.device_fmt != QuantFormat::Unknown ? p.norm.device_fmt
                                                                                : p.norm.source_fmt;
            if (nfmt != QuantFormat::F32 && nfmt != QuantFormat::F16 && nfmt != QuantFormat::BF16) {
                return refused("volta mixer: Mamba norm WeightPlan format must be F32/F16/BF16");
            }
            const bool flat_ok = (p.norm.rows == 1 && p.norm.cols == inner) ||
                                 (p.norm.cols == 1 && p.norm.rows == inner);
            if (!flat_ok) {
                return stage_err("mixer", "Mamba norm WeightPlan must be [1 x inner_size] or [inner_size x 1]");
            }
            r = validate_weight(device, p.norm, nfmt, p.norm.rows, p.norm.cols, "ssm norm weight", "mixer");
            if (!r.ok()) return r;
        }
        const int64_t need_state =
            ((static_cast<int64_t>(s.conv_width) - 1) * conv_dim + s.n_head * s.head_dim * state) * 4;
        if (p.state_bytes == 0) {
            p.state_bytes = need_state;
        } else if (p.state_bytes < need_state) {
            return stage_err("mixer", "state_bytes too small (need " + std::to_string(need_state) + ")");
        }
        // Mamba-2 never clamps dt at a time_step_min floor (Cascade 3 has ~19% of dt below 0.001).
        p.flags |= kMixerFlagNoDtClamp;
        return {};
    }
    if (s.kind != MixerKind::Gdn) {
        return refused("volta mixer: only MixerKind::Gdn and MixerKind::Mamba are implemented (got a different "
                       "mixer kind)");
    }
    if (s.n_embd <= 0 || s.head_dim <= 0 || s.n_head <= 0) {
        return stage_err("mixer", "shape n_embd/n_head/head_dim not populated");
    }
    const int head_dim = s.head_dim;
    const int h_v = s.n_head;
    if (s.conv_width != 4) return refused("volta mixer: GDN conv_width must be 4 (got " +
                                          std::to_string(s.conv_width) + ")");
    const int channels = s.inner_size > 0 ? s.inner_size : (2 * h_v + h_v) * head_dim;
    const int h_k = (channels / head_dim - h_v) / 2;
    if (channels % head_dim != 0 || h_k <= 0 || 2 * h_k + h_v != channels / head_dim) {
        return stage_err("mixer", "inner_size must equal (2*h_k + h_v)*head_dim");
    }
    p.backend_tag = static_cast<uint32_t>(channels);
    Result r = validate_weight(device, p.qkv,
                               p.qkv.device_fmt != QuantFormat::Unknown ? p.qkv.device_fmt : p.qkv.source_fmt,
                               channels, s.n_embd, "qkv weight", "mixer");
    if (!r.ok()) return r;
    WeightPlan& z = p.z.data != nullptr ? p.z : p.gate;
    const char* zname = p.z.data != nullptr ? "z weight" : "gate weight";
    if (z.data == nullptr) return stage_err("mixer", "GDN needs a z/gate projection weight");
    r = validate_weight(device, z, z.device_fmt != QuantFormat::Unknown ? z.device_fmt : z.source_fmt,
                        static_cast<int64_t>(h_v) * head_dim, s.n_embd, zname, "mixer");
    if (!r.ok()) return r;
    r = validate_weight(device, p.a, p.a.device_fmt != QuantFormat::Unknown ? p.a.device_fmt : p.a.source_fmt,
                        h_v, s.n_embd, "a(alpha) weight", "mixer");
    if (!r.ok()) return r;
    r = validate_weight(device, p.b, p.b.device_fmt != QuantFormat::Unknown ? p.b.device_fmt : p.b.source_fmt,
                        h_v, s.n_embd, "b(beta) weight", "mixer");
    if (!r.ok()) return r;
    r = validate_weight(device, p.conv,
                        p.conv.device_fmt != QuantFormat::Unknown ? p.conv.device_fmt : p.conv.source_fmt,
                        channels, 4, "conv weight", "mixer");
    if (!r.ok()) return r;
    r = validate_weight(device, p.out, p.out.device_fmt != QuantFormat::Unknown ? p.out.device_fmt : p.out.source_fmt,
                        s.n_embd, static_cast<int64_t>(h_v) * head_dim, "out weight", "mixer");
    if (!r.ok()) return r;
    if (p.norm.data != nullptr) {
        const QuantFormat nfmt = p.norm.device_fmt != QuantFormat::Unknown ? p.norm.device_fmt : p.norm.source_fmt;
        if (nfmt != QuantFormat::F32 && nfmt != QuantFormat::F16 && nfmt != QuantFormat::BF16) {
            return refused("volta mixer: norm WeightPlan format must be F32/F16/BF16 (got " +
                           std::string(quant_format_name(nfmt)) + ")");
        }
        const bool flat_ok = (p.norm.rows == 1 && p.norm.cols == head_dim) ||
                             (p.norm.cols == 1 && p.norm.rows == head_dim);
        if (!flat_ok) {
            return stage_err("mixer", "norm WeightPlan must be [1 x head_dim] or [head_dim x 1]");
        }
        r = validate_weight(device, p.norm, nfmt, p.norm.rows, p.norm.cols, "norm weight", "mixer");
        if (!r.ok()) return r;
    }
    const int64_t state_floats = static_cast<int64_t>(3) * channels + static_cast<int64_t>(head_dim) * h_v * head_dim;
    if (p.state_bytes > 0 && p.state_bytes < state_floats * 4) {
        return stage_err("mixer", "state_bytes too small (need " + std::to_string(state_floats * 4) + ")");
    }
    if (p.state == nullptr && p.state_bytes == 0) {
        // state may be supplied per call in MixerArgs::state; only remember the minimum size in state_bytes.
        p.state_bytes = state_floats * 4;
    }
    if (p.norm_w != nullptr && p.shape.state_size == 0) p.shape.state_size = head_dim;
    if (p.shape.state_size == 0) p.shape.state_size = head_dim;
    return {};
}

Result prepare_head(Device& device, HeadPlan& p) {
    if (p.n_embd <= 0 || p.n_vocab <= 0) return stage_err("head", "n_embd/n_vocab not populated");
    Result r = validate_weight(device, p.weight,
                               p.weight.device_fmt != QuantFormat::Unknown ? p.weight.device_fmt : p.weight.source_fmt,
                               p.n_vocab, p.n_embd, "head weight", "head");
    if (!r.ok()) return r;
    if (p.norm_w != nullptr && p.norm_eps <= 0.0f) p.norm_eps = 1e-6f;
    if (p.logit_scale <= 0.0f) p.logit_scale = 1.0f;
    return {};
}

OpInfo info(bool available, bool capturable, bool deterministic = true) {
    OpInfo i;
    i.version = static_cast<uint16_t>(kStageApiVersion);
    i.available = available;
    i.capturable = capturable;
    i.deterministic = deterministic;
    return i;
}

OpTable make_table() {
    OpTable t;
    t.api_version = kStageApiVersion;

    t.codec.info = info(true, /*capturable=*/false, true);
    t.codec.supports_format = &supports_format;
    t.codec.supports_kv = &supports_kv;
    t.codec.resolve_weight = &resolve_weight;
    t.codec.repack_weight = &repack_weight;
    t.codec.release_weight = &release_weight;
    t.codec.quantize_act = &codec_quantize_act;
    t.codec.dequantize_rows = &codec_dequantize_rows;
    t.codec.kv_encode = &codec_kv_encode;
    t.codec.kv_decode = &codec_kv_decode;

    t.attention.info = info(true, true, true);
    t.attention.decode = &attention_decode_op;
    t.attention.prompt = &attention_prompt_op;
    t.attention.batch = &attention_batch_op;

    t.router.info = info(true, true, true);
    t.router.topk = &router_topk_op;

    t.moe.info = info(true, true, true);
    t.moe.decode = &moe_decode_op;
    t.moe.prompt = &moe_prompt_op;

    t.ffn.info = info(true, true, true);
    t.ffn.decode = &ffn_decode_op;
    t.ffn.prompt = &ffn_prompt_op;

    t.mixer.info = info(true, true, true);
    t.mixer.step = &mixer_step_op;
    t.mixer.chunk = &mixer_chunk_op;

    // PromptOps (whole-layer-loop) is not provided: models drive per-stage Attention/Ffn/Moe/Mixer prompt calls.
    t.prompt.info = info(false, false, false);

    // VerifyOps window kernel is model-specific; the generic per-row Attention/Moe/Ffn prompt ops with tree_mask
    // support are only partially available in this generic backend. Leave unavailable until T5 model extension.
    t.verify.info = info(false, false, false);

    t.head.info = info(true, true, true);
    t.head.logits = &head_logits_op;
    t.head.logits_and_sample = nullptr;

    t.sample.info = info(true, true, true);
    t.sample.draw = &sample_draw_op;

    // Drafter (MTP/DFlash2/DSpark) is model-specific: extension seam for T5/T6.
    t.drafter.info = info(false, false, false);

    t.cpu.info = info(true, /*capturable=*/false, true);
    t.cpu.decode = &cpu_expert_decode_op;
    t.cpu.prompt = &cpu_expert_prompt_op;

    // Vision runs on CPU in the initial old-GPU release; GPU vision tower is an optional extension.
    t.vision.info = info(false, false, false);

    // Always installed: model extensions (T5) register entries at plan/startup time through ext_volta.hpp;
    // unknown arch/version returns null so models use the generic stage ops. Mirrors ext_ampere.hpp/ext_turing.hpp.
    t.extension = &extension_lookup;
    return t;
}

const OpTable& table() {
    static const OpTable t = make_table();
    return t;
}

bool supports_device(const DeviceCaps& caps) {
    if (caps.kind != BackendKind::Cuda) return false;
    // Family is Volta sm_70 (V100) and sm_72 (Xavier) only: sm_71 and every other family are refused here
    // (Pascal/Turing/Ampere have their own backends; Ada/Blackwell are not targets, D1/D3).
    return caps.cc_major == 7 && (caps.cc_minor == 0 || caps.cc_minor == 2);
}

Result open_device(Device& device) {
    if (!supports_device(device.caps())) {
        return refused("volta backend supports CUDA cc 7.0 / 7.2 only, got " + caps_summary(device.caps()));
    }
    VoltaDeviceState* st = new VoltaDeviceState();
    st->cc = device.caps().cc_major * 10 + device.caps().cc_minor;
    st->sms = device.caps().sms;
    st->max_smem_optin = device.caps().max_smem_optin;
    st->warm_done = false;
    device.set_state(st);
    return {};
}

void close_device(Device& device) {
    VoltaDeviceState* st = device_state(device);
    if (st == nullptr) return;
    release_device_allocations(device, st);
    delete st;
    device.set_state(nullptr);
}

Result prepare(Device& device, StagePlan& plan, Stream stream) {
    (void)stream;
    VoltaDeviceState* st = device_state(device);
    if (st == nullptr) return error("volta prepare: device has no Volta state (open_device not called)");
    if (plan.attention != nullptr) {
        Result r = prepare_attention(device, *plan.attention);
        if (!r.ok()) return r;
    }
    if (plan.router != nullptr) {
        Result r = prepare_router(device, *plan.router);
        if (!r.ok()) return r;
    }
    if (plan.moe != nullptr) {
        Result r = prepare_moe(device, *plan.moe);
        if (!r.ok()) return r;
    }
    if (plan.ffn != nullptr) {
        Result r = prepare_ffn(device, *plan.ffn);
        if (!r.ok()) return r;
    }
    if (plan.mixer != nullptr) {
        Result r = prepare_mixer(device, *plan.mixer);
        if (!r.ok()) return r;
    }
    if (plan.head != nullptr) {
        Result r = prepare_head(device, *plan.head);
        if (!r.ok()) return r;
    }
    if (plan.prompt != nullptr || plan.verify != nullptr || plan.drafter != nullptr || plan.vision != nullptr) {
        return refused("volta prepare: a stage plan was populated for an op group this backend leaves unavailable");
    }
    if (!st->warm_done) {
        Result r = warm_kernels(device);
        if (!r.ok()) return r;
        st->warm_done = true;
    }
    return {};
}

}  // namespace

const Backend& make_backend() {
    static const Backend backend{BackendKind::Cuda,
                                 "cuda-volta",
                                 kBackendApiVersion,
                                 &table(),
                                 &supports_device,
                                 &open_device,
                                 &close_device,
                                 &prepare};
    return backend;
}

}  // namespace basalt::backend::arch::volta
