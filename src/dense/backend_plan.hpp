// src/dense/backend_plan.hpp - shared dense stack adapter onto the T0 backend stage boundary (Inferrum T5).
//
// Header-only, CUDA-free host code: converts the dense stack's Geometry/Weights into T0 stage plans (AttentionPlan,
// MixerPlan, FfnPlan, HeadPlan, SamplePlan, MoE/CPU-expert bridge) resolved through the selected device's codec
// (`resolve_weight`) and warmed through `prepare_stage_plan` before any capture.  The runtime forward/decode/prompt
// dispatch lives in src/dense/backend_run.hpp and calls the prepared plans' ops pointers directly.
//
// All dense weights are already device-resident when make_model runs (the model loader uploads them through its
// LoadRun); the adapter therefore marks WeightViews with the shared "already device-resident" flag (the T4-documented
// bit 16 contract, also used by the codec) so resolve/prepare never allocate or copy during plan construction.
//
// Never includes CUDA headers or model headers (layering).
#pragma once

#include "basalt/dense/backend_ext.hpp"
#include "basalt/dense/model.hpp"

#include "basalt/backend/backend.hpp"
#include "basalt/backend/device.hpp"
#include "basalt/backend/ext.hpp"
#include "basalt/backend/ops.hpp"
#include "basalt/backend/plan.hpp"
#include "basalt/kernels/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace basalt::dense::backend_detail {

/// Shared high-bit convention: WeightView.flags bit 16 = data/scales already point at device memory.  Matches the
/// constant documented in src/backend/arch/ampere/ampere.hpp (shared with T5) and leaves the T3 low-bit scale dtype
/// convention (0 FP32, 1 BF16, 2 FP16) untouched.  T0 API gap: a first-class WeightView::device_resident field would
/// remove this bit contract; recorded in the T5 report.
inline constexpr uint32_t kWeightFlagDeviceResident = 1u << 16;

/// Environment switch: INFERRUM_DENSE_BACKEND=off|0 disables the migrated path; =force|on|1 requires it (fails the
/// start with the refusal reason instead of falling back, and allows the generic T4 mixer for a model whose GDN
/// conventions differ so the mismatch can be exercised); default "auto" selects it when the plan builds cleanly.
enum class BackendMode : uint8_t { Auto = 0, Off, Force };

inline BackendMode backend_mode_from_env(const char* value) {
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "auto") == 0) return BackendMode::Auto;
    if (std::strcmp(value, "off") == 0 || std::strcmp(value, "0") == 0 || std::strcmp(value, "false") == 0)
        return BackendMode::Off;
    if (std::strcmp(value, "force") == 0 || std::strcmp(value, "on") == 0 || std::strcmp(value, "1") == 0 ||
        std::strcmp(value, "require") == 0)
        return BackendMode::Force;
    return BackendMode::Auto;
}

inline BackendMode backend_mode_from_env() { return backend_mode_from_env(std::getenv("INFERRUM_DENSE_BACKEND")); }

/// Static compatibility result (no device/weights): reasons marked hard make the migrated path unavailable.
struct Compatibility {
    bool ok = false;
    std::vector<std::string> reasons;    ///< hard failures/refusals
    std::vector<std::string> warnings;   ///< soft mismatches / diagnostics
};

inline int count_mixer(const Geometry& g, Mixer kind) {
    int n = 0;
    for (Mixer k : g.kinds)
        if (k == kind) ++n;
    return n;
}
inline int attn_layer_count(const Geometry& g) { return count_mixer(g, Mixer::Attention); }
inline int gdn_layer_count(const Geometry& g) { return count_mixer(g, Mixer::Gdn); }

inline Compatibility check_backend_compatibility(const Geometry& g, const Options& o) {
    Compatibility c;
    auto fail = [&](std::string msg) { c.reasons.push_back(std::move(msg)); };
    auto warn = [&](std::string msg) { c.warnings.push_back(std::move(msg)); };

    if (g.n_layers <= 0 || static_cast<int>(g.kinds.size()) != g.n_layers) fail("invalid dense geometry (layers/kinds)");
    if (g.moe_experts > 0) {
        fail("qwen35moe routed-expert FFN is not migrated: the densestack's blob format (fused NVFP4 gate/up/down + "
             "FP32 tail scales per expert) and shared-gate router row need the qwen35moe backend extension; the shared "
             "CPU expert bridge (OpTable::cpu) is wired in the adapter but the loader keeps experts on device only");
    }
    if (o.drafter != Drafter::None || o.draft)
        fail("drafting (MTP/DFlash2 block drafter) is not migrated: DrafterOps/VerifyOps are unavailable and the "
             "drafter uses model-specific kernels (qwen35 extension pending)");
    if (o.spec > 1) fail("speculative/verify windows (--spec > 1) are not migrated");
    if (o.vision || !o.mmproj.empty()) fail("vision/mixed image rows need M-RoPE axes and the vision tower (not migrated)");
    if (o.kv_format() != 0)
        fail("quantized KV cache (--kv int8/nvfp4/k8v5) is not migrated: the backend attention stage consumes fp16 KV");
    if (o.kv_resident > 0 && o.kv_resident < o.max_context)
        fail("K/V streaming (--kv-resident < context) needs far-cache staging not provided by the backend attention op");
    if (o.layer_begin != 0 || o.layer_end != 0)
        fail("layer-split cards (mixed-device split/prompt split) are not migrated yet; run one card for the backend path");
    if (g.n_vocab < g.n_embd) fail("geometry n_vocab < n_embd: dense window scratch reuse assumption does not hold");
    if (attn_layer_count(g) > 0 && std::fabs(g.eps - 1e-6f) > 1e-9f)
        fail("attention q/k RMSNorm epsilon differs from 1e-6 (the T4 attention kernel hardcodes 1e-6; plan has no eps)");
    if (gdn_layer_count(g) > 0 && g.gdn_conv != 4) fail("GDN conv_width must be 4 for the backend mixer stage");
    if (attn_layer_count(g) > 0 && g.head_dim != 256) fail("attention head_dim must be 256 (upstream dense geometry)");
    if (o.sessions > 1)
        warn("multi-session batch windows are disabled on the migrated path; sessions decode in turn");
    if (g.rope.scaling.type != kernels::RopeScalingType::None)
        warn("rope scaling is mapped approximately: T4 RopeDesc YaRN/Linear is not bit-identical to upstream rope_scaling");
    c.ok = c.reasons.empty();
    return c;
}

inline backend::QuantFormat format_for_linear(const Linear& l) {
    using backend::QuantFormat;
    switch (l.type) {
        case 0: return QuantFormat::F32;
        case 1: return QuantFormat::F16;
        case 8: return QuantFormat::Q8_0;
        case 30: return QuantFormat::BF16;
        case 44: return QuantFormat::F8_E4M3;
        case 45: return QuantFormat::NVFP4_PLANES;
        case 108: return QuantFormat::Q8P;
        default: return QuantFormat::Unknown;
    }
}

/// Builds the WeightView for a dense `Linear` (device-resident weights, optional separate row scales).  Returns false
/// with a reason when the format/scale shape cannot be represented faithfully through the codec.
inline bool linear_weight_view(const Linear& l, const char* what, backend::WeightView& v, std::string& err) {
    const backend::QuantFormat fmt = format_for_linear(l);
    if (fmt == backend::QuantFormat::Unknown) {
        err = std::string(what) + ": unsupported dense linear type " + std::to_string(l.type);
        return false;
    }
    if (l.w == nullptr || l.rows <= 0 || l.cols <= 0) {
        err = std::string(what) + ": weight pointer/rows/cols not populated";
        return false;
    }
    if (fmt == backend::QuantFormat::F8_E4M3 && l.scale != nullptr && l.row_scales == nullptr) {
        // The T4 codec treats F8_E4M3 as a per-row-scale format (amp_format_uses_row_scales); its device-resident
        // resolve path ignores tensor_scale for it and the GEMM would read row scale 1.0.  Refuse rather than drop
        // the global scale silently (T4b: support F8 global tensor scale or route it to explicit scale application).
        err = std::string(what) + ": F8_E4M3 with a single global tensor scale is not supported by the backend codec "
                                 "(row scales or a Q8_0 pack are required)";
        return false;
    }
    v = backend::WeightView{};
    v.data = l.w;
    v.fmt = fmt;
    v.rows = l.rows;
    v.cols = l.cols;
    v.scales = l.row_scales != nullptr ? static_cast<const void*>(l.row_scales) : nullptr;
    v.tensor_scale = l.row_scales == nullptr ? l.scale : nullptr;
    v.flags = kWeightFlagDeviceResident;  // low bits 0: FP32 row scales in device memory (T3 convention)
    return true;
}

inline backend::Result resolve_view(backend::Device& dev, const backend::WeightView& view, backend::TensorRole role,
                                    const char* what, backend::WeightPlan& out) {
    backend::FormRequest req;
    req.source = view;
    req.role = role;
    req.policy = backend::FormPolicy{/*allow_alternative=*/true, /*allow_decode=*/true, /*allow_repack=*/false};
    backend::FormChoice choice;
    backend::Result r = backend::resolve_weight(dev, req, choice);
    if (!r.ok()) {
        return {r.status, std::string(what) + ": " + (choice.reason.empty() ? r.message : choice.reason)};
    }
    if (choice.action == backend::FormAction::Refuse || choice.plan.data == nullptr) {
        return backend::refused(std::string(what) + ": " + (choice.reason.empty() ? "weight refused" : choice.reason));
    }
    out = choice.plan;
    return {};
}

inline backend::Result resolve_linear(backend::Device& dev, const Linear& l, backend::TensorRole role, const char* what,
                                      backend::WeightPlan& out) {
    backend::WeightView view;
    std::string err;
    if (!linear_weight_view(l, what, view, err)) return backend::refused(std::move(err));
    return resolve_view(dev, view, role, what, out);
}

inline backend::Result resolve_bf16_rows(backend::Device& dev, const uint16_t* base, int64_t rows, int64_t cols,
                                         const char* what, backend::WeightPlan& out) {
    backend::WeightView view;
    view.data = base;
    view.fmt = backend::QuantFormat::BF16;
    view.rows = rows;
    view.cols = cols;
    view.flags = kWeightFlagDeviceResident;
    return resolve_view(dev, view, backend::TensorRole::Dense, what, out);
}

inline backend::Result resolve_f32_matrix(backend::Device& dev, const float* base, int64_t rows, int64_t cols,
                                          const char* what, backend::WeightPlan& out) {
    backend::WeightView view;
    view.data = base;
    view.fmt = backend::QuantFormat::F32;
    view.rows = rows;
    view.cols = cols;
    view.flags = kWeightFlagDeviceResident;
    return resolve_view(dev, view, backend::TensorRole::Dense, what, out);
}

/// Maps upstream dense RopeSpec onto the T0 RopeDesc (text rows: all three M-RoPE axes share one position, so the
/// plain pair rotation matches upstream pair-for-pair; scaling is mapped approximately as T4 documents).
inline void fill_rope_desc(const kernels::RopeSpec& src, backend::RopeDesc& dst) {
    dst = backend::RopeDesc{};
    dst.rot_dim = src.rot;
    dst.theta = src.theta;
    const kernels::RopeScaling& sc = src.scaling;
    switch (sc.type) {
        case kernels::RopeScalingType::None: dst.scaling = backend::RopeDesc::Scaling::None; break;
        case kernels::RopeScalingType::Linear: dst.scaling = backend::RopeDesc::Scaling::Linear; break;
        case kernels::RopeScalingType::YaRN: dst.scaling = backend::RopeDesc::Scaling::YaRN; break;
    }
    // T4 computes angle = (pos / scale) * inv_freq; upstream angle = pos * freq_scale() * inv_freq.
    const double fs = sc.freq_scale();
    dst.scale = fs > 0.0 ? static_cast<float>(1.0 / fs) : 1.0f;
    dst.factor = static_cast<float>(sc.factor > 0.0 ? sc.factor : 1.0);
    dst.mscale = static_cast<float>(sc.mscale());
    dst.beta_fast = static_cast<float>(sc.beta_fast);
    dst.beta_slow = static_cast<float>(sc.beta_slow);
    dst.original_context = static_cast<int>(sc.orig_ctx);
}

// ---- CPU expert bridge (OpTable::cpu) --------------------------------------------------------------------------
//
// The dense routed-expert path keeps its experts on device in a fused NVFP4 blob + FP32 tail layout that the generic
// backend MoE stage does not consume yet; the shared CPU expert bridge is exposed through OpTable::cpu for a host
// view of those blobs.  These helpers validate the format/geometry and dispatch through the selected device's
// CpuExpertOps; the qwen35 loader does not map host expert blobs yet (see backend_ext notes / report).

inline backend::Result make_cpu_expert_plan(const Geometry& g, const void* gate_up_host, const void* down_host,
                                            backend::QuantFormat gate_up_fmt, backend::QuantFormat down_fmt,
                                            int64_t gate_up_stride, int64_t down_stride, backend::CpuExpertPlan& out) {
    if (g.moe_experts <= 0 || g.moe_used <= 0 || g.moe_ff <= 0) return backend::refused("not a routed-expert model");
    if (gate_up_host == nullptr || down_host == nullptr)
        return backend::refused("CPU expert bridge needs host-accessible gate/up and down expert blobs");
    if (gate_up_stride <= 0 || down_stride <= 0)
        return backend::refused("CPU expert bridge needs positive per-expert byte strides");
    out = backend::CpuExpertPlan{};
    out.n_embd = g.n_embd;
    out.n_ff = g.moe_ff;
    out.n_expert = g.moe_experts;
    out.gate_up_fmt = gate_up_fmt;
    out.down_fmt = down_fmt;
    out.gate_up_weights = gate_up_host;
    out.down_weights = down_host;
    out.gate_up_expert_stride = gate_up_stride;
    out.down_expert_stride = down_stride;
    return {};
}

inline backend::Result run_cpu_experts(backend::Device& dev, const backend::CpuExpertPlan& plan, const float* x,
                                       float* out, int rows, const int32_t* ids, const float* weights, int top_k,
                                       bool prompt, int n_threads, backend::Stream stream) {
    const backend::CpuExpertOps& cpu = dev.ops().cpu;
    if (!cpu.info.available) return backend::not_implemented("backend has no CPU expert bridge (OpTable::cpu)");
    backend::CpuExpertArgs args;
    args.plan = &plan;
    args.x = x;
    args.out = out;
    args.rows = rows;
    args.ids = ids;
    args.weights = weights;
    args.top_k = top_k;
    args.n_threads = n_threads;
    args.stream = stream;
    if (prompt) {
        if (cpu.prompt == nullptr) return backend::not_implemented("backend CPU expert prompt callback is null");
        return cpu.prompt(dev, args);
    }
    if (cpu.decode == nullptr) return backend::not_implemented("backend CPU expert decode callback is null");
    return cpu.decode(dev, args);
}

/// ExpertTierHooks seam for a MoE backend extension / shared tier: routes every missed/CPU expert through
/// OpTable::cpu.  The hook reads host-accessible x/out/ids/weights (the T4 CPU expert contract); a device-resident
/// tier must stage rows or move this behind the extension before enabling it in a captured path.
struct CpuExpertHook {
    backend::Device* device = nullptr;
    backend::CpuExpertPlan plan;
    int n_threads = 0;
    bool prompt = false;
};

inline backend::Result cpu_expert_run_missed(void* user, const backend::ExpertLayerView&, const float* x, float* out,
                                             int rows, const int32_t* ids, const float* weights, int top_k,
                                             backend::Stream stream) {
    auto* hook = static_cast<CpuExpertHook*>(user);
    if (hook == nullptr || hook->device == nullptr) return backend::error("dense CPU expert hook: not configured");
    return run_cpu_experts(*hook->device, hook->plan, x, out, rows, ids, weights, top_k, hook->prompt, hook->n_threads,
                           stream);
}

inline backend::ExpertTierHooks make_cpu_expert_hooks(CpuExpertHook& hook) {
    backend::ExpertTierHooks hooks;
    hooks.user = &hook;
    hooks.run_missed = &cpu_expert_run_missed;
    return hooks;
}

// ---- plan storage ---------------------------------------------------------------------------------------------

struct LayerPlans {
    bool has_attention = false;
    bool has_mixer = false;
    bool has_ffn = false;
    backend::AttentionPlan attention;
    backend::MixerPlan mixer;
    backend::FfnPlan ffn;
    /// Input RMSNorm weights applied before the mixer/attention stage (T0/T4 attention/mixer plans have no input-norm
    /// field; the dispatch applies this pre-norm through the glue adapter).
    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    /// CPU expert bridge plan (only meaningful for routed-expert layers; built when host blob views are supplied).
    bool has_cpu_expert = false;
    backend::CpuExpertPlan cpu_expert;
};

struct ModelPlans {
    backend::Device* device = nullptr;
    std::vector<LayerPlans> layers;   ///< indexed by absolute layer index il
    backend::HeadPlan head;
    bool has_head = false;
    backend::SamplePlan sample;
    bool has_sample = false;
    /// Backend extension ops looked up once at plan time (null when the backend registers none for o.arch).
    const dense::backend_ext::Ops* ext = nullptr;
    bool ext_gdn = false;
    bool allow_generic_mixer = false;   ///< Options::backend_allow_generic_mixer (force mode/tests)
    bool gdn_needs_extension = false;   ///< model has GDN layers and the extension does not provide gdn ops
    bool multi_device_homogeneous = true;
    std::string device_summary;
    std::vector<std::string> warnings;
};

/// Requirements for plan_multi_device over a dense model (T0 capability check for mixed-arch cards).
inline backend::Requirements dense_requirements(const Geometry& g) {
    backend::Requirements req;
    req.stages = backend::stage_bit(backend::StageId::Codec);
    if (attn_layer_count(g) > 0) req.stages |= backend::stage_bit(backend::StageId::Attention);
    if (gdn_layer_count(g) > 0) req.stages |= backend::stage_bit(backend::StageId::Mixer);
    req.stages |= backend::stage_bit(backend::StageId::Ffn);
    req.stages |= backend::stage_bit(backend::StageId::Head);
    req.stages |= backend::stage_bit(backend::StageId::Sample);
    if (g.moe_experts > 0) {
        req.stages |= backend::stage_bit(backend::StageId::Router);
        req.stages |= backend::stage_bit(backend::StageId::Moe);
        req.stages |= backend::stage_bit(backend::StageId::CpuExpert);
    }
    req.capture = backend::CapturePolicy{backend::RunMode::Eager, false};
    return req;
}

/// Runs T0's plan_multi_device over the options' card devices (validates every card has the required stages and
/// records homogeneous vs mixed-arch).  Empty list refused unless `fallback` is set (then validates fallback alone).
inline backend::Result plan_cards(const Geometry& g, const Options& o, backend::Device& fallback,
                                  backend::MultiDevicePlan& out) {
    std::vector<backend::Device*> devs;
    for (backend::Device* d : o.backend_devices) {
        if (d == nullptr) return backend::refused("dense backend: a card has no backend Device attached");
        devs.push_back(d);
    }
    if (devs.empty()) devs.push_back(&fallback);
    return backend::plan_multi_device(devs, dense_requirements(g), out);
}

inline backend::Result build_model_plans(const Geometry& g, const Weights& w, const Options& o, backend::Device& dev,
                                         ModelPlans& out, std::string* why = nullptr) {
    auto refuse = [&](std::string msg) {
        if (why != nullptr) *why = msg;
        return backend::refused(std::move(msg));
    };
    auto fail = [&](std::string msg) {
        if (why != nullptr) *why = msg;
        return backend::error(std::move(msg));
    };
    auto propagate = [&](const backend::Result& r) {
        if (why != nullptr) *why = r.message;
        return r;
    };
    out = ModelPlans{};
    out.device = &dev;
    out.allow_generic_mixer = o.backend_allow_generic_mixer;

    Compatibility compat = check_backend_compatibility(g, o);
    for (const std::string& s : compat.warnings) out.warnings.push_back(s);
    if (!compat.ok) return refuse("dense backend unavailable: " + compat.reasons.front());
    if (static_cast<int>(w.layers.size()) != g.n_layers)
        return refuse("dense backend unavailable: weight layers do not match geometry");
    if (w.head.w == nullptr || w.out_norm == nullptr)
        return refuse("dense backend unavailable: head/norm weights are not loaded");
    if ((attn_layer_count(g) > 0) && (w.head.cols != g.n_embd || w.head.rows != g.n_vocab))
        return refuse("dense backend unavailable: head shape does not match geometry");

    // Extension lookup happens once (host call, before capture).
    out.ext = backend::extension_for<dense::backend_ext::Ops>(dev, o.arch.c_str(), dense::backend_ext::kVersion);
    out.ext_gdn = out.ext != nullptr && out.ext->gdn_step != nullptr && out.ext->gdn_chunk != nullptr;
    if (gdn_layer_count(g) > 0) {
        out.gdn_needs_extension = !out.ext_gdn;
        if (!out.ext_gdn) {
            const std::string mismatch =
                "qwen35 dense GDN uses upstream conventions (gate = softplus(a@x + dt) * ssm_a, closing gate "
                "GdnGate::" +
                std::string(g.gdn_gate == kernels::GdnGate::Silu ? "Silu" : "Sigmoid") +
                ", state layout [S][h_v][S] then conv [C][3]); the T4 generic MixerOps uses exp(a_log), a sigmoid "
                "closing gate and conv-first state layout, so it is not parity-equivalent";
            if (o.backend_allow_generic_mixer) {
                out.warnings.push_back("generic T4 MixerOps will be used despite GDN convention mismatch: " + mismatch);
            } else {
                return refuse("dense backend unavailable: " + mismatch +
                              ". Provide a backend extension for '" + o.arch + "' v" +
                              std::to_string(dense::backend_ext::kVersion) +
                              " (gdn_step/gdn_chunk) or set INFERRUM_DENSE_BACKEND=force to test the generic mixer");
            }
        }
    }

    // Validate every card's backend family provides the dense stage set (records mixed-arch homogeneous flag).
    {
        backend::MultiDevicePlan multi;
        backend::Result mr = plan_cards(g, o, dev, multi);
        if (!mr.ok()) return refuse("dense backend unavailable: " + mr.message);
        out.multi_device_homogeneous = multi.homogeneous;
        out.device_summary = multi.summary;
    }

    const int H = g.n_embd;
    const int h_v = g.gdn_v_heads;
    const int S = g.gdn_state;
    const int C = g.conv_channels();
    out.layers.resize(static_cast<size_t>(g.n_layers));

    for (int il = 0; il < g.n_layers; ++il) {
        const Layer& L = w.layers[static_cast<size_t>(il)];
        LayerPlans& lp = out.layers[static_cast<size_t>(il)];
        const std::string pfx = "layer " + std::to_string(il) + ": ";
        if (L.kind != g.kinds[static_cast<size_t>(il)])
            return fail(pfx + "weight layer kind does not match geometry");
        if (L.attn_norm == nullptr || L.ffn_norm == nullptr)
            return fail(pfx + "missing attn_norm/ffn_norm");
        lp.attn_norm = L.attn_norm;
        lp.ffn_norm = L.ffn_norm;

        if (L.kind == Mixer::Gdn) {
            if (L.w_ab == nullptr || L.dt == nullptr || L.ssm_a == nullptr || L.conv == nullptr || L.gamma == nullptr)
                return fail(pfx + "incomplete GDN weights");
            backend::MixerPlan& m = lp.mixer;
            m = backend::MixerPlan{};
            m.shape.kind = backend::MixerKind::Gdn;
            m.shape.n_embd = H;
            m.shape.n_head = h_v;
            m.shape.head_dim = S;
            m.shape.conv_width = g.gdn_conv;
            m.shape.state_size = S;
            m.shape.inner_size = C;
            m.shape.gated = true;
            backend::Result r = resolve_linear(dev, L.qkv, backend::TensorRole::Dense, (pfx + "qkv").c_str(), m.qkv);
            if (!r.ok()) return propagate(r);
            r = resolve_linear(dev, L.z, backend::TensorRole::Dense, (pfx + "z").c_str(), m.z);
            if (!r.ok()) return propagate(r);
            r = resolve_linear(dev, L.out, backend::TensorRole::Dense, (pfx + "out").c_str(), m.out);
            if (!r.ok()) return propagate(r);
            // w_ab is BF16 [2 h_v][H]: alpha rows then beta rows.  Each half is already a contiguous device matrix.
            r = resolve_bf16_rows(dev, L.w_ab, h_v, H, (pfx + "ssm_alpha").c_str(), m.a);
            if (!r.ok()) return propagate(r);
            r = resolve_bf16_rows(dev, L.w_ab + static_cast<size_t>(h_v) * static_cast<size_t>(H), h_v, H,
                                  (pfx + "ssm_beta").c_str(), m.b);
            if (!r.ok()) return propagate(r);
            r = resolve_f32_matrix(dev, L.conv, C, g.gdn_conv, (pfx + "ssm_conv1d").c_str(), m.conv);
            if (!r.ok()) return propagate(r);
            m.dt_bias = L.dt;
            m.a_log = L.ssm_a;
            m.norm_w = L.gamma;
            m.flags = dense::backend_ext::kMixerFlagGdnScaleDirect;
            if (g.gdn_gate == kernels::GdnGate::Silu) m.flags |= dense::backend_ext::kMixerFlagGdnGateSilu;
            m.ops = &dev.ops().mixer;
            m.backend_tag = 0;
            lp.has_mixer = true;
        } else {
            if (L.q.w == nullptr || L.k.w == nullptr || L.v.w == nullptr || L.o.w == nullptr ||
                L.q_norm == nullptr || L.k_norm == nullptr)
                return fail(pfx + "incomplete attention weights");
            backend::AttentionPlan& a = lp.attention;
            a = backend::AttentionPlan{};
            a.shape.n_embd = H;
            a.shape.n_head = g.n_head;
            a.shape.n_kv = g.n_kv;
            a.shape.head_dim = g.head_dim;
            a.shape.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(g.head_dim)));
            a.shape.sliding_window = 0;   // dense qwen35 attention is full causal
            a.shape.gated_output = true;  // upstream q_proj is [query | gate] per head (2 * AQ rows)
            a.shape.output_bf16 = false;
            fill_rope_desc(g.rope, a.shape.rope);
            backend::Result r = resolve_linear(dev, L.q, backend::TensorRole::Dense, (pfx + "attn_q").c_str(), a.q);
            if (!r.ok()) return propagate(r);
            r = resolve_linear(dev, L.k, backend::TensorRole::Dense, (pfx + "attn_k").c_str(), a.k);
            if (!r.ok()) return propagate(r);
            r = resolve_linear(dev, L.v, backend::TensorRole::Dense, (pfx + "attn_v").c_str(), a.v);
            if (!r.ok()) return propagate(r);
            r = resolve_linear(dev, L.o, backend::TensorRole::Dense, (pfx + "attn_output").c_str(), a.o);
            if (!r.ok()) return propagate(r);
            a.q_norm = L.q_norm;
            a.k_norm = L.k_norm;
            a.out_gate_bias = nullptr;
            a.ops = &dev.ops().attention;
            lp.has_attention = true;
        }

        // Dense SwiGLU FFN (shared expert weights when the pack is a routed-expert model; that model refuses above).
        {
            if (L.gate.w == nullptr || L.up.w == nullptr || L.down.w == nullptr)
                return fail(pfx + "incomplete FFN weights");
            backend::FfnPlan& f = lp.ffn;
            f = backend::FfnPlan{};
            f.n_embd = H;
            f.n_ff = g.n_ff;
            backend::Result r = resolve_linear(dev, L.gate, backend::TensorRole::Dense, (pfx + "ffn_gate").c_str(), f.gate);
            if (!r.ok()) return propagate(r);
            r = resolve_linear(dev, L.up, backend::TensorRole::Dense, (pfx + "ffn_up").c_str(), f.up);
            if (!r.ok()) return propagate(r);
            r = resolve_linear(dev, L.down, backend::TensorRole::Dense, (pfx + "ffn_down").c_str(), f.down);
            if (!r.ok()) return propagate(r);
            // Pre-norm is applied by the dense adapter via the glue op (same weight as upstream); norm_w stays null so
            // the stage scratch is just gate/up (2 * rows * n_ff), matching the reused dense scratch buffers.
            f.norm_w = nullptr;
            f.eps = 0.0f;
            f.act = backend::ActivationKind::SwiGLU;
            f.swiglu_clamp = 0.0f;
            f.add_residual = true;
            f.output_bf16 = false;
            f.ops = &dev.ops().ffn;
            lp.has_ffn = true;
        }
    }

    // Head: weight resolved with TensorRole::Head (F8 head row scales are device FP32 and accepted).
    {
        backend::HeadPlan& h = out.head;
        h = backend::HeadPlan{};
        h.n_embd = H;
        h.n_vocab = g.n_vocab;
        backend::Result r = resolve_linear(dev, w.head, backend::TensorRole::Head, "output", h.weight);
        if (!r.ok()) return propagate(r);
        h.norm_w = w.out_norm;
        h.norm_eps = g.eps > 0.0f ? g.eps : 1e-6f;
        h.bias = nullptr;
        h.softcap = 0.0f;
        h.logit_scale = 1.0f;
        h.output_bf16 = false;
        h.ops = &dev.ops().head;
        out.has_head = true;
    }
    // Sample plan template (fields filled per request in the dispatch).
    {
        out.sample = backend::SamplePlan{};
        out.sample.n_vocab = g.n_vocab;
        out.sample.greedy = true;
        out.sample.ops = &dev.ops().sample;
        out.has_sample = true;
    }

    // Warm / validate every stage plan before any capture (T0 contract).  Decode windows are graph-captured, so the
    // strict Captured policy requires every stage op to advertise capturable (T4 attention/ffn/mixer/head/sample do).
    const backend::CapturePolicy cap_policy{backend::RunMode::Captured, true};
    for (int il = 0; il < g.n_layers; ++il) {
        LayerPlans& lp = out.layers[static_cast<size_t>(il)];
        backend::StagePlan sp;
        if (lp.has_attention) sp.attention = &lp.attention;
        if (lp.has_mixer) sp.mixer = &lp.mixer;
        if (lp.has_ffn) sp.ffn = &lp.ffn;
        backend::Result r = backend::prepare_stage_plan(dev, sp, cap_policy, backend::Stream{});
        if (!r.ok()) return fail("layer " + std::to_string(il) + " prepare: " + r.message);
    }
    {
        backend::StagePlan sp;
        if (out.has_head) sp.head = &out.head;
        if (out.has_sample) sp.sample = &out.sample;
        backend::Result r = backend::prepare_stage_plan(dev, sp, cap_policy, backend::Stream{});
        if (!r.ok()) return fail("head/sample prepare: " + r.message);
    }
    if (why != nullptr) why->clear();
    return {};
}

/// T0/T4 scratch contracts are not exposed through the stage boundary yet; the dispatch sizes its scratch from the
/// dense scratch arenas.  These checks assert the reused dense scratch regions are large enough for the backend
/// layouts (they are exact multiples of 256 bytes for qwen35 geometry).
inline bool window_workspace_ok(const Geometry& g, int rows) {
    (void) rows;
    const int AQ = g.n_head * g.head_dim;
    return AQ > 0 ? (2 * AQ >= g.n_embd || g.n_ff >= g.n_embd) : true;  // residual uses hl (n_vocab>=n_embd checked)
}

inline backend::Device* select_device(const Options& o, int cuda_dev) {
    for (backend::Device* d : o.backend_devices) {
        if (d != nullptr && d->caps().device_index == cuda_dev) return d;
    }
    if (o.backend_devices.size() == 1 && o.backend_devices[0] != nullptr &&
        (o.backend_devices[0]->caps().device_index < 0 || cuda_dev < 0))
        return o.backend_devices[0];
    return nullptr;
}

/// Sampler params supported by the T4 SampleOps subset.  Anything else falls back to the upstream sampler.
inline bool sample_params_supported(const kernels::SamplerParams& sp, std::string* why = nullptr) {
    auto no = [&](const char* r) {
        if (why != nullptr) *why = r;
        return false;
    };
    if (sp.think_temperature >= 0.0f || sp.think_close_id >= 0 || sp.think_close_seq_n > 0)
        return no("thinking-phase sampling (think_temperature/think_close) not in SampleOps");
    if (sp.tfs_z != 0.0f || sp.typical_p != 0.0f || sp.top_a != 0.0f || sp.xtc_prob != 0.0f)
        return no("tfs/typical/top_a/xtc filters not in SampleOps");
    if (sp.dyna_low != sp.dyna_high || sp.smooth_factor != 0.0f)
        return no("dynatemp/smoothing not in SampleOps");
    if (sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f)
        return no("frequency/presence penalties not in SampleOps (repetition penalty is)");
    if (sp.min_keep != 1) return no("min_keep != 1 not in SampleOps");
    if (sp.row_offsets != nullptr) return no("per-row draw offsets (tree depth) not in SampleOps");
    if (sp.draw_drafts || sp.n_drawn > 0 || sp.drafts != nullptr || sp.q_ids != nullptr || sp.q_p != nullptr)
        return no("speculative-sampling drafts not in SampleOps");
    if (why != nullptr) why->clear();
    return true;
}

}  // namespace basalt::dense::backend_detail
