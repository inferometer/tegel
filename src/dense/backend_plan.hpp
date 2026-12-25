// src/dense/backend_plan.hpp - shared dense stack adapter onto the T0 backend stage boundary (Tegel T5).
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

#include "../backend/common/lowbit_geometry.hpp"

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

/// Environment switch: TEGEL_DENSE_BACKEND=off|0 disables the migrated path; =force|on|1 requires it (fails the
/// start with the refusal reason instead of falling back); default "auto" selects it when the plan builds cleanly.
/// force NEVER permits the generic T4 mixer for upstream-convention GDN: a qwen35 GDN model requires a registered
/// extension declaring the model's conventions in both force and auto mode (Options::backend_allow_generic_mixer is
/// kept only as a legacy field and is ignored).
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

inline BackendMode backend_mode_from_env() { return backend_mode_from_env(std::getenv("TEGEL_DENSE_BACKEND")); }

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
        fail("quantized KV cache (--kv int8/nvfp4/k8v5) is not wired into the migrated dense attention path: the path only "
             "builds fp16 KvCacheView (KvFormat::F16). T4 attention itself supports INT8 KV with fp16 scales per 64 "
             "values, but upstream dense int8 cells use a different layout (per-32 scales, packed with NVFP4/K8V5 "
             "variants) and would need an explicit layout conversion; run the upstream dense kernels for quantized KV");
    if (o.kv_resident > 0 && o.kv_resident < o.max_context)
        fail("K/V streaming (--kv-resident < context) needs far-cache staging not provided by the backend attention op");
    // Layer-split cards (o.layer_begin/layer_end) are supported by the backend path when the model extension provides
    // the cross-card hand-off glue; build_model_plans validates that below.
    if (g.n_vocab < g.n_embd) fail("geometry n_vocab < n_embd: dense window scratch reuse assumption does not hold");
    if (attn_layer_count(g) > 0 && std::fabs(g.eps - 1e-6f) > 1e-9f)
        fail("attention q/k RMSNorm epsilon differs from 1e-6 (the T4 attention kernel hardcodes 1e-6; plan has no eps)");
    if (gdn_layer_count(g) > 0 && g.gdn_conv != 4) fail("GDN conv_width must be 4 for the backend mixer stage");
    if (gdn_layer_count(g) > 0 && g.gdn_gate != kernels::GdnGate::Silu && g.gdn_gate != kernels::GdnGate::Sigmoid)
        fail("unsupported GDN closing gate convention (only GdnGate::Silu/GdnGate::Sigmoid are defined)");
    if (attn_layer_count(g) > 0 && g.head_dim != 256) fail("attention head_dim must be 256 (upstream dense geometry)");
    if (o.sessions > 1)
        warn("multi-session batch windows are disabled on the migrated path; sessions decode in turn");
    if (g.rope.scaling.type != kernels::RopeScalingType::None)
        warn("rope scaling is mapped approximately: T4 RopeDesc YaRN/Linear is not bit-identical to upstream rope_scaling");
    c.ok = c.reasons.empty();
    return c;
}

/// Maps a dense `Linear` type id to the backend form space.  `Linear::type` uses GGUF/engine type ids, so use the
/// shared pack-type table (T3): the codec's own per-arch capability policy then decides Native/Decode/Repack/None
/// instead of a second hard-coded whitelist silently reporting "unsupported type".  The qwen35 loader still only
/// constructs Q8_0, NVFP4_PLANES and F8_E4M3 linear weights (plus the engine-only Q8P plane form on the upstream
/// path); NVFP4_PLANES/Q8P are refused by the old-GPU backend codecs today and F8 with a global tensor scale is
/// refused explicitly in linear_weight_view.
inline backend::QuantFormat format_for_linear(const Linear& l) {
    if (l.type < 0 || l.type > 0xFFFF) return backend::QuantFormat::Unknown;
    return backend::quant_format_from_type(static_cast<uint16_t>(l.type));
}

/// Builds the WeightView for a dense `Linear` (device-resident weights, optional separate row scales).  Returns false
/// with a reason when the format/scale shape cannot be represented faithfully through the codec.
inline bool linear_weight_view(const Linear& l, const char* what, backend::WeightView& v, std::string& err) {
    const backend::QuantFormat fmt = format_for_linear(l);
    if (fmt == backend::QuantFormat::Unknown) {
        err = std::string(what) + ": unknown dense linear weight type " + std::to_string(l.type) +
              " (no backend QuantFormat mapping; re-convert the pack to Q8_0/F8_E4M3)";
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
    /// Plan-wide GDN dispatch decision: true only when the extension declares both gdn_step/gdn_chunk and covers the
    /// model's required conventions.  `call_mixer` uses ONLY this flag, so step/chunk can never mix implementations.
    bool ext_gdn = false;
    uint32_t gdn_conventions_required = 0;   ///< convention bits required by Geometry (diagnostics/tests)
    uint32_t gdn_conventions_declared = 0;   ///< convention bits declared by the extension (diagnostics/tests)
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

inline std::string gdn_convention_names(uint32_t bits) {
    static constexpr struct { uint32_t bit; const char* name; } kNames[] = {
        {dense::backend_ext::kGdnConventionGateSigmoid, "gate=sigmoid"},
        {dense::backend_ext::kGdnConventionGateSilu, "gate=silu"},
        {dense::backend_ext::kGdnConventionScaleExp, "scale=exp(a_log)"},
        {dense::backend_ext::kGdnConventionScaleDirect, "scale=ssm_a(direct)"},
        {dense::backend_ext::kGdnConventionStateConvFirst, "state=conv-first(T4)"},
        {dense::backend_ext::kGdnConventionStateUpstream, "state=[S][h_v][S]+conv[C][3](upstream)"},
    };
    std::string s;
    for (const auto& n : kNames) {
        if ((bits & n.bit) == 0) continue;
        if (!s.empty()) s += ", ";
        s += n.name;
    }
    return s.empty() ? std::string("none") : s;
}

/// Convention bits the dense model's GDN plan requires.  qwen35 uses the upstream gate formula
/// (softplus(a@x+dt)*ssm_a directly), the model's GdnGate closing activation and upstream state layout.
inline uint32_t required_gdn_conventions(const Geometry& g) {
    uint32_t bits = dense::backend_ext::kGdnConventionScaleDirect |
                    dense::backend_ext::kGdnConventionStateUpstream;
    bits |= g.gdn_gate == kernels::GdnGate::Silu ? dense::backend_ext::kGdnConventionGateSilu
                                                 : dense::backend_ext::kGdnConventionGateSigmoid;
    return bits;
}

/// Upstream qwen35 GDN state size (conv history [C][3] + recurrence [S][h_v][S], FP32).  Geometry must be positive.
inline int64_t extension_gdn_state_bytes(const Geometry& g) {
    if (g.gdn_state <= 0 || g.gdn_v_heads <= 0) return 0;
    const int64_t C = g.conv_channels();
    if (C <= 0) return 0;
    return (static_cast<int64_t>(g.gdn_state) * static_cast<int64_t>(g.gdn_v_heads) * g.gdn_state +
            static_cast<int64_t>(C) * 3) * 4;
}

/// Adapter-side validation for a GDN MixerPlan that is dispatched through the model extension (never through the
/// generic T4 MixerOps).  The generic arch prepare_mixer ignores the convention flags above and assumes the T4
/// conv-first state layout, so extension GDN plans are validated here and skipped from generic prepare.
inline backend::Result validate_extension_gdn_plan(const Geometry& g, const backend::MixerPlan& m) {
    auto bad = [](std::string msg) { return backend::error(std::move(msg)); };
    const int h_v = g.gdn_v_heads, S = g.gdn_state, C = g.conv_channels(), VD = g.value_width();
    if (g.n_embd <= 0 || h_v <= 0 || S <= 0 || C <= 0 || VD <= 0 || g.gdn_conv != 4)
        return bad("extension GDN plan: invalid qwen35 GDN/geometry dimensions");
    if (m.shape.kind != backend::MixerKind::Gdn) return bad("extension GDN plan: MixerShape kind is not Gdn");
    if (m.shape.n_embd != g.n_embd || m.shape.n_head != h_v || m.shape.head_dim != S ||
        m.shape.conv_width != 4 || m.shape.state_size != S || m.shape.inner_size != C || !m.shape.gated)
        return bad("extension GDN plan: MixerShape does not match qwen35 geometry");
    const uint32_t want_flags = dense::backend_ext::kMixerFlagGdnScaleDirect |
                                (g.gdn_gate == kernels::GdnGate::Silu
                                     ? dense::backend_ext::kMixerFlagGdnGateSilu
                                     : 0u);
    if (m.flags != want_flags)
        return bad("extension GDN plan: MixerPlan flags do not record the model's qwen35 conventions");
    auto shape_ok = [&](const backend::WeightPlan& p, int64_t rows, int64_t cols, const char* what) {
        if (p.data == nullptr || p.rows != rows || p.cols != cols)
            return bad(std::string("extension GDN plan: weight ") + what + " is missing or has the wrong shape");
        return backend::Result{};
    };
    // The extension GDN kernel decodes a fixed set of row-block formats.  Validate the format geometry and whole-row
    // block alignment here (the Q8_0 fast path and block decoders truncate/overread unaligned columns otherwise).
    auto matrix_ok = [&](const backend::WeightPlan& p, int64_t rows, int64_t cols, const char* what) {
        backend::Result sr = shape_ok(p, rows, cols, what);
        if (!sr.ok()) return sr;
        const backend::QuantFormat fmt =
            p.device_fmt != backend::QuantFormat::Unknown ? p.device_fmt : p.source_fmt;
        int elems = 0, bytes = 0;
        if (!backend::lowbit::geometry(fmt, elems, bytes))
            return backend::refused(std::string("extension GDN plan: weight ") + what + " format " +
                                    backend::quant_format_name(fmt) +
                                    " is not supported by the qwen35 extension GDN kernel");
        if (cols % elems != 0)
            return backend::refused(std::string("extension GDN plan: weight ") + what + " columns " +
                                    std::to_string(cols) + " are not a multiple of the " +
                                    backend::quant_format_name(fmt) + " block size " + std::to_string(elems));
        const int64_t expected_rb = (cols / elems) * bytes;
        if (p.row_bytes < 0 || (p.row_bytes > 0 && p.row_bytes < expected_rb))
            return bad(std::string("extension GDN plan: weight ") + what + " row_bytes " +
                       std::to_string(p.row_bytes) + " is smaller than the row width " +
                       std::to_string(expected_rb));
        return backend::Result{};
    };
    backend::Result r = matrix_ok(m.qkv, C, g.n_embd, "qkv");
    if (!r.ok()) return r;
    r = matrix_ok(m.z, VD, g.n_embd, "z");
    if (!r.ok()) return r;
    r = matrix_ok(m.a, h_v, g.n_embd, "a");
    if (!r.ok()) return r;
    r = matrix_ok(m.b, h_v, g.n_embd, "b");
    if (!r.ok()) return r;
    r = shape_ok(m.conv, C, 4, "conv");
    if (!r.ok()) return r;
    const backend::QuantFormat conv_fmt = m.conv.device_fmt != backend::QuantFormat::Unknown
                                              ? m.conv.device_fmt
                                              : m.conv.source_fmt;
    if (conv_fmt != backend::QuantFormat::F32 && conv_fmt != backend::QuantFormat::F16 &&
        conv_fmt != backend::QuantFormat::BF16)
        return backend::refused("extension GDN plan: conv weight format must be F32/F16/BF16");
    {
        int elems = 0, bytes = 0;
        backend::quant_block_geometry(conv_fmt, elems, bytes);
        const int64_t expected_rb = (int64_t) 4 * bytes;
        if (m.conv.row_bytes < 0 || (m.conv.row_bytes > 0 && m.conv.row_bytes < expected_rb))
            return bad("extension GDN plan: weight conv row_bytes " + std::to_string(m.conv.row_bytes) +
                       " is smaller than the row width " + std::to_string(expected_rb));
    }
    r = matrix_ok(m.out, g.n_embd, VD, "out");
    if (!r.ok()) return r;
    if (m.norm_w == nullptr || m.dt_bias == nullptr || m.a_log == nullptr)
        return bad("extension GDN plan: dt_bias/a_log(norm ssm_a)/norm_w must be populated");
    const int64_t state_bytes = extension_gdn_state_bytes(g);
    if (state_bytes <= 0 || m.state_bytes <= 0)
        return bad("extension GDN plan: state_bytes must be nonzero and equal the upstream GDN state size");
    if (m.state_bytes != state_bytes)
        return bad("extension GDN plan: state_bytes is not the upstream GDN state size");
    return {};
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

    Compatibility compat = check_backend_compatibility(g, o);
    for (const std::string& s : compat.warnings) out.warnings.push_back(s);
    if (!compat.ok) return refuse("dense backend unavailable: " + compat.reasons.front());
    if (static_cast<int>(w.layers.size()) != g.n_layers)
        return refuse("dense backend unavailable: weight layers do not match geometry");
    const int lb = std::clamp(o.layer_begin, 0, g.n_layers);
    const int le = o.layer_end > 0 ? std::min(o.layer_end, g.n_layers) : g.n_layers;
    if (lb >= le) return refuse("dense backend unavailable: empty layer range on this card");
    const bool split_card = o.layer_begin != 0 || o.layer_end != 0;
    if (lb == 0) {
        if (w.head.w == nullptr || w.out_norm == nullptr)
            return refuse("dense backend unavailable: head/norm weights are not loaded");
        if ((attn_layer_count(g) > 0) && (w.head.cols != g.n_embd || w.head.rows != g.n_vocab))
            return refuse("dense backend unavailable: head shape does not match geometry");
    }

    // Extension lookup happens once (host call, before capture).  GDN dispatch is all-or-nothing at plan level:
    // an absent extension, a partial step/chunk pair or mismatched declared conventions is a hard refusal in every
    // mode including TEGEL_DENSE_BACKEND=force.  The generic T4 mixer is never a silent fallback for qwen35 GDN
    // (its gate/scale formula and conv-first state layout differ from upstream, and generic prepare_mixer ignores
    // kMixerFlagGdn* convention flags).
    out.ext = backend::extension_for<dense::backend_ext::Ops>(dev, o.arch.c_str(), dense::backend_ext::kVersion);
    out.ext_gdn = false;
    if (gdn_layer_count(g) > 0) {
        const uint32_t required = required_gdn_conventions(g);
        out.gdn_conventions_required = required;
        const std::string required_text = gdn_convention_names(required);
        if (out.ext == nullptr) {
            return refuse("dense backend unavailable: no matching dense extension registered for '" + o.arch + "' v" +
                          std::to_string(dense::backend_ext::kVersion) +
                          " (needs gdn_step/gdn_chunk with conventions: " + required_text +
                          "); generic T4 MixerOps does not match qwen35 GDN conventions (softplus*exp(a_log), "
                          "sigmoid closing gate, conv-first state) and is never used as a fallback, including under "
                          "TEGEL_DENSE_BACKEND=force. Run with the extension or the upstream dense kernels");
        }
        const bool have_step = out.ext->gdn_step != nullptr;
        const bool have_chunk = out.ext->gdn_chunk != nullptr;
        if (!have_step || !have_chunk) {
            std::string missing;
            if (!have_step) missing += "gdn_step";
            if (!have_chunk) missing += std::string(missing.empty() ? "" : " and ") + "gdn_chunk";
            return refuse("dense backend unavailable: partial dense extension for '" + o.arch + "' v" +
                          std::to_string(dense::backend_ext::kVersion) + " provides only " +
                          (have_step || have_chunk ? "one of gdn_step/gdn_chunk" : "neither gdn_step nor gdn_chunk") +
                          " (missing " + missing +
                          "); GDN dispatch is all-or-nothing per model plan (mixed generic/extension step/chunk "
                          "would corrupt the recurrent state). Provide both callbacks");
        }
        const uint32_t declared = out.ext->gdn_conventions;
        out.gdn_conventions_declared = declared;
        if ((declared & required) != required) {
            const uint32_t missing = required & ~declared;
            return refuse("dense backend unavailable: dense extension for '" + o.arch + "' conventions [" +
                          gdn_convention_names(declared) + "] do not cover qwen35 GDN requirements [" +
                          required_text + "] (missing: " + gdn_convention_names(missing) +
                          "); refusing to run mismatched generic T4 mixer fallback");
        }
        out.ext_gdn = true;
    }
    if (split_card) {
        if (out.ext == nullptr || out.ext->load_mapped == nullptr || out.ext->store_mapped == nullptr ||
            out.ext->wait_flag == nullptr || out.ext->signal_flag == nullptr)
            return refuse("dense backend unavailable: a layer-split card needs cross-card hand-off ops in the dense "
                          "extension (load_mapped/store_mapped/wait_flag/signal_flag missing)");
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

    for (int il = lb; il < le; ++il) {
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
            // Plan-wide extension dispatch was validated above; record the upstream state size explicitly instead of
            // letting generic prepare_mixer derive the T4 conv-first layout (same byte total, different meaning).
            m.state_bytes = extension_gdn_state_bytes(g);
            m.ops = &dev.ops().mixer;
            m.backend_tag = 0;
            backend::Result vr = validate_extension_gdn_plan(g, m);
            if (!vr.ok()) return fail(pfx + vr.message);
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

    // Head: weight resolved with TensorRole::Head (F8 head row scales are device FP32 and accepted).  Only the card
    // that runs layer 0 holds the head and sampler; later cards of a layer split run their layers only.
    if (lb == 0) {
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
    if (lb == 0) {
        out.sample = backend::SamplePlan{};
        out.sample.n_vocab = g.n_vocab;
        out.sample.greedy = true;
        out.sample.ops = &dev.ops().sample;
        out.has_sample = true;
    }

    // Warm / validate every stage plan before any capture (T0 contract).  Decode windows are graph-captured, so the
    // strict Captured policy requires every stage op to advertise capturable (T4 attention/ffn/mixer/head/sample do).
    // Extension-dispatched GDN mixer plans are validated by validate_extension_gdn_plan above and intentionally NOT
    // passed to the generic arch prepare_mixer: that prepare ignores kMixerFlagGdn* flags and validates the T4
    // conv-first boxes, which are the wrong convention for the extension's upstream state layout.  call_mixer uses the
    // plan-wide ext_gdn decision, so these plans never reach the generic MixerOps at runtime.
    const backend::CapturePolicy cap_policy{backend::RunMode::Captured, true};
    for (int il = lb; il < le; ++il) {
        LayerPlans& lp = out.layers[static_cast<size_t>(il)];
        backend::StagePlan sp;
        if (lp.has_attention) sp.attention = &lp.attention;
        if (lp.has_mixer && !out.ext_gdn) sp.mixer = &lp.mixer;
        if (lp.has_ffn) sp.ffn = &lp.ffn;
        backend::Result r = backend::prepare_stage_plan(dev, sp, cap_policy, backend::Stream{});
        if (!r.ok()) return fail("layer " + std::to_string(il) + " prepare: " + r.message);
    }
    if (lb == 0) {
        backend::StagePlan sp;
        if (out.has_head) sp.head = &out.head;
        if (out.has_sample) sp.sample = &out.sample;
        backend::Result r = backend::prepare_stage_plan(dev, sp, cap_policy, backend::Stream{});
        if (!r.ok()) return fail("head/sample prepare: " + r.message);
    }
    if (why != nullptr) why->clear();
    return {};
}

/// Whether model startup/ensure must initialize the upstream dense product kernels (MMQ contexts and tile loads,
/// gqa warmup, and the MMQ iota identity row map).  The migrated backend path uses its own T0 stage ops and never
/// launches those upstream kernels; on old-GPU profiles the upstream targets carry only sm80/86 cubins, so touching
/// them on sm60..75 fails with "no kernel image".  Keep the upstream path unchanged (true when not backend-active).
inline bool upstream_dense_startup_needed(bool backend_active) { return !backend_active; }

/// Scratch span sizes computed from geometry (mirrors the T4 stage layouts) instead of pointer subtraction between
/// unrelated scratch members.  model.cpp carves the reused dense scratch members in these exact T4-layout orders and
/// checks contiguity at allocation time; backend_run.hpp reports these computed sizes with the region's base pointer.
inline constexpr uint64_t scratch_align_256(uint64_t v) { return (v + 255ull) & ~255ull; }

/// T4 AttentionPlan shape for qwen35: gated_output=true (q rows 2*AQ), fp32 scratch q|k|v|out.
inline uint64_t plan_attention_scratch_bytes(const Geometry& g, int rows) {
    const uint64_t r = static_cast<uint64_t>(rows);
    const uint64_t aq = static_cast<uint64_t>(g.n_head) * static_cast<uint64_t>(g.head_dim);
    const uint64_t kv = static_cast<uint64_t>(g.n_kv) * static_cast<uint64_t>(g.head_dim);
    return scratch_align_256(r * 2 * aq * 4) + 2 * scratch_align_256(r * kv * 4) + scratch_align_256(r * aq * 4);
}

/// T4 FfnPlan scratch for the dense SwiGLU FFN with pre-norm applied outside (gate + up sections only).
inline uint64_t plan_ffn_scratch_bytes(const Geometry& g, int rows) {
    return 2 * scratch_align_256(static_cast<uint64_t>(rows) * static_cast<uint64_t>(g.n_ff) * 4);
}

/// T4 GDN MixerArgs scratch: [rows][C] qkv, [rows][VD] z, [rows][h_v] gate, [rows][h_v] beta, [rows][VD] o_work with
/// 256-byte aligned section starts (the last section has no trailing padding).
inline uint64_t plan_mixer_scratch_bytes(const Geometry& g, uint64_t rows) {
    const uint64_t c = static_cast<uint64_t>(g.conv_channels());
    const uint64_t vd = static_cast<uint64_t>(g.value_width());
    const uint64_t hv = static_cast<uint64_t>(g.gdn_v_heads);
    return scratch_align_256(rows * c * 4) + scratch_align_256(rows * vd * 4) + 2 * scratch_align_256(rows * hv * 4) +
           rows * vd * 4;
}

/// T4 HeadPlan scratch (out_norm pre-norm fp32 rows).
inline uint64_t plan_head_scratch_bytes(const Geometry& g, int rows) {
    return scratch_align_256(static_cast<uint64_t>(rows) * static_cast<uint64_t>(g.n_embd) * 4);
}

inline uint64_t ptr_addr(const void* p) { return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p)); }

/// Contiguity checks for the reused dense scratch regions (called by model.cpp after carving them from the arena).
inline bool attention_scratch_contiguous(const Geometry& g, int rows, const void* qfull, const void* k,
                                         const void* v, const void* qo) {
    const uint64_t r = static_cast<uint64_t>(rows);
    const uint64_t aq = static_cast<uint64_t>(g.n_head) * static_cast<uint64_t>(g.head_dim);
    const uint64_t kv = static_cast<uint64_t>(g.n_kv) * static_cast<uint64_t>(g.head_dim);
    if (qfull == nullptr || k == nullptr || v == nullptr || qo == nullptr) return false;
    const uint64_t q_bytes = scratch_align_256(r * 2 * aq * 4);
    const uint64_t k_bytes = scratch_align_256(r * kv * 4);
    const uint64_t v_bytes = scratch_align_256(r * kv * 4);
    return ptr_addr(k) == ptr_addr(qfull) + q_bytes && ptr_addr(v) == ptr_addr(k) + k_bytes &&
           ptr_addr(qo) == ptr_addr(v) + v_bytes;
}

inline bool ffn_scratch_contiguous(const Geometry& g, int rows, const void* gate, const void* up) {
    if (gate == nullptr || up == nullptr) return false;
    const uint64_t bytes = scratch_align_256(static_cast<uint64_t>(rows) * static_cast<uint64_t>(g.n_ff) * 4);
    return ptr_addr(up) == ptr_addr(gate) + bytes;
}

inline bool mixer_scratch_contiguous(const Geometry& g, uint64_t rows, const void* qkv, const void* z,
                                     const void* gate, const void* beta, const void* y) {
    if (qkv == nullptr || z == nullptr || gate == nullptr || beta == nullptr || y == nullptr) return false;
    const uint64_t c = static_cast<uint64_t>(g.conv_channels());
    const uint64_t vd = static_cast<uint64_t>(g.value_width());
    const uint64_t hv = static_cast<uint64_t>(g.gdn_v_heads);
    const uint64_t c_bytes = scratch_align_256(rows * c * 4);
    const uint64_t vd_bytes = scratch_align_256(rows * vd * 4);
    const uint64_t hv_bytes = scratch_align_256(rows * hv * 4);
    return ptr_addr(z) == ptr_addr(qkv) + c_bytes && ptr_addr(gate) == ptr_addr(z) + vd_bytes &&
           ptr_addr(beta) == ptr_addr(gate) + hv_bytes && ptr_addr(y) == ptr_addr(beta) + hv_bytes;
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
    // draw_drafts alone only allows drawn drafts: a window that holds none draws as usual
    if (sp.n_drawn > 0 || sp.drafts != nullptr || sp.q_ids != nullptr || sp.q_p != nullptr)
        return no("speculative-sampling drafts not in SampleOps");
    if (why != nullptr) why->clear();
    return true;
}

}  // namespace basalt::dense::backend_detail
