// src/models/nemotronh/plan.hpp - host-side T0 stage plans for a Nemotron-H / Cascade 3 layer.
//
// These helpers fill the backend-neutral stage descriptors from the pack geometry and resolved weight plans:
//   * router: sigmoid scores, top-k chosen with the selection-only bias (`kRouteBiasSelectionOnly`), unbiased
//     normalised weights times `expert_weights_scale` (2.5 for Cascade 3);
//   * NoPE attention: `RopeDesc.rot_dim = 0`, no q/k norm, fp16 KV;
//   * MoE: gateless ReLU^2 routed experts (`[up | down]`) plus a gateless ReLU^2 shared expert, with host-backed
//     expert blobs (`kExpertLayerFlagHostBacked`) so prepare_moe never uploads the 16+ GiB expert section;
//   * Mamba-2: `MixerKind::Mamba`, `state_bytes` (2,170,880 B for a Cascade 3 layer), `kMixerFlagNoDtClamp`, FP32
//     state layout, weight slots and norm epsilon.
//
// The functions are pure host code (no CUDA headers) so unit tests can build plans from the converter metadata and
// compare them with the checked-in backend prepare rules. WeightPlan fields are filled by the loader after resolving
// the pack tensors through the selected backend codec; passing a fully populated structure lets the same helpers build
// executable plans in the model.
#pragma once

#include "basalt/backend/stages/attention.hpp"
#include "basalt/backend/stages/head.hpp"
#include "basalt/backend/stages/mixer.hpp"
#include "basalt/backend/stages/moe.hpp"
#include "models/nemotronh/meta.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::models::nemotronh {

inline constexpr uint64_t align256(uint64_t v) { return (v + 255ull) & ~255ull; }

/// Resolved attention projection weights (rows x cols in backend convention).
struct AttentionWeights {
    backend::WeightPlan q, k, v, o;
};

/// Resolved Mamba-2 weights and device-resident FP32 vectors. `norm` is the flat F32 `[1 x inner_size]` view of
/// `ssm_norm.weight` (group-major); `ssm_norm` is the optional device pointer to the same flattened vector. A
/// loader may populate either or both: prepare_mixer accepts `norm` alone and prefers `ssm_norm` when non-null.
struct MambaWeights {
    backend::WeightPlan qkv, conv, out, norm;
    const float* dt_bias = nullptr;
    const float* ssm_a = nullptr;
    const float* ssm_d = nullptr;
    const float* conv_bias = nullptr;
    const float* ssm_norm = nullptr;
};

/// Resolved MoE weights: router matrix and the ungated shared-expert up/down matrices. Routed experts live in the
/// host-mapped experts section and are described by `ExpertLayer` + `experts_base` in fill_moe_plan.
struct MoeWeights {
    backend::WeightPlan router;
    const float* bias = nullptr;
    backend::WeightPlan shared_up;
    backend::WeightPlan shared_down;
};

/// Router: sigmoid(logits), top-k chosen with sigmoid(logits) + exp_probs_b.bias (selection only), unbiased weights
/// normalised and multiplied by expert_weights_scale (2.5 for Cascade 3). `bias` is the device pointer to
/// exp_probs_b.bias when a loader has uploaded it (null in a metadata-only plan).
inline void fill_router_plan(const Geometry& g, const float* bias, backend::RouterPlan& out) {
    out = backend::RouterPlan{};
    out.bias = bias;
    out.n_embd = g.n_embd;
    out.n_expert = g.n_expert;
    out.top_k = g.n_used;
    out.score = backend::RouterScore::Sigmoid;
    out.normalize = g.expert_norm;
    out.routed_scale = g.expert_scale;
    out.softcap = 0.0f;
    out.route_flags = backend::kRouteBiasSelectionOnly;
}

inline void fill_router_plan(const Geometry& g, const backend::WeightPlan& router_weight, const float* bias,
                             backend::RouterPlan& out) {
    fill_router_plan(g, bias, out);
    out.router = router_weight;
}

/// NoPE GQA attention: full causal, scale 1/sqrt(head_dim), no q/k norm, no RoPE (rot_dim 0; the GGUF's
/// rope.dimension_count is an unused llama.cpp default).
inline void fill_attention_plan(const Geometry& g, backend::AttentionPlan& out) {
    out = backend::AttentionPlan{};
    out.shape.n_embd = g.n_embd;
    out.shape.n_head = g.n_head;
    out.shape.n_kv = g.n_head_kv;
    out.shape.head_dim = g.head_dim;
    out.shape.scale = g.attention_scale();
    out.shape.sliding_window = 0;
    out.shape.gated_output = false;
    out.shape.output_bf16 = false;
    out.shape.rope = backend::RopeDesc{};
    out.shape.rope.rot_dim = 0;
    out.shape.rope.theta = 0.0f;
    out.shape.rope.scaling = backend::RopeDesc::Scaling::None;
    out.q_norm = nullptr;
    out.k_norm = nullptr;
    out.out_gate_bias = nullptr;
    out.flags = 0;
}

inline void fill_attention_plan(const Geometry& g, const AttentionWeights& w, backend::AttentionPlan& out) {
    fill_attention_plan(g, out);
    out.q = w.q;
    out.k = w.k;
    out.v = w.v;
    out.o = w.o;
}

/// Shared-expert plan: gateless ReLU^2 (`up` [n_ff_shared][n_embd], `down` [n_embd][n_ff_shared]), no gate.
inline void fill_shared_plan(const Geometry& g, const backend::WeightPlan* up, const backend::WeightPlan* down,
                             backend::SharedExpertPlan& out) {
    out = backend::SharedExpertPlan{};
    out.gated = false;
    out.act = backend::ActivationKind::ReLU2;
    out.swiglu_clamp = 0.0f;
    if (g.n_shared <= 0) return;
    if (up != nullptr) out.up = *up;
    if (out.up.rows == 0) out.up.rows = g.n_ff_shexp;
    if (out.up.cols == 0) out.up.cols = g.n_embd;
    if (down != nullptr) out.down = *down;
    if (out.down.rows == 0) out.down.rows = g.n_embd;
    if (out.down.cols == 0) out.down.cols = g.n_ff_shexp;
}

/// Routed expert view for one MoE layer. The pack stores one ungated `[up | down]` blob per expert:
/// `up` is [n_ff_exp][n_embd], `down` is [n_embd][n_ff_exp], with `blob_bytes` between consecutive experts.
/// `experts_base` points at byte 0 of the pack's experts section (host-mapped); null leaves data pointers null for
/// metadata-only planning. `kExpertLayerFlagHostBacked` is always set: old-GPU MoE prepare validates the views
/// without uploading the multi-GiB expert section, and the MoE stage routes through CPU/tier hooks (or the
/// backend's default CPU fallback) at run time.
inline void fill_experts_view(const Geometry& g, const ExpertLayer* expert, const uint8_t* experts_base,
                              backend::ExpertLayerView& out) {
    out = backend::ExpertLayerView{};
    out.n_embd = g.n_embd;
    out.n_ff = g.n_ff_exp;
    out.n_expert = g.n_expert;
    out.top_k = g.n_used;
    out.gated = false;
    out.flags = backend::kExpertLayerFlagHostBacked;
    out.gate_up_fmt = backend::QuantFormat::Unknown;
    if (expert == nullptr || !expert->listed) return;
    const backend::QuantFormat up_fmt = backend::quant_format_from_type(static_cast<uint16_t>(expert->up_type));
    const backend::QuantFormat down_fmt = backend::quant_format_from_type(static_cast<uint16_t>(expert->down_type));
    out.up.fmt = up_fmt;
    out.up.rows = g.n_ff_exp;
    out.up.cols = g.n_embd;
    out.up.bytes = static_cast<int64_t>(expert->up_bytes);
    out.up_expert_stride = static_cast<int64_t>(expert->blob_bytes);
    out.down.fmt = down_fmt;
    out.down.rows = g.n_embd;
    out.down.cols = g.n_ff_exp;
    out.down.bytes = static_cast<int64_t>(expert->down_bytes);
    out.down_expert_stride = static_cast<int64_t>(expert->blob_bytes);
    out.down_fmt = down_fmt;
    if (experts_base != nullptr) {
        const uint8_t* up = experts_base + expert->offset;
        out.up.data = up;
        out.down.data = up + expert->up_bytes;
    }
}

/// Ungated ReLU^2 routed experts plus the gateless ReLU^2 shared expert. The expert blob is [up | down]: `up` is
/// [n_ff][n_embd] and `down` is [n_embd][n_ff]; `gate`/`gate_up` stay null. `tier` is an optional plan-level
/// ExpertTierHooks pointer; with host-backed experts prepare does not upload and run_missed owns execution.
inline void fill_moe_plan(const Geometry& g, const ExpertLayer* expert, const MoeWeights& w,
                          backend::MoePlan& out, const uint8_t* experts_base = nullptr,
                          backend::ExpertTierHooks* tier = nullptr) {
    out = backend::MoePlan{};
    out.n_embd = g.n_embd;
    out.n_ff = g.n_ff_exp;
    out.n_expert = g.n_expert;
    out.top_k = g.n_used;
    fill_router_plan(g, w.router, w.bias, out.router);
    fill_experts_view(g, expert, experts_base, out.experts);
    out.has_shared = g.n_shared > 0;
    fill_shared_plan(g, g.n_shared > 0 ? &w.shared_up : nullptr, g.n_shared > 0 ? &w.shared_down : nullptr,
                     out.shared);
    out.gated = false;
    out.act = backend::ActivationKind::ReLU2;
    out.swiglu_clamp = 0.0f;
    out.gate_softcap = 0.0f;
    out.up_softcap = 0.0f;
    out.gelu = false;
    out.relu2 = true;
    out.tier = tier;
}

inline void fill_moe_plan(const Geometry& g, const ExpertLayer* expert, const float* selection_bias,
                          backend::MoePlan& out, const uint8_t* experts_base = nullptr) {
    MoeWeights w;
    w.bias = selection_bias;
    fill_moe_plan(g, expert, w, out, experts_base);
}

/// Mamba-2 mixer geometry + semantics. `state_bytes` is the documented per-layer FP32 state:
/// `((conv_width - 1) * conv_dim + n_head * head_dim * state_size) * 4` = 2,170,880 B for Cascade 3.
/// `kMixerFlagNoDtClamp` records that `dt = softplus(dt_raw + dt_bias)` is never floored.
inline void fill_mamba_plan(const Geometry& g, backend::MixerPlan& out) {
    out = backend::MixerPlan{};
    out.shape.kind = backend::MixerKind::Mamba;
    out.shape.n_embd = g.n_embd;
    out.shape.n_head = g.ssm_heads;
    out.shape.head_dim = g.ssm_head_dim();
    out.shape.conv_width = g.ssm_conv;
    out.shape.state_size = g.ssm_state;
    out.shape.inner_size = g.ssm_inner;
    out.shape.group_count = g.ssm_groups;
    out.shape.time_step_rank = g.ssm_heads;
    out.shape.gated = true;
    out.norm_eps = g.rms_eps > 0.0f ? g.rms_eps : 1e-5f;
    out.state_bytes = g.mamba_layer_state_bytes();
    out.flags = backend::kMixerFlagNoDtClamp;
}

inline void fill_mamba_plan(const Geometry& g, const MambaWeights& w, backend::MixerPlan& out) {
    fill_mamba_plan(g, out);
    out.qkv = w.qkv;
    out.conv = w.conv;
    out.out = w.out;
    out.norm = w.norm;
    out.dt_bias = w.dt_bias;
    out.ssm_a = w.ssm_a;
    out.ssm_d = w.ssm_d;
    out.conv_bias = w.conv_bias;
    out.ssm_norm = w.ssm_norm;
}

/// Head: final RMSNorm, untied output projection, no softcap/logit scale.
inline void fill_head_plan(const Geometry& g, const backend::WeightPlan& weight, const float* norm_w,
                           backend::HeadPlan& out) {
    out = backend::HeadPlan{};
    out.n_embd = g.n_embd;
    out.n_vocab = g.n_vocab;
    out.weight = weight;
    out.norm_w = norm_w;
    out.norm_eps = g.rms_eps > 0.0f ? g.rms_eps : 1e-5f;
    out.bias = nullptr;
    out.softcap = 0.0f;
    out.logit_scale = 1.0f;
    out.output_bf16 = false;
    out.flags = 0;
}

inline void fill_sample_plan(const Geometry& g, backend::SamplePlan& out) {
    out = backend::SamplePlan{};
    out.n_vocab = g.n_vocab;
    out.greedy = true;
    out.temperature = 0.0f;
    out.top_k = 0;
    out.top_p = 1.0f;
    out.min_p = 0.0f;
    out.repetition_penalty = 1.0f;
    out.seed = 0;
}

/// Exact stage scratch spans required by the old-GPU backend stage ops for `rows` rows (all 256-byte aligned as the
/// backend partitioners lay them out). The session reuses one max-sized device scratch region per call.
inline uint64_t mamba_scratch_bytes(const Geometry& g, int rows) {
    const uint64_t r = static_cast<uint64_t>(rows);
    return align256(r * static_cast<uint64_t>(g.in_proj_width()) * 4) +
           align256(r * static_cast<uint64_t>(g.conv_dim()) * 4) +
           align256(r * static_cast<uint64_t>(g.ssm_inner) * 4);
}

inline uint64_t attention_scratch_bytes(const Geometry& g, int rows) {
    const uint64_t r = static_cast<uint64_t>(rows);
    const uint64_t qw = static_cast<uint64_t>(g.n_head) * g.head_dim;
    const uint64_t kvw = static_cast<uint64_t>(g.n_head_kv) * g.head_dim;
    return align256(r * qw * 4) + 2 * align256(r * kvw * 4) + align256(r * qw * 4);
}

inline uint64_t moe_scratch_bytes(const Geometry& g, int rows) {
    const uint64_t r = static_cast<uint64_t>(rows);
    const uint64_t ne = static_cast<uint64_t>(g.n_expert);
    const uint64_t k = static_cast<uint64_t>(g.n_used);
    uint64_t off = 0;
    off += align256(r * ne * 4);                          // router logits
    if (ne * 4 > 48000) off += align256(ne * 4);          // scores work only when logits exceed shared smem
    off += align256(r * k * 4);                           // ids
    off += align256(r * k * 4);                           // weights
    off += align256(r * sizeof(uint32_t));                // per-row router status
    off += align256(r * static_cast<uint64_t>(g.n_ff_exp) * 4);  // routed expert intermediate
    if (g.n_shared > 0) off += 2 * align256(r * static_cast<uint64_t>(g.n_ff_shexp) * 4);  // shared FFN scratch
    return off;
}

inline uint64_t head_scratch_bytes(const Geometry& g, int rows) {
    return align256(static_cast<uint64_t>(rows) * static_cast<uint64_t>(g.n_embd) * 4);
}

inline uint64_t sample_scratch_bytes(const Geometry& g, int rows) {
    return align256(static_cast<uint64_t>(rows) * static_cast<uint64_t>(g.n_vocab) * 4);
}


/// Device bytes one session reserves for a given context and max forward-rows (used by the session allocator and
/// host-tested against the Cascade 3 geometry):
///   * hidden: `x`, `xn`, `tmp` each [max_rows][n_embd] FP32 (3 * hidden_bytes);
///   * mamba_state: every Mamba layer's FP32 conv history + scan state (`mamba_layers * layer_state_bytes`);
///   * kv: one fp16 K and V cache per attention layer over `context` positions (`2 * kv_layer_elems * 2` bytes);
///   * stage_scratch: max of the Mamba/attention/MoE/head scratch spans;
///   * sample_scratch/logits: one row of the vocabulary.
struct SessionLayout {
    int max_rows = 0;
    int64_t context = 0;
    uint64_t hidden_bytes = 0;
    uint64_t mamba_state_bytes = 0;
    uint64_t kv_layer_elems = 0;     ///< uint16 elements in one layer's K or V buffer
    uint64_t kv_bytes = 0;
    uint64_t stage_scratch_bytes = 0;
    uint64_t sample_scratch_bytes = 0;
    uint64_t logits_bytes = 0;
};

inline SessionLayout session_layout(const Geometry& g, int64_t context, int max_rows) {
    SessionLayout l;
    l.max_rows = max_rows;
    l.context = context < 1 ? 1 : context;
    l.hidden_bytes = static_cast<uint64_t>(max_rows) * static_cast<uint64_t>(g.n_embd) * sizeof(float);
    l.mamba_state_bytes = static_cast<uint64_t>(g.mamba_layers()) * static_cast<uint64_t>(g.mamba_layer_state_bytes());
    l.kv_layer_elems = static_cast<uint64_t>(l.context) * static_cast<uint64_t>(g.n_head_kv) *
                       static_cast<uint64_t>(g.head_dim);
    l.kv_bytes = static_cast<uint64_t>(2) * static_cast<uint64_t>(g.attention_layers()) * l.kv_layer_elems *
                 sizeof(uint16_t);
    const uint64_t s_mamba = g.mamba_layers() > 0 ? mamba_scratch_bytes(g, max_rows) : 0;
    const uint64_t s_attn = g.attention_layers() > 0 ? attention_scratch_bytes(g, max_rows) : 0;
    const uint64_t s_moe = g.moe_layers() > 0 ? moe_scratch_bytes(g, max_rows) : 0;
    const uint64_t s_head = head_scratch_bytes(g, 1);
    l.stage_scratch_bytes = std::max<uint64_t>(std::max<uint64_t>(s_mamba, s_attn),
                                               std::max<uint64_t>(std::max<uint64_t>(s_moe, s_head), 1024));
    l.sample_scratch_bytes = sample_scratch_bytes(g, 1);
    l.logits_bytes = static_cast<uint64_t>(g.n_vocab) * sizeof(float);
    return l;
}

}  // namespace basalt::models::nemotronh
