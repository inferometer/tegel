// src/models/nemotronh/plan.hpp - host-side T0 stage-plan scaffold for a nemotronh layer.
//
// These helpers fill the backend-neutral stage descriptors from the pack geometry (they need no device or weight bytes):
// the router's selection-only bias semantics (`kRouteBiasSelectionOnly`), sigmoid scores, top-k normalisation and 2.5
// scale; NoPE attention (`RopeDesc.rot_dim = 0`); the gateless ReLU^2 MoE and shared expert plans; and the Mamba-2
// geometry. They are the single place the adapter/model sets those fields, so a later loader/session reuses them rather
// than re-deriving the semantics. Weight handles and the backend `ops` pointers are filled by the loader once a device
// exists (the backends' ungated-expert and Mamba-2 kernels are still required; see docs/models/nemotron-cascade3.md).
#pragma once

#include "basalt/backend/stages/attention.hpp"
#include "basalt/backend/stages/mixer.hpp"
#include "basalt/backend/stages/moe.hpp"
#include "models/nemotronh/meta.hpp"

namespace basalt::models::nemotronh {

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
}

/// Ungated ReLU^2 routed experts plus the gateless ReLU^2 shared expert. The expert blob is [up | down]: `up` is
/// [n_ff][n_embd] and `down` is [n_embd][n_ff]; `gate`/`gate_up` stay null. The backend must support this ungated form
/// (T0 MoePlan::relu2 / SharedExpertPlan::gated=false) before a session can run.
inline void fill_moe_plan(const Geometry& g, const ExpertLayer* expert, const float* selection_bias,
                          backend::MoePlan& out) {
    out = backend::MoePlan{};
    out.n_embd = g.n_embd;
    out.n_ff = g.n_ff_exp;
    out.n_expert = g.n_expert;
    out.top_k = g.n_used;
    fill_router_plan(g, selection_bias, out.router);
    out.experts.n_embd = g.n_embd;
    out.experts.n_ff = g.n_ff_exp;
    out.experts.n_expert = g.n_expert;
    out.experts.top_k = g.n_used;
    out.experts.up.rows = g.n_ff_exp;
    out.experts.up.cols = g.n_embd;
    out.experts.down.rows = g.n_embd;
    out.experts.down.cols = g.n_ff_exp;
    out.experts.gate_up_fmt = backend::QuantFormat::Unknown;
    out.experts.down_fmt = backend::QuantFormat::Unknown;
    if (expert != nullptr) {
        // QuantFormat's numeric values are the stable pack/GGUF type ids (backend/types.hpp).
        const auto fmt = [](int t) {
            return t >= 0 && t != 0xFFFF ? static_cast<backend::QuantFormat>(t) : backend::QuantFormat::Unknown;
        };
        out.experts.up.fmt = fmt(expert->up_type);
        out.experts.down.fmt = fmt(expert->down_type);
        out.experts.gate_up_fmt = out.experts.up.fmt;
        out.experts.down_fmt = out.experts.down.fmt;
    }
    out.has_shared = g.n_shared > 0;
    out.shared = backend::SharedExpertPlan{};
    out.shared.gated = false;
    out.shared.act = backend::ActivationKind::ReLU2;
    if (g.n_shared > 0) {
        out.shared.up.rows = g.n_ff_shexp;
        out.shared.up.cols = g.n_embd;
        out.shared.down.rows = g.n_embd;
        out.shared.down.cols = g.n_ff_shexp;
    }
    out.act = backend::ActivationKind::ReLU2;
    out.relu2 = true;
    out.gelu = false;
}

/// Mamba-2 mixer geometry: in_proj splits z | xBC | dt, conv width 4 over 6144 values, 64 heads x 64, state 128,
/// 8 groups of 512 for the gated RMSNorm, dt = softplus(dt_raw + dt_bias) with NO clamp. T0 MixerShape has the common
/// fields; the backend's Mamba-2 kernel still needs the weight mapping (in_proj/conv/dt_bias/a_log/D/ssm_norm/out) and
/// the FP32 state layout, which are the documented remaining gaps.
inline void fill_mamba_plan(const Geometry& g, backend::MixerPlan& out) {
    out = backend::MixerPlan{};
    out.shape.kind = backend::MixerKind::Mamba;
    out.shape.n_embd = g.n_embd;
    out.shape.n_head = g.ssm_heads;
    out.shape.head_dim = g.ssm_head_dim();
    out.shape.conv_width = g.ssm_conv;
    out.shape.state_size = g.ssm_state;
    out.shape.inner_size = g.ssm_inner;
    out.shape.gated = true;
    out.flags = 0;   // no Mamba-2 flag fields exist in T0 yet; never clamp dt
}

}  // namespace basalt::models::nemotronh
