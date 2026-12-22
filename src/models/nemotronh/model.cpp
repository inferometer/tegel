// src/models/nemotronh/model.cpp - validates a nemotronh pack and refuses cleanly while the required backend stages and
// model session are not implemented. No CUDA work is done here; the refusal happens before any allocation or read.
#include "models/nemotronh/model.hpp"

#include "models/nemotronh/plan.hpp"

#include <string>

namespace basalt::models::nemotronh {

std::string backend_gaps_message(const Geometry& g) {
    std::string s = "nemotronh: pack validated (" + std::to_string(g.n_layers) + " layers: " +
                    std::to_string(g.mamba_layers()) + " Mamba-2, " + std::to_string(g.moe_layers()) + " MoE, " +
                    std::to_string(g.attention_layers()) + " NoPE attention";
    if (g.dense_layers() > 0) s += ", " + std::to_string(g.dense_layers()) + " dense MLP";
    if (g.n_expert > 0)
        s += "; " + std::to_string(g.n_expert) + " experts top-" + std::to_string(g.n_used) + " + " +
             std::to_string(g.n_shared) + " shared, scale " + std::to_string(g.expert_scale);
    s += "), but this model has no forward/session yet. Remaining required backend/model work: ";
    s += "(1) ungated ReLU^2 routed and shared experts (T0 MoePlan/SharedExpertPlan and the T4/T6/T7/Pascal/Volta "
         "kernels reject a missing gate matrix; experts are [up | down] blocks, no gate); ";
    s += "(2) Mamba-2 mixer kernels behind MixerKind::Mamba with FP32 state, conv history, per-group gated RMSNorm and "
         "NO dt clamp (dt = softplus(dt_raw + dt_bias)); ";
    s += "(3) router route_flags wiring: RouterPlan.route_flags = kRouteBiasSelectionOnly (selection-only bias after "
         "sigmoid, unbiased normalised weights x 2.5) must be honoured by the backends' router kernels; ";
    s += "(4) NoPE attention wiring (RopeDesc.rot_dim = 0, fp16 KV) and embedding/RMSNorm/residual glue; ";
    s += "(5) ExpertTier/CPU expert pool integration for the 15-18 GiB expert section (single-card VRAM spill); ";
    if (g.latent > 0) s += "(6) MoE latent projection (moe_latent_size=" + std::to_string(g.latent) + "); ";
    s += "vision is not part of Nemotron Cascade 3 (text-only), and there is no MTP drafter. Refusing cleanly instead "
         "of computing wrong math.";
    return s;
}

model::Result NemotronModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                  std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    (void) reads;
    (void) sessions;
    if (req.paths.empty()) return {model::Status::Error, "nemotronh: no model path"};
    std::string err;
    if (!open_pack(req.paths.front(), pack_, err)) return {model::Status::Error, "nemotronh: " + err};
    const Geometry& g = pack_.geo;
    desc_ = model::ModelDesc{};
    desc_.arch = kArch;
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = g.n_shared;
    desc_.context_length = g.context_length;
    for (const ExpertLayer& e : pack_.experts) {
        if (!e.listed) continue;
        desc_.expert_gate_up_type.push_back(e.up_type);
        desc_.expert_down_type.push_back(e.down_type);
    }
    if (req.gpus.cards.size() > 1)
        return {model::Status::Refused, "nemotronh: one card only (the Mamba-2 state and expert tier are single-device; "
                                        "gpu-mode peer/split is not implemented)"};
    if (req.vision)
        return {model::Status::Error, "nemotronh: --vision: Nemotron Cascade 3 has no vision tower in its GGUF/pack"};
    if (req.draft || req.spec >= 2)
        return {model::Status::Error, "nemotronh: no drafter in the pack (Cascade 3 has no MTP block); use --spec 0"};
    if (!req.kv.empty() && req.kv != "fp16")
        return {model::Status::Error, "nemotronh: --kv " + req.kv + " is not implemented; only fp16 KV"};
    if (g.dense_layers() > 0)
        return {model::Status::NotImplemented, "nemotronh: dense MLP layers (-) are not wired; this build supports the "
                                                "Cascade 3 M/E/* geometry only"};
    // Build the host-side router/attention/MoE/Mamba stage descriptors for their semantics (not uploaded): this keeps
    // route_flags = kRouteBiasSelectionOnly and NoPE rot_dim = 0 in one place for the backend work to consume.
    if (g.moe_layers() > 0) {
        backend::MoePlan moe;
        const ExpertLayer* first = nullptr;
        for (const ExpertLayer& e : pack_.experts)
            if (e.listed) { first = &e; break; }
        fill_moe_plan(g, first, nullptr, moe);
        backend::AttentionPlan attn;
        fill_attention_plan(g, attn);
        backend::MixerPlan mamba;
        fill_mamba_plan(g, mamba);
        (void) moe;
        (void) attn;
        (void) mamba;
    }
    return {model::Status::NotImplemented, backend_gaps_message(g)};
}

model::Result NemotronModel::attach(const model::LoadRequest& req,
                                    std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    (void) req;
    (void) sessions;
    return {model::Status::NotImplemented, "nemotronh: no session exists for this model yet"};
}

}  // namespace basalt::models::nemotronh
