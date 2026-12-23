// src/models/mistral5/oldgpu/model.cpp - see model.hpp.
#include "models/mistral5/oldgpu/model.hpp"

#include "basalt/core/expert_cache.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "models/mistral5/meta.hpp"

#include <algorithm>
#include <utility>

namespace basalt::models::mistral5::oldgpu {

namespace {

constexpr int64_t kContext = 32768;   // without --max-context
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

/// Every (MoE layer, expert), the profile's order first. The profile counts the drafter's layer, which this runtime lacks.
bool rank_experts(const std::string& profile, const Pack& p, std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err) {
    const int64_t layers = p.geo.n_moe + 1, experts = p.geo.n_expert;
    std::vector<std::pair<int32_t, int32_t>> listed;
    int64_t slots = 0;
    if (!profile.empty() && !core::read_expert_profile(core::FileRange(profile), layers, experts, listed, slots, err)) return false;
    std::vector<uint8_t> seen(static_cast<size_t>(layers * experts), 0);
    const auto add = [&](int32_t l, int32_t e) {
        uint8_t& s = seen[static_cast<size_t>(l * experts + e)];
        if (s == 0 && l < p.geo.n_moe) ranked.emplace_back(l, e);
        s = 1;
    };
    for (const auto& [l, e] : listed) add(l, e);
    for (int32_t e = 0; e < experts; ++e)
        for (int32_t l = 0; l < layers; ++l) add(l, e);
    return true;
}

}  // namespace

model::Result Model::plan(const model::LoadRequest& req, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    const auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "mistral5: " + e}; };
    if (req.paths.empty()) return fail("no model path");
    if (req.sessions > 1) return {model::Status::Refused, "mistral5: one slot only on this card"};
    if (req.vision) return {model::Status::NotImplemented, "mistral5: this card's runtime reads no images"};
    if (!open_pack(req.paths.front(), pack_, err_)) return fail(err_);
    const Geometry& g = pack_.geo;
    desc_.arch = kArch;
    desc_.n_layers = static_cast<int64_t>(g.blocks.size());
    desc_.n_embd = g.n_embd, desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert, desc_.n_expert_used = g.n_used, desc_.n_ff_exp = g.n_ff_exp, desc_.n_expert_shared = 1;
    desc_.context_length = g.context_length;
    context_ = req.max_context > 0 ? req.max_context : kContext;
    if (g.context_length > 0 && context_ > g.context_length)
        return fail("--max-context " + std::to_string(context_) + " is over the model's " + std::to_string(g.context_length));
    auto map = platform::MappedFile::open_ro(req.paths.front(), &err_);
    if (!map) return fail(err_);
    map_ = std::move(*map);

    Stage::Setup s;
    s.pack = &pack_;
    s.file = map_.data();
    s.device = req.gpus.cards.empty() ? 0 : req.gpus.cards.front().device;
    s.last = static_cast<int>(g.blocks.size());
    s.context = context_;
    s.chunk = static_cast<int>(std::min<int64_t>(kChunk, context_));
    s.keep_free = static_cast<uint64_t>(std::max(0, req.vram_reserve_given ? req.vram_reserve_mib : models::kMistral5Reserve.mib)) << 20;
    if (!rank_experts(req.expert_profile, pack_, s.ranked, err_)) return fail(err_);
    stages_.push_back(std::make_unique<Stage>());
    if (!stages_.back()->open(s, err_)) return fail(err_);
    const RoutedExperts& e = stages_.back()->experts();
    basalt::log::info("basalt mistral5", "experts: %lld of %lld in VRAM (%.2f GiB), context %lld, fp16 KV %.2f GiB",
                      static_cast<long long>(e.slots()), static_cast<long long>(g.n_moe) * g.n_expert, static_cast<double>(e.bytes()) / kGiB,
                      static_cast<long long>(context_), static_cast<double>(stages_.back()->kv_bytes()) / kGiB);
    return {};
}

model::Result Model::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (stages_.empty()) return {model::Status::Error, "mistral5: the model is not planned"};
    sessions.push_back(model::make_conversation_session(*this, "fp16"));
    return {};
}

bool Model::reset() {
    pos_ = 0;
    for (const auto& s : stages_)
        if (!s->reset(err_)) return false;
    return true;
}

bool Model::feed(const int32_t* tokens, int n, bool prompt) {
    if (n < 1 || n > kChunk || pos_ + n > context_) return err_ = "a feed outside the chunk or the context", false;
    Stage& s = *stages_.front();
    if (!s.embed(tokens, n, err_) || !s.forward(n, pos_, prompt, err_) || (!prompt && !s.token_done(err_))) return false;
    pos_ += n;
    last_rows_ = n;
    return true;
}

bool Model::logits(std::vector<float>& out) {
    if (last_rows_ == 0) return err_ = "no token was fed", false;
    out.resize(static_cast<size_t>(pack_.geo.n_vocab));
    return stages_.back()->logits(last_rows_, out.data(), err_);
}

void Model::running_state(core::RunningState& s) const {
    stages_.front()->running_state(s.regions);
    s.stream = stages_.front()->stream();
}

model::ModelSession::ExpertCounts Model::expert_counts() const {
    model::ModelSession::ExpertCounts c;
    for (const auto& s : stages_) c.hits += s->experts().hits(), c.lookups += s->experts().lookups();
    return c;
}

std::vector<model::ModelSession::CardExperts> Model::card_experts() const {
    std::vector<model::ModelSession::CardExperts> v;
    for (const auto& s : stages_) v.push_back({s->device(), s->experts().slots(), static_cast<uint64_t>(s->experts().bytes())});
    return v;
}

std::vector<model::ModelSession::CardKv> Model::card_kv() const {
    std::vector<model::ModelSession::CardKv> v;
    for (const auto& s : stages_) v.push_back({s->device(), s->kv_bytes()});
    return v;
}

}  // namespace basalt::models::mistral5::oldgpu
