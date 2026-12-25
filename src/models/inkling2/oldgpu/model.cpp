// src/models/inkling2/oldgpu/model.cpp - see model.hpp.
#include "models/inkling2/oldgpu/model.hpp"

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "models/inkling2/meta.hpp"

#include <algorithm>
#include <utility>

namespace basalt::models::inkling2::oldgpu {

namespace {

constexpr int64_t kContext = 32768;   // without --max-context
constexpr int kReserveMib = 512;      // a card leaves free without --vram-reserve-mib: every buffer is there before the experts
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

/// Every (layer, expert), the profile's order first, then the core's: its layers run several times a token.
bool rank_experts(const std::string& profile, const Geometry& g, std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err) {
    std::vector<std::pair<int32_t, int32_t>> listed;
    int64_t slots = 0;
    if (!profile.empty() && !core::read_expert_profile(core::FileRange(profile), g.n_layers, g.n_expert, listed, slots, err)) return false;
    std::vector<uint8_t> seen(static_cast<size_t>(g.n_layers) * static_cast<size_t>(g.n_expert), 0);
    const auto add = [&](int32_t l, int32_t e) {
        uint8_t& s = seen[static_cast<size_t>(l) * static_cast<size_t>(g.n_expert) + static_cast<size_t>(e)];
        if (s == 0) ranked.emplace_back(l, e);
        s = 1;
    };
    for (const auto& [l, e] : listed) add(l, e);
    for (const bool core : {true, false})
        for (int32_t e = 0; e < g.n_expert; ++e)
            for (int32_t l = 0; l < g.n_layers; ++l)
                if (g.looped(l) == core) add(l, e);
    return true;
}

}  // namespace

model::Result Model::plan(const model::LoadRequest& req, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    const auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "inkling2: " + e}; };
    if (req.paths.empty()) return fail("no model path");
    if (req.sessions > 1) return {model::Status::Refused, "inkling2: one slot only on this card"};
    if (req.vision) return {model::Status::NotImplemented, "inkling2: this card's runtime reads no images"};
    if (!open_pack(req.paths.front(), pack_, err_)) return fail(err_);
    const Geometry& g = pack_.geo;
    desc_.arch = kArch;
    desc_.n_layers = g.n_layers, desc_.n_embd = g.n_embd, desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert, desc_.n_expert_used = g.n_used, desc_.n_ff_exp = g.n_ff_exp;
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
    if (req.gpus.cards.size() > 1) s.helper = req.gpus.cards[1].device;
    s.context = context_;
    s.chunk = chunk_ = static_cast<int>(std::min<int64_t>(kChunk, context_));
    s.keep_free = static_cast<uint64_t>(std::max(0, req.vram_reserve_given ? req.vram_reserve_mib : kReserveMib)) << 20;
    s.keep_free += core::pin_mapping_bytes(pack_.experts_range.bytes);   // the tables of the experts held in page-locked RAM
    if (!rank_experts(req.expert_profile, g, s.ranked, err_)) return fail(err_);
    stage_ = std::make_unique<Stage>();
    if (!stage_->open(s, err_)) return fail(err_);
    const auto& experts = stage_->experts();
    basalt::log::info("basalt inkling2", "card %d: experts: %lld of %lld in VRAM (%.2f GiB), %.2f GiB held in RAM, context %lld, fp16 KV %.2f GiB", s.device,
                      static_cast<long long>(experts.slots()), static_cast<long long>(experts.total()), static_cast<double>(experts.bytes()) / kGiB,
                      static_cast<double>(experts.held_bytes()) / kGiB, static_cast<long long>(context_), static_cast<double>(stage_->kv_bytes()) / kGiB);
    if (s.helper >= 0)
        for (const auto& side : experts.sides())
            basalt::log::info("basalt inkling2", "card %d%s: %lld experts, %.0f%% of a prompt's uploads", side->device(), side->helper() ? " (experts only)" : "",
                              static_cast<long long>(side->card.places()), 100.0 * side->link);
    return {};
}

model::Result Model::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (!stage_) return {model::Status::Error, "inkling2: the model is not planned"};
    sessions.push_back(model::make_conversation_session(*this, "fp16"));
    return {};
}

bool Model::reset() {
    pos_ = 0;
    return stage_->reset(err_);
}

/// A long read has no chunk of few rows: the expert tier computes those like single rows.
int Model::next_rows(int64_t left) const {
    if (left <= chunk_) return static_cast<int>(left);
    return left - chunk_ > Stage::kFewRows ? chunk_ : chunk_ - Stage::kFewRows;
}

bool Model::feed(const int32_t* tokens, int n, bool prompt) {
    if (n < 1 || n > chunk_ || pos_ + n > context_) return err_ = "a feed outside the chunk or the context", false;
    if (!stage_->forward(tokens, n, pos_, prompt, prompt && long_read_, err_)) return false;
    pos_ += n;
    last_rows_ = n;
    return true;
}

bool Model::logits(int row, std::vector<float>& out) {
    if (row < 0 || row >= last_rows_) return err_ = "logits of a row that was not fed", false;
    out.resize(static_cast<size_t>(pack_.geo.n_vocab));
    return stage_->logits(row, out.data(), err_);
}

void Model::running_state(core::RunningState& s) const {
    stage_->running_state(s.regions);
    s.stream = stage_->stream();
}

std::vector<model::ConversationCells> Model::cells(int64_t positions) const {
    std::vector<model::ConversationCells> all;
    for (const Stage::Cells& s : stage_->full_cells()) {
        model::ConversationCells& c = all.emplace_back();
        c.device = stage_->device();
        c.shape.cells = positions, c.shape.page_size = 1;
        c.shape.heads = pack_.geo.n_head_kv, c.shape.head_dim = pack_.geo.head_dim;
        const size_t bytes = static_cast<size_t>(positions) * stage_->cell_bytes();
        c.parts[0] = {reinterpret_cast<uint8_t*>(s.k), bytes}, c.parts[1] = {reinterpret_cast<uint8_t*>(s.v), bytes};
    }
    return all;
}

bool Model::copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) {
    const core::OnDevice on(device);
    return cudaMemcpyAsync(to, from, bytes, to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, stage_->stream()) == cudaSuccess &&
           cudaStreamSynchronize(stage_->stream()) == cudaSuccess;
}

std::vector<model::ModelSession::CardExperts> Model::card_experts() const {
    std::vector<model::ModelSession::CardExperts> v;
    for (const auto& side : stage_->experts().sides()) v.push_back({side->device(), side->card.places(), static_cast<uint64_t>(side->card.bytes())});
    return v;
}

model::WeightPlaces Model::weight_places() const {
    const auto& experts = stage_->experts();
    model::WeightPlaces w;
    w.experts_vram = static_cast<uint64_t>(experts.bytes()), w.experts_ram = experts.held_bytes(), w.experts_file = experts.in_file_bytes();
    if (const TensorRef* t = pack_.find("token_embd.weight")) w.trunk_host = t->bytes;
    return w;
}

}  // namespace basalt::models::inkling2::oldgpu
