// src/models/nemotronh/oldgpu/model.cpp - see model.hpp.
#include "models/nemotronh/oldgpu/model.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "models/nemotronh/meta.hpp"
#include "oldgpu/expert_ranking.hpp"
#include "oldgpu/window.hpp"

#include <algorithm>
#include <utility>

namespace basalt::models::nemotronh::oldgpu {

namespace {

constexpr int64_t kContext = 32768;   // without --max-context
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

/// The first layer of the second card: the MoE layers divide as the shares do, and a card starts with a mixer.
int cut_layers(const Geometry& g, double first_share) {
    const int moe = std::clamp(static_cast<int>(first_share * g.moe_layers() + 0.5), 1, g.moe_layers() - 1);
    int l = 0;
    for (int seen = 0; seen < moe; ++l) seen += g.kind(l) == 'E';
    return l;
}

}  // namespace

model::Result Model::plan(const model::LoadRequest& req, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    const auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "nemotronh: " + e}; };
    if (req.paths.empty()) return fail("no model path");
    if (req.sessions > 1) return {model::Status::Refused, "nemotronh: one slot only on this card"};
    if (req.vision) return fail("--vision: a text model");
    if (!open_pack(req.paths.front(), pack_, err_)) return fail(err_);
    const Geometry& g = pack_.geo;
    if (const std::string why = Stage::refusal(g); !why.empty()) return {model::Status::NotImplemented, "nemotronh: " + why};
    desc_.arch = kArch;
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd, desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert, desc_.n_expert_used = g.n_used, desc_.n_ff_exp = g.n_ff_exp, desc_.n_expert_shared = g.n_shared;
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
    s.last = g.n_layers;
    s.context = context_;
    s.chunk = chunk_ = static_cast<int>(std::min<int64_t>(kChunk, context_));
    s.window = window_ = std::clamp(req.spec, 1, kWindow);
    s.cpu_share = req.prefill_cpu_share;
    s.keep_free = static_cast<uint64_t>(std::max(0, req.vram_reserve_given ? req.vram_reserve_mib : models::kNemotronhReserve.mib)) << 20;
    s.keep_free += core::pin_mapping_bytes(pack_.experts_range.bytes);   // the tables of the experts held in page-locked RAM
    if (!basalt::oldgpu::rank_experts(req.expert_profile, g.moe_layers(), g.n_expert, s.ranked, err_)) return fail(err_);
    const bool split = req.gpus.cards.size() > 1;
    s.least_cc = compute_capability(s.device);
    if (split) s.least_cc = std::min(s.least_cc, compute_capability(req.gpus.cards[1].device));
    s.half_cores = core::devices_tensor_cores({s.device, split ? req.gpus.cards[1].device : s.device});
    if (split) {
        const std::vector<model::GpuCards::Card>& c = req.gpus.cards;
        const double share = req.gpus.given.size() == 2 ? req.gpus.given[0] : static_cast<double>(c[0].free) / static_cast<double>(c[0].free + c[1].free);
        s.last = cut_layers(g, share);
        // the card without the last layers has nothing to do when the logits are due: it takes the output matrix's last rows
        s.head_rows = HeadPart::first(g.n_vocab);
        head_rest_ = std::make_unique<HeadPart>();   // before the stage counts the card's free memory
        if (!head_rest_->open(Stage::output_matrix(pack_, map_.data(), window_), s.device, err_)) return fail(err_);
    }
    first_ = std::make_unique<Stage>();
    if (!first_->open(s, err_)) return fail(err_);
    stages_ = {first_.get()};
    if (split) {
        s.device = req.gpus.cards[1].device;
        s.first = std::exchange(s.last, g.n_layers);
        second_ = std::make_unique<basalt::oldgpu::SecondStage<Stage>>();
        if (!second_->open(s, static_cast<size_t>(chunk_) * static_cast<size_t>(g.n_embd), err_)) return fail(err_);
        stages_.push_back(&second_->stage);
    }
    for (const Stage* t : stages_)
        basalt::log::info("basalt nemotronh", "card %d: %d layers, experts: %lld of %lld in VRAM (%.2f GiB), %.2f GiB held in RAM, context %lld, fp16 KV %.2f GiB, %lld of the experts' places lent to prompt chunks over %d tokens",
                          t->device(), t->layers(), static_cast<long long>(t->experts().slots()), static_cast<long long>(t->experts().total()),
                          static_cast<double>(t->experts().bytes()) / kGiB, static_cast<double>(t->experts().held_bytes()) / kGiB,
                          static_cast<long long>(context_), static_cast<double>(t->kv_bytes()) / kGiB, static_cast<long long>(t->experts().lendable()), Stage::kPiece);
    return {};
}

model::Result Model::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (stages_.empty()) return {model::Status::Error, "nemotronh: the model is not planned"};
    sessions.push_back(model::make_conversation_session(*this, "fp16"));
    return {};
}

bool Model::reset() {
    std::string dropped;   // a failed prompt's state goes with it
    if (second_) (void) second_->settle(dropped);
    pos_ = 0;
    decoded_ = 0;
    for (Stage* s : stages_)
        if (!s->reset(err_)) return false;
    return true;
}

bool Model::feed(const int32_t* tokens, int n, bool prompt) {
    if (n < 1 || n > chunk_ || pos_ + n > context_) return err_ = "a feed outside the chunk or the context", false;
    if (!prompt && n > window_) return err_ = "this runtime decodes up to " + std::to_string(window_) + " tokens at a time", false;
    const Stage::Rows how = prompt ? how_ : Stage::Rows::decoded;
    if (!first_->embed(tokens, n, err_) || !first_->forward(n, pos_, how, err_)) return false;
    if (second_) {
        float* across = second_->buffer(err_);
        if (across == nullptr || !first_->give_rows(across, n, err_)) return false;
        if (prompt) second_->queue(n, pos_, how);
        else if (!second_->settle(err_) || !second_->stage.take_rows(across, n, err_) || !second_->stage.forward(n, pos_, how, err_)) return false;
    }
    pos_ += n;
    last_rows_ = n;
    decoded_ = prompt ? 0 : n;
    return true;
}

bool Model::keep(int64_t position) {
    if (position == pos_) return true;
    const int kept = basalt::oldgpu::kept_rows(pos_, decoded_, position);
    if (kept < 1) return err_ = "position " + std::to_string(position) + " is not in the last window, which ends at " + std::to_string(pos_), false;
    for (Stage* s : stages_)
        if (!s->keep(kept, err_)) return false;
    pos_ = position;
    last_rows_ = decoded_ = kept;
    return true;
}

double Model::off_card_expert_share() const { return basalt::oldgpu::off_card_share(stages_); }

bool Model::logits(int row, std::vector<float>& out) {
    if (row < 0 || row >= last_rows_) return err_ = "logits of a row that was not fed", false;
    out.resize(static_cast<size_t>(pack_.geo.n_vocab));
    return stages_.back()->logits(row, head_rest_.get(), out.data(), err_);
}

bool Model::shortlist(int row, int n, float temperature, model::ShortList& out) {
    if (row < 0 || row >= last_rows_) return err_ = "logits of a row that was not fed", false;
    return stages_.back()->shortlist(row, head_rest_.get(), n, temperature, out, err_);
}

void Model::running_state(core::RunningState& s) const {
    first_->running_state(s.regions);
    s.stream = first_->stream();
    if (!second_) return;
    second_->stage.running_state(s.peer_regions);
    s.peer_stream = second_->stage.stream();
    s.peer_device = second_->stage.device();
}

model::ModelSession::ExpertCounts Model::expert_counts() const {
    model::ModelSession::ExpertCounts c;
    for (const Stage* s : stages_) c.hits += s->experts().hits(), c.lookups += s->experts().lookups();
    return c;
}

std::vector<model::ModelSession::CardExperts> Model::card_experts() const {
    std::vector<model::ModelSession::CardExperts> v;
    for (const Stage* s : stages_)
        for (const auto& side : s->experts().sides()) v.push_back({side->device(), side->card.places(), static_cast<uint64_t>(side->card.bytes())});
    return v;
}

std::vector<model::ModelSession::CardKv> Model::card_kv() const {
    std::vector<model::ModelSession::CardKv> v;
    for (const Stage* s : stages_) v.push_back({s->device(), s->kv_bytes()});
    return v;
}

std::vector<model::ConversationCells> Model::cells(int64_t positions) const {
    std::vector<model::ConversationCells> all;
    for (const Stage* s : stages_)
        for (int i = 0; i < s->attention_layers(); ++i) {
            model::ConversationCells& c = all.emplace_back();
            c.device = s->device();
            // a position's keys and values lie together
            c.shape.cells = positions, c.shape.page_size = 1, c.shape.heads = pack_.geo.n_head_kv, c.shape.head_dim = 2 * kAttnDim;
            c.parts[0] = {reinterpret_cast<uint8_t*>(s->cells(i)), static_cast<size_t>(positions) * kv_row_values(pack_.geo.n_head_kv) * 2};
        }
    return all;
}

bool Model::copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) {
    const core::OnDevice on(device);
    for (const Stage* s : stages_)
        if (s->device() == device)
            return cudaMemcpyAsync(to, from, bytes, to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, s->stream()) == cudaSuccess &&
                   cudaStreamSynchronize(s->stream()) == cudaSuccess;
    return false;
}

model::WeightPlaces Model::weight_places() const {
    model::WeightPlaces w;
    for (const Stage* s : stages_) {
        w.experts_vram += static_cast<uint64_t>(s->experts().bytes());
        w.experts_ram += s->experts().held_bytes();
        w.experts_file += s->experts().in_file_bytes();
    }
    if (const TensorRef* t = pack_.find("token_embd.weight")) w.trunk_host = t->bytes;
    return w;
}

}  // namespace basalt::models::nemotronh::oldgpu
