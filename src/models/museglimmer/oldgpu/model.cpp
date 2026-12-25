// src/models/museglimmer/oldgpu/model.cpp - see model.hpp.
#include "models/museglimmer/oldgpu/model.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "models/museglimmer/meta.hpp"

#include <algorithm>
#include <cstdio>
#include <utility>

namespace basalt::models::museglimmer::oldgpu {

namespace {

constexpr int64_t kContext = 32768;   // without --max-context
constexpr int kReserveMib = 256;      // a card leaves free without --vram-reserve-mib
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

std::string gib(uint64_t b) {
    char t[32];
    std::snprintf(t, sizeof t, "%.2f GiB", static_cast<double>(b) / kGiB);
    return t;
}

bool free_bytes(int device, uint64_t& bytes, std::string& err) {
    const core::OnDevice on(device);
    size_t f = 0, all = 0;
    if (!good(cudaMemGetInfo(&f, &all), "free memory", err)) return false;
    bytes = f;
    return true;
}

}  // namespace

Model::~Model() {
    for (const auto& s : stages_) cudaStreamSynchronize(s->stream());
    for (Crossing& c : crossing_) {
        if (c.rows) cudaFreeHost(c.rows);
        if (c.given) cudaEventDestroy(c.given);
        if (c.taken) cudaEventDestroy(c.taken);
    }
}

bool Model::choose(const model::LoadRequest& req, const Stage::Setup& all, Cut& cut) {
    const int layers = pack_.geo.n_layers;
    const auto& cards = req.gpus.cards;
    const uint64_t keep = static_cast<uint64_t>(std::max(0, req.vram_reserve_given ? req.vram_reserve_mib : kReserveMib)) << 20;
    uint64_t room[2] = {};
    for (size_t i = 0; i < std::min<size_t>(cards.size(), 2); ++i) {
        if (!free_bytes(cards[i].device, room[i], err_)) return false;
        room[i] -= std::min(room[i], keep);
    }
    Drafter::Setup d;
    d.pack = all.pack, d.file = all.file, d.context = all.context, d.chunk = all.chunk;
    const bool wanted = req.draft && pack_.geo.draft.layers > 0;
    uint64_t drafter = 0;
    if (wanted && !Drafter::need(d, drafter, err_)) return false;
    uint64_t need[2] = {};
    const auto fits = [&](int first, bool draft, bool& yes) {
        Stage::Setup s = all;
        s.last = first;
        if (!Stage::need(s, need[0], err_)) return false;
        need[1] = 0;
        if (first < layers) {
            s.first = first, s.last = layers;
            if (!Stage::need(s, need[1], err_)) return false;
        }
        need[first < layers ? 1 : 0] += draft ? drafter : 0;
        yes = need[0] <= room[0] && need[1] <= room[1];
        return true;
    };
    for (const bool draft : {true, false}) {
        if (draft && !wanted) continue;
        const bool given = cards.size() > 1 && req.gpus.given.size() == 2;
        const int shared = given ? std::clamp(static_cast<int>(req.gpus.given[0] * layers + 0.5), 1, layers - 1) : 0;
        const int most = given ? shared : cards.size() > 1 ? layers - 1 : layers, least = given ? shared : cards.size() > 1 ? 1 : layers;
        for (int first = most; first >= least; --first) {
            bool yes = false;
            if (!fits(first, draft, yes)) return false;
            if (!yes) continue;
            cut = {first, draft};
            if (wanted && !draft) basalt::log::warn("basalt museglimmer", "the drafter's %s do not fit beside the model: decoding without it", gib(drafter).c_str());
            return true;
        }
    }
    err_ = "the model needs " + gib(need[0] + need[1]) + " with a context of " + std::to_string(all.context) + ", and " + gib(room[0] + room[1]) + " are free; use a smaller --max-context or a second card";
    return false;
}

model::Result Model::plan(const model::LoadRequest& req, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    const auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "museglimmer: " + e}; };
    if (req.paths.empty()) return fail("no model path");
    if (req.sessions > 1) return {model::Status::Refused, "museglimmer: one slot only on this card"};
    if (req.vision) return {model::Status::NotImplemented, "museglimmer: this card's runtime reads no images"};
    if (!open_pack(req.paths.front(), pack_, err_)) return fail(err_);
    const Geometry& g = pack_.geo;
    desc_.arch = kArch;
    desc_.n_layers = g.n_layers, desc_.n_embd = g.n_embd, desc_.n_vocab = g.n_vocab;
    desc_.context_length = g.context_length;
    context_ = req.max_context > 0 ? req.max_context : kContext;
    if (g.context_length > 0 && context_ > g.context_length)
        return fail("--max-context " + std::to_string(context_) + " is over the model's " + std::to_string(g.context_length));
    auto map = platform::MappedFile::open_ro(req.paths.front(), &err_);
    if (!map) return fail(err_);
    map_ = std::move(*map);

    Stage::Setup s;
    s.pack = &pack_, s.file = map_.data();
    s.device = req.gpus.cards.empty() ? 0 : req.gpus.cards.front().device;
    s.last = g.n_layers, s.context = context_;
    s.chunk = static_cast<int>(std::min<int64_t>(kChunk, context_));
    s.ring = kRing;
    s.window = g.draft.layers > 0 ? std::clamp(req.spec, 1, kRows) : 1;
    Cut cut;
    if (!choose(req, s, cut)) return fail(err_);
    if (!cut.draft) s.window = 1;
    window_ = s.window;
    for (int first = 0, card = 0; first < g.n_layers; first = s.last, ++card) {
        s.first = first, s.last = card == 0 ? cut.first : g.n_layers;
        if (card > 0) s.device = req.gpus.cards[static_cast<size_t>(card)].device;
        stages_.push_back(std::make_unique<Stage>());
        if (!stages_.back()->open(s, err_)) return fail(err_);
        basalt::log::info("basalt museglimmer", "card %d: layers %d-%d%s, context %lld, fp16 KV %s", s.device, s.first, s.last - 1,
                          s.last == g.n_layers ? " and the head" : "", static_cast<long long>(context_), gib(stages_.back()->kv_bytes()).c_str());
    }
    if (stages_.size() > 1)
        for (Crossing& c : crossing_) {
            if (!good(cudaHostAlloc(reinterpret_cast<void**>(&c.rows), static_cast<size_t>(s.chunk) * static_cast<size_t>(g.n_embd) * 4, cudaHostAllocPortable), "the cards' exchange", err_)) return fail(err_);
            const core::OnDevice first(stages_[0]->device());
            if (!good(cudaEventCreateWithFlags(&c.given, cudaEventDisableTiming), "an event", err_)) return fail(err_);
            const core::OnDevice second(stages_[1]->device());
            if (!good(cudaEventCreateWithFlags(&c.taken, cudaEventDisableTiming), "an event", err_)) return fail(err_);
        }
    if (cut.draft) {
        Drafter::Setup d;
        d.pack = &pack_, d.file = map_.data(), d.context = context_, d.chunk = s.chunk, d.last = stages_.back().get();
        drafter_ = std::make_unique<Drafter>();
        if (!drafter_->open(d, err_)) return fail(err_);
        basalt::log::info("basalt museglimmer", "drafter: DFlash 2 on card %d, %d layers, blocks of %d, %s", stages_.back()->device(), g.draft.layers, g.draft.block, gib(drafter_->bytes()).c_str());
    }
    return {};
}

model::Result Model::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (stages_.empty()) return {model::Status::Error, "museglimmer: the model is not planned"};
    sessions.push_back(model::make_conversation_session(*this, "fp16"));
    return {};
}

bool Model::reset() {
    if (!settle()) return false;
    restored(0);
    return true;
}

void Model::restored(int64_t position) {
    pos_ = position, last_rows_ = head_rows_ = 0;
    if (drafter_) drafter_->rewind(position, false);
}

bool Model::keep(int64_t position) {
    if (position == pos_) return true;
    if (position > pos_ || position <= pos_ - last_rows_) return err_ = "position " + std::to_string(position) + " is not in the last window, which ends at " + std::to_string(pos_), false;
    last_rows_ -= static_cast<int>(pos_ - position);
    pos_ = position;
    if (drafter_) drafter_->rewind(position, true);
    return true;
}

bool Model::settle() {
    for (const auto& s : stages_)
        if (!s->drain(err_)) return false;
    return true;
}

// Every step only queues work, so the second card reads one chunk while the first reads the next.
bool Model::feed(const int32_t* tokens, int n, bool prompt) {
    if (n < 1 || n > kChunk || pos_ + n > context_ || (!prompt && n > window_)) return err_ = "a feed outside the chunk or the context", false;
    Stage &a = *stages_.front(), &b = *stages_.back();
    const auto tap = [&](const Stage& s) {
        return drafter_ ? Stage::Tap([&](int l, const float* x, int rows, std::string& err) { return drafter_->tap(s, l, x, rows, prompt, err); }) : Stage::Tap();
    };
    if (!a.embed(tokens, n, err_)) return false;
    if (&a != &b) {
        Crossing& c = crossing_[crossed_++ % 2];
        if (!good(cudaEventSynchronize(c.taken), "the second card's work", err_) || !a.forward(n, pos_, prompt, tap(a), err_) || !a.give(c.rows, n, c.given, err_) ||
            (drafter_ && !drafter_->begin(n, prompt, c.given, err_)) || !b.take(c.rows, n, c.given, err_))
            return false;
        const core::OnDevice on(b.device());
        if (!good(cudaEventRecord(c.taken, b.stream()), "the second card's work", err_)) return false;
    } else if (drafter_ && !drafter_->begin(n, prompt, nullptr, err_)) {
        return false;
    }
    if (!b.forward(n, pos_, prompt, tap(b), err_) || (drafter_ && !drafter_->commit(n, pos_, prompt, err_))) return false;
    pos_ += n;
    last_rows_ = n;
    head_row_ = head_rows_ = 0;
    if (prompt) return true;
    head_rows_ = n;
    return b.head(0, n, err_);
}

bool Model::have_head(int row) {
    if (row < 0 || row >= last_rows_) return err_ = "logits of a row that was not fed", false;
    if (row >= head_row_ && row < head_row_ + head_rows_) return true;
    head_row_ = row, head_rows_ = 1;
    return stages_.back()->head(row, 1, err_);
}

bool Model::logits(int row, std::vector<float>& out) {
    out.resize(static_cast<size_t>(pack_.geo.n_vocab));
    return have_head(row) && stages_.back()->logits(row - head_row_, out.data(), err_);
}

bool Model::likeliest(int row, int32_t& token) { return have_head(row) && stages_.back()->likeliest(row - head_row_, token, err_); }

bool Model::draft(int32_t anchor, int n, const std::function<bool(int, int)>&, int32_t* ids, float* chance, int& made) {
    return drafter_->draft(anchor, static_cast<int>(std::min<int64_t>(n, context_ - pos_ - 1)), ids, chance, made, err_);
}

void Model::running_state(core::RunningState& s) const {
    stages_.front()->rings(pos_, s.regions);
    s.stream = stages_.front()->stream();
    if (stages_.size() < 2) return;
    stages_.back()->rings(pos_, s.peer_regions);
    s.peer_stream = stages_.back()->stream();
    s.peer_device = stages_.back()->device();
}

std::vector<model::ModelSession::CardKv> Model::card_kv() const {
    std::vector<model::ModelSession::CardKv> v;
    for (const auto& s : stages_) v.push_back({s->device(), s->kv_bytes()});
    return v;
}

}  // namespace basalt::models::museglimmer::oldgpu
