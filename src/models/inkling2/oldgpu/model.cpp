// src/models/inkling2/oldgpu/model.cpp - see model.hpp.
#include "models/inkling2/oldgpu/model.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/layer_cut.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "models/inkling2/meta.hpp"
#include "oldgpu/card_rates.hpp"
#include "oldgpu/cells.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace basalt::models::inkling2::oldgpu {

namespace {

constexpr int64_t kContext = 32768;   // without --max-context
constexpr int kReserveMib = 512;      // a card leaves free without --vram-reserve-mib
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
// What begins a conversation's running state. A state stored with another layout has another size or another number here;
// the layout before this one had no number (and all convolution inputs before all rings), so its size differs.
constexpr uint64_t kStateLayout = 2;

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

/// A split's layers for core::layer_cut(): what each keeps on its card (its weights and a conversation's state, with a
/// context of `context` positions), its experts, how often a token passes it, and the weights a row meets in a pass, which
/// is its work at a card's product rate.
std::vector<core::CutLayer> cut_layers(const Pack& p, int64_t context, int chunk) {
    const Geometry& g = p.geo;
    const double E = g.n_embd, kv = static_cast<double>(g.n_head_kv) * g.head_dim, qd = static_cast<double>(g.n_head) * g.head_dim;
    const double ring = static_cast<double>(std::min<int64_t>(g.window + std::min(chunk, Stage::kPiece), context));
    std::vector<core::CutLayer> layers(static_cast<size_t>(g.n_layers));
    for (const auto& [name, t] : p.tensors)
        if (name.rfind("blk.", 0) == 0)
            if (const int l = std::atoi(name.c_str() + 4); l >= 0 && l < g.n_layers) layers[static_cast<size_t>(l)].dense += static_cast<double>(t.bytes);
    for (int l = 0; l < g.n_layers; ++l) {
        core::CutLayer& c = layers[static_cast<size_t>(l)];
        const bool full = !g.swa[static_cast<size_t>(l)];
        c.passes = g.looped(l) ? g.loop_passes : 1;
        c.dense += c.passes * (2.0 * (kv + E) * (kTaps - 1) + (full ? static_cast<double>(context) : ring) * kv) * 4.0;
        c.experts = static_cast<double>(p.experts[static_cast<size_t>(l)].blob_bytes) * g.n_expert;
        c.work = E * (2.0 * qd + g.n_head * (g.rel + 1.0) + 2.0 * kv + (full ? 2.0 * kTaps * g.n_head_kv : 0.0)) + qd * E + E * g.n_expert +
                 3.0 * g.n_used * E * g.n_ff_exp;
        if (c.passes > 1.0) c.work += (c.passes - 1.0) / c.passes * 16.0 * E * g.gate_rank;   // the controllers of the passes after the first
    }
    return layers;
}

/// The turn gpu-mode auto compares what two cards can do by: a long chat that grows reads little and writes much.
constexpr int kTurnRead = 2000, kTurnWritten = 500;

/// Seconds a mode is estimated to take for that turn's prompt and for its answer, by the cards' rates. The times count
/// every expert as used alike, though a usage profile sets the most used on the cards, so they are too high for writing,
/// for every mode alike: they rank the modes and forecast none. A card's attention is not in them.
struct Turn {
    double read = 0.0, write = 0.0;
    double all() const { return read + write; }
};
/// Rows of a prompt in `parts` that follow each other, each as long as the slower of computing and uploading takes.
double read_time(double row, double uploading, int parts) { return parts * std::max(row * kTurnRead / parts, uploading); }
/// A token computes one row and brings up, of what a chunk's rows lack, the experts it uses.
double write_time(const Geometry& g, double row, double uploading) { return kTurnWritten * (row + uploading * g.n_used / g.n_expert); }

/// Every layer on a card with `room` for them, at `product` weights a second and `link` bytes a second.
Turn turn_one(const Geometry& g, const std::vector<core::CutLayer>& layers, double room, double product, double link) {
    const core::CutPart p = core::cut_part(layers, 0, g.n_layers, {room, product, link});   // computing: of a row
    return {read_time(p.computing, p.uploading, 1), write_time(g, p.computing, p.uploading)};
}
/// The layers below `cut` on the first card: a prompt over a piece goes in two parts, one on each card at a time.
Turn turn_split(const Geometry& g, const std::vector<core::CutLayer>& layers, int cut, const core::CutCard& first, const core::CutCard& second) {
    const core::CutPart a = core::cut_part(layers, 0, cut, first), b = core::cut_part(layers, cut, g.n_layers, second);
    return {read_time(std::max(a.computing, b.computing), std::max(a.uploading, b.uploading), kTurnRead > Stage::kPiece ? 2 : 1),
            write_time(g, a.computing + b.computing, a.uploading + b.uploading)};
}
/// Every layer on the first card, and experts on a helper with `helper_room` for them: it computes the part of the experts
/// that it holds, whose rows and results cross both links through host memory.
Turn turn_helper(const Geometry& g, const std::vector<core::CutLayer>& layers, const core::CutCard& first, const core::CutCard& helper) {
    double experts = 0.0, routed = 0.0, visits = 0.0;   // bytes; the experts' weights a row meets; a token's visits
    for (const core::CutLayer& l : layers)
        experts += l.experts, routed += l.passes * 3.0 * g.n_used * g.n_embd * g.n_ff_exp, visits += l.passes;
    const core::CutPart all = core::cut_part(layers, 0, g.n_layers, {first.room + helper.room, first.speed, first.link + helper.link});
    const double there = experts > 0.0 ? std::min(1.0, helper.room / experts) : 0.0;   // the part of the experts' work on the helper
    const double here = all.computing - there * routed / first.speed, away = there * routed / helper.speed;
    const double crossing = visits * g.n_embd * sizeof(float) * (1.0 + g.n_used * there) * (1.0 / first.link + 1.0 / helper.link);   // a row's
    return {std::max({here * kTurnRead, away * kTurnRead, all.uploading + crossing * kTurnRead}), write_time(g, here + away + crossing, all.uploading)};
}

/// What a card does in a second (oldgpu/card_rates.hpp), with a chunk's products as every card of the run computes them.
struct Rates {
    double product = 0.0, link = 0.0;
};
Rates rates_of(const Pack& p, const uint8_t* file, int device, bool half_cores) {
    const Geometry& g = p.geo;
    const core::OnDevice on(device);
    Rates r;
    r.link = basalt::oldgpu::link_rate(nullptr);
    if (const TensorRef* t = p.find(g.loop_start, "attn_q.weight"))
        r.product = basalt::oldgpu::product_rate(nullptr, t->type, file + t->offset, g.n_head * g.head_dim, g.n_embd, true, half_cores);
    return r;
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

    const std::vector<model::GpuCards::Card>& cards = req.gpus.cards;
    const bool two = cards.size() > 1, choose = two && req.gpus.mode == program::GpuMode::Auto;
    if (two && req.gpus.mode == program::GpuMode::Peer && !req.gpus.given.empty()) return fail("--gpu-share divides a split's layers; a helper card takes the experts its link brings");
    if (req.gpus.diag_cut >= g.n_layers) return fail("--diag-gpu-cut " + std::to_string(req.gpus.diag_cut) + ": the model has " + std::to_string(g.n_layers) + " layers");
    Stage::Setup s;
    s.pack = &pack_;
    s.file = map_.data();
    s.device = cards.empty() ? 0 : cards.front().device;
    s.last = g.n_layers;
    s.context = context_;
    s.chunk = chunk_ = static_cast<int>(std::min<int64_t>(kChunk, context_));
    s.cpu_share = req.prefill_cpu_share;
    s.keep_free = static_cast<uint64_t>(std::max(0, req.vram_reserve_given ? req.vram_reserve_mib : kReserveMib)) << 20;
    s.keep_free += core::pin_mapping_bytes(pack_.experts_range.bytes);   // the tables of the experts held in page-locked RAM
    if (!rank_experts(req.expert_profile, g, s.ranked, err_)) return fail(err_);

    // What two cards do together, in the order to try: gpu-mode auto goes on to the next where one does not start.
    enum class Way { One, Helper, Split };
    const char* const names[] = {"one card", "peer", "split"};
    std::vector<Way> ways = {!two ? Way::One : req.gpus.mode == program::GpuMode::Peer ? Way::Helper : Way::Split};
    int cut = 0;
    double links[2] = {0.0, 0.0};   // the cards', where the rates were timed
    std::string why;
    if (two && ways.front() == Way::Split && req.gpus.diag_cut > 0) {
        cut = req.gpus.diag_cut, why = "--diag-gpu-cut sets the cut";
    } else if (two && ways.front() == Way::Split && req.gpus.given.size() == 2) {   // the layers divide as the shares do
        cut = std::clamp(static_cast<int>(std::lround(req.gpus.given[0] * g.n_layers)), 1, g.n_layers - 1), why = "--gpu-share sets the cut";
    } else if (two && ways.front() == Way::Split) {
        // by what the cards do in a second: the slower of the two, computing or waiting for its link, sets a prompt's pace
        const bool half_cores = core::devices_tensor_cores({cards[0].device, cards[1].device});
        const Rates here = rates_of(pack_, map_.data(), cards[0].device, half_cores), there = rates_of(pack_, map_.data(), cards[1].device, half_cores);
        const int rows = std::min(chunk_, std::max(Stage::kPiece, (chunk_ / 2 + Stage::kPiece - 1) / Stage::kPiece * Stage::kPiece));   // a part of a chunk
        const TensorRef* head = pack_.find("output.weight");
        // beside its layers a stage keeps the buffers of a piece's rows; the head is the last card's
        const double beside = 32.0 * Stage::kPiece * g.n_embd * sizeof(float) + static_cast<double>(s.keep_free), head_bytes = head != nullptr ? static_cast<double>(head->bytes) : 0.0;
        const auto room = [&](const model::GpuCards::Card& c, double more) { return std::max(0.0, static_cast<double>(c.free) - beside - more); };
        const std::vector<core::CutLayer> layers = cut_layers(pack_, context_, chunk_);
        const core::LayerCut c = core::layer_cut(layers, {room(cards[0], 0.0), here.product / rows, here.link}, {room(cards[1], head_bytes), there.product / rows, there.link}, 1, g.n_layers);
        cut = c.first, links[0] = here.link, links[1] = there.link;
        basalt::log::info("basalt inkling2", "the cards' products run at %.0f and %.0f G weights a second, their links at %.1f and %.1f GB/s: with layers below %d on card %d, "
                          "%d prompt rows compute in %.0f ms and their experts arrive in %.0f ms", 1e-9 * here.product, 1e-9 * there.product, 1e-9 * here.link, 1e-9 * there.link,
                          cut, cards[0].device, rows, 1e3 * c.computing, 1e3 * c.uploading);
        if (choose) {
            // the modes by the turn's estimate, the main card alone with that card's own products
            const bool own_cores = core::devices_tensor_cores({cards[0].device});
            const Rates alone = own_cores == half_cores ? here : rates_of(pack_, map_.data(), cards[0].device, own_cores);
            const bool timed = here.product > 0.0 && there.product > 0.0 && alone.product > 0.0 && here.link > 0.0 && there.link > 0.0;
            if (!timed) {
                ways = {Way::Split, Way::Helper, Way::One}, why = "the cards' rates could not be timed";
            } else {
                const double room_here = room(cards[0], head_bytes);
                Turn turns[3];
                turns[static_cast<int>(Way::One)] = turn_one(g, layers, room_here, alone.product, alone.link);
                turns[static_cast<int>(Way::Helper)] = turn_helper(g, layers, {room_here, here.product, here.link}, {room(cards[1], 0.0), there.product, there.link});
                turns[static_cast<int>(Way::Split)] = turn_split(g, layers, cut, {room(cards[0], 0.0), here.product, here.link}, {room(cards[1], head_bytes), there.product, there.link});
                ways = {Way::One, Way::Helper};
                if (c.share > 0.0) ways.push_back(Way::Split);   // a cut leaves both cards room for their layers
                std::stable_sort(ways.begin(), ways.end(), [&](Way a, Way b) { return turns[static_cast<int>(a)].all() < turns[static_cast<int>(b)].all(); });
                char text[320];
                int at = std::snprintf(text, sizeof text, "%d tokens read and %d written, estimated", kTurnRead, kTurnWritten);
                for (const Way w : ways)
                    at += std::snprintf(text + at, sizeof text - static_cast<size_t>(at), "%s %s %.1f + %.1f s", w == ways.front() ? "" : ",", names[static_cast<int>(w)],
                                        turns[static_cast<int>(w)].read, turns[static_cast<int>(w)].write);
                why = text;
                if (!(c.share > 0.0)) why += "; no cut leaves both cards room for their layers";
            }
        }
    }
    const auto open = [&](Way way) {
        Stage::Setup first = s;
        first.link[0] = links[0];
        if (way == Way::Split) first.last = cut, first.other = cards[1].device;
        if (way == Way::Helper) first.helper = cards[1].device, first.link[1] = links[1];
        first_ = std::make_unique<Stage>();
        if (!first_->open(first, err_)) return false;
        stages_ = {first_.get()};
        if (way != Way::Split) return true;
        Stage::Setup later = s;
        later.first = cut, later.part = 1, later.link[0] = links[1];
        later.device = cards[1].device, later.other = cards[0].device;
        second_ = std::make_unique<basalt::oldgpu::SecondStage<Stage>>();
        const size_t most = static_cast<size_t>(std::max(first_rows(chunk_, true), chunk_ - first_rows(chunk_, true)));
        if (!second_->open(later, static_cast<size_t>(Stage::most_across(g, cut)) * most * static_cast<size_t>(g.n_embd), err_)) return false;
        stages_.push_back(&second_->stage);
        if (first_->runs() != second_->stage.runs()) return err_ = "the cut leaves the cards unequal turns", false;
        return true;
    };
    Way way = ways.front();
    for (size_t i = 0; i < ways.size(); ++i) {
        way = ways[i];
        if (open(way)) break;
        if (i + 1 == ways.size()) return fail(err_);
        basalt::log::warn("basalt inkling2", "gpu-mode auto: %s does not start (%s)", names[static_cast<int>(way)], err_.c_str());
        stages_.clear(), second_.reset(), first_.reset();
    }
    const bool split = way == Way::Split;
    if (choose) basalt::log::info("basalt inkling2", "gpu-mode auto: %s%s%s", names[static_cast<int>(way)], why.empty() ? "" : ": ", why.c_str());
    else if (split) basalt::log::info("basalt inkling2", "layers below %d on card %d, the others on card %d%s%s", cut, cards[0].device, cards[1].device, why.empty() ? "" : ": ", why.c_str());
    for (const Stage* t : stages_) {
        const auto& experts = t->experts();
        const std::string layers = split ? std::to_string(t->layers()) + " layers, " : std::string();
        basalt::log::info("basalt inkling2", "card %d: %sexperts: %lld of %lld in VRAM (%.2f GiB), %.2f GiB held in RAM, context %lld, fp16 KV %.2f GiB", t->device(), layers.c_str(),
                          static_cast<long long>(experts.slots()), static_cast<long long>(experts.total()), static_cast<double>(experts.bytes()) / kGiB,
                          static_cast<double>(experts.held_bytes()) / kGiB, static_cast<long long>(context_), static_cast<double>(t->kv_bytes()) / kGiB);
    }
    if (way == Way::Helper)
        for (const auto& side : first_->experts().sides())
            basalt::log::info("basalt inkling2", "card %d%s: %lld experts, %.0f%% of a prompt's uploads", side->device(), side->helper() ? " (experts only)" : "",
                              static_cast<long long>(side->card.places()), 100.0 * side->link);
    return {};
}

model::Result Model::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (stages_.empty()) return {model::Status::Error, "inkling2: the model is not planned"};
    sessions.push_back(model::make_conversation_session(*this, "fp16"));
    return {};
}

bool Model::reset() {
    std::string dropped;   // a failed prompt's state goes with it
    if (second_) (void) second_->settle(dropped);
    pos_ = 0;
    for (Stage* s : stages_)
        if (!s->reset(err_)) return false;
    return true;
}

int Model::first_rows(int n, bool prompt) const {
    if (!second_ || !prompt || n <= Stage::kPiece) return n;
    return std::min(n, (n / 2 + Stage::kPiece - 1) / Stage::kPiece * Stage::kPiece);
}

bool Model::feed(const int32_t* tokens, int n, bool prompt) {
    if (n < 1 || n > chunk_ || pos_ + n > context_) return err_ = "a feed outside the chunk or the context", false;
    Part parts[kParts];
    parts[0].rows = first_rows(n, prompt), parts[1] = {nullptr, parts[0].rows, n - parts[0].rows};
    const int n_parts = parts[1].rows > 0 ? 2 : 1;
    for (int i = 0; i < n_parts; ++i) parts[i].streams = &streams_[parts_++ % (2 * kParts)];
    const auto how = [&](const Part& p, int run) {
        Stage::Rows r;
        r.streams = p.streams, r.tokens = tokens + p.at, r.at = p.at, r.feed = n, r.run = run;
        r.prompt = prompt, r.cores = prompt && long_read_;
        return r;
    };
    if (!second_) {
        if (!first_->forward(n, pos_, how(parts[0], 0), err_)) return false;
    } else {
        // a decoded token's rows go through the second stage's runs here; a prompt's go behind this thread, part by part
        if (!prompt && !second_->settle(err_)) return false;
        Stage& second = second_->stage;
        float* across[kParts] = {};
        int64_t job[kParts] = {};
        for (int run = 0; run < first_->runs(); ++run)
            for (int i = 0; i < n_parts; ++i) {
                const Part& p = parts[i];
                Stage::Rows r = how(p, run);
                const int64_t pos = pos_ + p.at;
                if (run > 0 && ((prompt && !second_->wait(job[i], err_)) || !first_->take_rows(across[i], p.rows, err_))) return false;
                if (!first_->forward(p.rows, pos, r, err_)) return false;
                if ((across[i] = second_->buffer(err_)) == nullptr || !first_->give_rows(across[i], r, p.rows, err_)) return false;
                if (run + 1 < first_->runs()) r.across = across[i];   // its streams come back in the buffer they went in
                if (prompt) job[i] = second_->queue(p.rows, pos, r);
                else if (!second.take_rows(across[i], p.rows, err_) || !second.forward(p.rows, pos, r, err_) || !second.drain(err_)) return false;
            }
    }
    std::copy(parts, parts + kParts, last_);
    pos_ += n;
    last_rows_ = n;
    return true;
}

bool Model::logits(int row, std::vector<float>& out) {
    if (row < 0 || row >= last_rows_) return err_ = "logits of a row that was not fed", false;
    out.resize(static_cast<size_t>(pack_.geo.n_vocab));
    return stages_.back()->logits(*last_[row < last_[0].rows ? 0 : 1].streams, row, out.data(), err_);
}

void Model::running_state(core::RunningState& s) const {
    s.head.resize(sizeof kStateLayout);
    std::memcpy(s.head.data(), &kStateLayout, sizeof kStateLayout);
    first_->running_state(s.regions);
    s.stream = first_->stream();
    if (!second_) return;
    second_->stage.running_state(s.peer_regions);
    s.peer_stream = second_->stage.stream();
    s.peer_device = second_->stage.device();
}

std::vector<model::ConversationCells> Model::cells(int64_t positions) const {
    // in the visits' order, wherever the cards divide the layers
    std::vector<std::pair<int, model::ConversationCells>> found;
    for (const Stage* t : stages_)
        for (const Stage::Cells& c : t->full_cells())
            found.emplace_back(c.slot, basalt::oldgpu::cells_of(t->device(), positions, pack_.geo.n_head_kv, pack_.geo.head_dim, {{c.k, t->cell_bytes()}, {c.v, t->cell_bytes()}}));
    std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<model::ConversationCells> all;
    for (auto& f : found) all.push_back(std::move(f.second));
    return all;
}

bool Model::copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) {
    for (const Stage* t : stages_)
        if (t->device() == device) return basalt::oldgpu::copy_cells(device, t->stream(), to, from, bytes, to_host);
    return false;
}

model::ModelSession::ExpertCounts Model::expert_counts() const {
    model::ModelSession::ExpertCounts c;
    for (const Stage* t : stages_) c.hits += t->experts().hits(), c.lookups += t->experts().lookups();
    return c;
}

std::vector<model::ModelSession::CardExperts> Model::card_experts() const {
    std::vector<model::ModelSession::CardExperts> v;
    for (const Stage* t : stages_)
        for (const auto& side : t->experts().sides()) v.push_back({side->device(), side->card.places(), static_cast<uint64_t>(side->card.bytes())});
    return v;
}

std::vector<model::ModelSession::CardKv> Model::card_kv() const {
    std::vector<model::ModelSession::CardKv> v;
    for (const Stage* t : stages_) v.push_back({t->device(), t->kv_bytes()});
    return v;
}

model::WeightPlaces Model::weight_places() const {
    model::WeightPlaces w;
    for (const Stage* t : stages_) {
        const auto& experts = t->experts();
        w.experts_vram += static_cast<uint64_t>(experts.bytes()), w.experts_ram += experts.held_bytes(), w.experts_file += experts.in_file_bytes();
    }
    if (const TensorRef* t = pack_.find("token_embd.weight")) w.trunk_host = t->bytes;
    return w;
}

}  // namespace basalt::models::inkling2::oldgpu
