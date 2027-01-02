// src/models/inkling2/oldgpu/model.cpp - see model.hpp.
#include "models/inkling2/oldgpu/model.hpp"

#include "backend/common/cpu_expert_run.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/layer_cut.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/system.hpp"
#include "models/inkling2/meta.hpp"
#include "models/inkling2/vision.hpp"
#include "oldgpu/card_rates.hpp"
#include "oldgpu/cells.hpp"
#include "oldgpu/expert_ranking.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <utility>

namespace basalt::models::inkling2::oldgpu {

namespace {

constexpr int64_t kContext = 32768;   // without --max-context
// A card leaves free without --vram-reserve-mib, for other programs: this one asks the driver for nothing more once it is loaded. On an
// RTX 3070 the memory in use moved by 2 MiB at most after seven starts, through reads of 33,000 tokens and 1,300 written ones each.
// On Windows and WSL2, whose driver pages device memory, models::old_gpu_reserve_bytes raises it to 700.
constexpr int kReserveMib = 300;
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
// What begins a conversation's running state. A state stored with another layout has another size or another number here;
// the layout before this one had no number (and all convolution inputs before all rings), so its size differs.
constexpr uint64_t kStateLayout = 2;

constexpr int kZhaCells = 3;          // the format number of --kv zha's rows in a stored chat, beside Kv's

/// Every (layer, expert), the profile's order first, then the core's: its layers run several times a token.
bool rank_experts(const std::string& profile, const Geometry& g, std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err) {
    std::vector<std::pair<int32_t, int32_t>> listed;
    int64_t slots = 0;
    if (!profile.empty() && !core::read_expert_profile(core::FileRange(profile), g.n_layers, g.n_expert, listed, slots, err)) return false;
    basalt::oldgpu::say_ranking(profile, listed.size());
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
/// context of `context` positions in the format `form`), its experts, how often a token passes it, and the weights a row meets in a pass, which
/// is its work at a card's product rate.
std::vector<core::CutLayer> cut_layers(const Pack& p, int64_t context, Kv form, int chunk) {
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
        c.dense += c.passes * 2.0 * ((kv + E) * (kTaps - 1) * 4.0 + (full ? static_cast<double>(Stage::kv_array_bytes(g, form, context)) : ring * static_cast<double>(kv_cell_bytes(form, g.n_head_kv))));
        c.experts = static_cast<double>(p.experts[static_cast<size_t>(l)].blob_bytes) * g.n_expert;
        c.work = E * (2.0 * qd + g.n_head * (g.rel + 1.0) + 2.0 * kv + (full ? 2.0 * kTaps * g.n_head_kv : 0.0)) + qd * E + E * g.n_expert +
                 3.0 * g.n_used * E * g.n_ff_exp;
        if (c.passes > 1.0) c.work += (c.passes - 1.0) / c.passes * 16.0 * E * g.gate_rank;   // the controllers of the passes after the first
    }
    return layers;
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
        r.product = basalt::oldgpu::product_rate(nullptr, t->type, file + t->offset, g.n_head * g.head_dim, g.n_embd, true, half_cores, basalt::oldgpu::kClockWait);
    return r;
}

}  // namespace

model::Result Model::plan(const model::LoadRequest& req, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    const auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "inkling2: " + e}; };
    if (req.paths.empty()) return fail("no model path");
    if (req.sessions > kMostChats) return {model::Status::Refused, "inkling2: at most " + std::to_string(kMostChats) + " slots on this card"};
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

    zha_ = req.kv == "zha";
    if (req.vision && req.sessions > 1) return {model::Status::Refused, "inkling2: pictures are read with one conversation: --max-running 1, or without --vision"};
    if (zha_ && req.sessions > 1) return {model::Status::Refused, "inkling2: --kv zha holds one conversation: --max-running 1, or --kv fp16 or int8"};
    const std::vector<model::GpuCards::Card>& cards = req.gpus.cards;
    const bool two = cards.size() > 1, choose = two && req.gpus.mode == program::GpuMode::Auto;
    if (zha_ && two && (req.gpus.mode == program::GpuMode::Split || req.gpus.diag_cut > 0 || !req.gpus.given.empty()))
        return {model::Status::Refused, "inkling2: --kv zha does not run with the layers divided between two cards yet: --gpu-mode peer lets the second one compute experts"};
    if (two && req.gpus.mode == program::GpuMode::Peer && !req.gpus.given.empty()) return fail("--gpu-share divides a split's layers; a helper card takes the experts its link brings");
    if (req.gpus.diag_cut >= g.n_layers) return fail("--diag-gpu-cut " + std::to_string(req.gpus.diag_cut) + ": the model has " + std::to_string(g.n_layers) + " layers");
    Stage::Setup s;
    s.pack = &pack_;
    s.file = map_.data();
    s.device = cards.empty() ? 0 : cards.front().device;
    s.last = g.n_layers;
    s.context = context_;
    s.kv = kv_ = req.kv == "int8" ? Kv::Int8 : Kv::Fp16, s.zha = zha_;
    // a chunk's uploads do not grow with its rows, so a long prompt goes in longer ones where the context holds more
    s.chunk = chunk_ = static_cast<int>(std::min<int64_t>(kLongChunk, context_));
    s.chats = std::max(1, req.sessions);
    s.cpu_share = req.prefill_cpu_share;
    backend::common::set_cpu_threads(req.pool_workers);
    s.keep_free = models::old_gpu_reserve_bytes(req.vram_reserve_given, req.vram_reserve_mib, kReserveMib, platform::gpu_memory_pages());
    s.keep_free += core::pin_mapping_bytes(pack_.experts_range.bytes);   // the tables of the experts held in page-locked RAM
    if (!rank_experts(req.expert_profile, g, s.ranked, err_)) return fail(err_);
    picture_full_ = req.image_full_size;
    if (req.vision) {
        // the tower waits in RAM; the first card's last expert places are what a picture borrows
        if (g.image_token < 0 || g.image_token >= g.n_vocab) return fail("--vision: the pack names no image token");
        const core::OnDevice on(s.device);
        std::string why;
        if (!pictures_.open(pack_.vision, kProjector, g.n_embd, true, static_cast<int>(std::max(1u, std::thread::hardware_concurrency() / 2)), why))
            return fail("--vision: " + why);
        // the most a picture asks for; the first card's experts lend it, or what they have (note_picture_limit)
        s.picture_bytes = pictures_.card_bytes(kMaxCells);
    }

    // What two cards do together, in the order to try: gpu-mode auto goes on to the next where one does not start.
    enum class Way { One, Helper, Split };
    const char* const names[] = {"one card", "peer", "split"};
    std::vector<Way> ways = {!two ? Way::One : req.gpus.mode == program::GpuMode::Peer ? Way::Helper : Way::Split};
    int cut = 0;
    double links[2] = {0.0, 0.0};   // the cards', where the rates were timed
    std::string why;
    if (choose && zha_) ways = {Way::Helper, Way::One}, why = "--kv zha does not divide the layers yet";
    if (two && ways.front() == Way::Split && req.gpus.diag_cut > 0) {
        cut = req.gpus.diag_cut, why = "--diag-gpu-cut sets the cut";
    } else if (two && ways.front() == Way::Split && req.gpus.given.size() == 2) {   // the layers divide as the shares do
        cut = std::clamp(static_cast<int>(std::lround(req.gpus.given[0] * g.n_layers)), 1, g.n_layers - 1), why = "--gpu-share sets the cut";
    } else if (two && ways.front() == Way::Split) {
        // by what the cards do in a second: the slower of the two sets a prompt's pace, and a card's kernels wait for its experts
        const bool half_cores = core::devices_tensor_cores({cards[0].device, cards[1].device});
        Rates here, there;   // both at once: each waits for its card's clock
        {
            std::thread other([&] { there = rates_of(pack_, map_.data(), cards[1].device, half_cores); });
            here = rates_of(pack_, map_.data(), cards[0].device, half_cores);
            other.join();
        }
        const int rows = std::min(chunk_, std::max(Stage::kPiece, (chunk_ / 2 + Stage::kPiece - 1) / Stage::kPiece * Stage::kPiece));   // a part of a chunk
        const TensorRef* head = pack_.find("output.weight");
        // beside its layers a stage keeps the buffers of a piece's rows; the head is the last card's
        const double beside = 32.0 * Stage::kPiece * g.n_embd * sizeof(float) + static_cast<double>(s.keep_free), head_bytes = head != nullptr ? static_cast<double>(head->bytes) : 0.0;
        const auto room = [&](const model::GpuCards::Card& c, double more) { return std::max(0.0, static_cast<double>(c.free) - beside - more); };
        const std::vector<core::CutLayer> layers = cut_layers(pack_, context_, kv_, chunk_);
        // a chunk of more than a piece has its rows in the last places of each card, whose experts are uploaded with the others
        const double lent = chunk_ > Stage::kPiece ? static_cast<double>(Stage::chunk_bytes(g, chunk_)) : 0.0;
        const core::LayerCut c = core::layer_cut(layers, {room(cards[0], 0.0), here.product / rows, here.link, lent, false},
                                                 {room(cards[1], head_bytes), there.product / rows, there.link, lent, false}, 1, g.n_layers, core::kCutNear);
        cut = c.first, links[0] = here.link, links[1] = there.link;
        basalt::log::info("basalt inkling2", "the cards' products run at %.0f and %.0f G weights a second, their links at %.2f and %.2f GB/s: with layers below %d on card %d, "
                          "%d prompt rows compute in %.0f ms and their experts arrive in %.0f ms", 1e-9 * here.product, 1e-9 * there.product, 1e-9 * here.link, 1e-9 * there.link,
                          cut, cards[0].device, rows, 1e3 * c.computing, 1e3 * c.uploading);
        if (c.other > 0)
            basalt::log::info("basalt inkling2", "the cut below layer %d takes %.1f ms and the one below %d %.1f ms, with %.0f and %.0f MiB free", cut, 1e3 * c.pace, c.other, 1e3 * c.other_pace,
                              static_cast<double>(cards[0].free) / (1 << 20), static_cast<double>(cards[1].free) / (1 << 20));
        if (choose) {
            // No time is estimated for a mode: a usage profile holds ranks, not how often an expert is used, so what a token or a
            // prompt finds on the cards is not known before the load. The rule: one card where it holds every expert (a second
            // one then adds only its link); else the split, which puts as many experts on cards as a helper does and reads a
            // long prompt on both; the helper where no cut leaves both cards room for their layers.
            const core::CutPart alone = core::cut_part(layers, 0, g.n_layers, {room(cards[0], head_bytes), 1.0, 0.0});
            if (alone.share >= 1.0) ways = {Way::One, Way::Split, Way::Helper}, why = "this card holds every expert";
            else if (c.share > 0.0) ways = {Way::Split, Way::Helper, Way::One}, why = "one card lacks room for the experts, and both take layers";
            else ways = {Way::Helper, Way::One}, why = "one card lacks room for the experts, and no cut leaves both cards room for their layers";
        }
    }
    const auto open = [&](Way way) {
        Stage::Setup first = s;
        first.link[0] = links[0];
        if (way == Way::Split) first.last = cut, first.other = cards[1].device;
        // a helper's rows and results cross in page-locked RAM of the chunk's size, and its read gains nothing from more rows
        if (way == Way::Helper) first.helper = cards[1].device, first.link[1] = links[1], first.chunk = std::min(first.chunk, kChunk);
        first_ = std::make_unique<Stage>();
        if (!first_->open(first, err_)) return false;
        note_picture_limit();
        stages_ = {first_.get()};
        chunk_ = first_->chunk();
        if (way != Way::Split) return true;
        Stage::Setup later = s;
        later.first = cut, later.part = 1, later.link[0] = links[1];
        later.picture_bytes = 0;   // the encoder works on the first card
        later.device = cards[1].device, later.other = cards[0].device;
        second_ = std::make_unique<basalt::oldgpu::SecondStage<Stage>>();
        const size_t most = static_cast<size_t>(std::max(first_rows(s.chunk, true), s.chunk - first_rows(s.chunk, true)));
        if (!second_->open(later, static_cast<size_t>(Stage::most_across(g, cut)) * most * static_cast<size_t>(g.n_embd), err_)) return false;
        stages_.push_back(&second_->stage);
        chunk_ = std::min(first_->chunk(), second_->stage.chunk());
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
    if (split) two_cards_ = "split:" + std::to_string(cut) + "/" + std::to_string(g.n_layers);
    else if (way == Way::Helper) two_cards_ = "peer";
    if (choose) basalt::log::info("basalt inkling2", "gpu-mode auto: %s%s%s", names[static_cast<int>(way)], why.empty() ? "" : ": ", why.c_str());
    else if (split) basalt::log::info("basalt inkling2", "layers below %d on card %d, the others on card %d%s%s", cut, cards[0].device, cards[1].device, why.empty() ? "" : ": ", why.c_str());
    for (const Stage* t : stages_) {
        const auto& experts = t->experts();
        const std::string layers = split ? std::to_string(t->layers()) + " layers, " : std::string();
        basalt::log::info("basalt inkling2", "card %d: %sexperts: %lld of %lld in VRAM (%.2f GiB), %.2f GiB held in RAM, context %lld, %s KV %.2f GiB", t->device(), layers.c_str(),
                          static_cast<long long>(experts.slots()), static_cast<long long>(experts.total()), static_cast<double>(experts.bytes()) / kGiB,
                          static_cast<double>(experts.held_bytes()) / kGiB, static_cast<long long>(context_), kv_name(), static_cast<double>(t->kv_bytes()) / kGiB);
        if (t->most_kv_bytes() > t->kv_bytes())
            basalt::log::info("basalt inkling2", "card %d: the K/V grows with the chat, %.2f GiB at %lld tokens, where %lld experts stay", t->device(),
                              static_cast<double>(t->most_kv_bytes()) / kGiB, static_cast<long long>(context_), static_cast<long long>(experts.steady()));
        if (const int asked = way == Way::Helper ? std::min(s.chunk, kChunk) : s.chunk; t->chunk() < asked)
            basalt::log::info("basalt inkling2", "card %d: a prompt is read %d tokens at a time, not %d, beside the K/V of %lld tokens", t->device(), t->chunk(), asked,
                              static_cast<long long>(context_));
        if (const int ring = experts.sides().front()->ring(), usual = way == Way::Helper ? RoutedExperts::kLongRing : RoutedExperts::kRing; ring < usual && context_ > t->chunk())
            basalt::log::info("basalt inkling2", "card %d: its upload ring has %d parts, not %d, beside the K/V of %lld tokens: %lld experts have a place", t->device(), ring, usual,
                              static_cast<long long>(context_), static_cast<long long>(experts.slots()));
    }
    if (zha_)
        basalt::log::info("basalt inkling2", "--kv zha (experimental): the full layers' keys and values lie in RAM in 4 bits, %.2f GiB, and a token reads the parts of the chat an index ranks best: "
                          "answers change more than with int8", static_cast<double>(zha::Index::ram_bytes(first_->index().shape())) / kGiB);
    if (way == Way::Helper)
        for (const auto& side : first_->experts().sides())
            basalt::log::info("basalt inkling2", "card %d%s: %lld experts, %.0f%% of a prompt's uploads", side->device(), side->helper() ? " (experts only)" : "",
                              static_cast<long long>(side->card.places()), 100.0 * side->link);
    return {};
}

model::Result Model::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (stages_.empty()) return {model::Status::Error, "inkling2: the model is not planned"};
    if (req.sessions <= 1) {   // one conversation: the model itself, and nothing ever selects
        sessions.push_back(model::make_conversation_session(*this, kv_name()));
        return {};
    }
    chats_.assign(static_cast<size_t>(req.sessions), Chat{});
    for (int i = 0; i < req.sessions; ++i) {
        slots_.push_back(model::conversation_slot(*this, *this, i));
        sessions.push_back(model::make_slot_session(*slots_.back(), *this, i, kv_name()));
    }
    return {};
}

void Model::trim(int64_t positions) {
    // one conversation keeps its room until a shorter one has written kLongAnswer tokens (feed): nobody else wants it
    // with several, what this one has past `positions` is another's room at once: a conversation that left the card keeps its first step
    if (!chats_.empty()) (void) hold_kv(std::max<int64_t>(positions, 1), true, true);
}

bool Model::select(int slot) {
    if (slot == chat_) return true;
    if (slot < 0 || slot >= static_cast<int>(chats_.size())) return err_ = "no such conversation", false;
    if (!settle()) return false;   // a second card runs a chunk behind
    chats_[static_cast<size_t>(chat_)] = {pos_, read_to_, written_, long_read_};
    for (Stage* s : stages_) s->select(slot);
    const Chat& c = chats_[static_cast<size_t>(slot)];
    pos_ = c.pos, read_to_ = c.read_to, written_ = c.written, long_read_ = c.long_read;
    chat_ = slot;
    last_rows_ = 0;   // the chunk's buffers hold another conversation's rows by now
    return true;
}

bool Model::feed_slots(std::span<const model::SlotRows> rows) {
    if (chats_.empty()) return err_ = "this start feeds one conversation at a time", false;
    if (!end_pictures()) return false;
    pieces_.clear(), pieces_tokens_.clear();
    for (const model::SlotRows& r : rows) {
        const bool twice = std::any_of(pieces_.begin(), pieces_.end(), [&](const Stage::Piece& p) { return p.chat == r.slot; });
        if (r.n < 1 || twice || !select(r.slot)) return twice || r.n < 1 ? (err_ = "a conversation's rows come once in a feed of several", false) : false;
        if (pos_ + r.n > context_) return err_ = "a feed outside the context", false;
        read_to_ = 0, written_ += r.n;
        if (!hold_kv(pos_ + r.n, written_ >= kLongAnswer)) return false;   // its room before anything of the feed is computed
        pieces_.push_back({r.slot, pos_, r.n});
        pieces_tokens_.insert(pieces_tokens_.end(), r.tokens, r.tokens + r.n);
    }
    const int n = static_cast<int>(pieces_tokens_.size());
    if (n < 1 || n > kSlotsRows) return err_ = "a feed of several conversations outside its rows", false;
    Part part{&streams_[parts_++ % (2 * kParts)], 0, n};
    Stage::Rows how;
    how.streams = part.streams, how.tokens = pieces_tokens_.data(), how.feed = n, how.pieces = pieces_;
    // each piece has its own position; with two cards each runs its layers for all rows, which cross in one transfer
    if (second_ && !second_->settle(err_)) return false;
    float* across = nullptr;
    for (int run = 0; run < first_->runs(); ++run) {
        how.run = run, how.across = nullptr;
        if (run > 0 && !first_->take_rows(across, n, err_)) return false;
        if (!first_->forward(n, 0, how, err_)) return false;
        if (!second_) break;
        Stage& second = second_->stage;
        if ((across = second_->buffer(err_)) == nullptr || !first_->give_rows(across, how, n, err_)) return false;
        if (run + 1 < first_->runs()) how.across = across;   // its streams come back in the buffer they went in
        if (!second.take_rows(across, n, err_) || !second.forward(n, 0, how, err_) || !second.drain(err_)) return false;
    }
    last_[0] = part, last_[1] = {};
    together_.assign(chats_.size(), {});
    for (int at = 0; const Stage::Piece& p : pieces_) {
        if (!select(p.chat)) return false;   // the stage is on the last piece's conversation, as this is at the end
        pos_ += p.rows;
        together_[static_cast<size_t>(p.chat)] = {at, p.rows};
        at += p.rows;
    }
    return true;
}

bool Model::reset() {
    std::string dropped;   // a failed prompt's state goes with it
    if (second_) (void) second_->settle(dropped);
    if (!end_pictures()) return false;
    pos_ = read_to_ = 0;
    for (Stage* s : stages_)
        if (!s->reset(err_)) return false;
    return true;
}

int Model::first_rows(int n, bool prompt) const {
    if (!second_ || !prompt || n <= Stage::kPiece) return n;
    return std::min(n, (n / 2 + Stage::kPiece - 1) / Stage::kPiece * Stage::kPiece);
}

bool Model::hold_kv(int64_t positions, bool give_back, bool left) {
    refused_ = false;
    for (Stage* s : stages_) {
        if (!s->moves_kv(positions, give_back, left)) continue;
        if (!settle() || !s->hold_kv(positions, give_back, refused_, err_, left)) return false;   // a card before it may keep the cells it has grown
        basalt::log::info("basalt inkling2", "card %d: a K/V for %lld tokens, %lld experts have a place", s->device(), static_cast<long long>(positions), static_cast<long long>(s->experts().slots()));
    }
    return true;
}

bool Model::encode_picture(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    namespace vision = basalt::vision;
    vision::Image img, prepared;   // the decoded picture is what the encoder reads unless it has alpha or is scaled
    std::vector<uint8_t> alpha;
    ImagePlan plan;
    if (!vision::decode_image(data, bytes, img, err_, vision::kMaxImagePixels, &alpha) || !plan_image(img.w, img.h, plan, err_)) return false;
    if (const int most = picture_cells_ > 0 ? picture_cells_ : kCpuCells; !picture_full_ && plan.cols * plan.rows > most) {
        // more cells than the card encodes: the CPU would take minutes, so the picture is scaled as the release scales one over its own limit
        const int cells = plan.cols * plan.rows;
        if (!plan_image(img.w, img.h, plan, err_, most)) return false;
        basalt::log::warn("basalt inkling2", "picture of %d x %d pixels (%d cells) scaled to %d x %d (%d cells), %s; --image-full-size reads it at its own size, on the CPU in minutes where the card has no room",
                          img.w, img.h, cells, plan.w, plan.h, plan.cols * plan.rows,
                          picture_cells_ > 0 ? "the most the card's experts have room for" : "no card encodes here and the CPU is slow");
    }
    if (!alpha.empty() || plan.scaled) prepared = encoder_input(img, alpha, plan);
    if (!settle()) return false;
    const core::OnDevice on(first_->device());
    const auto room = [this](uint64_t want) {
        std::string why;
        picture_loan_ = true;
        uint8_t* at = first_->lend_pictures(want, why);
        if (at == nullptr && !why.empty()) basalt::log::warn("basalt inkling2", "pictures: the experts' places were not lent (%s)", why.c_str());
        return at;
    };
    std::string why;
    if (!pictures_.encode_padded(prepared.rgb.empty() ? img : prepared, plan.cells(), room, rows, why)) {
        (void) end_pictures();
        return err_ = why, false;
    }
    n_rows = plan.cells();
    grid = {plan.cols, plan.rows};
    if (rows.size() != static_cast<size_t>(n_rows) * static_cast<size_t>(pack_.geo.n_embd)) return err_ = "the vision tower's rows are not the model's width", false;
    return true;
}

void Model::note_picture_limit() {
    picture_cells_ = 0;
    if (!pictures_.opened()) return;
    const uint64_t room = first_->picture_room();
    const int lo = picture_cells_ = pictures_.most_tokens(room, kMaxCells);
    if (lo > 0)
        basalt::log::info("basalt inkling2", "pictures: the vision tower waits in RAM (%.2f GiB page-locked); card %d encodes a picture of up to %d cells in up to %.0f MiB that its experts "
                          "lend while it is read (they keep %.2f GiB of copies in RAM)%s",
                          static_cast<double>(pictures_.host_bytes()) / kGiB, first_->device(), lo, static_cast<double>(pictures_.card_bytes(lo)) / 1048576.0,
                          static_cast<double>(room) / kGiB, lo < kMaxCells ? "; a larger one is scaled down to that" : "");
    else
        basalt::log::warn("basalt inkling2", "pictures: card %d's experts have no room to lend the encoder: the CPU encodes, slowly, and a picture of more than %d cells is scaled down",
                          first_->device(), kCpuCells);
}

bool Model::end_pictures() {
    if (!picture_loan_) return true;
    picture_loan_ = false;
    const core::OnDevice on(first_->device());
    pictures_.done();
    return first_->end_pictures(err_);
}

bool Model::feed(const int32_t* tokens, int n, bool prompt) {
    if (n < 1 || n > chunk_ || pos_ + n > context_) return err_ = "a feed outside the chunk or the context", false;
    if (!end_pictures()) return false;
    if (!prompt) read_to_ = 0;
    written_ = prompt ? 0 : written_ + n;
    if (!hold_kv(std::max(pos_ + n, read_to_), written_ >= kLongAnswer)) return false;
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
    together_.clear();
    pos_ += n;
    last_rows_ = n;
    return true;
}

bool Model::logits(int row, std::vector<float>& out) {
    out.resize(static_cast<size_t>(pack_.geo.n_vocab));
    if (!together_.empty()) {   // this conversation's rows among those of the feed of several
        const SlotsRow mine = together_[static_cast<size_t>(chat_)];
        if (row < 0 || row >= mine.rows) return err_ = "logits of a row that was not fed", false;
        return stages_.back()->logits(*last_[0].streams, mine.at + row, out.data(), err_);
    }
    if (row < 0 || row >= last_rows_) return err_ = "logits of a row that was not fed", false;
    return stages_.back()->logits(*last_[row < last_[0].rows ? 0 : 1].streams, row, out.data(), err_);
}

void Model::running_state(core::RunningState& s) const {
    s.head.resize(sizeof kStateLayout);
    std::memcpy(s.head.data(), &kStateLayout, sizeof kStateLayout);
    first_->running_state(s.regions);
    s.stream = first_->stream(), s.leaving = first_->leaving();
    if (!second_) return;
    second_->stage.running_state(s.peer_regions);
    s.peer_stream = second_->stage.stream();
    s.peer_device = second_->stage.device(), s.peer_leaving = second_->stage.leaving();
}

std::vector<model::ConversationCells> Model::cells(int64_t positions) const {
    // in the visits' order, wherever the cards divide the layers
    std::vector<std::pair<int, model::ConversationCells>> found;
    if (zha_) {   // RAM is their place
        const zha::Index& index = first_->index();
        for (int l = 0; l < index.shape().layers; ++l) {
            zha::Index::Part p[zha::Index::kParts];
            index.parts(l, p);
            found.emplace_back(first_->index_slots()[static_cast<size_t>(l)], basalt::oldgpu::cells_of(-1, positions, pack_.geo.n_head_kv, pack_.geo.head_dim,
                               {{p[0].at, p[0].row_bytes}, {p[1].at, p[1].row_bytes}, {p[2].at, p[2].row_bytes}, {p[3].at, p[3].row_bytes}}, kZhaCells));
        }
    }
    for (const Stage* t : stages_)
        for (const Stage::Cells& c : t->full_cells())
            found.emplace_back(c.slot, basalt::oldgpu::cells_of(t->device(), positions, pack_.geo.n_head_kv, pack_.geo.head_dim, {{c.k, t->cell_bytes()}, {c.v, t->cell_bytes()}}, static_cast<int>(kv_)));
    std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<model::ConversationCells> all;
    for (auto& f : found) all.push_back(std::move(f.second));
    return all;
}

bool Model::move_cells(std::span<const model::CellPiece> pieces, bool to_host) {
    // the card's kernels read and write the index's rows in RAM themselves
    if (zha_ && !first_->drain(err_)) return false;
    const bool done = cell_copies_.run(pieces, to_host);
    if (zha_ && !to_host) first_->index().rows_written();
    return done;
}

bool Model::copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) {
    if (zha_ && device < 0) {
        if (!first_->drain(err_)) return false;
        std::memcpy(to, from, bytes);
        if (!to_host) first_->index().rows_written();
        return true;
    }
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
