// src/models/gemma4/oldgpu/model.cpp - see model.hpp.
#include "models/gemma4/oldgpu/model.hpp"

#include "backend/common/cpu_expert_run.hpp"
#include "backend/common/weight_memory.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/system.hpp"
#include "models/gemma4/meta.hpp"
#include "oldgpu/cells.hpp"
#include "oldgpu/expert_ranking.hpp"
#include "oldgpu/lay.hpp"

#include <algorithm>
#include <limits>
#include <cmath>
#include <cstdio>

namespace basalt::models::gemma4::oldgpu {

namespace {

constexpr int64_t kContext = 32768;   // without --max-context
/// A card leaves free without --vram-reserve-mib, more on Windows and WSL2 (models::old_gpu_reserve_bytes). Inkling's figure for these cards, not measured for Gemma 4.
constexpr int kReserveMib = 512;
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
// --side-queues auto (oldgpu/side_ways.hpp): steps timed each way, kept short because the start waits for them, the warm ones
// before, the rows of a window, the token every step writes, and the share of the time the side queue has to save
constexpr int kQueueLeastCc = 75;   ///< with experts in RAM: the cards from which the side queue gained in written texts (RTX 20)
constexpr int kQueueRows = 24, kQueueWarm = 4, kQueueWindow = 4;
/// The timing's text: 24 ordinary tokens spread evenly over the vocabulary, none special and none unused (read off the
/// token types of the 26B A4B's file). No meaning is needed, only tokens as different as a text's.
constexpr int32_t kQueueTokens[kQueueRows] = {5461,   16384,  27306,  38229,  49152,  60074,  70997,  81920,  92842,  103765, 114688, 125610,
                                              136533, 147456, 158378, 169301, 180224, 191146, 202069, 212992, 223914, 234837, 245760, 251000};
constexpr double kQueueGain = 0.01, kQueueClear = 0.03;
constexpr uint64_t kDriverRounding = 16 * backend::WeightMemory::kPage;   // what the driver rounds each of the tier's allocations up to, which the count leaves out

std::string gib(uint64_t b) {
    char t[32];
    std::snprintf(t, sizeof t, "%.2f GiB", static_cast<double>(b) / kGiB);
    return t;
}

std::string too_many(int sessions) { return sessions > Model::kMostChats ? "at most " + std::to_string(Model::kMostChats) + " slots on these cards" : ""; }

int capability(int device) {
    cudaDeviceProp p;
    return cudaGetDeviceProperties(&p, device) == cudaSuccess ? p.major * 10 + p.minor : 0;
}

}  // namespace

bool Model::choose_queues(const std::string& setting, std::vector<std::string>& told) {
    bool one = setting == "on", few = setting == "on";
    const auto use = [&](bool a, bool b) {
        for (Stage* s : stages_) s->beside(a, b);
    };
    const int window = std::min(window_, kQueueWindow);
    // Timed at the start only where every expert is on a card: there a step is the same work whatever its tokens. With
    // experts in RAM the list's tokens use far more of those than a text does (docs/oldgpu/GEMMA4.md), so the ways take
    // turns on the replies' own tokens (try_side_ways). What they must overturn by a margin is what texts measured: the
    // side queue gained in single rows on RTX 20 and RTX 30 cards; no GTX card was measured. A GTX 16 has an RTX 20's
    // capability and no tensor cores. Windows keep one queue without a trial: the draft policy times the widths itself and
    // almost never feeds the full one, so their trial did not end in 28,080 written tokens and only disturbed that timing.
    int64_t off = 0, all = 0;
    int least = std::numeric_limits<int>::max();
    bool cores = true;
    for (const Stage* s : stages_) {
        off += s->experts().total() - s->experts().slots(), all += s->experts().total();
        least = std::min(least, capability(s->device())), cores = cores && s->on_cores();
    }
    if (setting == "auto" && pack_.geo.moe() && off > 0) {
        const bool rtx = least >= kQueueLeastCc && cores;
        try_side_ways(true, false, rtx ? 1 : 0, 0);
        told.push_back("--side-queues auto: " + std::to_string(off) + " of " + std::to_string(all) +
                       " experts are off the cards: the two ways take turns on the first written tokens; unless those show the other way by a margin, a single row keeps " +
                       (rtx ? "the MLP beside (by texts measured on RTX 20 and RTX 30 cards)" : "one queue (no GTX card was measured)") +
                       (window_ > 1 ? "; windows: one queue, not timed (not measured)" : ""));
    } else if (setting == "auto" && pack_.geo.moe() && context_ >= int64_t{kQueueWarm + kQueueRows} * window) {
        static constexpr std::string_view names[] = {"one queue", "the MLP beside"};
        // The whole model at once: a token crosses both cards of a split. Step i writes the list's tokens from i * rows on at
        // the positions of the same numbers, in one way and then again in the other (oldgpu/side_ways.hpp): the second writes
        // the bits the first wrote. The tier counts nothing meanwhile, and reset() empties the conversation.
        struct Uncounted {
            const std::vector<Stage*>& stages;
            explicit Uncounted(const std::vector<Stage*>& s) : stages(s) {
                for (Stage* t : stages) t->uncounted(true);
            }
            ~Uncounted() {
                for (Stage* t : stages) t->uncounted(false);
            }
        } uncounted(stages_);
        const auto time = [&](int rows, const std::string& what, bool& beside) {
            const auto step = [&](int way, int i) {
                int32_t ids[kQueueWindow];
                for (int j = 0; j < rows; ++j) ids[j] = static_cast<int32_t>(kQueueTokens[(i * rows + j) % kQueueRows] % pack_.geo.n_vocab);
                use(way == 1, way == 1);
                restored(int64_t{i} * rows);
                if (!feed(ids, rows, false)) return false;
                for (Stage* s : stages_)
                    if (!s->drain(err_)) return false;
                return true;
            };
            basalt::oldgpu::SideTimes t;
            if (!reset() || !basalt::oldgpu::time_side_ways(2, kQueueWarm, kQueueRows, kQueueGain, kQueueClear, step, t)) return false;
            beside = t.best == 1;
            told.push_back(basalt::oldgpu::side_line(what, names, t));
            return true;
        };
        if (!time(1, "a single row", one) || (window > 1 && !time(window, "a window of " + std::to_string(window) + " rows", few)) || !reset()) return false;
    }
    use(one, few);
    beside_one_ = one, beside_few_ = few;
    return true;
}

void Model::side_way(bool window, int way) {
    (window ? beside_few_ : beside_one_) = way == 1;
    for (Stage* s : stages_) s->beside(beside_one_, beside_few_);
}

void Model::side_decided(bool window, const basalt::oldgpu::SideTrial& trial) {
    static constexpr std::string_view names[] = {"one queue", "the MLP beside"};
    basalt::log::info("basalt gemma4", "%s", trial.line(window ? "a window of " + std::to_string(window_) + " rows" : std::string("a single row"), names).c_str());
}

int64_t Model::default_context(const Geometry& g) { return g.context_length > 0 ? std::min(kContext, g.context_length) : kContext; }

bool Model::lay(const model::LoadRequest& req, const Pack& pack, const uint8_t* file, int64_t context, const std::vector<uint64_t>& free, Lay& out, std::string& err) {
    const Geometry& g = pack.geo;
    const std::vector<model::GpuCards::Card>& cards = req.gpus.cards;
    std::vector<int>& devices = out.devices;
    devices = {cards.empty() ? 0 : cards.front().device};
    if (cards.size() > 1) devices.push_back(cards[1].device);
    if (free.size() < devices.size()) return err = "the free memory of every card is not known", false;

    Stage::Setup& first = out.first;
    first = {};
    first.pack = &pack, first.file = file;
    first.device = devices.front();
    first.last = g.n_layers;
    first.context = context;
    first.window = std::clamp(req.spec, 1, kWindow);
    first.chats = std::max(1, req.sessions);
    first.cpu_share = req.prefill_cpu_share;
    first.keep_free = models::old_gpu_reserve_bytes(req.vram_reserve_given, req.vram_reserve_mib, kReserveMib, platform::gpu_memory_pages());
    first.least_cc = capability(devices.front());
    for (const int d : devices) first.least_cc = std::min(first.least_cc, capability(d));
    first.half_cores = core::devices_tensor_cores({devices.front(), devices.back()});
    first.side_queues = req.side_queues != "off";
    first.prompt_once = req.prompt_attention_fast;
    if (g.moe() && !basalt::oldgpu::rank_experts(req.expert_profile, g.n_layers, g.n_expert, first.ranked, err)) return false;

    basalt::oldgpu::LayAsk ask;
    ask.chunk = static_cast<int>(std::min<int64_t>(kChunk, context));
    ask.least_chunk = std::min(ask.chunk, Stage::kPiece);
    ask.helper_chunk = std::min(ask.chunk, 1024);   // NemoChonk's measured rule (oldgpu/lay.hpp): borrowed, not measured for Gemma 4
    ask.context = context;
    ask.two = devices.size() > 1;
    ask.helper_device = ask.two ? devices[1] : -1;
    ask.mode = req.gpus.mode == program::GpuMode::Peer ? basalt::oldgpu::LayAsk::Mode::peer
               : req.gpus.mode == program::GpuMode::Split ? basalt::oldgpu::LayAsk::Mode::split : basalt::oldgpu::LayAsk::Mode::automatic;
    ask.share_given = !req.gpus.given.empty();
    // a helper card computes experts: a dense model has none, and its second card takes layers
    ask.helper_first = g.moe();
    if (!g.moe() && ask.mode == basalt::oldgpu::LayAsk::Mode::peer) return err = "--gpu-mode peer: a dense model has no experts for a helper card; use --gpu-mode split", false;
    const auto free_of = [&](int device) { return device == devices.front() ? free.front() : free[1]; };
    const auto fits = [&](const Stage::Setup& s, std::string& why, std::string& e) {
        Stage::Need n;
        if (!Stage::need(s, n, e)) return false;
        const uint64_t room = n.all() + kDriverRounding + s.keep_free;
        if (room > free_of(s.device))
            why = "layers " + std::to_string(s.first) + " to " + std::to_string(s.last - 1) + " take " + gib(room) + " on card " + std::to_string(s.device) + " with a context of " +
                  std::to_string(s.context) + " tokens and " + std::to_string(s.chunk) + " tokens of a prompt at a time, and " + gib(free_of(s.device)) + " are free";
        return true;
    };
    // a helper is worth it by the experts it holds: where the main card has room for every one, the helper computes nothing
    // and the pair runs as one card; dividing the layers was the faster then (docs/oldgpu/GEMMA4.md)
    if (g.moe())
        ask.helper_idle = [&](std::string& why, std::string& e) {
            Stage::Need n;
            Stage::Residents r;
            if (!Stage::need(first, n, e)) return false;
            const uint64_t room = n.all() + kDriverRounding + first.keep_free;
            if (!Stage::residents(first, free_of(first.device) - room, free_of(first.helper), r, e)) return false;
            if (r.helper_n == 0) why = "card " + std::to_string(first.device) + " has room for every expert and a helper card none to compute";
            return true;
        };
    const auto cut = [&](Stage::Setup& a, Stage::Setup& b) {
        // the layers divide as the shares do, or as the cards' free memory
        const double share = req.gpus.given.size() == 2 ? req.gpus.given[0] : static_cast<double>(free.front()) / static_cast<double>(free.front() + free[1]);
        const int at = req.gpus.diag_cut > 0 && req.gpus.diag_cut < g.n_layers ? req.gpus.diag_cut : std::clamp(static_cast<int>(std::lround(share * g.n_layers)), 1, g.n_layers - 1);
        a.last = b.first = at;
        a.helper = b.helper = -1;
        b.device = devices.back();
    };
    return basalt::oldgpu::lay(ask, first, out.later, fits, cut, out.laid, err);
}

void Model::plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    struct Read {
        Pack pack;
        std::string err;
        bool ok = false;
    };
    const auto none = [&](const std::string& why) { p.reason = "gemma4: " + why; };
    if (ask.req.paths.empty()) return none("no model path");
    const Read& read = ask.reads->get<Read>([&](Read& r) { r.ok = open_pack(ask.req.paths.front(), r.pack, r.err); });
    if (!read.ok) return none(read.err);
    const Geometry& g = read.pack.geo;
    // what plan() refuses before it lays anything
    if (const std::string why = Stage::refusal(read.pack); !why.empty()) return none(why);
    if (const std::string why = too_many(ask.req.sessions); !why.empty()) return none(why);
    if (ask.req.vision) return none("this card's runtime reads no images yet");
    if (!ask.kv.empty() && ask.kv != "fp16") return none("this card's runtime keeps its K/V in FP16");
    p.kv = "fp16";
    p.context = ask.context > 0 ? ask.context : default_context(g);
    p.longest = g.context_length;
    p.host.available = ask.host_available;
    if (g.context_length > 0 && p.context > g.context_length) return (void) (p.why = "--max-context " + std::to_string(p.context) + " is over the model's " + std::to_string(g.context_length));
    std::vector<uint64_t> free;
    for (const model::CardRoom& c : ask.cards) free.push_back(c.free);
    Lay l;
    std::string err;
    if (!lay(ask.req, read.pack, nullptr, p.context, free, l, err)) return none(err);
    if (!l.laid.refusal.empty()) return (void) (p.why = l.laid.refusal);
    const bool split = l.laid.cards == basalt::oldgpu::Laid::Cards::split, peer = l.laid.cards == basalt::oldgpu::Laid::Cards::peer;
    const auto card = [&](size_t i, const char* role) -> model::CardMemory& {
        model::CardMemory& c = p.cards.emplace_back();
        c.device = l.devices[i], c.visible = ask.cards[i].visible, c.role = role;
        c.free = free[i], c.total = ask.cards[i].total, c.reclaimed = ask.cards[i].reclaimed;
        return c;
    };
    const Stage::Setup* stages[] = {&l.first, split ? &l.later : nullptr};
    for (size_t i = 0; i < 2 && stages[i] != nullptr; ++i) {
        const Stage::Setup& s = *stages[i];
        Stage::Need n;
        if (!Stage::need(s, n, err)) return none(err);
        model::CardMemory& c = card(i, i == 0 ? "main" : "split");
        c.reserve = s.keep_free;
        c.weights = n.weights, c.kv = n.kv_start, c.kv_full = n.kv, c.workspace = n.buffers, c.runtime = kDriverRounding;
        c.kv_per_token = n.kv_token;
        // at the start the full layers' cells hold their first step, and experts the rest of what the whole context takes
        const auto left = [&](uint64_t kv) {
            const uint64_t taken = c.weights + kv + c.workspace + c.runtime + c.reserve;
            return taken < c.free ? c.free - taken : 0;
        };
        Stage::Residents now, full;
        const uint64_t helper_free = peer ? free[1] : 0;
        if (!Stage::residents(s, left(n.kv_start), helper_free, now, err) || !Stage::residents(s, left(n.kv), helper_free, full, err)) return none(err);
        c.experts = now.n, c.experts_full = full.n, c.expert_bytes = now.bytes;
        p.experts_total += n.experts, p.experts_total_bytes += n.expert_bytes;
        int64_t held = now.n;
        uint64_t held_bytes = now.bytes;
        if (peer) {
            model::CardMemory& h = card(1, "peer");
            h.reserve = s.keep_free, h.runtime = now.helper_fixed;
            h.experts = now.helper_n, h.experts_full = full.helper_n, h.expert_bytes = now.helper_bytes;
            held += now.helper_n, held_bytes += now.helper_bytes;
        }
        p.host.experts += n.experts - std::min(n.experts, held);
        p.host.expert_bytes += n.expert_bytes - std::min(n.expert_bytes, held_bytes);
    }
}

model::Result Model::plan(const model::LoadRequest& req, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    const auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "gemma4: " + e}; };
    if (req.paths.empty()) return fail("no model path");
    if (const std::string why = too_many(req.sessions); !why.empty()) return {model::Status::Refused, "gemma4: " + why};
    if (req.vision) return {model::Status::NotImplemented, "gemma4: this card's runtime reads no images yet"};
    if (!req.kv.empty() && req.kv != "fp16") return {model::Status::NotImplemented, "gemma4: this card's runtime keeps its K/V in FP16"};
    if (!open_pack(req.paths.front(), pack_, err_)) return fail(err_);
    const Geometry& g = pack_.geo;
    if (const std::string why = Stage::refusal(pack_); !why.empty()) return {model::Status::NotImplemented, "gemma4: " + why};
    desc_.arch = kArch;
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd, desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert, desc_.n_expert_used = g.n_used, desc_.n_ff_exp = g.n_ff_exp;
    desc_.context_length = g.context_length;
    context_ = req.max_context > 0 ? req.max_context : default_context(g);
    if (g.context_length > 0 && context_ > g.context_length)
        return fail("--max-context " + std::to_string(context_) + " is over the model's " + std::to_string(g.context_length));
    auto map = platform::MappedFile::open_ro(req.paths.front(), &err_);
    if (!map) return fail(err_);
    map_ = std::move(*map);

    Lay l;
    std::vector<uint64_t> free;
    const std::vector<model::GpuCards::Card>& cards = req.gpus.cards;
    for (size_t i = 0; i < std::max<size_t>(1, std::min<size_t>(2, cards.size())); ++i) {
        const core::OnDevice on(cards.empty() ? 0 : cards[i].device);
        size_t f = 0, all = 0;
        if (const cudaError_t e = core::gpu_mem_info(&f, &all); e != cudaSuccess) return fail(std::string("free memory: ") + cudaGetErrorString(e));
        free.push_back(f);
    }
    backend::common::set_cpu_threads(req.pool_workers);
    if (!lay(req, pack_, map_.data(), context_, free, l, err_)) return fail(err_);
    const basalt::oldgpu::Laid& laid = l.laid;
    Stage::Setup &first = l.first, &later = l.later;
    if (!laid.refusal.empty()) return fail(laid.refusal);
    for (const std::string& line : laid.told) basalt::log::info("basalt gemma4", "%s", line.c_str());
    for (const std::string& line : laid.warned) basalt::log::warn("basalt gemma4", "%s", line.c_str());
    const bool split = laid.cards == basalt::oldgpu::Laid::Cards::split;
    chunk_ = laid.chunk, window_ = first.window;
    if (laid.cards == basalt::oldgpu::Laid::Cards::peer) two_cards_ = "peer";
    if (split) two_cards_ = "split:" + std::to_string(first.last) + "/" + std::to_string(g.n_layers);
    if (const TensorRef* t = pack_.find("token_embd.weight")) trunk_host_ = t->bytes;
    if (!open_stages(first, split ? &later : nullptr, static_cast<size_t>(chunk_) * static_cast<size_t>(g.n_embd), err_)) return fail(err_);
    // the status word of an option that rounds more than the exact form: only where it took effect, on every card
    if (req.prompt_attention_fast && std::all_of(stages_.begin(), stages_.end(), [](const Stage* t) { return t->on_cores(); })) rounding_ = "prompt-attention";
    std::vector<std::string> queues;
    if (!choose_queues(req.side_queues, queues)) return fail(err_);
    for (const std::string& line : queues) basalt::log::info("basalt gemma4", "%s", line.c_str());
    for (const Stage* t : stages_)
        basalt::log::info("basalt gemma4", "card %d: %d layers, experts: %lld of %lld in VRAM (%.2f GiB), %.2f GiB held in RAM, context %lld, fp16 KV %.2f GiB now, %d tokens of a prompt at a time, attention %s",
                          t->device(), t->layers(), static_cast<long long>(t->experts().slots()), static_cast<long long>(t->experts().total()),
                          static_cast<double>(t->experts().bytes()) / kGiB, static_cast<double>(t->experts().held_bytes()) / kGiB, static_cast<long long>(context_),
                          static_cast<double>(t->kv_bytes()) / kGiB, t->chunk(), !t->on_cores() ? "fp32" : req.prompt_attention_fast ? "on tensor cores, a prompt rounded once" : "on tensor cores");
    if (first.chats > 1) {
        uint64_t rings = 0;
        for (const Stage* t : stages_) rings += t->ring_bytes();
        basalt::log::info("basalt gemma4", "%d conversations: sliding windows of %.0f MiB each on the cards, and %s for the other layers' K/V; while several write, each writes a token a pass%s",
                          first.chats, static_cast<double>(rings) / 1048576.0, g.moe() ? "one context's room together" : "a whole context's room each", window_ > 1 ? ", and the windows of --spec are for one that writes alone" : "");
    }
    return {};
}

model::Result Model::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (stages_.empty()) return {model::Status::Error, "gemma4: the model is not planned"};
    if (req.sessions <= 1) {   // one conversation: the model itself, and nothing ever selects
        sessions.push_back(model::make_conversation_session(*this, "fp16"));
        return {};
    }
    open_chats(req.sessions);
    for (int i = 0; i < req.sessions; ++i) {
        slots_.push_back(model::conversation_slot(*this, *this, i));
        sessions.push_back(model::make_slot_session(*slots_.back(), *this, i, "fp16"));
    }
    return {};
}

std::vector<model::ConversationCells> Model::cells(int64_t positions) const {
    std::vector<model::ConversationCells> all;
    for (const Stage* s : stages_)
        for (const Stage::FullCells& c : s->full_cells()) {
            const size_t row = static_cast<size_t>(c.n_kv) * static_cast<size_t>(c.hd) * 2;
            if (c.k == nullptr) {   // keys are the values: one cache a position
                const basalt::oldgpu::CacheRows one[] = {{c.v, row}};
                all.push_back(basalt::oldgpu::cells_of(s->device(), positions, c.n_kv, c.hd, one));
            } else {
                const basalt::oldgpu::CacheRows two[] = {{c.k, row}, {c.v, row}};
                all.push_back(basalt::oldgpu::cells_of(s->device(), positions, c.n_kv, c.hd, two));
            }
        }
    return all;
}

}  // namespace basalt::models::gemma4::oldgpu
