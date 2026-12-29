// src/models/gemma4/oldgpu/model.cpp - see model.hpp.
#include "models/gemma4/oldgpu/model.hpp"

#include "backend/common/cpu_expert_run.hpp"
#include "backend/common/weight_memory.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "models/gemma4/meta.hpp"
#include "oldgpu/cells.hpp"
#include "oldgpu/expert_ranking.hpp"
#include "oldgpu/lay.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

namespace basalt::models::gemma4::oldgpu {

namespace {

constexpr int64_t kContext = 32768;   // without --max-context
constexpr int kReserveMib = 512;      // a card leaves free without --vram-reserve-mib (Inkling's figure for these cards, not measured for Gemma 4)
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
// --side-queues auto: rows written each way in turn (kept short: the start waits for it), in the order one queue, beside,
// beside, one queue; and the share of the time the side queue has to save to be taken
constexpr int kQueueRows = 24, kQueueWarm = 4, kQueueWindow = 4;
constexpr double kQueueGain = 0.01;
constexpr uint64_t kDriverRounding = 16 * backend::WeightMemory::kPage;   // what the driver rounds each of the tier's allocations up to, which the count leaves out

std::string gib(uint64_t b) {
    char t[32];
    std::snprintf(t, sizeof t, "%.2f GiB", static_cast<double>(b) / kGiB);
    return t;
}

int capability(int device) {
    cudaDeviceProp p;
    return cudaGetDeviceProperties(&p, device) == cudaSuccess ? p.major * 10 + p.minor : 0;
}

}  // namespace

std::string& Model::side_queues() {
    static std::string setting = "auto";
    return setting;
}

bool Model::choose_queues(std::vector<std::string>& told) {
    const std::string& setting = side_queues();
    bool one = setting == "on", few = setting == "on";
    const auto use = [&](bool a, bool b) {
        for (Stage* s : stages_) s->beside(a, b);
    };
    const int window = std::min(window_, kQueueWindow);
    const int64_t positions = 2 * kQueueWarm + 2 * kQueueRows;   // of the longer of the two timings, the windows'
    if (setting == "auto" && pack_.geo.moe() && context_ >= positions * std::max(1, window)) {
        int64_t fed = 0;
        // `n` rows, `rows` at a time, of ordinary tokens; the seconds until the cards have computed them
        const auto write = [&](int n, int rows, bool beside, double& seconds) {
            use(beside, beside);
            const auto from = std::chrono::steady_clock::now();
            for (int i = 0; i < n; i += rows) {
                int32_t ids[kQueueWindow];
                for (int r = 0; r < rows; ++r) ids[r] = static_cast<int32_t>(1000 + (fed++ * 7919) % std::max<int64_t>(1, pack_.geo.n_vocab - 2000));
                if (!feed(ids, rows, false)) return false;
                for (Stage* s : stages_)
                    if (!s->drain(err_)) return false;
            }
            seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
            return true;
        };
        const auto time = [&](int rows, const char* what, bool& beside) {
            double warm = 0.0, plain = 0.0, aside = 0.0;
            const int half = kQueueRows / 2 * rows;
            if (!reset() || !write(kQueueWarm * rows, rows, false, warm) || !write(kQueueWarm * rows, rows, true, warm) || !write(half, rows, false, plain) ||
                !write(half, rows, true, aside) || !write(half, rows, true, aside) || !write(half, rows, false, plain))
                return false;
            beside = aside < plain * (1.0 - kQueueGain);
            char line[200];
            std::snprintf(line, sizeof line, "--side-queues auto: %s %s, %.2f ms with the MLP in a queue beside the experts against %.2f in one queue (%d each)",
                          what, beside ? "on" : "off", aside * 1000.0 / kQueueRows, plain * 1000.0 / kQueueRows, kQueueRows);
            told.push_back(line);
            return true;
        };
        const std::string windows = "a window of " + std::to_string(window) + " rows";
        if (!time(1, "a single row", one) || (window > 1 && !time(window, windows.c_str(), few)) || !reset()) return false;
    }
    use(one, few);
    return true;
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
    first.cpu_share = req.prefill_cpu_share;
    first.keep_free = static_cast<uint64_t>(std::max(0, req.vram_reserve_given ? req.vram_reserve_mib : kReserveMib)) << 20;
    first.least_cc = capability(devices.front());
    for (const int d : devices) first.least_cc = std::min(first.least_cc, capability(d));
    first.half_cores = core::devices_tensor_cores({devices.front(), devices.back()});
    first.side_queues = side_queues() != "off";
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
        c.weights = n.weights, c.kv = n.kv_start, c.kv_full = n.kv, c.workspace = n.buffers + n.later, c.runtime = kDriverRounding;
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
    if (req.sessions > 1) return {model::Status::Refused, "gemma4: one slot only on this card"};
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
    std::vector<std::string> queues;
    if (!choose_queues(queues)) return fail(err_);
    for (const std::string& line : queues) basalt::log::info("basalt gemma4", "%s", line.c_str());
    for (const Stage* t : stages_)
        basalt::log::info("basalt gemma4", "card %d: %d layers, experts: %lld of %lld in VRAM (%.2f GiB), %.2f GiB held in RAM, context %lld, fp16 KV %.2f GiB now, %d tokens of a prompt at a time, attention %s",
                          t->device(), t->layers(), static_cast<long long>(t->experts().slots()), static_cast<long long>(t->experts().total()),
                          static_cast<double>(t->experts().bytes()) / kGiB, static_cast<double>(t->experts().held_bytes()) / kGiB, static_cast<long long>(context_),
                          static_cast<double>(t->kv_bytes()) / kGiB, t->chunk(), t->on_cores() ? "on tensor cores" : "fp32");
    return {};
}

model::Result Model::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (stages_.empty()) return {model::Status::Error, "gemma4: the model is not planned"};
    sessions.push_back(model::make_conversation_session(*this, "fp16"));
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
