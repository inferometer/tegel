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
#include <cmath>
#include <cstdio>

namespace basalt::models::gemma4::oldgpu {

namespace {

constexpr int64_t kContext = 32768;   // without --max-context
constexpr int kReserveMib = 512;      // a card leaves free without --vram-reserve-mib (Inkling's figure for these cards, not measured for Gemma 4)
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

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
    context_ = req.max_context > 0 ? req.max_context : g.context_length > 0 ? std::min(kContext, g.context_length) : kContext;
    if (g.context_length > 0 && context_ > g.context_length)
        return fail("--max-context " + std::to_string(context_) + " is over the model's " + std::to_string(g.context_length));
    auto map = platform::MappedFile::open_ro(req.paths.front(), &err_);
    if (!map) return fail(err_);
    map_ = std::move(*map);

    const std::vector<model::GpuCards::Card>& cards = req.gpus.cards;
    std::vector<int> devices{cards.empty() ? 0 : cards.front().device};
    if (cards.size() > 1) devices.push_back(cards[1].device);
    std::vector<uint64_t> free;
    for (const int device : devices) {
        const core::OnDevice on(device);
        size_t f = 0, all = 0;
        if (const cudaError_t e = core::gpu_mem_info(&f, &all); e != cudaSuccess) return fail(std::string("free memory: ") + cudaGetErrorString(e));
        free.push_back(f);
    }
    backend::common::set_cpu_threads(req.pool_workers);

    Stage::Setup first;
    first.pack = &pack_, first.file = map_.data();
    first.device = devices.front();
    first.last = g.n_layers;
    first.context = context_;
    first.window = std::clamp(req.spec, 1, kWindow);
    first.cpu_share = req.prefill_cpu_share;
    first.keep_free = static_cast<uint64_t>(std::max(0, req.vram_reserve_given ? req.vram_reserve_mib : kReserveMib)) << 20;
    first.least_cc = capability(devices.front());
    for (const int d : devices) first.least_cc = std::min(first.least_cc, capability(d));
    first.half_cores = core::devices_tensor_cores({devices.front(), devices.back()});
    if (g.moe() && !basalt::oldgpu::rank_experts(req.expert_profile, g.n_layers, g.n_expert, first.ranked, err_)) return fail(err_);

    basalt::oldgpu::LayAsk ask;
    ask.chunk = static_cast<int>(std::min<int64_t>(kChunk, context_));
    ask.least_chunk = std::min(ask.chunk, Stage::kPiece);
    ask.helper_chunk = std::min(ask.chunk, 1024);   // NemoChonk's measured rule (oldgpu/lay.hpp): borrowed, not measured for Gemma 4
    ask.context = context_;
    ask.two = devices.size() > 1;
    ask.helper_device = ask.two ? devices[1] : -1;
    ask.mode = req.gpus.mode == program::GpuMode::Peer ? basalt::oldgpu::LayAsk::Mode::peer
               : req.gpus.mode == program::GpuMode::Split ? basalt::oldgpu::LayAsk::Mode::split : basalt::oldgpu::LayAsk::Mode::automatic;
    ask.share_given = !req.gpus.given.empty();
    // a helper card computes experts: a dense model has none, and its second card takes layers
    ask.helper_first = g.moe();
    if (!g.moe() && ask.mode == basalt::oldgpu::LayAsk::Mode::peer) return fail("--gpu-mode peer: a dense model has no experts for a helper card; use --gpu-mode split");
    const auto free_of = [&](int device) { return device == devices.front() ? free.front() : free.back(); };
    const auto fits = [&](const Stage::Setup& s, std::string& why, std::string& err) {
        Stage::Need n;
        if (!Stage::need(s, n, err)) return false;
        // the count leaves out what the driver rounds each of the tier's allocations up to
        const uint64_t room = n.all() + 16 * backend::WeightMemory::kPage + s.keep_free;
        if (room > free_of(s.device))
            why = "layers " + std::to_string(s.first) + " to " + std::to_string(s.last - 1) + " take " + gib(room) + " on card " + std::to_string(s.device) + " with a context of " +
                  std::to_string(s.context) + " tokens and " + std::to_string(s.chunk) + " tokens of a prompt at a time, and " + gib(free_of(s.device)) + " are free";
        return true;
    };
    const auto cut = [&](Stage::Setup& a, Stage::Setup& b) {
        // the layers divide as the shares do, or as the cards' free memory
        const double share = req.gpus.given.size() == 2 ? req.gpus.given[0] : static_cast<double>(free.front()) / static_cast<double>(free.front() + free.back());
        const int at = req.gpus.diag_cut > 0 && req.gpus.diag_cut < g.n_layers ? req.gpus.diag_cut : std::clamp(static_cast<int>(std::lround(share * g.n_layers)), 1, g.n_layers - 1);
        a.last = b.first = at;
        a.helper = b.helper = -1;
        b.device = devices.back();
    };
    basalt::oldgpu::Laid laid;
    Stage::Setup later;
    if (!basalt::oldgpu::lay(ask, first, later, fits, cut, laid, err_)) return fail(err_);
    if (!laid.refusal.empty()) return fail(laid.refusal);
    for (const std::string& line : laid.told) basalt::log::info("basalt gemma4", "%s", line.c_str());
    for (const std::string& line : laid.warned) basalt::log::warn("basalt gemma4", "%s", line.c_str());
    const bool split = laid.cards == basalt::oldgpu::Laid::Cards::split;
    chunk_ = laid.chunk, window_ = first.window;
    if (laid.cards == basalt::oldgpu::Laid::Cards::peer) two_cards_ = "peer";
    if (split) two_cards_ = "split:" + std::to_string(first.last) + "/" + std::to_string(g.n_layers);
    if (const TensorRef* t = pack_.find("token_embd.weight")) trunk_host_ = t->bytes;
    if (!open_stages(first, split ? &later : nullptr, static_cast<size_t>(chunk_) * static_cast<size_t>(g.n_embd), err_)) return fail(err_);
    for (const Stage* t : stages_)
        basalt::log::info("basalt gemma4", "card %d: %d layers, experts: %lld of %lld in VRAM (%.2f GiB), %.2f GiB held in RAM, context %lld, fp16 KV %.2f GiB now, %d tokens of a prompt at a time",
                          t->device(), t->layers(), static_cast<long long>(t->experts().slots()), static_cast<long long>(t->experts().total()),
                          static_cast<double>(t->experts().bytes()) / kGiB, static_cast<double>(t->experts().held_bytes()) / kGiB, static_cast<long long>(context_),
                          static_cast<double>(t->kv_bytes()) / kGiB, t->chunk());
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
