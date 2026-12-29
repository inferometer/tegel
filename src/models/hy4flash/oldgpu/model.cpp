// src/models/hy4flash/oldgpu/model.cpp - see model.hpp.
#include "models/hy4flash/oldgpu/model.hpp"

#include "backend/common/cpu_expert_run.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/system.hpp"
#include "models/hy4flash/engram.hpp"
#include "models/hy4flash/meta.hpp"
#include "models/hy4flash/oldgpu/kernels.hpp"
#include "oldgpu/cells.hpp"
#include "oldgpu/lay.hpp"
#include "oldgpu/token_rows.hpp"

#include <algorithm>
#include <cstdio>
#include <utility>

namespace basalt::models::hy4flash::oldgpu {

namespace {

constexpr int64_t kContext = 32768;   // without --max-context
constexpr int kLeastChunk = 512;      // a card too small for this many rows of a prompt at a time is refused
constexpr int kReserveMib = 512;      // the room the expert tier never grows into; NemoChonk's figure, not measured for this model
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

/// Every (MoE layer, expert), the profile's order first. A profile of Basalt's may count a drafter's layers after the model's.
bool rank_experts(const std::string& profile, const Pack& p, std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err) {
    const int64_t layers = p.geo.n_layers - p.geo.n_dense, experts = p.geo.n_expert;
    std::vector<std::pair<int32_t, int32_t>> listed;
    int64_t slots = 0;
    if (!profile.empty() && !core::read_expert_profile(core::FileRange(profile), layers, experts, listed, slots, err)) return false;
    std::vector<uint8_t> seen(static_cast<size_t>(layers * experts), 0);
    const auto add = [&](int32_t l, int32_t e) {
        if (l < 0 || l >= layers || e < 0 || e >= experts) return;
        uint8_t& s = seen[static_cast<size_t>(l * experts + e)];
        if (s == 0) ranked.emplace_back(l, e);
        s = 1;
    };
    for (const auto& [l, e] : listed) add(l, e);
    for (int32_t e = 0; e < experts; ++e)
        for (int32_t l = 0; l < layers; ++l) add(l, e);
    return true;
}

std::string gib(uint64_t b) {
    char t[32];
    std::snprintf(t, sizeof t, "%.2f GiB", static_cast<double>(b) / kGiB);
    return t;
}

/// `why` stays empty when the card holds the stage for this context, and the helper, if there is one, a layer's experts.
bool fits(const Stage::Setup& s, std::string& why, std::string& err) {
    Stage::Need need;
    if (!Stage::need(s, need, err)) return false;
    const auto room = [&](int device, uint64_t& free) {
        const core::OnDevice on(device);
        size_t f = 0, all = 0;
        const cudaError_t e = core::gpu_mem_info(&f, &all);
        free = f;
        if (e != cudaSuccess) err = std::string("free memory: ") + cudaGetErrorString(e);
        return e == cudaSuccess;
    };
    uint64_t main = 0, helper = 0;
    if (!room(s.device, main) || (s.helper >= 0 && !room(s.helper, helper))) return false;
    uint64_t experts = 0;
    for (const ExpertLayer& l : s.pack->experts) experts = std::max(experts, static_cast<uint64_t>(s.pack->geo.n_expert) * l.blob_bytes);
    if (need.main + s.keep_free > main)
        why = "layers " + std::to_string(s.first) + " to " + std::to_string(s.last - 1) + " take " + gib(need.main + s.keep_free) + " on card " + std::to_string(s.device) +
              " with a context of " + std::to_string(s.context) + " and " + std::to_string(s.chunk) + " rows of a prompt at a time, and " + gib(main) + " are free";
    else if (s.helper >= 0 && need.helper + s.keep_free + experts > helper)
        why = "the helper has room for less than a layer's experts, " + gib(helper) + " free";
    return true;
}

}  // namespace

model::Result Model::plan(const model::LoadRequest& req, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    const auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "hy4flash: " + e}; };
    if (req.paths.empty()) return fail("no model path");
    if (req.sessions > 1) return {model::Status::Refused, "hy4flash: one slot only on this card"};
    if (req.vision) return {model::Status::NotImplemented, "hy4flash: this card's runtime reads no images yet"};
    if (!req.kv.empty() && req.kv != "fp16" && req.kv != "fp8") return {model::Status::Refused, "hy4flash: --kv " + req.kv + ": this card's runtime keeps fp16 rows (the default) or fp8"};
    if (req.ple_io != "direct") return {model::Status::NotImplemented, "hy4flash: --ple-io " + req.ple_io + ": this card's runtime reads the Engram table from the file (direct)"};
    if (req.route.tail_skip != 0) return {model::Status::Refused, "hy4flash: this runtime skips no experts"};
    if (req.route.prior != 0.0f) return {model::Status::NotImplemented, "hy4flash: --route-prior is not on this card's runtime yet"};
    if (!open_pack(req.paths.front(), pack_, err_)) return fail(err_);
    const Geometry& g = pack_.geo;
    desc_.arch = kArch;
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd, desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert, desc_.n_expert_used = g.n_used, desc_.n_ff_exp = g.n_ff_exp, desc_.n_expert_shared = g.n_shared;
    desc_.context_length = g.context_length;
    context_ = req.max_context > 0 ? req.max_context : kContext;
    if (g.context_length > 0 && context_ > g.context_length) return fail("--max-context " + std::to_string(context_) + " is over the model's " + std::to_string(g.context_length));
    if (g.n_dense != 1 || g.n_layers < 3) return fail("a layout this card's runtime does not run: one leading dense block, then layers with experts");
    auto map = platform::MappedFile::open_ro(req.paths.front(), &err_);
    if (!map) return fail(err_);
    map_ = std::move(*map);

    // the Engram table: its rows as the file has them, and each layer's norm weights
    const EngramInfo& en = pack_.engram;
    if (en.present) {
        // 43 is the GGUF's id of E4M3 rows, 44 the pack's; the rows are the same bytes
        engram_type_ = en.type == 43 ? static_cast<int>(backend::QuantFormat::F8_E4M3) : en.type;
        const bool typed = en.type == 43 || en.type == 44 || en.type == 30 || en.type == 20;
        if (!typed || en.row_values != Stage::kEngramValues || basalt::oldgpu::TokenRows{engram_type_, nullptr, 1, en.row_values}.row_bytes() != en.row_bytes)
            return fail("the Engram table's rows (type " + std::to_string(en.type) + ", " + std::to_string(en.row_bytes) + " bytes) are not E4M3, BF16 or IQ4_NL rows of 96 values");
        for (const int l : en.layers) {
            const TensorRef* t = pack_.find(l, "engram_lookup_norm.weight");
            if (t == nullptr || t->type != 0 || t->bytes != static_cast<uint64_t>(en.n_cols()) * en.row_values * 4) return fail("layer " + std::to_string(l) + " has no engram_lookup_norm.weight in F32");
            lookup_norm_.push_back(reinterpret_cast<const float*>(map_.data() + t->offset));
        }
        engram_ = std::make_unique<ngram::PleReader>();
        if (!engram_->open(en.path.empty() ? req.paths.front() : en.path, en.file_offset, en.rows, 256, uint64_t{1} << 20, err_, en.row_bytes)) return fail("the Engram table: " + err_);
        basalt::log::info("basalt hy4flash", "Engram table: %llu rows of %d values as %s, read from %s", static_cast<unsigned long long>(en.rows), en.row_values,
                          en.type == 30 ? "BF16 (the checkpoint's)" : en.type == 20 ? "IQ4_NL (the GGUF's rounding)" : "E4M3 (Basalt's rounding)",
                          en.path.empty() ? "the pack" : en.path.c_str());
    }

    Stage::Setup s;
    s.pack = &pack_;
    s.file = map_.data();
    s.device = req.gpus.cards.empty() ? 0 : req.gpus.cards.front().device;
    s.last = g.n_layers;
    s.context = context_;
    s.fp8_kv = req.kv == "fp8";
    s.window = window_ = std::clamp(req.spec, 1, kWindow);
    // A window verifies drafts whoever makes them: the program's, copied from the context (--suffix-draft), work here. The
    // model's own drafters do not: DFly2 and DFly2.1 are not ported.
    if (req.draft) basalt::log::warn("basalt hy4flash", "this card's runtime has no DFly drafter yet: windows of %d verify only the drafts copied from the context", window_);
    const int reserve = req.vram_reserve_given ? req.vram_reserve_mib : models::old_gpu_reserve_mib(kReserveMib, platform::gpu_memory_pages());
    s.cpu_share = req.prefill_cpu_share;
    backend::common::set_cpu_threads(req.pool_workers);
    s.keep_free = static_cast<uint64_t>(std::max(0, reserve)) << 20;
    s.keep_free += core::pin_mapping_bytes(pack_.experts_range.bytes);   // the tables of the experts held in page-locked RAM
    if (!rank_experts(req.expert_profile, pack_, s.ranked, err_)) return fail(err_);
    s.engram = [this](const int32_t* tokens, int rows, int64_t pos0, float* out, std::string& err) { return engram_rows(tokens, rows, pos0, out, err); };
    std::vector<int> devices;
    for (const model::GpuCards::Card& c : req.gpus.cards) devices.push_back(c.device);
    if (devices.empty()) devices.push_back(s.device);
    s.half_cores = core::devices_tensor_cores(devices);

    basalt::oldgpu::LayAsk ask;
    ask.chunk = static_cast<int>(std::min<int64_t>(kChunk, context_));
    ask.least_chunk = std::min(kLeastChunk, ask.chunk);
    ask.context = context_;
    ask.two = req.gpus.cards.size() > 1;
    ask.helper_device = ask.two ? req.gpus.cards[1].device : -1;
    ask.mode = req.gpus.mode == program::GpuMode::Peer ? basalt::oldgpu::LayAsk::Mode::peer
               : req.gpus.mode == program::GpuMode::Split ? basalt::oldgpu::LayAsk::Mode::split : basalt::oldgpu::LayAsk::Mode::automatic;
    ask.share_given = !req.gpus.given.empty();
    // The dense layers alone are about 6 GiB: on two 8 GB cards only a split leaves room for experts, so the split is tried
    // first. The helper's shortest chunk is NemoChonk's measured rule, borrowed until this model has its own.
    ask.helper_first = false;
    const auto cut = [&](Stage::Setup& first, Stage::Setup& later) {
        const std::vector<model::GpuCards::Card>& c = req.gpus.cards;
        const double share = req.gpus.given.size() == 2 ? req.gpus.given[0] : static_cast<double>(c[0].free) / static_cast<double>(c[0].free + c[1].free);
        // the last card also holds the output matrix: the layers divide by the shares, a layer with experts on each side
        later.first = first.last = std::clamp(static_cast<int>(share * g.n_layers + 0.5), g.n_dense + 1, g.n_layers - 1);
        later.device = c[1].device;
        later.engram = nullptr;   // its rows come with the streams
    };
    basalt::oldgpu::Laid laid;
    Stage::Setup later;
    if (!basalt::oldgpu::lay(ask, s, later, fits, cut, laid, err_)) return fail(err_);
    if (!laid.refusal.empty()) return fail(laid.refusal);
    for (const std::string& l : laid.told) basalt::log::info("basalt hy4flash", "%s", l.c_str());
    for (const std::string& l : laid.warned) basalt::log::warn("basalt hy4flash", "%s", l.c_str());
    chunk_ = laid.chunk;
    const bool split = laid.cards == basalt::oldgpu::Laid::Cards::split;
    two_cards_ = split ? "split:" + std::to_string(later.first) + "/" + std::to_string(g.n_layers) : laid.cards == basalt::oldgpu::Laid::Cards::peer ? "peer" : "";
    if (const TensorRef* t = pack_.find("token_embd.weight")) trunk_host_ = t->bytes;
    if (req.hold_checkpoints) {
        const core::OnDevice on(s.device);
        // the window layers' rings and the indexer's open groups (Stage::running_state), about 25 MiB
        const uint64_t ring = static_cast<uint64_t>(g.window + Stage::kAttend) * static_cast<uint64_t>(g.kv_lora + g.rope_dim) * 2;
        uint64_t state = 0;
        for (int l = 0; l < g.n_layers; ++l) state += g.swa[static_cast<size_t>(l)] ? ring : uint64_t{2} * (Stage::kAttend + 8) * static_cast<uint64_t>(g.idx_dim) * 4;
        req.hold_checkpoints(state, context_);
    }
    if (!open_stages(s, split ? &later : nullptr, Stage::across_floats(pack_, chunk_), err_)) return fail(err_);
    for (const Stage* t : stages_)
        basalt::log::info("basalt hy4flash", "card %d: %d layers, experts: %lld of %lld in VRAM (%.2f GiB), %.2f GiB held in RAM, context %lld, %s KV %.2f of %.2f GiB, prompt chunks of %d",
                          t->device(), t->layers(), static_cast<long long>(t->experts().slots()), static_cast<long long>(t->experts().total()),
                          static_cast<double>(t->experts().bytes()) / kGiB, static_cast<double>(t->experts().held_bytes()) / kGiB, static_cast<long long>(context_),
                          t->fp8_kv() ? "fp8" : "fp16", static_cast<double>(t->kv_bytes()) / kGiB, static_cast<double>(t->most_kv_bytes()) / kGiB, chunk_);
    return {};
}

model::Result Model::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (stages_.empty()) return {model::Status::Error, "hy4flash: the model is not planned"};
    sessions.push_back(model::make_conversation_session(*this, first_->fp8_kv() ? "fp8" : "fp16"));
    return {};
}

bool Model::reset() {
    history_.clear();
    return Staged<Stage>::reset();
}

bool Model::engram_rows(const int32_t* tokens, int rows, int64_t pos0, float* out, std::string& err) {
    const EngramInfo& en = pack_.engram;
    if (!en.present) return true;
    if (pos0 < 0 || static_cast<int64_t>(history_.size()) < pos0)
        return err = "the tokens before position " + std::to_string(pos0) + " are not known here: a row's Engram rows are hashed from it and the two before it", false;
    history_.resize(static_cast<size_t>(pos0));   // a window kept short, or a state that came back: what follows is fed again
    history_.insert(history_.end(), tokens, tokens + rows);
    const size_t cols = static_cast<size_t>(en.n_cols()), W = static_cast<size_t>(en.row_values), layers = en.layers.size(), R = static_cast<size_t>(rows);
    const size_t block = static_cast<size_t>(chunk_) * (cols * W + 1);   // Stage::engram_floats: a layer's values, then its rows' validity
    ids_.resize(layers * R * cols);
    raw_.resize(ids_.size() * en.row_bytes);
    for (size_t e = 0; e < layers; ++e) {
        float* valid = out + e * block + static_cast<size_t>(chunk_) * cols * W;
        for (size_t r = 0; r < R; ++r) {
            const int64_t p = pos0 + static_cast<int64_t>(r);
            const int32_t prev1 = p >= 1 ? history_[static_cast<size_t>(p - 1)] : -1, prev2 = p >= 2 ? history_[static_cast<size_t>(p - 2)] : -1;
            engram_ids(en, static_cast<int>(e), tokens[r], prev1, prev2, p, false, ids_.data() + (e * R + r) * cols, valid[r]);
            if (valid[r] == 0.0f) std::fill_n(ids_.data() + (e * R + r) * cols, cols, 0u);   // a row without an n-gram: its values are masked
        }
    }
    // every layer's rows at once: the ids need the tokens only, so no layer waits for the table
    const ngram::PleReader::Ticket t = engram_->issue(ids_.data(), ids_.size(), raw_.data());
    if (!engram_->collect(t, err)) return err = "the Engram table: " + err, false;
    const basalt::oldgpu::TokenRows read{engram_type_, raw_.data(), static_cast<int64_t>(ids_.size()), static_cast<int>(W)};
    float v[Stage::kEngramValues];
    for (size_t e = 0; e < layers; ++e) {
        const float* valid = out + e * block + static_cast<size_t>(chunk_) * cols * W;
        for (size_t r = 0; r < R; ++r)
            for (size_t c = 0; c < cols; ++c) {
                const size_t i = (e * R + r) * cols + c;
                read.row(static_cast<int64_t>(i), 1.0f, v);
                engram_norm_row(v, lookup_norm_[e] + c * W, valid[r], static_cast<int>(W), out + e * block + (r * cols + c) * W);
            }
    }
    return true;
}

std::vector<model::ConversationCells> Model::cells(int64_t positions) const {
    std::vector<model::ConversationCells> all;
    const Geometry& g = pack_.geo;
    for (const Stage* s : stages_)
        for (int l = 0; l < s->n_caches(); ++l) {
            const Stage::Cache c = s->cache(l);
            all.push_back(basalt::oldgpu::cells_of(s->device(), positions, 1, g.kv_lora + g.rope_dim, {{c.kv, s->kv_row_bytes()}, {c.pooled, Stage::kPooledBytes}}, s->fp8_kv() ? 2 : 0));
        }
    return all;
}

}  // namespace basalt::models::hy4flash::oldgpu
