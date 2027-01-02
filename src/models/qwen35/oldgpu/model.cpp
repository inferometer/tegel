// src/models/qwen35/oldgpu/model.cpp - see model.hpp.
#include "models/qwen35/oldgpu/model.hpp"

#include "backend/common/cpu_expert_run.hpp"
#include "backend/common/lowbit_decode.hpp"
#include "backend/common/lowbit_geometry.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/vision/preprocess.hpp"
#include "models/qwen35/meta.hpp"
#include "models/qwen35/sizing.hpp"
#include "oldgpu/cells.hpp"
#include "oldgpu/pack_form.hpp"
#include "oldgpu/token_rows.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <iterator>
#include <thread>
#include <utility>

namespace basalt::models::qwen35::oldgpu {
namespace {

constexpr int64_t kContext = 16384;      // without --max-context
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
/// What the driver takes beside the stage's own memory: the kernels at their first launch.
constexpr uint64_t kKernels = 192ull << 20;
/// --side-queues auto: the rows written each way after the warm ones, the widest window timed, the token they write, and the share
/// a queue of its own must save to be taken (Gemma 4's figures, oldgpu/side_ways.hpp).
constexpr int kQueueRows = 24, kQueueWarm = 4, kQueueWindow = 4;
/// The timing's text: 24 ordinary tokens spread evenly over the first 140,000 of the vocabulary (all of the ordinary type in
/// the 35B-A3B's file). No meaning is needed, only tokens as different as a text's.
constexpr int32_t kQueueTokens[kQueueRows] = {1000,  7000,  13000, 19000, 25000, 31000, 37000, 43000,  49000,  55000,  61000,  67000,
                                              73000, 79000, 85000, 91000, 97000, 103000, 109000, 115000, 121000, 127000, 133000, 139000};
constexpr double kQueueGain = 0.01, kQueueClear = 0.03;

std::string gib(uint64_t b) {
    char t[32];
    std::snprintf(t, sizeof t, "%.2f GiB", static_cast<double>(b) / kGiB);
    return t;
}

}  // namespace

Model::~Model() { cudaFreeHost(rows_h_); }

bool Model::place(const model::LoadRequest& req, std::vector<Stage::Setup>& setups) {
    const int layers = pack_.geo.n_layers;
    const uint64_t reserve = static_cast<uint64_t>(std::max(0, req.vram_reserve_given ? req.vram_reserve_mib : models::kQwen35Reserve.mib)) << 20;
    const std::vector<model::GpuCards::Card>& cards = req.gpus.cards;
    const int chats = std::max(1, req.sessions);
    std::vector<int64_t> free;
    for (size_t i = 0; i < std::clamp<size_t>(cards.size(), 1, 2); ++i) {
        Stage::Setup s;
        s.pack = &pack_;
        s.device = cards.empty() ? 0 : cards[i].device;
        s.last = layers;
        s.context = context_, s.chunk = static_cast<int>(std::min<int64_t>(chunk_, context_)), s.window = window_;
        s.mtp = mtp_, s.taps = block_.target_layers;
        s.chats = chats;
        s.threads = req.pool_workers;
        s.int8_kv = int8_kv_;
        setups.push_back(s);
        const core::OnDevice on(s.device);
        size_t f = 0, all = 0;
        if (const cudaError_t e = cudaMemGetInfo(&f, &all); e != cudaSuccess) return err_ = std::string("free memory: ") + cudaGetErrorString(e), false;
        free.push_back(static_cast<int64_t>(f) - static_cast<int64_t>(reserve + kKernels));
    }
    half_cores_ = core::devices_tensor_cores({setups.front().device, setups.back().device});
    using basalt::oldgpu::RowInputs;
    cards_ = {half_cores_, core::devices_least_cc({setups.front().device, setups.back().device})};
    const RowInputs asked = basalt::oldgpu::asked_row_inputs(req.row_inputs, cards_, row_file_);   // --row-inputs
    const bool rounded = basalt::oldgpu::row_inputs(asked, half_cores_, 0) != RowInputs::Fp32;
    few_rows_ = rounded;
    for (const Stage::Setup& s : setups) {   // q8_few_kernel's copies to shared memory: sm_80 and newer
        int major = 0;
        few_rows_ = few_rows_ && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, s.device) == cudaSuccess && major >= 8;
    }
    if (chats > 1) few_rows_ = false;   // several conversations write single rows, not copy windows
    // a window of copies needs no drafter and may be wider than a drafted one where the few-row kernel takes 16 rows in a pass
    lookup_ = windows(window_, few_rows_ && !mtp_, setups.front().chunk).copies;
    for (Stage::Setup& s : setups) s.window = lookup_;
    for (Stage::Setup& s : setups) s.half_cores = half_cores_, s.few_codes = rounded, s.few_fine = asked == RowInputs::Int16;   // few_codes: unless an MLP goes to host memory, below
    if (block_.present) {   // beside the last stage
        uint64_t bytes = 0;
        if (!basalt::oldgpu::Dflash2::need(drafter(nullptr), bytes, err_)) return false;
        free.back() -= static_cast<int64_t>(bytes);
    }
    /// The bytes setup i leaves free on its card, below 0 when it does not fit.
    const auto left = [&](size_t i, int64_t& out) {
        const uint64_t need = Stage::need(setups[i], err_);
        out = free[i] - static_cast<int64_t>(need);
        return need > 0;
    };
    if (setups.size() > 1) {
        const auto cut = [&](int at) { setups[0].last = setups[1].first = at; };
        if (req.gpus.given.size() == 2) {
            cut(std::clamp(static_cast<int>(std::lround(req.gpus.given[0] * layers)), 1, layers - 1));
        } else {   // where the first card leaves no more free than the second
            int lo = 1, hi = layers - 1;
            while (lo < hi) {
                int64_t a = 0, b = 0;
                cut((lo + hi) / 2);
                if (!left(0, a) || !left(1, b)) return false;
                if (a > b) lo = (lo + hi) / 2 + 1;
                else hi = (lo + hi) / 2;
            }
            cut(lo);
        }
        two_cards_ = "split:" + std::to_string(setups[0].last) + "/" + std::to_string(layers);
    }
    if (lookup_ > window_) {   // the wider buffers only where they push no MLP off its card
        bool fits = true;
        for (size_t i = 0; i < setups.size(); ++i) {
            int64_t room = 0;
            if (!left(i, room)) return false;
            fits = fits && room >= 0;
        }
        if (!fits) {
            lookup_ = window_;
            for (Stage::Setup& s : setups) s.window = window_;
        }
    }
    // the fewest MLPs in host memory with which each card holds the rest
    for (size_t i = 0; i < setups.size(); ++i) {
        Stage::Setup& s = setups[i];
        int64_t room = 0;
        if (!left(i, room)) return false;
        if (room >= 0) continue;
        int lo = 1, hi = s.last - s.first;
        s.hosted = hi;
        if (!left(i, room)) return false;
        if (room < 0)
            return err_ = "card " + std::to_string(s.device) + " lacks " + gib(static_cast<uint64_t>(-room)) + " for layers " + std::to_string(s.first) + " to " + std::to_string(s.last - 1) +
                          " with a context of " + std::to_string(context_) + ", with every MLP in host memory; a smaller --max-context takes less", false;
        while (lo < hi) {
            s.hosted = (lo + hi) / 2;
            if (!left(i, room)) return false;
            if (room < 0) lo = s.hosted + 1;
            else hi = s.hosted;
        }
        s.hosted = lo;
    }
    int hosted = 0;
    for (const Stage::Setup& s : setups) hosted += s.hosted;
    rows_why_ = basalt::oldgpu::choose_row_inputs(req.row_inputs, cards_, hosted, row_file_).why;
    if (basalt::oldgpu::row_inputs(asked, half_cores_, hosted) == RowInputs::Fp32) {
        for (Stage::Setup& s : setups) s.few_codes = false, s.window = window_;
        few_rows_ = false, lookup_ = window_;
    }
    if (setups.front().few_codes) { rounding_ = "row-inputs"; }
    return true;
}

model::Result Model::plan(const model::LoadRequest& req, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) try {
    const auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "qwen35: " + e}; };
    if (req.paths.empty()) return fail("no model path");
    if (req.sessions > kMostChats) return {model::Status::Refused, "qwen35: at most " + std::to_string(kMostChats) + " slots on this card"};
    const int chats = std::max(1, req.sessions);
    pack_.file = std::make_unique<GgufFile>(req.paths.front());
    for (const TensorInfo& t : pack_.file->tensors()) {
        pack_.tensors[t.name] = &t;
        if (t.shape.size() >= 2 && (t.name.rfind("blk.", 0) == 0 || t.name == "output.weight"))   // what rounded rows read: --row-inputs auto
            basalt::oldgpu::add_matrix(row_file_, basalt::oldgpu::block_type(static_cast<int>(t.type)), tensor_payload_bytes(t));
    }
    pack_.geo = geometry(*pack_.file, err_);
    if (!err_.empty()) return fail(err_);
    if (const std::string why = Stage::refusal(pack_.geo); !why.empty()) return {model::Status::NotImplemented, "qwen35: " + why};
    desc_ = describe_meta(*pack_.file);
    const bool moe = pack_.moe();
    if (moe) {
        desc_.n_expert = pack_.geo.moe_experts, desc_.n_expert_used = pack_.geo.moe_used, desc_.n_ff_exp = pack_.geo.moe_ff, desc_.n_expert_shared = 1;
        if (!open_experts(req.paths.front(), pack_, map_, err_)) return fail(err_);
    }
    const int64_t longest = pack_.geo.context_length;
    context_ = req.max_context > 0 ? req.max_context : longest > 0 ? std::min(kContext, longest) : kContext;
    if (longest > 0 && context_ > longest) return fail("--max-context " + std::to_string(context_) + " is over the model's " + std::to_string(longest));
    // with several conversations the drafters and windows stay off: each writes one token in its turn, exactly
    if (chats <= 1 && req.draft && req.spec > 1 && pack_.find("dflash.fc.weight") != nullptr) {
        if (!block_meta(*pack_.file, block_, pack_.geo.n_embd, pack_.geo.n_layers, err_)) return {model::Status::Error, err_};
        const MetaValue* ff = pack_.file->get("qwen35.dflash.feed_forward_length");
        block_ff_ = ff != nullptr ? static_cast<int>(ff->u) : 0;
        // what the shared drafter runs: taps in the layers' order, each a bit of its 32, and its kernels' shapes
        const std::vector<int>& taps = block_.target_layers;
        if (block_ff_ <= 0 || block_.conv_group <= 0 || block_.head_dim != basalt::oldgpu::gqa::kDim || block_.n_head / block_.n_kv < 4 || taps.size() > 32 ||
            std::adjacent_find(taps.begin(), taps.end(), std::greater_equal<int>()) != taps.end())
            return fail("the pack's block drafter has a shape this card's runtime does not run");
        window_ = std::min({req.spec, block_.block, Stage::kWindow});
    } else if (chats <= 1 && req.draft && req.spec > 1 && pack_.find("mtp.fc.weight") != nullptr && (!moe || pack_.drafter_experts())) {
        // the drafter's layer of the routed-expert variant has experts of its own: without them in the pack it does not draft
        mtp_ = true, window_ = std::min(req.spec, moe ? Stage::kWindow : Stage::kLayerWindow);
    }

    if (chats > 1) window_ = 1, mtp_ = false, block_.present = false;
    lookup_ = window_;   // place() widens it where the few-row kernel runs
    int8_kv_ = req.kv == "int8";

    std::vector<Stage::Setup> setups;
    if (moe) {
        if (!lay_experts(req, setups)) return fail(err_);
    } else {
        if (!place(req, setups)) return fail(err_);
        if (chunk_ < kLongChunk && std::any_of(setups.begin(), setups.end(), [](const Stage::Setup& s) { return s.hosted > 0; })) {
            chunk_ = kLongChunk, setups.clear();
            if (!place(req, setups)) return fail(err_);
        }
    }
    const size_t row = static_cast<size_t>(pack_.geo.n_embd);
    if (const cudaError_t e = cudaHostAlloc(reinterpret_cast<void**>(&rows_h_), static_cast<size_t>(chunk_) * row * 4 * (mtp_ ? 2 : 1), cudaHostAllocPortable); e != cudaSuccess)
        return fail(std::string("page-locked memory: ") + cudaGetErrorString(e));
    for (const Stage::Setup& s : setups) {
        stages_.push_back(std::make_unique<Stage>());
        if (!stages_.back()->open(s, err_)) return fail(err_);
        if (moe) {
            const Stage& t = *stages_.back();
            basalt::log::info("basalt qwen35", "card %d: layers %d to %d, experts: %lld of %lld in VRAM (%.2f GiB), %.2f GiB held in RAM, context %lld, %s KV %s at the full context, %lld of the experts' places lent to prompt chunks over %d tokens, %d CPU workers%s%s",
                              s.device, s.first, s.last - 1, static_cast<long long>(t.experts().slots()), static_cast<long long>(t.experts().total()),
                              static_cast<double>(t.experts().bytes()) / kGiB, static_cast<double>(t.experts().held_bytes()) / kGiB, static_cast<long long>(context_),
                              kv_name(), gib(t.kv_bytes()).c_str(), static_cast<long long>(t.lends() ? t.experts().lendable() : 0), Dense::kPiece, backend::common::cpu_task_threads(0),
                              s.helper >= 0 ? ", a helper card for experts" : "", s.mtp && s.last == pack_.geo.n_layers ? ", the drafter" : "");
            // the plan's promise against what the card gave: the free memory it was calculated from may have moved since
            if (auto_split_ && t.experts().slots() < t.experts().total())
                basalt::log::warn("basalt qwen35", "gpu-mode auto divided the layers expecting a place for every expert, and card %d has %lld of %lld: --gpu-mode peer may be the faster one",
                                  s.device, static_cast<long long>(t.experts().slots()), static_cast<long long>(t.experts().total()));
            continue;
        }
        basalt::log::info("basalt qwen35", "card %d: layers %d to %d, %d of their MLPs in host memory, context %lld, %s KV %s, row inputs %s%s", s.device, s.first, s.last - 1, s.hosted,
                          static_cast<long long>(context_), kv_name(), gib(stages_.back()->kv_bytes()).c_str(),
                          basalt::oldgpu::row_inputs_text(!s.few_codes ? basalt::oldgpu::RowInputs::Fp32 : s.few_fine ? basalt::oldgpu::RowInputs::Int16 : basalt::oldgpu::RowInputs::Int8, stages_.back()->dense_room().rounded(),
                                                          stages_.back()->dense_room().matrices, basalt::oldgpu::few_names(stages_.back()->dense_room().few_types), rows_why_).c_str(),
                          s.mtp && s.last == pack_.geo.n_layers ? ", the drafter" : "");
    }
    if (chats > 1)
        basalt::log::info("basalt qwen35", "%d conversations: each has its own recurrent state and K/V; %s; %s%s",
                          chats, moe ? "the K/V share one context's room" : "each conversation's K/V takes the full context on its card",
                          stages_.size() <= 1 ? "while several write, one row each runs in one fused forward (projections, MLP, router and routed experts shared; GDN scan and attention per row on its own state and K/V)"
                                              : "while several write, tokens run one conversation after another in turns (a fused pass needs one card)",
                          req.draft && req.spec > 1 ? ", and drafters and multi-token windows are off" : "");
    if (split()) {
        if (!behind_.open(static_cast<size_t>(chunk_) * row * (mtp_ ? 2 : 1), [this](const float* in, int rows, int64_t pos, std::string& err) { return read(in, rows, pos, err); }, err_))
            return fail(err_);
        crossing_ = behind_.buffer(err_);
    }
    if (block_.present) {
        drafter_ = std::make_unique<basalt::oldgpu::Dflash2>();
        if (!drafter_->open(drafter(&last()), err_)) return fail(err_);
        basalt::log::info("basalt qwen35", "drafter: DFlash 2 on card %d, %d layers, blocks of %d, %s", last().device(), static_cast<int>(block_.layers.size()), block_.block,
                          gib(drafter_->bytes()).c_str());
    }
    good_to_ = context_;
    if (req.vision && chats > 1) return {model::Status::Refused, "qwen35: pictures are read with one conversation: --max-running 1, or without --vision"};
    // Qwen3.6-35B-A3B: its K/V has no end to lend and no picture run of it has been checked (docs/oldgpu/QWEN36_35B.md)
    if (req.vision && moe) return fail("--vision: Qwen3.6-35B-A3B is refused, because no run of it with a picture has passed on this runtime yet; start it without --vision");
    if (req.vision && !open_pictures(req.paths.front())) return fail(err_);
    if (moe) {
        std::vector<std::string> queues;
        if (!choose_queues(req.side_queues, queues)) return fail(err_);
        for (const std::string& line : queues) basalt::log::info("basalt qwen35", "%s", line.c_str());
    }
    return {};
} catch (const std::exception& e) {
    return {model::Status::Error, std::string("qwen35: ") + e.what()};
}

model::Result Model::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (stages_.empty()) return {model::Status::Error, "qwen35: the model is not planned"};
    if (req.sessions <= 1) {   // one conversation: the model itself, and nothing ever selects
        sessions.push_back(model::make_conversation_session(*this, kv_name()));
        return {};
    }
    chats_.assign(static_cast<size_t>(req.sessions), Chat{});
    slot_row_.assign(static_cast<size_t>(req.sessions), kNoLogitsRow);
    for (int i = 0; i < req.sessions; ++i) {
        slots_.push_back(model::conversation_slot(*this, *this, i));
        sessions.push_back(model::make_slot_session(*slots_.back(), *this, i, kv_name()));
    }
    return {};
}

bool Model::select(int slot) {
    if (slot == chat_) return true;
    if (slot < 0 || slot >= static_cast<int>(chats_.size())) return err_ = "no such conversation", false;
    if (!settle()) return false;   // a second card runs a chunk behind
    Chat& from = chats_[static_cast<size_t>(chat_)];
    from.pos = pos_, from.read_to = read_to_, from.written = written_, from.fed_pos = fed_pos_;
    from.fed_rows = fed_rows_, from.refused = refused_, from.no_logits = no_logits_, from.fed_prompt = fed_prompt_, from.draft_told = draft_told_;
    from.how = how_;
    for (int i = 0; i < 2; ++i) from.unread[i] = unread_[i];
    for (int i = 0; i < kLookup; ++i) from.window_tokens[i] = window_tokens_[i], from.best[i] = best_[i];
    for (const auto& s : stages_) s->select(slot);
    const Chat& to = chats_[static_cast<size_t>(slot)];
    pos_ = to.pos, read_to_ = to.read_to, written_ = to.written, fed_pos_ = to.fed_pos;
    fed_rows_ = to.fed_rows, refused_ = to.refused, no_logits_ = to.no_logits, fed_prompt_ = to.fed_prompt, draft_told_ = to.draft_told;
    how_ = to.how;
    for (int i = 0; i < 2; ++i) unread_[i] = to.unread[i];
    for (int i = 0; i < kLookup; ++i) window_tokens_[i] = to.window_tokens[i], best_[i] = to.best[i];
    side_.drop();
    chat_ = slot;
    return true;
}

bool Model::feed_slots(std::span<const model::SlotRows> rows) {
    err_.clear();
    if (chats_.empty()) return err_ = "this start feeds one conversation at a time", false;
    if (split()) return err_ = "fused written passes need one card", false;
    if (rows.empty() || rows.size() > chats_.size()) return err_ = "a fused feed outside its conversations", false;
    if (side_.on()) side_.drop();   // the side queues' trial counts single rows; a fused row pass runs the flags as set
    // the current conversation's fields join the table, so every slot is read and written there
    {
        Chat& from = chats_[static_cast<size_t>(chat_)];
        from.pos = pos_, from.read_to = read_to_, from.written = written_, from.fed_pos = fed_pos_;
        from.fed_rows = fed_rows_, from.refused = refused_, from.no_logits = no_logits_, from.fed_prompt = fed_prompt_, from.draft_told = draft_told_;
        from.how = how_;
        for (int i = 0; i < 2; ++i) from.unread[i] = unread_[i];
        for (int i = 0; i < kLookup; ++i) from.window_tokens[i] = window_tokens_[i], from.best[i] = best_[i];
    }
    struct Pending {
        int slot = 0;
        int64_t pos = 0, positions = 0;
        bool give_back = false;
        int32_t token = 0;
    };
    std::vector<unsigned char> seen(chats_.size(), 0);
    std::vector<Pending> pending;
    std::vector<int32_t> tokens;
    std::vector<SlotRow> at;
    pending.reserve(rows.size()), tokens.resize(rows.size()), at.resize(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        const model::SlotRows& r = rows[i];
        if (r.n != 1 || r.tokens == nullptr) return err_ = "a fused feed takes one written token of a conversation", false;
        if (r.slot < 0 || r.slot >= static_cast<int>(chats_.size()) || seen[static_cast<size_t>(r.slot)])
            return err_ = "a row of a fused feed outside its conversations, or twice", false;
        seen[static_cast<size_t>(r.slot)] = 1;
        Chat& c = chats_[static_cast<size_t>(r.slot)];
        if (c.pos + 1 > context_) return err_ = "a feed outside the context", false;
        const basalt::oldgpu::FeedRoom room = basalt::oldgpu::feed_room(c.pos, 1, false, context_, c.read_to, c.written);
        tokens[i] = r.tokens[0];
        at[i] = SlotRow{r.slot, c.pos};
        pending.push_back({r.slot, c.pos, room.positions, room.give_back, r.tokens[0]});
    }
    // room in every row's K/V before anything of the pass is computed
    if (!settle()) return false;
    for (const Pending& p : pending) {
        bool moves = false;
        for (const auto& s : stages_) moves = moves || s->moves_kv_slot(p.slot, p.positions, p.give_back);
        if (!moves) continue;
        bool refused = false;
        for (const auto& s : stages_) {
            if (!s->moves_kv_slot(p.slot, p.positions, p.give_back)) continue;
            if (!settle() || !s->hold_kv_slot(p.slot, p.positions, p.give_back, refused, err_)) {
                chats_[static_cast<size_t>(p.slot)].refused = refused;
                if (p.slot == chat_) refused_ = refused;
                return false;
            }
        }
    }
    if (!fused_logged_) {
        fused_logged_ = true;
        basalt::log::info("basalt qwen35", "fused written pass: %zu conversation rows in one forward (projections, MLP, router and routed experts shared; GDN scan and attention per row on its conversation's state and K/V)",
                          rows.size());
    }
    if (!slot_row_.empty()) std::fill(slot_row_.begin(), slot_row_.end(), kNoLogitsRow);
    Stage& s = *stages_.front();
    if (!s.drain(err_) || !embed(tokens.data(), static_cast<int>(tokens.size()), rows_h_)) return false;
    if (!s.take(rows_h_, static_cast<int>(tokens.size()), err_) || !s.forward_slots(static_cast<int>(tokens.size()), at.data(), err_)) return false;
    std::vector<int32_t> best(rows.size());
    if (!last().heads(best.data(), err_)) return false;
    for (size_t i = 0; i < pending.size(); ++i) {
        const Pending& p = pending[i];
        Chat& c = chats_[static_cast<size_t>(p.slot)];
        c.pos = p.pos + 1, c.fed_pos = p.pos, c.fed_rows = 1, c.fed_prompt = false, c.no_logits = false;
        c.refused = false;
        c.unread[0] = c.unread[1] = false;
        c.window_tokens[0] = p.token;
        c.best[0] = best[i];
        slot_row_[static_cast<size_t>(p.slot)] = static_cast<int>(i);
    }
    const Chat& back = chats_[static_cast<size_t>(chat_)];
    pos_ = back.pos, read_to_ = back.read_to, written_ = back.written, fed_pos_ = back.fed_pos;
    fed_rows_ = back.fed_rows, refused_ = back.refused, no_logits_ = back.no_logits, fed_prompt_ = back.fed_prompt, draft_told_ = back.draft_told;
    how_ = back.how;
    for (int i = 0; i < 2; ++i) unread_[i] = back.unread[i];
    for (int i = 0; i < kLookup; ++i) window_tokens_[i] = back.window_tokens[i], best_[i] = back.best[i];
    return true;
}

void Model::trim(int64_t positions) {
    // one conversation keeps its room; with several, what a chat has past it is another's room at once
    if (chats_.empty()) return;
    const int64_t at = std::max<int64_t>(positions, 1);
    bool refused = false;
    std::string ignored;
    for (const auto& s : stages_) {
        if (!s->moves_kv(at, true, true)) continue;
        if (!settle() || !s->hold_kv(at, true, refused, ignored, true)) return;
    }
}

bool Model::choose_queues(const std::string& setting, std::vector<std::string>& told) {
    bool one = setting == "on", few = setting == "on";
    const auto use = [&](bool a, bool b) {
        for (const auto& s : stages_) s->beside(a, b);
    };
    const int window = std::min(window_, kQueueWindow);
    // Timed at the start only where every expert is on a card: there a step is the same work whatever its tokens. With
    // experts in RAM the list's tokens use far more of those than a text does (docs/oldgpu/GEMMA4.md), so the ways take
    // turns on the replies' own tokens (feed()).
    int64_t off = 0, all = 0;
    for (const auto& s : stages_) off += s->experts().total() - s->experts().slots(), all += s->experts().total();
    if (setting == "auto" && off > 0) {
        // What the replies' steps must overturn by a margin is what texts measured (docs/oldgpu/QWEN36_35B.md): one RTX 2070
        // gained with single rows and with windows, a GTX 1080 under 1 %; no other card and no two cards were measured.
        const bool rtx20 = stages_.size() == 1 && stages_.front()->one_rtx20();
        side_.set(true, window_ > 1, rtx20 ? 1 : 0, rtx20 ? 1 : 0);
        told.push_back("--side-queues auto: " + std::to_string(off) + " of " + std::to_string(all) +
                       " experts are off the cards: the two ways take turns on the first written tokens; unless those show the other way by a margin, single rows" +
                       (window_ > 1 ? " and windows" : "") +
                       (rtx20 ? " keep the shared expert beside (by texts measured on an RTX 20 card)" : " keep one queue (texts gained with the side queue on one RTX 20 card and under 1 % on a GTX 10 card; nothing else was measured)"));
    } else if (setting == "auto" && context_ >= int64_t{2} * (kQueueWarm + kQueueRows) * window) {
        static constexpr std::string_view names[] = {"one queue", "the shared expert beside"};
        // The whole model at once: a token crosses both cards of a split. Step i writes the list's tokens from i * rows on,
        // in one way and then again in the other (oldgpu/side_ways.hpp). The recurrence keeps its state, so the second
        // writes them behind the first, not in its place: a row more of context, the same work with every expert on a
        // card. The tier counts nothing meanwhile, and reset() empties the conversation.
        struct Uncounted {
            const std::vector<std::unique_ptr<Stage>>& stages;
            explicit Uncounted(const std::vector<std::unique_ptr<Stage>>& s) : stages(s) {
                for (const auto& t : stages) t->uncounted(true);
            }
            ~Uncounted() {
                for (const auto& t : stages) t->uncounted(false);
            }
        } uncounted(stages_);
        const auto time = [&](int rows, const std::string& what, bool& beside) {
            const auto step = [&](int way, int i) {
                int32_t ids[kQueueWindow];
                for (int j = 0; j < rows; ++j) ids[j] = static_cast<int32_t>(kQueueTokens[(i * rows + j) % kQueueRows] % pack_.geo.n_vocab);
                use(way == 1, way == 1);
                if (!feed(ids, rows, false)) return false;
                for (const auto& s : stages_)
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

bool Model::reset() {
    std::string dropped;   // a failed prompt's state goes with it
    if (split()) (void) behind_.settle(dropped);
    err_.clear();
    if (!end_region()) return false;
    if (!slot_row_.empty()) std::fill(slot_row_.begin(), slot_row_.end(), kNoLogitsRow);
    pos_ = 0, fed_rows_ = 0, read_to_ = written_ = 0;
    pics_.clear();
    for (const auto& s : stages_)
        if (!s->reset(err_)) return false;
    return true;
}

bool Model::embed(const int32_t* tokens, int n, float* out) {
    namespace lowbit = backend::lowbit;
    const TensorInfo* t = pack_.find("token_embd.weight");
    const int E = pack_.geo.n_embd;
    const auto type = static_cast<backend::QuantFormat>(t != nullptr ? t->type : 0);
    int elems = 0, bytes = 0;
    if (t == nullptr || !lowbit::geometry(type, elems, bytes) || E % elems != 0 || t->elements() != static_cast<uint64_t>(E) * static_cast<uint64_t>(pack_.geo.n_vocab))
        return err_ = "token_embd.weight is missing or of a type this runtime does not read", false;
    const basalt::oldgpu::TokenRows table{static_cast<int>(t->type), pack_.file->tensor_data(*t), pack_.geo.n_vocab, E};
    for (int r = 0; r < n; ++r) {
        if (tokens[r] < 0 || tokens[r] >= pack_.geo.n_vocab) return err_ = "token " + std::to_string(tokens[r]) + " is outside the vocabulary", false;
        table.row(tokens[r], 1.0f, out + static_cast<size_t>(r) * static_cast<size_t>(E));
    }
    return true;
}

basalt::oldgpu::Dflash2::Setup Model::drafter(const Stage* last) {
    basalt::oldgpu::Dflash2::Setup d;
    basalt::oldgpu::Dflash2Shape& sh = d.shape;
    sh.layers = static_cast<int>(block_.layers.size()), sh.block = block_.block, sh.mask_id = block_.mask_id;
    sh.n_head = block_.n_head, sh.n_kv = block_.n_kv, sh.hd = block_.head_dim, sh.n_ff = block_ff_, sh.window = block_.window;
    sh.conv_group = block_.conv_group, sh.rank = block_.rank, sh.top_k = block_.top_k, sh.taps = static_cast<int>(block_.target_layers.size());
    sh.eps = block_.eps, sh.rope_base = block_.theta;
    sh.width = pack_.geo.n_embd, sh.vocab = pack_.geo.n_vocab;
    d.pack = [this](const std::string& name, basalt::oldgpu::PackTensor& out) {
        const TensorInfo* t = pack_.find("dflash." + name);
        if (t != nullptr) out = {static_cast<int>(t->type), pack_.file->tensor_data(*t), tensor_payload_bytes(*t)};
        return t != nullptr;
    };
    d.context = context_, d.chunk = static_cast<int>(std::min<int64_t>(chunk_, context_)), d.half_cores = half_cores_;
    if (half_cores_) d.few_types = basalt::oldgpu::kFewLow | basalt::oldgpu::kFewMore;   // a checked window's taps, as the stage's own rows
    d.embed = [this](const int32_t* tokens, int rows, float* out, std::string& err) {
        if (embed(tokens, rows, out)) return true;
        err = err_;
        return false;
    };
    if (last == nullptr) return d;
    d.device = last->device(), d.stream = last->stream(), d.leaving = last->leaving(), d.head = &last->head_matrix();
    for (const int layer : block_.target_layers) d.crossing += layer < last->first();
    return d;
}

// A step's price by the rows it checks, with every MLP on cards that have q8_few_kernel: one row and two take the chains, and
// from the few-row kernel on a further row costs about a fortieth of the first. Measured on an RTX A4000 with the UD-IQ3_XXS file at a
// depth of 8,192 (docs/oldgpu/QWEN38_27B.md); the server's own times replace them as rounds are timed. From 9 rows on the kernel
// holds two rows a thread, so the price steps there and is nearly level to 16: measured the same way after 2,048 tokens (82 windows of
// 16 rows, 20 of 9 to 15) and raised by the ratio of the two depths' prices of 8 rows.
int Model::window_shape(double* check, double* rest, int n) const {
    if (!few_rows_ || mtp_) return 0;   // the layer drafter's steps are not in the table
    static constexpr double kCheck[] = {40.0, 47.0, 56.0, 59.0, 62.0, 63.0, 64.0, 65.0, 82.0, 83.0, 84.0, 86.0, 87.0, 88.0, 88.0, 88.0};
    const int rows = std::min({n, lookup_, static_cast<int>(std::size(kCheck))});
    for (int t = 0; t < rows; ++t) check[t] = kCheck[t], rest[t] = !drafter_ ? 0.0 : t == 0 ? 8.0 : 10.5;   // the drafter's pass, head and taps
    return rows;
}

Stage::Tap Model::taps(const Stage& s, Stage::Rows how, int slot) {
    if (!drafter_) return {};
    return [this, cores = how == Stage::Rows::long_prompt, slot, from = &s == &last() ? nullptr : s.stream()](int layer, const float* x, int rows, std::string& err) {
        const std::vector<int>& of = block_.target_layers;
        return drafter_->tap(static_cast<int>(std::find(of.begin(), of.end(), layer) - of.begin()), x, 0, rows, cores, from, slot, err);
    };
}

bool Model::last_part(const float* in, int rows, int64_t pos, Stage::Rows how, std::string& err) {
    Stage& s = last();
    const bool cores = how == Stage::Rows::long_prompt;
    // the taps of the first card's layers lie in host memory since its give()
    return s.take(in, rows, err) && (!drafter_ || drafter_->begin(rows, cores, nullptr, s.spare_rows(), slot(in), err)) &&
           s.forward(rows, pos, how, taps(s, how, slot(in)), unread_[slot(in)], err) && (!drafter_ || drafter_->commit(rows, pos, cores, err));
}

bool Model::read(const float* in, int rows, int64_t pos, std::string& err) {
    Stage& s = last();
    const float* tokens = in + static_cast<size_t>(rows) * static_cast<size_t>(pack_.geo.n_embd);
    const int pending = mtp_ ? static_cast<int>(pos - s.followed()) : 0;   // the position before the chunk's
    if (pending > 0 && !s.follow(tokens, 1, Stage::Rows::window, err)) return false;
    if (!last_part(in, rows, pos, how_, err)) return false;
    if (mtp_ && rows > 1 && !s.follow(tokens + pack_.geo.n_embd, rows - 1, how_, err)) return false;
    return s.drain(err);
}

bool Model::catch_up(int32_t token) {
    Stage& s = last();
    const int rows = static_cast<int>(pos_ - s.followed());
    if (rows <= 0) return true;
    // the tokens after the last window's rows, then the one at position()
    int32_t next[Stage::kWindow];
    for (int i = 0; i + 1 < rows; ++i) next[i] = window_tokens_[s.followed() + 1 + i - fed_pos_];
    next[rows - 1] = token;
    few_h_.resize(static_cast<size_t>(rows) * static_cast<size_t>(pack_.geo.n_embd));
    return embed(next, rows, few_h_.data()) && s.follow(few_h_.data(), rows, Stage::Rows::window, err_);
}

bool Model::feed(const int32_t* tokens, int n, bool prompt) {
    err_.clear();
    if (!slot_row_.empty()) {
        std::fill(slot_row_.begin(), slot_row_.end(), kNoLogitsRow);
        slot_row_[static_cast<size_t>(chat_)] = -1;   // its next logits are this feed's row 0
    }

    if (n < 1 || n > (prompt ? chunk_ : lookup_) || pos_ + n > context_) return err_ = "a feed outside the chunk or the context", false;
    side_.drop();
    if (!end_region() || (!prompt && !settle())) return false;
    const basalt::oldgpu::FeedRoom room = basalt::oldgpu::feed_room(pos_, n, prompt, context_, read_to_, written_);
    bool grows = false;   // a K/V block backed in this step is not a token's work
    if (!prompt && side_.on())
        for (const auto& t : stages_) grows = grows || t->moves_kv(room.positions, room.give_back);
    if (!hold_kv(room.positions, room.give_back)) return false;
    if (!note_pictures(pos_, n, prompt) || !place_rows(pos_ + n)) return false;
    if (!prompt) {
        // a written step runs from here to its tokens at the end of this feed
        if (const int way = side_.begin(n, window_); way >= 0) {
            (n > 1 ? beside_few_ : beside_one_) = way == 1;
            for (const auto& t : stages_) t->beside(beside_one_, beside_few_);
        }
    }
    const size_t E = static_cast<size_t>(pack_.geo.n_embd), values = static_cast<size_t>(n) * E;
    const Stage::Rows how = prompt ? how_ : Stage::Rows::window;
    // a prompt's later chunks leave one cell open, which read() fills
    if (mtp_ && !(prompt && fed_prompt_) && (!settle() || !catch_up(tokens[0]))) return false;
    Stage& s = *stages_.front();
    const bool unread = std::exchange(no_logits_, false) && prompt;
    const bool seen = prompt && !spans_.empty();
    if (seen) {   // a picture's cells take their rows below, whatever token stands there
        text_ids_.assign(tokens, tokens + n);
        for (int i = 0; i < n; ++i)
            if (picture_row(pos_ + i) != nullptr) text_ids_[static_cast<size_t>(i)] = 0;
    }
    if (!s.drain(err_) || !embed(seen ? text_ids_.data() : tokens, n, rows_h_)) return false;   // the last chunk may still read rows_h_
    for (int i = 0; seen && i < n; ++i)
        if (const float* row = picture_row(pos_ + i)) std::copy_n(row, E, rows_h_ + static_cast<size_t>(i) * E);
    if (!split()) unread_[slot(rows_h_)] = unread;
    if (split()) {
        // the buffer before the forward: until it is free the chunk two back may read the block drafter's slot that goes with it
        float* across = behind_.buffer(err_);
        if (across == nullptr || !s.take(rows_h_, n, err_) || !s.forward(n, pos_, how, taps(s, how, slot(across)), false, err_) || !s.give(across, n, err_)) return false;
        unread_[slot(across)] = unread;
        if (prompt) {
            if (mtp_) std::copy_n(rows_h_, values, across + values);
            behind_.queue(n, pos_);
        } else if (!last_part(across, n, pos_, how, err_)) {
            return false;
        }
    } else if (prompt) {
        if (mtp_) std::copy_n(rows_h_, values, rows_h_ + values);
        if (!read(rows_h_, n, pos_, err_)) return false;
    } else if (!last_part(rows_h_, n, pos_, how, err_)) {
        return false;
    }
    if (!prompt) {
        std::copy_n(tokens, n, window_tokens_);
        if (!last().heads(best_, err_)) return false;
        bool window = false;
        // Clean unless the K/V grew. An expert that takes a place on the card is no exception here: three written steps in
        // four bring one (RTX 2070, 47 % of the experts in RAM), so both ways meet them alike and the medians carry them.
        if (const basalt::oldgpu::SideTrial* decided = side_.end(!grows, window)) {
            static constexpr std::string_view names[] = {"one queue", "the shared expert beside"};
            basalt::log::info("basalt qwen35", "%s", decided->line(window ? "a window of " + std::to_string(window_) + " rows" : std::string("a single row"), names).c_str());
        }
    }
    fed_pos_ = pos_, fed_rows_ = n, fed_prompt_ = prompt;
    pos_ += n;
    return true;
}

bool Model::logits(int row, std::vector<float>& out) {
    if (row < 0 || row >= fed_rows_) return err_ = "logits of a row that was not fed", false;
    out.resize(static_cast<size_t>(pack_.geo.n_vocab));
    int phys = row;
    if (!slot_row_.empty()) {
        const int base = chat_ < static_cast<int>(slot_row_.size()) ? slot_row_[static_cast<size_t>(chat_)] : kNoLogitsRow;
        if (base == kNoLogitsRow) return err_ = "logits of a row that was not fed", false;
        if (base >= 0) phys = base + row;
    }
    return last().logits(phys, fed_prompt_, out.data(), err_);
}

bool Model::likeliest(int row, int32_t& token) {
    if (row < 0 || row >= fed_rows_) return err_ = "a token of a row that was not fed", false;
    if (!slot_row_.empty() && slot_row_[static_cast<size_t>(chat_)] == kNoLogitsRow) return err_ = "a token of a row that was not fed", false;
    token = fed_prompt_ ? -1 : best_[row];
    return true;
}

bool Model::keep(int64_t position) {
    err_.clear();
    if (position == pos_) return true;
    const int64_t rows = position - fed_pos_;
    if (fed_prompt_ || rows < 1 || rows >= fed_rows_) return err_ = "a position outside the last window", false;
    for (const auto& s : stages_)
        if (!s->keep(static_cast<int>(rows), err_)) return false;
    pos_ = position;
    return true;
}

bool Model::draft(int32_t anchor, int n, const std::function<bool(int, int)>& need, int32_t* ids, float* chance, int& made) {
    made = 0;
    err_.clear();
    if (!settle()) return false;
    Stage& s = last();
    n = static_cast<int>(std::min<int64_t>(n, context_ - pos_ - 1));
    if (drafter_) return drafter_->draft(anchor, pos_, std::clamp(n, 0, drafter_->drafts()), ids, chance, made, err_);
    if (!mtp_ || pos_ == 0 || n < 1 || s.followed() >= pos_) return true;
    if (!hold_kv(std::min(pos_ + n, context_), false)) return false;   // the drafter's cells of the tokens it proposes
    if (!catch_up(anchor)) return false;
    for (;;) {
        if (!s.drafted(ids[made], chance[made], err_)) return false;
        if (ids[made] < 0) {   // it costs the draft alone
            if (!std::exchange(draft_told_, true)) basalt::log::warn("basalt qwen35", "%s", "the drafter's logits held an invalid number: replies go on without such drafts");
            return true;
        }
        if (++made == n || !need(made, n)) return true;
        few_h_.resize(static_cast<size_t>(pack_.geo.n_embd));
        if (!embed(ids + made - 1, 1, few_h_.data()) || !s.chain(few_h_.data(), pos_ - 1 + made, err_)) return false;
    }
}

void Model::restored(int64_t position) {
    (void) end_region();
    if (!slot_row_.empty()) std::fill(slot_row_.begin(), slot_row_.end(), kNoLogitsRow);
    pos_ = position, fed_rows_ = 0, read_to_ = 0;
    drop_pictures(position);
    for (const auto& s : stages_) s->restored(position);
}

/// The state's own pictures, those that start below it.
void Model::restored_head(const uint8_t* head) {
    if (pictures_head() != 0) basalt::oldgpu::read_pictures(head, pos_, pics_);
}

void Model::running_state(core::RunningState& s) const {
    stages_.front()->running_state(s.regions);
    s.stream = stages_.front()->stream(), s.leaving = stages_.front()->leaving();
    if (split()) {
        last().running_state(s.peer_regions);
        s.peer_stream = last().stream();
        s.peer_device = last().device(), s.peer_leaving = last().leaving();
    }
    // the drafter's behind all layers', so that a saved state has the same bytes wherever the cards divide the layers
    if (drafter_) drafter_->rings(split() ? s.peer_regions : s.regions);
    if (pictures_head() == 0) return;
    // the conversation's pictures: a state's positions follow from them
    s.head.resize(pictures_head());
    basalt::oldgpu::write_pictures(pics_, s.head.data());
}

std::vector<model::ConversationCells> Model::cells(int64_t positions) const {
    std::vector<model::ConversationCells> all;
    for (const auto& s : stages_)
        for (const basalt::oldgpu::attention::Cache& c : s->caches()) {
            const size_t row = static_cast<size_t>(basalt::oldgpu::attention::cell_words(c.form)) * sizeof(uint16_t);
            all.push_back(basalt::oldgpu::cells_of(s->device(), positions, 1, basalt::oldgpu::attention::kDim, {{c.k, row}, {c.v, row}}, int8_kv_ ? 1 : 0));
        }
    return all;
}

bool Model::copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) {
    if (!end_region()) return false;
    for (const auto& s : stages_)
        if (s->device() == device) return basalt::oldgpu::copy_cells(device, s->stream(), to, from, bytes, to_host);
    return false;
}

model::WeightPlaces Model::weight_places() const {
    model::WeightPlaces w;
    for (const auto& s : stages_) {
        const basalt::oldgpu::ExpertTally t = s->tally();
        w.experts_vram += t.vram, w.experts_ram += t.ram, w.experts_file += t.file;
        w.trunk_host += s->hosted_bytes();
    }
    if (const TensorInfo* t = pack_.find("token_embd.weight")) w.trunk_host += tensor_payload_bytes(*t);
    return w;
}

// ---- pictures ----------------------------------------------------------------------------------------------------------

bool Model::open_pictures(const std::string& path) {
    core::ModelFile file;
    std::string why;
    if (!file.open(path, why)) return err_ = "--vision: " + path + " is no pack with a vision tower (" + why + "); attach one with tools/convert/convert.py --mmproj FILE --into PACK", false;
    const core::OnDevice on(stages_.front()->device());
    const unsigned cores = std::thread::hardware_concurrency();
    if (!pictures_.open(file.range("vision/mmproj"), "qwen3vl_merger", pack_.geo.n_embd, true, static_cast<int>(std::max(1u, cores / 2)), why))
        return err_ = "--vision: " + why, false;
    vision_ = true;
    basalt::log::info("basalt qwen35", "pictures: the vision tower waits in RAM (%s page-locked); a picture's encoder takes free memory of card %d or the end of its KV cache",
                      gib(pictures_.host_bytes()).c_str(), stages_.front()->device());
    return true;
}

bool Model::end_region() {
    if (!lost_.empty()) return err_ = lost_, false;
    if (stages_.empty() || !stages_.front()->lent()) return true;
    const core::OnDevice on(stages_.front()->device());
    pictures_.done();
    if (stages_.front()->give_back(lost_)) return true;
    return err_ = lost_, false;
}

bool Model::encode_canvas(const std::vector<float>& patches, vision::Size canvas, std::vector<float>& rows) {
    err_.clear();
    if (!pictures_.opened()) return err_ = "this engine encodes no pictures: start it with --vision", false;
    if (!lost_.empty()) return err_ = lost_, false;
    if (!settle()) return false;
    Stage& s = *stages_.front();
    const core::OnDevice on(s.device());
    std::string why;
    // one region for a request's pictures: a second, larger picture gives the first one's back before it asks
    const auto room = [&](uint64_t bytes) { return end_region() ? s.lend(bytes, kSpare, pos_) : nullptr; };
    if (pictures_.encode(patches, canvas, room, rows, why)) return true;
    (void) end_region();
    return err_ = why, false;
}

bool Model::encode_picture(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    vision::Image img;
    std::vector<uint8_t> alpha;
    if (!vision::decode_image(data, bytes, img, err_, vision::kMaxImagePixels, &alpha)) return false;
    vision::over_white(img, alpha);
    const vision::Geometry geo;   // the processor's limits, as Basalt's runtime of the model takes them (dense/session_prompt.cpp)
    const vision::Size sz = vision::fit_size(img.w, img.h, geo);
    std::vector<float> planar, patches;
    vision::normalize_planar(vision::to_canvas(img, sz), planar);
    vision::patchify(planar, sz, geo, patches);
    if (!encode_canvas(patches, sz, rows)) return false;
    n_rows = static_cast<int>(rows.size() / static_cast<size_t>(pack_.geo.n_embd));
    grid = {sz.w / (geo.patch * geo.merge), sz.h / (geo.patch * geo.merge)};
    return true;
}

bool Model::encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) { return encode_canvas(patches, vision::Size{w, h}, rows); }

bool Model::note_pictures(int64_t from, int n, bool prompt) {
    drop_pictures(from);
    if (!prompt) return true;
    for (const model::PrefillImageSpan& sp : spans_) {
        if (sp.pos < from || sp.pos >= from + n || sp.n_rows <= 0) continue;
        if (static_cast<int>(pics_.size()) >= kMostPictures) return err_ = "the conversation holds " + std::to_string(kMostPictures) + " pictures already", false;
        pics_.push_back({static_cast<int32_t>(sp.pos), sp.n_rows, sp.grid.nx, sp.grid.ny});
    }
    return true;
}

const float* Model::picture_row(int64_t cell) const {
    for (const model::PrefillImageSpan& sp : spans_)
        if (cell >= sp.pos && cell < sp.pos + sp.n_rows && sp.rows != nullptr) return sp.rows + (cell - sp.pos) * pack_.geo.n_embd;
    return nullptr;
}

/// The rows from the first cell that another list of pictures placed otherwise are made again, a step ahead; without
/// pictures they are a text's again. A text's row is cos and sin of position x theta^(-pair / pairs), as Stage::buffers
/// makes it, so a cell without pictures before it gets the bits it had.
bool Model::place_rows(int64_t to) {
    if (pics_.empty() && table_pics_.empty()) return true;
    size_t same = 0;
    while (same < pics_.size() && same < table_pics_.size() && pics_[same] == table_pics_[same]) ++same;
    if (same < pics_.size() || same < table_pics_.size()) {
        int64_t first = context_;
        if (same < pics_.size()) first = std::min<int64_t>(first, pics_[same].start);
        if (same < table_pics_.size()) first = std::min<int64_t>(first, table_pics_[same].start);
        good_to_ = std::min(good_to_, first);
        table_pics_ = pics_;
    }
    // the drafter's cells lie past the window's
    const int64_t from = good_to_, need = std::min(context_, to + Stage::kWindow + 1);
    if (!pics_.empty() && from >= need) return true;
    const int64_t end = pics_.empty() ? dirty_to_ : std::min(context_, need + kTableStep);
    if (end > from) {
        if (!settle()) return false;   // a chunk still read behind this one keeps its angles
        const kernels::RopeSpec& rope = pack_.geo.rope;
        const int half = rope.rot / 2;
        turn_rows_.resize(static_cast<size_t>(end - from) * static_cast<size_t>(half) * 2);
        int axis[128];
        for (int i = 0; i < half; ++i) axis[i] = rope.axis[i];
        basalt::oldgpu::picture_turns(pics_, from, end, static_cast<double>(rope.theta), half, axis, context_ - 1, turn_rows_.data());
        for (const auto& s : stages_)
            if (!s->turns(from, end, turn_rows_.data(), err_)) return false;
    }
    if (pics_.empty()) good_to_ = context_, dirty_to_ = 0;
    else good_to_ = end, dirty_to_ = std::max(dirty_to_, end);
    return true;
}

std::vector<model::ModelSession::CardKv> Model::card_kv() const {
    std::vector<model::ModelSession::CardKv> v;
    for (const auto& s : stages_) v.push_back({s->device(), s->kv_bytes()});
    return v;
}

}  // namespace basalt::models::qwen35::oldgpu
