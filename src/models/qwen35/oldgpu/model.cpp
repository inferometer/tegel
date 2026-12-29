// src/models/qwen35/oldgpu/model.cpp - see model.hpp.
#include "models/qwen35/oldgpu/model.hpp"

#include "backend/common/cpu_expert_run.hpp"
#include "backend/common/lowbit_decode.hpp"
#include "backend/common/lowbit_geometry.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "models/qwen35/meta.hpp"
#include "oldgpu/cells.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <utility>

namespace basalt::models::qwen35::oldgpu {
namespace {

constexpr int64_t kContext = 16384;      // without --max-context
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
/// What the driver takes beside the stage's own memory: the kernels at their first launch.
constexpr uint64_t kKernels = 192ull << 20;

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
    backend::common::set_cpu_threads(req.pool_workers);   // of the experts that the CPU computes (--pool-workers)
    std::vector<int64_t> free;
    for (size_t i = 0; i < std::clamp<size_t>(cards.size(), 1, 2); ++i) {
        Stage::Setup s;
        s.pack = &pack_;
        s.device = cards.empty() ? 0 : cards[i].device;
        s.last = layers;
        s.context = context_, s.chunk = static_cast<int>(std::min<int64_t>(chunk_, context_)), s.window = window_;
        s.threads = req.pool_workers;
        s.int8_kv = int8_kv_;
        setups.push_back(s);
        const core::OnDevice on(s.device);
        size_t f = 0, all = 0;
        if (const cudaError_t e = cudaMemGetInfo(&f, &all); e != cudaSuccess) return err_ = std::string("free memory: ") + cudaGetErrorString(e), false;
        free.push_back(static_cast<int64_t>(f) - static_cast<int64_t>(reserve + kKernels));
    }
    const bool cores = core::devices_tensor_cores({setups.front().device, setups.back().device});
    for (Stage::Setup& s : setups) s.half_cores = s.few_codes = cores;   // few_codes: unless an MLP goes to host memory, below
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
    // the CPU's rows are FP32, and an MLP's arithmetic must not hang on where it lies
    if (std::any_of(setups.begin(), setups.end(), [](const Stage::Setup& s) { return s.hosted > 0; }))
        for (Stage::Setup& s : setups) s.few_codes = false;
    return true;
}

model::Result Model::plan(const model::LoadRequest& req, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) try {
    const auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "qwen35: " + e}; };
    if (req.paths.empty()) return fail("no model path");
    if (req.sessions > 1) return {model::Status::Refused, "qwen35: one slot only on this card"};
    if (req.vision) return {model::Status::NotImplemented, "qwen35: this card's runtime reads no images"};
    pack_.file = std::make_unique<GgufFile>(req.paths.front());
    for (const TensorInfo& t : pack_.file->tensors()) pack_.tensors[t.name] = &t;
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
    // the drafter's layer of the routed-expert variant has experts of its own: without them in the pack it does not draft
    if (req.draft && req.spec > 1 && pack_.find("mtp.fc.weight") != nullptr && (!moe || pack_.drafter_experts()))
        window_ = std::min(req.spec, moe ? Stage::kWindow : Stage::kDenseWindow);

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
    if (const cudaError_t e = cudaHostAlloc(reinterpret_cast<void**>(&rows_h_), static_cast<size_t>(chunk_) * row * 4 * (window_ > 1 ? 2 : 1), cudaHostAllocPortable); e != cudaSuccess)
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
                              s.helper >= 0 ? ", a helper card for experts" : "", s.window > 1 && s.last == pack_.geo.n_layers ? ", the drafter" : "");
            // the plan's promise against what the card gave: the free memory it was calculated from may have moved since
            if (auto_split_ && t.experts().slots() < t.experts().total())
                basalt::log::warn("basalt qwen35", "gpu-mode auto divided the layers expecting a place for every expert, and card %d has %lld of %lld: --gpu-mode peer may be the faster one",
                                  s.device, static_cast<long long>(t.experts().slots()), static_cast<long long>(t.experts().total()));
            continue;
        }
        basalt::log::info("basalt qwen35", "card %d: layers %d to %d, %d of their MLPs in host memory, context %lld, %s KV %s%s", s.device, s.first, s.last - 1, s.hosted,
                          static_cast<long long>(context_), kv_name(), gib(stages_.back()->kv_bytes()).c_str(), s.window > 1 && s.last == pack_.geo.n_layers ? ", the drafter" : "");
    }
    if (split() && !behind_.open(static_cast<size_t>(chunk_) * row * (window_ > 1 ? 2 : 1), [this](const float* in, int rows, int64_t pos, std::string& err) { return read(in, rows, pos, err); }, err_))
        return fail(err_);
    return {};
} catch (const std::exception& e) {
    return {model::Status::Error, std::string("qwen35: ") + e.what()};
}

model::Result Model::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (stages_.empty()) return {model::Status::Error, "qwen35: the model is not planned"};
    sessions.push_back(model::make_conversation_session(*this, kv_name()));
    return {};
}

bool Model::reset() {
    std::string dropped;   // a failed prompt's state goes with it
    if (split()) (void) behind_.settle(dropped);
    err_.clear();
    pos_ = 0, fed_rows_ = 0, read_to_ = written_ = 0;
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
    const uint8_t* base = pack_.file->tensor_data(*t);
    const size_t row = static_cast<size_t>(E / elems) * static_cast<size_t>(bytes);
    for (int r = 0; r < n; ++r) {
        if (tokens[r] < 0 || tokens[r] >= pack_.geo.n_vocab) return err_ = "token " + std::to_string(tokens[r]) + " is outside the vocabulary", false;
        const uint8_t* from = base + static_cast<size_t>(tokens[r]) * row;
        float* to = out + static_cast<size_t>(r) * static_cast<size_t>(E);
        if (type == backend::QuantFormat::BF16)
            for (int i = 0; i < E; ++i) to[i] = lowbit::bf16_to_f32(lowbit::ld16(from + 2 * i));
        else
            for (int i = 0; i < E; ++i) to[i] = lowbit::decode_elem(type, from + i / elems * bytes, i % elems);
    }
    return true;
}

bool Model::read(const float* in, int rows, int64_t pos, std::string& err) {
    Stage& s = last();
    const float* tokens = in + static_cast<size_t>(rows) * static_cast<size_t>(pack_.geo.n_embd);
    const int pending = window_ > 1 ? static_cast<int>(pos - s.followed()) : 0;   // the position before the chunk's
    if (pending > 0 && !s.follow(tokens, 1, Stage::Rows::window, err)) return false;
    if (!s.take(in, rows, err) || !s.forward(rows, pos, how_, err)) return false;
    if (window_ > 1 && rows > 1 && !s.follow(tokens + pack_.geo.n_embd, rows - 1, how_, err)) return false;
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
    if (n < 1 || n > (prompt ? chunk_ : window_) || pos_ + n > context_) return err_ = "a feed outside the chunk or the context", false;
    if (!prompt && !settle()) return false;
    const basalt::oldgpu::FeedRoom room = basalt::oldgpu::feed_room(pos_, n, prompt, context_, read_to_, written_);
    if (!hold_kv(room.positions, room.give_back)) return false;
    const size_t E = static_cast<size_t>(pack_.geo.n_embd), values = static_cast<size_t>(n) * E;
    const bool drafting = window_ > 1;
    // a prompt's later chunks leave one cell open, which read() fills
    if (drafting && !(prompt && fed_prompt_) && (!settle() || !catch_up(tokens[0]))) return false;
    Stage& s = *stages_.front();
    if (!s.drain(err_) || !embed(tokens, n, rows_h_)) return false;   // the last chunk may still read rows_h_
    if (split()) {
        if (!s.take(rows_h_, n, err_) || !s.forward(n, pos_, prompt ? how_ : Stage::Rows::window, err_)) return false;
        float* across = behind_.buffer(err_);
        if (across == nullptr || !s.give(across, n, err_)) return false;
        if (prompt) {
            if (drafting) std::copy_n(rows_h_, values, across + values);
            behind_.queue(n, pos_);
        } else if (!last().take(across, n, err_) || !last().forward(n, pos_, Stage::Rows::window, err_)) {
            return false;
        }
    } else if (prompt) {
        if (drafting) std::copy_n(rows_h_, values, rows_h_ + values);
        if (!read(rows_h_, n, pos_, err_)) return false;
    } else if (!s.take(rows_h_, n, err_) || !s.forward(n, pos_, Stage::Rows::window, err_)) {
        return false;
    }
    if (!prompt) {
        std::copy_n(tokens, n, window_tokens_);
        if (!last().heads(best_, err_)) return false;
    }
    fed_pos_ = pos_, fed_rows_ = n, fed_prompt_ = prompt;
    pos_ += n;
    return true;
}

bool Model::logits(int row, std::vector<float>& out) {
    if (row < 0 || row >= fed_rows_) return err_ = "logits of a row that was not fed", false;
    out.resize(static_cast<size_t>(pack_.geo.n_vocab));
    return last().logits(row, fed_prompt_, out.data(), err_);
}

bool Model::likeliest(int row, int32_t& token) {
    if (row < 0 || row >= fed_rows_) return err_ = "a token of a row that was not fed", false;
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
    if (window_ < 2 || pos_ == 0 || n < 1 || s.followed() >= pos_) return true;
    if (!hold_kv(std::min(pos_ + n, context_), false)) return false;   // the drafter's cells of the tokens it proposes
    if (!catch_up(anchor)) return false;
    for (;;) {
        if (!s.drafted(ids[made], chance[made], err_)) return false;
        if (++made == n || !need(made, n)) return true;
        few_h_.resize(static_cast<size_t>(pack_.geo.n_embd));
        if (!embed(ids + made - 1, 1, few_h_.data()) || !s.chain(few_h_.data(), pos_ - 1 + made, err_)) return false;
    }
}

void Model::restored(int64_t position) {
    pos_ = position, fed_rows_ = 0, read_to_ = 0;
    for (const auto& s : stages_) s->restored(position);
}

void Model::running_state(core::RunningState& s) const {
    stages_.front()->running_state(s.regions);
    s.stream = stages_.front()->stream();
    if (!split()) return;
    last().running_state(s.peer_regions);
    s.peer_stream = last().stream();
    s.peer_device = last().device();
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

std::vector<model::ModelSession::CardKv> Model::card_kv() const {
    std::vector<model::ModelSession::CardKv> v;
    for (const auto& s : stages_) v.push_back({s->device(), s->kv_bytes()});
    return v;
}

}  // namespace basalt::models::qwen35::oldgpu
