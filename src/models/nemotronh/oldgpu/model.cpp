// src/models/nemotronh/oldgpu/model.cpp - see model.hpp.
#include "models/nemotronh/oldgpu/model.hpp"

#include "backend/common/cpu_expert_run.hpp"
#include "backend/common/weight_memory.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/system.hpp"
#include "models/nemotronh/meta.hpp"
#include "oldgpu/expert_ranking.hpp"
#include "oldgpu/fit.hpp"
#include "oldgpu/window.hpp"

#include <algorithm>
#include <cstdio>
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

std::vector<int> devices_of(const model::LoadRequest& req) {
    std::vector<int> d{req.gpus.cards.empty() ? 0 : req.gpus.cards.front().device};
    if (req.gpus.cards.size() > 1) d.push_back(req.gpus.cards[1].device);
    return d;
}

std::string gib(uint64_t b) {
    char t[32];
    std::snprintf(t, sizeof t, "%.2f GiB", static_cast<double>(b) / kGiB);
    return t;
}

}  // namespace

bool Model::lay(const model::LoadRequest& req, const Pack& pack, const uint8_t* file, int64_t context, const std::vector<uint64_t>& free, Laid& out, std::string& err) {
    const Geometry& g = pack.geo;
    const std::vector<int> devices = devices_of(req);
    Stage::Setup s;
    s.pack = &pack;
    s.file = file;
    s.last = g.n_layers;
    s.context = context;
    s.chunk = static_cast<int>(std::min<int64_t>(req.prompt_chunk > 0 ? req.prompt_chunk : usual_chunk(devices.size()), context));
    s.window = windows(req.spec).copies;
    s.cpu_share = req.prefill_cpu_share;
    const uint64_t reserve = models::old_gpu_reserve_bytes(req.vram_reserve_given, req.vram_reserve_mib, models::kNemotronhReserve.mib, platform::gpu_memory_pages());
    s.keep_free = reserve + core::pin_mapping_bytes(pack.experts_range.bytes);   // the tables of the experts held in page-locked RAM
    if (!basalt::oldgpu::rank_experts(req.expert_profile, g.moe_layers(), g.n_expert, s.ranked, err)) return false;
    s.least_cc = compute_capability(devices.front());
    for (const int d : devices) s.least_cc = std::min(s.least_cc, compute_capability(d));
    s.half_cores = core::devices_tensor_cores({devices.front(), devices.back()});
    out.stages.assign(devices.size(), s);
    if (devices.size() > 1) {
        const double share = req.gpus.given.size() == 2 ? req.gpus.given[0] : static_cast<double>(free[0]) / static_cast<double>(free[0] + free[1]);
        out.stages[0].last = out.stages[1].first = cut_layers(g, share);
        // the card without the last layers has nothing to do when the logits are due: it takes the output matrix's last rows
        out.stages[1].head_rows = HeadPart::first(g.n_vocab);
        out.head = HeadPart::bytes(Stage::output_matrix(pack, file, s.window));
    }
    // the longest prompt chunk with which every card holds its layers: a shorter one's buffers take less, and a long prompt more time.
    // Only a chunk that was asked for, or one of kChunk, is worth a shorter upload ring: short turns are read slower with it
    bool read = true;
    (void) basalt::oldgpu::chunk_to_fit(s.chunk, Stage::kPiece, {RoutedExperts::kRing, RoutedExperts::kRing / 2}, [&](int rows, int parts) {
        const bool longer = req.prompt_chunk == 0 && rows > kChunk;
        if (longer && parts < RoutedExperts::kRing) return false;
        out.needs.clear(), out.why.clear();
        for (size_t i = 0; i < devices.size() && read && out.why.empty(); ++i) {
            Stage::Setup& t = out.stages[i];
            for (Stage::Setup& all : out.stages) all.chunk = rows, all.ring = parts;
            t.device = devices[i];
            // the count leaves out what the driver rounds each of the tier's allocations up to
            const auto room = [&](const Stage::Need& n) { return n.all() + (i == 0 ? out.head : 0) + 8 * backend::WeightMemory::kPage + t.keep_free; };
            Stage::Need& n = out.needs.emplace_back();
            // lending takes rows of the stage's own beside a long chunk's: a card without room for both keeps the chunk's alone,
            // which leaves hardly a place for the experts of written tokens, so a chunk over kChunk rows only lends
            for (const int piece : {Stage::kLongPiece, Stage::kPiece, 0}) {
                if (piece > 0 ? rows <= Stage::kPiece : longer) continue;
                t.lent_piece = piece;
                read = read && Stage::need(t, n = {}, err);
                if (!read || room(n) <= free[i]) break;
            }
            if (read && room(n) > free[i])
                out.why = "layers " + std::to_string(t.first) + " to " + std::to_string(t.last - 1) + " take " + gib(room(n)) + " on card " + std::to_string(t.device) + " with a context of " +
                          std::to_string(context) + " and " + std::to_string(rows) + " rows of a prompt at a time, and " + gib(free[i]) + " are free";
        }
        return !read || out.why.empty();
    });
    if (!read) return false;
    return true;
}

void Model::plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    struct Read {
        Pack pack;
        std::string err;
        bool ok = false;
    };
    const Read& read = ask.reads->get<Read>([&](Read& r) { r.ok = open_pack(ask.req.paths.front(), r.pack, r.err); });
    const Geometry& g = read.pack.geo;
    std::string err = read.err;
    if (read.ok) err = Stage::refusal(g);
    if (!err.empty()) return (void) (p.reason = "nemotronh: " + err);
    p.kv = ask.kv;
    p.context = ask.context > 0 ? ask.context : kContext;
    p.longest = g.context_length;
    std::vector<uint64_t> free;
    for (const model::CardRoom& c : ask.cards) free.push_back(c.free);
    Laid laid;
    if (!lay(ask.req, read.pack, nullptr, p.context, free, laid, err)) return (void) (p.reason = "nemotronh: " + err);
    p.why = laid.why;
    if (g.context_length > 0 && p.context > g.context_length) p.why = "--max-context " + std::to_string(p.context) + " is over the model's " + std::to_string(g.context_length);
    for (size_t i = 0; i < laid.needs.size(); ++i) {   // where the plan does not fit, up to the first card that lacks room
        const Stage::Setup& s = laid.stages[i];
        const Stage::Need& n = laid.needs[i];
        model::CardMemory& c = p.cards.emplace_back();
        c.device = s.device, c.role = i == 0 ? "main" : "split";
        c.free = free[i], c.total = ask.cards[i].total, c.reserve = s.keep_free;
        c.weights = n.weights + (i == 0 ? laid.head : 0), c.kv = c.kv_full = n.kv, c.workspace = n.buffers;
        c.kv_per_token = n.kv / static_cast<uint64_t>(p.context);
        const uint64_t taken = c.used() + c.reserve;
        if (!Stage::residents(s, taken < c.free ? c.free - taken : 0, c.experts, c.expert_bytes, err)) return (void) (p.reason = "nemotronh: " + err);
        c.experts_full = c.experts;
        p.experts_total += n.experts, p.experts_total_bytes += n.expert_bytes;
        p.host.experts += n.experts - c.experts;
        p.host.expert_bytes += n.expert_bytes - std::min(n.expert_bytes, c.expert_bytes);
    }
    p.host.available = ask.host_available;
}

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

    std::vector<uint64_t> free;
    for (int device : devices_of(req)) {
        const core::OnDevice on(device);
        size_t f = 0, all = 0;
        if (const cudaError_t e = core::gpu_mem_info(&f, &all); e != cudaSuccess) return fail(std::string("free memory: ") + cudaGetErrorString(e));
        free.push_back(f);
    }
    backend::common::set_cpu_threads(req.pool_workers);
    Laid laid;
    if (!lay(req, pack_, map_.data(), context_, free, laid, err_)) return fail(err_);
    if (!laid.why.empty()) {
        const int64_t longest = basalt::oldgpu::largest_to_fit(1024, context_, [&](int64_t context) {
            Laid l;
            return lay(req, pack_, map_.data(), context, free, l, err_) && l.why.empty();
        });
        return fail(laid.why + (longest > 0 ? "; --max-context " + std::to_string(longest) + " is the most that fits" : "; no context fits"));
    }
    const Stage::Setup& s = laid.stages.front();
    const int64_t asked = std::min<int64_t>(req.prompt_chunk, context_);
    if (s.chunk < asked) basalt::log::warn("basalt nemotronh", "--prefill %lld does not fit: prompt chunks of %d tokens", static_cast<long long>(asked), s.chunk);
    const int usual = usual_chunk(laid.stages.size());
    if (req.prompt_chunk == 0 && s.chunk < std::min<int64_t>(usual, context_))
        basalt::log::warn("basalt nemotronh", "a context of %lld tokens leaves VRAM for %d tokens of a prompt at a time, not %d: a longer prompt takes longer; a smaller --max-context keeps the speed",
                          static_cast<long long>(context_), s.chunk, usual);
    for (size_t i = 0; i < laid.stages.size(); ++i) {   // near a card's limit a few dozen MiB decide it
        const Stage::Setup& t = laid.stages[i];
        const uint64_t need = laid.needs[i].all() + (i == 0 ? laid.head : 0) + 8 * backend::WeightMemory::kPage + t.keep_free;
        basalt::log::info("basalt nemotronh", "card %d: prompt chunks of %d tokens, %s, %lld MiB needed, %lld MiB free, with the whole K/V and the reserve", t.device, t.chunk,
                          t.lends() ? "borrowed from the experts" : "memory of its own", static_cast<long long>((need + (1 << 20) - 1) >> 20), static_cast<long long>(free[i] >> 20));
    }
    chunk_ = s.chunk, windows_ = windows(req.spec);
    if (laid.stages.size() > 1) {
        int moe = 0;
        for (int l = 0; l < s.last; ++l) moe += g.kind(l) == 'E';
        two_cards_ = "split:" + std::to_string(moe) + "/" + std::to_string(g.moe_layers());
        head_rest_ = std::make_unique<HeadPart>();
        if (!head_rest_->open(Stage::output_matrix(pack_, map_.data(), windows_.copies), s.device, err_)) return fail(err_);
    }
    first_ = std::make_unique<Stage>();
    if (!first_->open(s, err_)) return fail(err_);
    stages_ = {first_.get()};
    if (laid.stages.size() > 1) {
        second_ = std::make_unique<basalt::oldgpu::SecondStage<Stage>>();
        if (!second_->open(laid.stages[1], static_cast<size_t>(chunk_) * static_cast<size_t>(g.n_embd), err_)) return fail(err_);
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
    if (!prompt && n > windows_.copies) return err_ = "this runtime decodes up to " + std::to_string(windows_.copies) + " tokens at a time", false;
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
    s.stream = first_->stream(), s.leaving = first_->leaving();
    if (!second_) return;
    second_->stage.running_state(s.peer_regions);
    s.peer_stream = second_->stage.stream();
    s.peer_device = second_->stage.device(), s.peer_leaving = second_->stage.leaving();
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
