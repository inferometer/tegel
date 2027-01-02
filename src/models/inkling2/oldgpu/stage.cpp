// src/models/inkling2/oldgpu/stage.cpp - see stage.hpp.
#include "models/inkling2/oldgpu/stage.hpp"
#include "models/inkling2/oldgpu/zha_notice.hpp"
#include "models/inkling2/oldgpu/zha_refs.hpp"

#include "backend/common/weight_memory.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/spin_wait.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "oldgpu/attend.hpp"
#include "oldgpu/chunk_buffers.hpp"
#include "oldgpu/experts_layout.hpp"
#include "oldgpu/fit.hpp"
#include "oldgpu/growing_kv.hpp"
#include "oldgpu/routing.hpp"
#include "oldgpu/rows.hpp"
#include "oldgpu/token_rows.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace basalt::models::inkling2::oldgpu {

namespace {

constexpr int kF32 = 0;
constexpr float kDepthEps = 1e-6f;   // of the norms inside the depth mix and the controllers
// How experts take each other's places, by replays of three conversations' routing (TECHNIQUES.md 7): a use counts half after 24
// tokens, a prompt's row 0.3 of a written token, and the looped layers start with four places of five at the most. The profile
// alone gives them nine of ten on an 8 GB card; replies then miss 8 to 19 % more experts, and reads stream 1 to 6 % fewer.
constexpr double kUseHalfLife = 24.0;
constexpr double kLoopedPlaces = 0.8;
constexpr double kPromptUse = 0.3;

bool good(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

}  // namespace

Stage::~Stage() {
    if (stream_ == nullptr) return;
    experts_.close();
    const core::OnDevice on(s_.device);
    cudaStreamSynchronize(stream_);
    for (void* p : owned_) backend::WeightMemory::instance().free(p);
    for (void* p : owned_host_) cudaFreeHost(p);
    if (routed_ev_) cudaEventDestroy(routed_ev_);
    cudaStreamDestroy(stream_);
}

// ---- weights ----------------------------------------------------------------------------------------------------------

template <class T>
bool Stage::take(T*& p, size_t count, const char* what, std::string& err) {
    void* v = nullptr;
    if (!good(backend::WeightMemory::instance().alloc(&v, count * sizeof(T)), what, err)) return false;
    owned_.push_back(v);
    p = static_cast<T*>(v);
    return true;
}

template <class T>
bool Stage::take_host(T*& p, size_t count, std::string& err) {
    void* v = nullptr;
    if (!good(cudaHostAlloc(&v, count * sizeof(T), cudaHostAllocMapped | cudaHostAllocPortable), "page-locked memory", err)) return false;
    owned_host_.push_back(v);
    p = static_cast<T*>(v);
    return true;
}

/// FP32 values, stored so or in BF16.
bool Stage::f32(const std::string& name, int64_t n, const float*& out, std::string& err, int64_t columns) {
    const TensorRef* t = s_.pack->find(name);
    const uint64_t size = t != nullptr && t->type == basalt::oldgpu::kBf16 ? 2 : 4;
    if (t == nullptr || (t->type != kF32 && t->type != basalt::oldgpu::kBf16) || t->bytes != static_cast<uint64_t>(n) * size)
        return err = t == nullptr ? "the pack lacks " + name : name + " is not FP32 or BF16 of " + std::to_string(n) + " values", false;
    float* d = nullptr;
    if (!take(d, static_cast<size_t>(n), name.c_str(), err)) return false;
    const uint8_t* from = s_.file + t->offset;
    const int64_t rows = n / columns;
    std::vector<float> v(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const uint8_t* at = from + static_cast<uint64_t>(i) * size;
        float& to = v[static_cast<size_t>(i % rows * columns + i / rows)];
        if (size == 2) to = bf16_to_fp32(read_u16(at));
        else std::memcpy(&to, at, 4);
    }
    out = d;
    return good(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice), name.c_str(), err);
}

bool Stage::matrix(const std::string& name, int64_t n_out, int64_t n_in, Matrix& out, std::string& err) {
    const TensorRef* t = s_.pack->find(name);
    const uint64_t bytes = t != nullptr ? basalt::oldgpu::matrix_bytes(t->type, n_out, n_in) : 0;
    if (bytes == 0 || t->bytes != bytes) return err = t == nullptr ? "the pack lacks " + name : name + " has type " + std::to_string(t->type) + ", or another shape than expected", false;
    out.type = t->type, out.n_out = static_cast<int>(n_out), out.n_in = static_cast<int>(n_in);
    uint8_t* d = nullptr;
    if (!take(d, bytes, name.c_str(), err)) return false;
    if (!good(cudaMemcpy(d, s_.file + t->offset, bytes, cudaMemcpyHostToDevice), name.c_str(), err)) return false;
    out.w = d;
    dense_room_.need(out.type, out.n_in);
    if (basalt::oldgpu::find_top(s_.file + t->offset, out)) return true;
    return err = name + ": its scales span more than the FP16 products hold", false;
}

bool Stage::projections(const std::string& b, Layer& w, std::string& err) {
    const int64_t E = g_.n_embd, heads = g_.n_head, kv = static_cast<int64_t>(g_.n_head_kv) * g_.head_dim, qd = heads * g_.head_dim, taps = kTaps * g_.n_head_kv;
    struct Part {
        const char* name;
        int64_t n_out;
        Matrix* m;
        Matrix* group;
    };
    std::vector<Part> parts = {{"attn_q", qd, &w.q, &w.of_q}, {"attn_gate", qd, &w.gate, &w.of_q}, {"attn_rel", heads * g_.rel, &w.rel, &w.of_q}, {"attn_sink", heads, &w.sink, &w.of_q}, {"attn_k", kv, &w.k, &w.of_k}};
    if (w.full) parts.push_back({"attn_k_conv_proj", taps, &w.k_taps, &w.of_k});
    parts.push_back({"attn_v", kv, &w.v, &w.of_v});
    if (w.full) parts.push_back({"attn_v_conv_proj", taps, &w.v_taps, &w.of_v});
    const TensorRef* first = s_.pack->find(b + "attn_q.weight");
    uint64_t bytes = 0;
    for (const Part& p : parts) {
        const std::string name = b + p.name + ".weight";
        const TensorRef* t = s_.pack->find(name);
        const uint64_t size = t != nullptr ? basalt::oldgpu::matrix_bytes(t->type, p.n_out, E) : 0;
        if (size == 0 || t->bytes != size || t->type != first->type) return err = t == nullptr ? "the pack lacks " + name : name + " has another shape or type than expected", false;
        bytes += size;
    }
    uint8_t* d = nullptr;
    if (!take(d, bytes, (b + "attn").c_str(), err)) return false;
    dense_room_.need(first->type, static_cast<int>(E));
    for (const Part& p : parts) {
        const TensorRef* t = s_.pack->find(b + p.name + ".weight");
        Matrix& m = *p.m;
        m.type = t->type, m.n_out = static_cast<int>(p.n_out), m.n_in = static_cast<int>(E), m.w = d;
        if (!good(cudaMemcpy(d, s_.file + t->offset, t->bytes, cudaMemcpyHostToDevice), t->name.c_str(), err)) return false;
        if (!basalt::oldgpu::find_top(s_.file + t->offset, m)) return err = t->name + ": its scales span more than the FP16 products hold", false;
        for (Matrix* g : {p.group, &w.all}) {
            if (g->n_out == 0) *g = m;
            else g->n_out += m.n_out;
        }
        d += t->bytes;
    }
    return true;
}

bool Stage::load(std::string& err) {
    const int64_t E = g_.n_embd, heads = g_.n_head, kv = static_cast<int64_t>(g_.n_head_kv) * g_.head_dim, qd = heads * g_.head_dim, rank = g_.gate_rank;
    layers_.resize(static_cast<size_t>(g_.n_layers));
    for (int i = s_.first; i < s_.last; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        Layer& w = layers_[static_cast<size_t>(i)];
        w.full = !g_.swa[static_cast<size_t>(i)], w.boundary = g_.boundary(i);
        if (w.full) {
            if (!f32(b + "attn_q_inp_norm.weight", E, w.norm[0], err) || !f32(b + "attn_k_inp_norm.weight", E, w.norm[1], err) ||
                !f32(b + "attn_v_inp_norm.weight", E, w.norm[2], err))
                return false;
        } else {
            if (!f32(b + "attn_norm.weight", E, w.norm[0], err)) return false;
            w.norm[1] = w.norm[2] = w.norm[0];
        }
        if (i > 0 && !f32(b + "attn_res_query.weight", (w.full ? 3 : 1) * E, w.mix, err)) return false;
        if (!projections(b, w, err) || !matrix(b + "attn_output.weight", E, qd, w.out, err) ||
            !f32(b + "attn_q_clip.weight", qd, w.q_clip, err) || !f32(b + "attn_rel_clip.weight", heads * g_.rel, w.rel_clip, err) ||
            !f32(b + "attn_rel_bias.weight", static_cast<int64_t>(g_.rel) * g_.extent, w.rel_table, err, g_.rel) ||
            !f32(b + "attn_k_conv.weight", kv * kTaps, w.k_conv, err) || !f32(b + "attn_v_conv.weight", kv * kTaps, w.v_conv, err) ||
            !f32(b + "attn_post_conv.weight", E * kTaps, w.out_conv, err) || !f32(b + "ffn_post_conv.weight", E * kTaps, w.ffn_conv, err) ||
            !f32(b + "ffn_res_query.weight", E, w.ffn_mix, err) || !f32(b + "ffn_norm.weight", E, w.ffn_norm, err) ||
            !f32(b + "ffn_gate_inp.weight", E * g_.n_expert, w.router, err) || !f32(b + "exp_probs_b.bias", g_.n_expert, w.router_bias, err))
            return false;
        if (g_.looped(i) && g_.loop_passes > 1) {
            if (!f32(b + "loop_msg_query.weight", kStreams * E, w.messages, err)) return false;
            const char* const names[kStreams] = {"q", "k", "v", "ffn"};
            for (int c = 0; c < kStreams; ++c) {
                const std::string n = b + "loop_" + names[c] + "_ctrl_";
                if (!f32(n + "down.weight", rank * 2 * E, w.down[c], err) || !f32(n + "gain.weight", E * rank, w.gain[c], err) ||
                    !f32(n + "forget.weight", E * rank, w.forget[c], err))
                    return false;
            }
        }
    }
    if (s_.first == 0 && !f32("token_embd_norm.weight", E, embed_norm_, err)) return false;
    return s_.last < g_.n_layers || (f32("output_norm.weight", E, output_norm_, err) && f32("output_res_query.weight", E, output_mix_, err) &&
                                     matrix("output.weight", g_.n_vocab, E, head_, err));
}

zha::Shape Stage::index_shape(int64_t context) const {
    zha::Shape s;
    s.kv_heads = g_.n_head_kv, s.context = context, s.rows = std::min(s_.chunk, kPiece), s.n_rel = g_.rel, s.extent = g_.extent;
    s.cores = chunk_way_ == Way::Cores;
    for (const Visit& v : g_.visits) s.layers += !g_.swa[static_cast<size_t>(v.layer)];
    return s;
}

bool Stage::open_index(std::string& err) {
    const zha::Shape s = index_shape(s_.context);
    if (err = zha::Index::refused(s); !err.empty()) return err = "--kv zha does not take " + err, false;
    std::vector<Visit> visits;
    std::vector<float> refs;
    if (!zha_refs(g_, visits, refs, err)) return false;
    const uint64_t need = zha::Index::ram_bytes(s) + platform::ram_reserve();
    if (const uint64_t have = platform::pinnable_memory(); have > 0 && have < need)
        return err = "--kv zha keeps the keys and values of " + std::to_string(s.context) + " tokens in RAM, " + std::to_string(zha::Index::ram_bytes(s) >> 20) + " MiB beside the " +
                     std::to_string(platform::ram_reserve() >> 20) + " MiB left free, and " + std::to_string(have >> 20) + " MiB are free: a smaller --max-context takes less", false;
    for (const Visit& v : visits) index_slots_.push_back(v.slot);
    return index_.open(s, refs.data(), s_.device, stream_, err);
}

bool Stage::buffers(std::string& err) {
    const size_t R = static_cast<size_t>(s_.chunk), P = std::min(R, static_cast<size_t>(kPiece)), E = static_cast<size_t>(g_.n_embd);
    const size_t kv = static_cast<size_t>(g_.n_head_kv) * g_.head_dim, qd = static_cast<size_t>(g_.n_head) * g_.head_dim, k = static_cast<size_t>(g_.n_used);
    const size_t ring = static_cast<size_t>(std::min<int64_t>(g_.window + static_cast<int64_t>(P), s_.context));
    const size_t conv = 2 * (kv + E) * (kTaps - 1);
    const auto mine = [&](const Visit& v) { return v.layer >= s_.first && v.layer < s_.last; };
    // a visit's convolution inputs, then its window's ring: what a conversation's copy needs beside the cells before it
    size_t full = 0, window = 0;
    for (size_t i = 0; i < g_.visits.size(); ++i) {
        const Visit& v = g_.visits[i];
        if (!mine(v)) continue;
        (g_.swa[static_cast<size_t>(v.layer)] ? window : full) += 1;
        if (i > 0 && mine(g_.visits[i - 1])) runs_.back().second = static_cast<int>(i) + 1;
        else runs_.emplace_back(static_cast<int>(i), static_cast<int>(i) + 1);
    }
    const size_t rings = 2 * ring * cell_bytes();   // a window's keys and values
    const size_t recent = s_.zha ? static_cast<size_t>(zha::Index::ring_bytes(index_shape(s_.context))) : 0;   // a full layer's in the index
    state_bytes_ = (full + window) * conv * 4 + window * rings + full * recent;
    if (!take(state_, state_bytes_, "the conversation's state", err)) return false;
    rings_bytes_ = window * rings + full * recent;
    kv_positions_ = s_.context + basalt::oldgpu::kKvPast;
    slots_.resize(g_.visits.size());
    // one conversation's visits: their convolution inputs and rings in `state`, the full layers' caches in `cells`; with
    // --kv zha, which holds one conversation, the full layers' recent keys in `state` too and their caches in the index
    uint8_t* piece = nullptr;
    if (s_.zha && (!open_index(err) || !take(piece, 2 * P * cell_bytes(), "a piece's keys and values", err))) return false;
    int indexed = 0;
    const auto lay = [&](uint8_t* state, std::vector<Slot>& slots, core::PooledKv& cells) {
        const auto place = [&](const Visit& v) {
            Slot& s = slots[static_cast<size_t>(v.slot)];
            const bool swa = g_.swa[static_cast<size_t>(v.layer)];
            s.state = {state, conv * 4 + (swa ? rings : s_.zha ? recent : 0)};
            auto* c = reinterpret_cast<float*>(state);
            s.k_conv = c, s.v_conv = c + kv * (kTaps - 1), s.out_conv = s.v_conv + kv * (kTaps - 1), s.ffn_conv = s.out_conv + E * (kTaps - 1);
            state += conv * 4;
            if (!swa && s_.zha) {
                s.k = piece, s.v = piece + P * cell_bytes(), s.ring = static_cast<int>(P), s.index = indexed++;
                index_.place_ring(s.index, state);
                state += recent;
                return true;
            }
            if (!swa) {
                for (uint8_t** c : {&s.k, &s.v})
                    if ((*c = static_cast<uint8_t*>(cells.add(cell_bytes(), kv_positions_, err))) == nullptr) return false;
                return true;
            }
            s.k = state, s.v = s.k + ring * cell_bytes(), s.ring = static_cast<int>(ring);
            state += rings;
            return true;
        };
        for (int l = s_.first; l < s_.last; ++l)   // by layer, a core layer's passes together: see running_state()
            for (const Visit& v : g_.visits)
                if (v.layer == l && !place(v)) return false;
        return true;
    };
    if (!lay(state_, slots_, kv_)) return false;
    if (!kv_.empty()) {
        kv_pool_.pool.set_budget(UINT64_MAX);
        std::string none;
        bool refused = false;
        (void) kv_pool_.open_reservoir(none);   // without virtual memory the caches are whole from the start
        if (!kv_.back(std::min(basalt::oldgpu::kKvStep, kv_positions_), kv_pool_, stream_, refused, err)) return false;
    }
    // the conversations beside the first: a state each from the start, and caches that take the experts' places as they grow
    chats_.resize(static_cast<size_t>(s_.chats > 1 ? s_.chats : 0));
    for (size_t i = 1; i < chats_.size(); ++i) {
        chats_[i] = std::make_unique<Chat>();
        Chat& c = *chats_[i];
        c.slots.resize(g_.visits.size());
        bool refused = false;
        if (!take(c.state, state_bytes_, "a further conversation's state", err) || !lay(c.state, c.slots, c.kv) ||
            !good(cudaMemsetAsync(c.state, 0, state_bytes_, stream_), "clearing a further conversation's state", err) ||
            (!c.kv.empty() && !c.kv.back(std::min(basalt::oldgpu::kKvStep, kv_positions_), kv_pool_, stream_, refused, err)))
            return false;
    }
    const char* what = "the chunk's buffers";
    const size_t H = s_.helper >= 0 ? R : std::min(R, static_cast<size_t>(kFewRows));   // rows with experts off the card
    for (int i = 0; i < 4; ++i)
        if (!take(in_[i], P * E, what, err) || !take(msg_[i], P * E, what, err) || !take(ctl_[i], P * E, what, err)) return false;
    const size_t heads = static_cast<size_t>(g_.n_head), taps = kTaps * static_cast<size_t>(g_.n_head_kv);
    Projected &p = of_rows_, &o = of_row_;
    if (!take(p.q, P * qd, what, err) || !take(p.gate, P * qd, what, err) || !take(p.rel, P * heads * g_.rel, what, err) || !take(p.sink, P * heads, what, err) || !take(p.k, P * kv, what, err) ||
        !take(p.v, P * kv, what, err) || !take(p.k_taps, P * taps, what, err) || !take(p.v_taps, P * taps, what, err) || !take(o.q, 2 * (qd + kv + taps) + heads * (g_.rel + 1), what, err))
        return false;
    o.gate = o.q + qd, o.rel = o.gate + qd, o.sink = o.rel + heads * g_.rel, o.k = o.sink + heads, o.k_taps = o.k + kv;
    dense_room_.rows = s_.chunk, dense_room_.half_cores = chunk_way_ == Way::Cores;
    if (s_.first == 0 && !take_host(emb_h_, R * E, err)) return false;
    return take(control_work_, 4 * P * g_.gate_rank, what, err) &&
           take(heads_, P * qd, what, err) && take(mixed_, P * E, what, err) &&
           take(attend_work_, attend_work_floats(kAttendRows, g_.n_head), what, err) && take(logits_, static_cast<size_t>(g_.n_vocab), what, err) &&
           dense_.open(dense_room_, err) && take_host(x_h_, H * E, err) &&
           take_host(pairs_h_, H * k * E, err) && take_host(logits_h_, static_cast<size_t>(g_.n_vocab), err) && take_host(ids_h_, R * k, err) &&
           take_host(off_h_, R * k, err);
}

Stage::ChunkRows Stage::rows_at(const Geometry& g, uint8_t* at, int rows) {
    const size_t R = static_cast<size_t>(rows), E = static_cast<size_t>(g.n_embd), k = static_cast<size_t>(g.n_used);
    ChunkRows c;
    c.n = rows;
    basalt::oldgpu::ChunkBuffers part(at);
    for (float*& r : c.rows) part(r, R * E);
    part(c.ffn_in, R * E), part(c.ffn_out, R * E), part(c.logit, R * static_cast<size_t>(g.n_expert)), part(c.weights, R * k), part(c.pairs, R * k * E);
    part(c.off, (R * k + 3) / 4 * 4);
    c.bytes = part.bytes();
    return c;
}
Stage::ChunkRows Stage::chunk_rows(uint8_t* at, int rows) const { return rows_at(g_, at, rows); }
uint64_t Stage::kv_array_bytes(const Geometry& g, Kv kv, int64_t context) {
    constexpr uint64_t kPage = backend::WeightMemory::kPage;
    return (static_cast<uint64_t>(context + basalt::oldgpu::kKvPast) * kv_cell_bytes(kv, g.n_head_kv) + kPage - 1) / kPage * kPage;
}
uint64_t Stage::chunk_bytes(const Geometry& g, int rows) { return rows_at(g, nullptr, rows).bytes; }

void Stage::use_rows(const ChunkRows& c) {
    std::copy(std::begin(c.rows), std::end(c.rows), std::begin(rows_));
    ffn_in_ = c.ffn_in, ffn_out_ = c.ffn_out, logit_ = c.logit, weights_ = c.weights, pairs_ = c.pairs, off_ = c.off;
    chunk_rows_ = c.n;
}

uint64_t Stage::lent_bytes(int held) const {
    if (held <= kFewRows) return 0;
    return chunk_rows(nullptr, held).bytes + (index_.on() && held > kPiece ? zha::Index::staged_bytes(index_.shape()) : 0);   // --kv zha's staged chunks lie behind the buffers
}

bool Stage::ready(int rows, std::string& err) {
    // a chunk borrows the places its own rows need, in whole pieces: a turn of a chat takes few experts off the card
    const int held = rows > kFewRows ? std::min(s_.chunk, (rows + kPiece - 1) / kPiece * kPiece) : kFewRows;
    if (!lends_ || held == chunk_rows_) return true;
    // a single piece's experts come through the side's own ring: with the lent one it would empty twice the places
    if (!experts_.ready(rows, lent_bytes(held), err, held > kPiece ? -1 : 0)) return false;
    const ChunkRows c = held > kFewRows ? chunk_rows(experts_.lent(), held) : chunk_rows(own_rows_, kFewRows);
    use_rows(c);
    if (index_.on()) index_.lend(held > kPiece ? experts_.lent() + c.bytes : nullptr);
    return true;
}

uint8_t* Stage::lend_pictures(uint64_t bytes, std::string& err) {
    const core::OnDevice on(s_.device);
    if (!good(cudaStreamSynchronize(stream_), "the stage's work", err)) return nullptr;
    return experts_.lend_pictures(bytes, err);
}

bool Stage::end_pictures(std::string& err) {
    const core::OnDevice on(s_.device);
    // as ready() left them: a long chunk's buffers borrowed, or none
    return good(cudaStreamSynchronize(stream_), "the stage's work", err) && experts_.ready(lends_ && chunk_rows_ > kFewRows ? chunk_rows_ : 1, lent_bytes(chunk_rows_), err, chunk_rows_ > kPiece ? -1 : 0);
}

bool Stage::experts_setup(RoutedExperts::Setup& e, std::string& err) {
    basalt::oldgpu::ExpertShape shape;
    shape.n_in = g_.n_embd, shape.n_ff = g_.n_ff_exp, shape.n_expert = g_.n_expert, shape.n_used = g_.n_used, shape.gated = true;
    e.half_life = kUseHalfLife;
    e.prompt_use = kPromptUse;
    for (int i = s_.first; i < s_.last; ++i) {
        e.passes.push_back(g_.looped(i) ? g_.loop_passes : 1);
        const inkling2::ExpertLayer& p = s_.pack->experts[static_cast<size_t>(i)];
        if (!basalt::oldgpu::add_expert_layer(shape, i, p.up_type, p.d_type, p.offset, p.blob_bytes, err, p.gu_type)) return false;
    }
    expert_model_ = std::make_unique<RowExperts>(std::move(shape), basalt::oldgpu::ExpertActivation{g_.gate_softcap, g_.up_softcap}, "inkling2",
                                                  chunk_way_ == Way::Cores);
    e.model = expert_model_.get();
    e.blobs = s_.file + s_.pack->experts_range.offset;
    e.file = s_.pack->experts_range;
    e.all_layers = s_.last == g_.n_layers;   // the stage behind a cut opens after the one before it
    e.divided = s_.first > 0 || !e.all_layers;
    e.log = "basalt inkling2";
    e.max_rows = s_.chunk;
    e.full_chunks = s_.context > s_.chunk;
    e.device = s_.device;
    e.helper = s_.helper;
    e.stream = stream_;
    e.cpu_share = s_.cpu_share;
    e.link[0] = s_.link[0], e.link[1] = s_.link[1];
    for (const auto& [layer, expert] : s_.ranked)
        if (layer >= s_.first && layer < s_.last) e.ranked.emplace_back(layer - s_.first, expert);
    e.ranked = core::at_most(e.ranked, kLoopedPlaces, [&](int32_t l) { return e.passes[static_cast<size_t>(l)] > 1; });
    return true;
}

bool Stage::open(const Setup& s, std::string& err) {
    s_ = s;
    g_ = s.pack->geo;
    // a card without the half-precision cores decides for every card of the run
    chunk_way_ = core::devices_tensor_cores({s.device, s.helper < 0 ? s.device : s.helper, s.other < 0 ? s.device : s.other}) ? Way::Cores : Way::Chunk;
    const core::OnDevice on(s.device);
    if (!good(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "a stream", err) ||
        !good(cudaEventCreateWithFlags(&routed_ev_, cudaEventDisableTiming), "an event", err) || !load(err) || !buffers(err))
        return false;
    for (Layer& w : layers_)
        for (Matrix* m : {&w.q, &w.k, &w.v, &w.gate, &w.rel, &w.sink, &w.out, &w.k_taps, &w.v_taps})
            if (m->w != nullptr) dense_.load(*m);
    RoutedExperts::Setup e;
    e.picture_bytes = s.picture_bytes;
    if (!experts_setup(e, err)) return false;
    if (!kv_.empty()) {
        e.kv = &kv_, e.kv_pool = &kv_pool_, e.kv_positions = kv_positions_;
        for (size_t i = 1; i < chats_.size(); ++i) e.more_kv.push_back(&chats_[i]->kv);
    }
    // Beside the K/V of the whole context the stage needs rows of its own for a piece, a long chunk's in places the experts
    // lend, and the upload ring. The count leaves out what the driver rounds each of the tier's allocations up to.
    constexpr uint64_t kRounding = 16 * backend::WeightMemory::kPage, kMargin = backend::WeightMemory::kBlock + kRounding;
    size_t room = 0, all = 0;
    if (!good(cudaMemGetInfo(&room, &all), "free memory", err)) return false;
    const int own = std::min(kFewRows, s_.chunk), least = std::min(kPiece, s_.chunk);
    const uint64_t whole = kv_.growth(kv_positions_);
    uint64_t staged = index_.on() ? zha::Index::staged_bytes(index_.shape()) : 0;   // the chunks a long read brings from RAM
    const auto needs = [&](int rows, int parts, uint64_t grown) {
        e.ring = parts, e.max_rows = rows, e.own_rows = own, e.lent_bytes = rows > own ? chunk_rows(nullptr, rows).bytes + staged : 0, e.full_chunks = s.context > rows;
        return chunk_rows(nullptr, own).bytes + RoutedExperts::bytes(e, 0) + grown + kMargin + s.keep_free;
    };
    constexpr int kLeast = RoutedExperts::kRing / 2;
    if (index_.on()) {
        // the same start with int8, which has neither the index nor its staged chunks and keeps the windows in 8 bits
        const uint64_t kept = std::exchange(staged, 0), other = 2 * index_slots_.size() * kv_array_bytes(g_, Kv::Int8, s.context);
        const uint64_t windows = rings_bytes_ - index_slots_.size() * zha::Index::ring_bytes(index_.shape());
        const uint64_t state = rings_bytes_ - windows / cell_bytes() * kv_cell_bytes(Kv::Int8, g_.n_head_kv);   // what its state takes less
        const uint64_t free = room + zha::Index::card_bytes(index_.shape()) + state;
        const auto int8 = basalt::oldgpu::chunk_to_fit(s_.chunk, kPiece, {RoutedExperts::kLongRing, RoutedExperts::kRing, kLeast}, [&](int rows, int parts) { return needs(rows, parts, other) <= free; });
        if (int8.rows > 0) {
            int64_t experts = 0;
            uint64_t taken = 0;
            // the experts take the margin, and a long chunk's buffers lie in their places
            const uint64_t beside = needs(int8.rows, int8.parts, other) - RoutedExperts::borrowed(e, 0) - kMargin;
            RoutedExperts::places(e, 0, static_cast<int64_t>(free - beside), experts, taken);
            basalt::log::warn("basalt inkling2", "%s", zha_notice({s.context, int8.rows, s_.chunk, experts, static_cast<int64_t>(e.ranked.size())}).c_str());
        }
        staged = kept;
    }
    const basalt::oldgpu::ChunkFit fit =
        basalt::oldgpu::chunk_to_fit(s_.chunk, kPiece, {RoutedExperts::kLongRing, RoutedExperts::kRing, kLeast}, [&](int rows, int parts) { return needs(rows, parts, whole) <= room; });
    if (fit.rows > 0) s_.chunk = fit.rows;
    if (const uint64_t need = fit.rows > 0 ? needs(fit.rows, fit.parts, whole) : needs(least, kLeast, whole); need > room) {
        // what the message names is counted as this start was
        const uint64_t past = need - room;
        if (index_.on())
            return err = "card " + std::to_string(s.device) + " lacks " + std::to_string((past + (1u << 20) - 1) >> 20) + " MiB beside --kv zha's index of " + std::to_string(s.context) + " tokens (" +
                         std::to_string(kv_bytes() >> 20) + " MiB): a smaller --max-context takes less", false;
        const int64_t fits = basalt::oldgpu::largest_to_fit(basalt::oldgpu::kKvStep, s.context, [&](int64_t context) { return needs(least, kLeast, kv_.growth(context + basalt::oldgpu::kKvPast)) <= room; });
        const bool int8 = s.kv == Kv::Fp16 && needs(least, kLeast, 2 * full_cells().size() * kv_array_bytes(g_, Kv::Int8, s.context)) <= room;
        return err = "card " + std::to_string(s.device) + " lacks " + std::to_string((past + (1u << 20) - 1) >> 20) + " MiB for the K/V of " + std::to_string(s.context) + " tokens (" +
                     std::to_string(most_kv_bytes() >> 20) + " MiB)" + (fits > 0 ? ": --max-context " + std::to_string(fits) + " fits" : "") +
                     (int8 ? std::string(fits > 0 ? ", and" : ":") + " --kv int8 fits " + std::to_string(s.context) : ""), false;
    }
    lends_ = s_.chunk > own;
    if (!take(own_rows_, chunk_rows(nullptr, own).bytes, "the chunk's buffers", err)) return false;
    use_rows(chunk_rows(own_rows_, own));
    return experts_.open(e, err) && reset(err) && experts_.fill(s.keep_free, err) && experts_.hold(err);
}

bool Stage::hold_kv(int64_t positions, bool give_back, bool& refused, std::string& err, bool left) {
    const core::OnDevice on(s_.device);
    if (experts_.hold_kv(positions, give_back, refused, err, &kv_now(), left)) return true;
    if (refused) err = "the K/V could not grow to " + std::to_string(positions) + " tokens on CUDA" + std::to_string(s_.device) + ": " + err;
    return false;
}

void Stage::select(int chat) {
    if (chat == chat_ || chats_.empty()) return;
    if (!chats_[static_cast<size_t>(chat_)]) chats_[static_cast<size_t>(chat_)] = std::make_unique<Chat>();   // the first one's caches stay kv_
    Chat &from = *chats_[static_cast<size_t>(chat_)], &to = *chats_[static_cast<size_t>(chat)];
    from.state = state_, from.slots.swap(slots_);
    state_ = to.state, slots_.swap(to.slots);
    chat_ = chat;
}

uint64_t Stage::kv_bytes() const {
    uint64_t n = rings_bytes_ * std::max<size_t>(1, chats_.size()) + kv_.backing() + (index_.on() ? zha::Index::card_bytes(index_.shape()) : 0);
    for (size_t i = 1; i < chats_.size(); ++i) n += chats_[i]->kv.backing();
    return n;
}

bool Stage::reset(std::string& err) {
    const core::OnDevice on(s_.device);
    leaving_.before_write(state_, state_bytes_);
    return good(cudaMemsetAsync(state_, 0, state_bytes_, stream_), "clearing the state", err);
}
void Stage::running_state(std::vector<core::DeviceRegion>& r) const { r.push_back({state_, state_bytes_}); }
std::vector<Stage::Cells> Stage::full_cells() const {
    std::vector<Cells> v;
    for (size_t i = 0; i < slots_.size(); ++i)
        if (slots_[i].k != nullptr && slots_[i].ring == 0) v.push_back({static_cast<int>(i), slots_[i].k, slots_[i].v});
    return v;
}

// ---- the forward ------------------------------------------------------------------------------------------------------

int Stage::Streams::fresh() {
    for (int i = 0; i < kRows; ++i)
        if (!used[i]) return used[i] = true, i;
    throw std::runtime_error("inkling2: more residual streams than the model has");
}

void Stage::Streams::enter(const Geometry& g, const Visit& v) {
    const auto drop_bank = [&] {
        for (int i = 0; i < n_bank; ++i) used[bank[i]] = false;
        n_bank = 0;
    };
    if (v.layer == g.loop_end) return drop_bank();
    if (v.layer != g.loop_start) return;
    if (v.pass == 0) {
        before_core = n_blocks;   // the blocks the prelude leaves
        return;
    }
    drop_bank();
    for (int i = before_core + 1; i < n_blocks; ++i) bank[n_bank++] = blocks[i];
    bank[n_bank++] = cur;
    cur = blocks[before_core];   // the core's first block, again
    n_blocks = before_core;
}

void Stage::Streams::attended(bool boundary, int to) {
    if (boundary) blocks[n_blocks++] = std::exchange(cur, to);
}

int Stage::Streams::lacking(int part, int out[kRows]) const {
    int n = 0;
    for (int i = 0; i < kRows; ++i)
        if (used[i] && (held[i] >> part & 1) == 0) out[n++] = i;
    return n;
}

int Stage::most_across(const Geometry& g, int cut) {
    Streams t;
    t.cur = t.fresh();
    t.wrote(t.cur, 0);
    int most = 0, last = 0, lack[kRows];
    for (const Visit& v : g.visits) {
        const int part = v.layer < cut ? 0 : 1;
        if (part != last) {
            const int n = t.lacking(part, lack);
            for (int i = 0; i < n; ++i) t.held[lack[i]] |= static_cast<uint8_t>(1 << part);
            most = std::max(most, n), last = part;
        }
        t.enter(g, v);
        const int to = g.boundary(v.layer) ? t.fresh() : t.cur;
        t.wrote(to, part);
        t.attended(g.boundary(v.layer), to);
        t.wrote(t.cur, part);
    }
    return most;
}

const float* Stage::picture_row(int64_t cell) const {
    for (const model::PrefillImageSpan& sp : spans_)
        if (cell >= sp.pos && cell < sp.pos + sp.n_rows && sp.rows != nullptr) return sp.rows + (cell - sp.pos) * g_.n_embd;
    return nullptr;
}

bool Stage::embed(const int32_t* tokens, int rows, int64_t pos0, std::string& err) {
    const TensorRef* t = s_.pack->find("token_embd.weight");
    const int E = g_.n_embd;
    const basalt::oldgpu::TokenRows table{t != nullptr ? t->type : -1, t != nullptr ? s_.file + t->offset : nullptr, g_.n_vocab, E};
    if (t == nullptr || (t->type != basalt::oldgpu::kQ8 && t->type != basalt::oldgpu::kBf16) || t->bytes != table.row_bytes() * static_cast<uint64_t>(g_.n_vocab))
        return err = "the pack's token_embd is neither Q8_0 nor BF16 [n_vocab][n_embd]", false;
    for (int r = 0; r < rows; ++r) {
        if (tokens[r] < 0 || tokens[r] >= g_.n_vocab) return err = "token " + std::to_string(tokens[r]) + " is outside the vocabulary", false;
        float* to = emb_h_ + static_cast<size_t>(r) * E;
        if (const float* seen = picture_row(pos0 + r))
            std::memcpy(to, seen, static_cast<size_t>(E) * sizeof(float));
        else
            table.row(tokens[r], 1.0f, to);
    }
    if (!good(cudaMemcpyAsync(ffn_in_, emb_h_, static_cast<size_t>(rows) * E * 4, cudaMemcpyHostToDevice, stream_), "the embeddings", err)) return false;
    const Norm n{ffn_in_, embed_norm_, cur()};
    norm_rows(&n, 1, rows, E, g_.rms_eps, stream_);
    // a picture's rows as they came, over what the norm made of them
    for (int r = 0, end = 0; r < rows; r = end) {
        end = r + 1;
        if (picture_row(pos0 + r) == nullptr) continue;
        while (end < rows && picture_row(pos0 + end) != nullptr) ++end;
        const size_t at = static_cast<size_t>(r) * E;
        if (!good(cudaMemcpyAsync(cur() + at, ffn_in_ + at, static_cast<size_t>(end - r) * E * 4, cudaMemcpyDeviceToDevice, stream_), "a picture's rows", err)) return false;
    }
    return true;
}

Mix Stage::states(const Streams& t, const float* query, int n_query, size_t at) const {
    Mix m;
    for (int i = 0; i < t.n_blocks; ++i) m.state[m.n_state++] = rows_[t.blocks[i]] + at;
    m.state[m.n_state++] = rows_[t.cur] + at;
    m.query = query, m.n_query = n_query;
    return m;
}

Mix Stage::messages(const Layer& w, int first, int n, size_t at) const {
    Mix m;
    for (int i = 0; i < t_->n_bank; ++i) m.state[m.n_state++] = stream_at(t_->bank[i]) + at;
    m.query = w.messages + static_cast<size_t>(first) * g_.n_embd, m.n_query = n;
    for (int j = 0; j < n; ++j) m.out[j] = msg_[first + j] + msg_at_;
    return m;
}

void Stage::control(const Layer& w, int first, int n, const float* const* cur, const float* const* norm, float* const* out, int rows, float* copy) {
    Control c[kStreams];
    Norm to[kStreams];
    for (int j = 0; j < n; ++j) {
        const int s = first + j;
        c[j] = {cur[j], msg_[s] + msg_at_, w.down[s], w.gain[s], w.forget[s], ctl_[s]};
        to[j] = {ctl_[s], norm[j], out[j], copy};
    }
    control_rows(c, n, rows, g_.n_embd, g_.gate_rank, kDepthEps, control_work_, stream_);
    norm_rows(to, n, rows, g_.n_embd, g_.rms_eps, stream_);
}

bool Stage::project(const Layer& w, const Visit& v, int rows, bool cores, std::string& err) {
    const bool apart = w.full || v.pass > 0;
    const float *xq = in_[0], *xk = in_[apart ? 1 : 0], *xv = in_[apart ? 2 : 0];
    if (rows == 1 && !cores) {
        Projected& o = of_row_;
        o.v = o.k + (w.full ? w.of_k.n_out : w.k.n_out), o.v_taps = o.v + w.v.n_out;
        if (!apart) return dense_.run(stream_, w.all, xq, o.q, 1, false, err);
        return dense_.run(stream_, w.of_q, xq, o.q, 1, false, err) && dense_.run(stream_, w.of_k, xk, o.k, 1, false, err) && dense_.run(stream_, w.of_v, xv, o.v, 1, false, err);
    }
    const Projected& o = of_rows_;
    return dense_.run(stream_, w.q, xq, o.q, rows, cores, err) && dense_.run(stream_, w.gate, xq, o.gate, rows, cores, err, true) &&
           dense_.run(stream_, w.rel, xq, o.rel, rows, cores, err, true) && dense_.run(stream_, w.sink, xq, o.sink, rows, cores, err, true) &&
           dense_.run(stream_, w.k, xk, o.k, rows, cores, err, !apart) && (!w.full || dense_.run(stream_, w.k_taps, xk, o.k_taps, rows, cores, err, true)) &&
           dense_.run(stream_, w.v, xv, o.v, rows, cores, err, !apart) && (!w.full || dense_.run(stream_, w.v_taps, xv, o.v_taps, rows, cores, err, true));
}

int Stage::piece_rows(int64_t pos, int left, int rows) const {
    if (!index_.on() || rows <= kPiece) return std::min(kPiece, left);
    return std::min(kPiece - static_cast<int>(pos % zha::kTile), left);
}

bool Stage::attention(const Layer& w, const Visit& v, float* to, int rows, int64_t pos0, size_t at, bool cores, Conv* tail, std::span<const Piece> pieces, std::string& err) {
    const int E = g_.n_embd;
    // the inputs of Q, K and V: one row over depth for all three, or in a full layer one each
    const float* x[3] = {cur() + at, cur() + at, cur() + at};
    if (w.mix != nullptr) {
        Mix m[2] = {states(*t_, w.mix, w.full ? 3 : 1, base_ + at)};
        for (int j = 0; j < m[0].n_query; ++j) {
            m[0].out[j] = in_[j];
            if (v.pass == 0) m[0].norm[j] = w.norm[j];
        }
        if (v.pass > 0) m[1] = messages(w, kQ, tail != nullptr ? kStreams : 3, at);
        mix_rows(m, v.pass > 0 ? 2 : 1, rows, E, kDepthEps, g_.rms_eps, stream_);
        for (int j = 0; j < 3; ++j) x[j] = in_[w.full ? j : 0];
        if (v.pass > 0) control(w, kQ, 3, x, w.norm, in_, rows);
    } else {
        const Norm n{x[0], w.norm[0], in_[0]};
        norm_rows(&n, 1, rows, E, g_.rms_eps, stream_);
    }
    if (!project(w, v, rows, cores, err)) return false;
    const Projected& p = rows == 1 && !cores ? of_row_ : of_rows_;
    // each conversation's rows into its caches and over them; the projections before and the output after are of all rows
    if (pieces.empty()) attend_rows(w, v, p, 0, rows, pos0, cores, at > 0);
    for (int r = 0; const Piece& piece : pieces) {
        select(piece.chat);
        attend_rows(w, v, p, r, piece.rows, piece.pos, false, false);
        r += piece.rows;
    }
    if (!dense_.run(stream_, w.out, heads_, mixed_, rows, cores, err)) return false;
    for (int r = 0; const Piece& piece : pieces) {   // each conversation's convolution, which the layer's mix runs
        select(piece.chat);
        const size_t from = static_cast<size_t>(r) * E;
        *tail++ = {mixed_ + from, w.out_conv, slots_[static_cast<size_t>(v.slot)].out_conv, w.boundary, to + from};
        r += piece.rows;
    }
    if (!pieces.empty()) return true;
    // one conversation's convolution is a launch of its own: inside the layer's mix it took a written token longer, on one block
    conv_rows({mixed_, w.out_conv, slots_[static_cast<size_t>(v.slot)].out_conv, w.boundary, to + at}, rows, E, stream_);
    return true;
}

void Stage::attend_rows(const Layer& w, const Visit& v, const Projected& p, int row0, int rows, int64_t pos0, bool cores, bool goes_on) {
    const int heads = g_.n_head, kv = g_.n_head_kv, qd = heads * g_.head_dim;
    const Slot& slot = slots_[static_cast<size_t>(v.slot)];
    const size_t first = static_cast<size_t>(row0);
    float *const q = p.q + first * qd, *const rel_rows = p.rel + first * heads * g_.rel;
    const float *const sink = p.sink + first * heads, *const gate = p.gate + first * qd;
    float* const out = heads_ + first * qd;
    const float alpha = w.full ? g_.log_alpha : 0.0f, floor = w.full ? g_.log_floor : 0.0f;
    const Clip clips[2] = {{q, w.q_clip, g_.head_dim, heads, g_.qk_clip, alpha, floor}, {rel_rows, w.rel_clip, g_.rel, heads, g_.rel_clip, alpha, floor}};
    Attend a;
    a.k = slot.k, a.v = slot.v, a.kv = s_.kv, a.n_head = heads, a.kv_heads = kv, a.window = w.full ? 0 : g_.window, a.ring = slot.ring;
    KvStore s;
    s.k = p.k + first * w.k.n_out, s.v = p.v + first * w.v.n_out, s.k_conv = w.k_conv, s.v_conv = w.v_conv, s.k_state = slot.k_conv, s.v_state = slot.v_conv;
    if (w.full) s.k_taps = p.k_taps + first * w.k_taps.n_out, s.v_taps = p.v_taps + first * w.v_taps.n_out;
    s.limit = g_.qk_clip, s.eps = g_.rms_eps;
    store_kv(s, a, clips, pos0, rows, stream_);
    const RelBias rel{rel_rows, w.rel_table, g_.rel, g_.extent};
    if (slot.index >= 0) {
        zha::Feed f;
        f.k = reinterpret_cast<const uint16_t*>(slot.k), f.v = reinterpret_cast<const uint16_t*>(slot.v), f.cells = slot.ring;
        f.q = q, f.rel = rel_rows, f.table = w.rel_table, f.sinks = sink, f.out = out;
        f.pos = pos0, f.rows = rows, f.prompt = cores, f.goes_on = goes_on;
        index_.attend(slot.index, f);
        gate_rows(out, gate, static_cast<int64_t>(rows) * qd, stream_);
    }
    for (int r = 0, n = 0; slot.index < 0 && r < rows; r += n) {
        n = cores ? rows : std::min(kAttendRows, rows - r);
        const size_t h = static_cast<size_t>(r) * qd;
        attend(a, q + h, {rel_rows + static_cast<size_t>(r) * heads * g_.rel, rel.table, rel.n_rel, rel.extent}, sink + static_cast<size_t>(r) * heads, gate + h, pos0 + r, n,
               out + h, attend_work_, cores ? chunk_way_ : Way::Rows, stream_);
    }
}

bool Stage::moe(const Layer& w, const Visit& v, int rows, bool prompt, bool cores, std::span<const Conv> tails, std::span<const Piece> pieces, std::string& err) {
    const size_t E = static_cast<size_t>(g_.n_embd);
    const bool off_card = s_.helper >= 0 || !cores;   // a long read's experts all run on the card
    size_t piece = 0;
    for (int r = 0, m = 0; r < rows; r += m, ++piece) {
        m = pieces.empty() ? std::min(kPiece, rows - r) : pieces[piece].rows;
        const Conv tail = pieces.empty() ? tails[0] : tails[piece];
        const size_t at = static_cast<size_t>(r) * E;
        msg_at_ = pieces.empty() ? 0 : at;
        float *const to = ffn_in_ + at, *const copy = off_card ? x_h_ + at : nullptr;
        Mix d[2] = {states(*t_, w.ffn_mix, 1, base_ + at)};
        d[0].conv = tail;
        d[0].out[0] = to;
        if (v.pass == 0) d[0].norm[0] = w.ffn_norm, d[0].copy = copy;
        const bool ask = v.pass > 0 && tail.x == nullptr;   // the attention left no message
        if (ask) d[1] = messages(w, kFfn, 1, at);
        mix_rows(d, ask ? 2 : 1, m, g_.n_embd, kDepthEps, g_.rms_eps, stream_);
        if (v.pass > 0) control(w, kFfn, 1, &to, &w.ffn_norm, &to, m, copy);
    }
    msg_at_ = 0;
    f32_rows(w.router, ffn_in_, logit_, g_.n_embd, g_.n_expert, rows, stream_);
    basalt::oldgpu::route(logit_, w.router_bias, rows, g_.n_expert, g_.n_used, g_.expert_scale, ids_h_, weights_, stream_);
    cudaError_t e;
    // this waits for the last visit's sum, which read the host memory the experts write next
    if (!good(cudaEventRecord(routed_ev_, stream_), "the routes", err)) return false;
    for (core::SpinWait wait; (e = cudaEventQuery(routed_ev_)) == cudaErrorNotReady;) wait();
    if (!good(e, "the routes", err)) return false;
    RoutedExperts::Call c;
    c.layer = v.layer - s_.first, c.rows = rows, c.prompt = prompt, c.rounded = cores;
    c.ids = ids_h_, c.x = ffn_in_, c.host_x = x_h_, c.out = pairs_, c.host_out = pairs_h_, c.off = off_h_;
    if (!experts_.run(c, err)) return false;
    // every block of the sum asks where its row's pairs are: for many rows that is asked on the card, where no block waits for the link
    const bool many = rows > kFewRows;
    if (many) basalt::oldgpu::fetch(off_h_, off_, (static_cast<size_t>(rows) * g_.n_used + 3) / 4 * 4, stream_);
    basalt::oldgpu::combine_pairs(pairs_, pairs_h_, many ? off_ : off_h_, weights_, rows, g_.n_used, g_.n_embd, ffn_out_, stream_);
    if (pieces.empty()) conv_rows({ffn_out_, w.ffn_conv, slots_[static_cast<size_t>(v.slot)].ffn_conv, false, cur()}, rows, g_.n_embd, stream_);
    for (int r = 0; const Piece& p : pieces) {   // each conversation's own inputs
        select(p.chat);
        conv_rows({ffn_out_ + static_cast<size_t>(r) * E, w.ffn_conv, slots_[static_cast<size_t>(v.slot)].ffn_conv, false, cur() + static_cast<size_t>(r) * E}, p.rows, g_.n_embd, stream_);
        r += p.rows;
    }
    return true;
}

bool Stage::take_rows(const float* across, int, std::string&) {
    across_ = across;
    return true;
}

bool Stage::land(int rows, std::string& err) {
    int lack[kRows];
    const int n = t_->lacking(s_.part, lack);
    const size_t floats = static_cast<size_t>(rows) * g_.n_embd;
    for (int i = 0; i < n; ++i) {
        if (!good(cudaMemcpyAsync(stream_at(lack[i]), across_ + static_cast<size_t>(i) * floats, floats * 4, cudaMemcpyHostToDevice, stream_), "the other card's rows", err)) return false;
        t_->held[lack[i]] |= static_cast<uint8_t>(1 << s_.part);
    }
    return true;
}

bool Stage::give_rows(float* across, const Rows& how, int rows, std::string& err) {
    const core::OnDevice on(s_.device);
    int lack[kRows];
    const int n = how.streams->lacking(1 - s_.part, lack);
    const size_t floats = static_cast<size_t>(rows) * g_.n_embd, base = static_cast<size_t>(how.at) * g_.n_embd;
    for (int i = 0; i < n; ++i)
        if (!good(cudaMemcpyAsync(across + static_cast<size_t>(i) * floats, rows_[lack[i]] + base, floats * 4, cudaMemcpyDeviceToHost, stream_), "the rows for the other card", err)) return false;
    return drain(err);
}

bool Stage::drain(std::string& err) {
    const core::OnDevice on(s_.device);
    return good(cudaStreamSynchronize(stream_), "the stage's work", err);
}

bool Stage::forward(int rows, int64_t pos0, const Rows& how, std::string& err) try {
    const core::OnDevice on(s_.device);
    if (rows < 1 || how.at < 0 || how.at + rows > how.feed || how.feed > s_.chunk || pos0 + rows > s_.context || how.run < 0 || how.run >= runs() || how.streams == nullptr)
        return err = "rows outside the stage's chunk, context or layers", false;
    const auto leave = [&](const Visit& v) {   // a checkpoint of what this visit writes over has left the card
        const core::DeviceRegion& r = slots_[static_cast<size_t>(v.slot)].state;
        leaving_.before_write(r.dev, r.bytes);
    };
    int in_pieces = 0;
    for (const Piece& p : how.pieces) {
        if (p.rows < 1 || p.pos + p.rows > s_.context || p.chat < 0 || p.chat >= std::max(1, s_.chats)) return err = "a piece outside the context or the stage's conversations", false;
        in_pieces += p.rows;
    }
    if (!how.pieces.empty() && (in_pieces != rows || rows > kPiece || how.prompt || how.cores || how.at != 0 || index_.on()))
        return err = "pieces of several conversations are written rows of one whole stage", false;
    // a stage's every run begins as a forward of its experts: between two of them the other part of a feed may run here
    if (!good(cudaStreamSynchronize(stream_), "the stage's work", err) || !ready(how.feed, err) || !experts_.begin(how.prompt, how.cores, err)) return false;
    t_ = how.streams, base_ = static_cast<size_t>(how.at) * g_.n_embd;
    Streams& t = *t_;
    const auto [from, to_visit] = runs_[static_cast<size_t>(how.run)];
    if (from == 0) {
        t = {};
        t.cur = t.fresh();
        if (!embed(how.tokens, rows, pos0, err)) return false;
        t.wrote(t.cur, s_.part);
    } else if (!land(rows, err)) {
        return false;
    }
    for (int i = from; i < to_visit; ++i) {
        const Visit& v = g_.visits[static_cast<size_t>(i)];
        const Layer& w = layers_[static_cast<size_t>(v.layer)];
        if (how.prompt && !stop_.go_on(stream_, err)) return false;
        // a layer runs a second time in this forward
        if (i > from && v.pass > g_.visits[static_cast<size_t>(i) - 1].pass && !experts_.settle(err)) return false;
        if (how.pieces.empty()) leave(v);
        for (const Piece& p : how.pieces) select(p.chat), leave(v);
        t.enter(g_, v);
        if (how.prompt && !experts_.read_ahead(v.layer - s_.first, rows, err)) return false;
        const int to = w.boundary ? t.fresh() : t.cur;
        tails_.assign(std::max<size_t>(1, how.pieces.size()), Conv{});
        for (int r = 0, m = 0; how.pieces.empty() && r < rows; r += m)
            if (m = piece_rows(pos0 + r, rows - r, rows); !attention(w, v, stream_at(to), m, pos0 + r, static_cast<size_t>(r) * g_.n_embd, how.cores, nullptr, {}, err)) return false;
        if (!how.pieces.empty() && !attention(w, v, stream_at(to), rows, 0, 0, false, tails_.data(), how.pieces, err)) return false;
        t.wrote(to, s_.part);
        t.attended(w.boundary, to);
        if (!moe(w, v, rows, how.prompt, how.cores, tails_, how.pieces, err)) return false;
        t.wrote(t.cur, s_.part);
    }
    if (how.run + 1 == runs()) experts_.end(rows);
    if (!good(cudaGetLastError(), "the forward", err)) return false;
    return how.across == nullptr || give_rows(how.across, how, rows, err);
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Stage::logits(const Streams& t, int row, float* host, std::string& err) try {
    const core::OnDevice on(s_.device);
    Mix m = states(t, output_mix_, 1, static_cast<size_t>(row) * g_.n_embd);
    m.out[0] = in_[0], m.norm[0] = output_norm_;
    mix_rows(&m, 1, 1, g_.n_embd, kDepthEps, g_.rms_eps, stream_);
    if (!dense_.run(stream_, head_, in_[0], logits_, 1, false, err)) return false;
    if (g_.logit_softcap > 0.0f) softcap(logits_, g_.logit_softcap, g_.n_vocab, stream_);
    if (!good(cudaMemcpyAsync(logits_h_, logits_, static_cast<size_t>(g_.n_vocab) * 4, cudaMemcpyDeviceToHost, stream_), "the logits", err) ||
        !good(cudaStreamSynchronize(stream_), "the logits", err))
        return false;
    std::memcpy(host, logits_h_, static_cast<size_t>(g_.n_vocab) * 4);
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

}  // namespace basalt::models::inkling2::oldgpu
