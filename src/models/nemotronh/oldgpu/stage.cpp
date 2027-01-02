// src/models/nemotronh/oldgpu/stage.cpp - see stage.hpp.
#include "models/nemotronh/oldgpu/stage.hpp"

#include "backend/common/weight_memory.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/spin_wait.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "oldgpu/chunk_buffers.hpp"
#include "oldgpu/routing.hpp"
#include "oldgpu/rows.hpp"
#include "oldgpu/token_rows.hpp"
#include "oldgpu/window.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace basalt::models::nemotronh::oldgpu {
using basalt::oldgpu::ExpertShape, basalt::oldgpu::RowExperts, basalt::oldgpu::kQ8, basalt::oldgpu::matrix_bytes;

namespace {

constexpr int kF32 = 0;
// How experts take each other's places (TECHNIQUES.md 7): a use counts half after 32 tokens, a prompt's row 0.3 of a written token.
constexpr double kUseHalfLife = 32.0;
constexpr double kPromptUse = 0.3;

bool good(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

}  // namespace

std::string Stage::refusal(const Geometry& g) {
    if (g.dense_layers() > 0) return "this card's runtime has no dense MLP layers";
    if (g.latent > 0) return "this card's runtime has no latent experts";
    if (g.n_shared != 1) return "this card's runtime takes one shared expert";
    if (!g.expert_norm) return "this card's runtime divides the experts' weights by their sum";
    if (g.ssm_conv != kTaps || g.ssm_state != kState || g.ssm_head_dim() != kHeadDim || g.ssm_group_size() != kNormGroup)
        return "this card's runtime has no Mamba-2 scan of these sizes";
    if (g.head_dim != kAttnDim || g.n_head != g.n_head_kv * kGroupHeads) return "this card's runtime has no attention of these sizes";
    if (g.n_embd % 128 != 0) return "this card's runtime takes rows of a multiple of 128 values";
    return {};
}

Stage::~Stage() {
    experts_.close();
    if (stream_ == nullptr) return;
    const core::OnDevice on(s_.device);
    cudaStreamSynchronize(stream_);
    for (void* p : owned_) backend::WeightMemory::instance().free(p);
    for (void* p : owned_host_) cudaFreeHost(p);
    for (cudaEvent_t e : {routed_ev_, normed_ev_})
        if (e) cudaEventDestroy(e);
    cudaStreamDestroy(stream_);
}

// ---- weights ----------------------------------------------------------------------------------------------------------

template <class T>
bool Stage::take(T*& p, size_t count, const char* what, std::string& err) {
    if (counting_) return counted_.add(count * sizeof(T)), true;
    void* v = nullptr;
    if (!good(backend::WeightMemory::instance().alloc(&v, count * sizeof(T)), what, err)) return false;
    owned_.push_back(v);
    p = static_cast<T*>(v);
    return true;
}

template <class T>
bool Stage::take_host(T*& p, size_t count, std::string& err) {
    if (counting_) return true;
    void* v = nullptr;
    if (!good(cudaHostAlloc(&v, count * sizeof(T), cudaHostAllocMapped | cudaHostAllocPortable), "page-locked memory", err)) return false;
    owned_host_.push_back(v);
    p = static_cast<T*>(v);
    return true;
}

const uint8_t* Stage::tensor(const std::string& name, int type, uint64_t bytes, uint64_t tail, std::string& err, uint64_t first) {
    if (first == 0) first = bytes;   // of them, as many go to the card
    const TensorRef* t = s_.pack->find(name);
    if (t == nullptr || t->type != type || t->bytes != bytes) {
        err = t == nullptr ? "the pack lacks " + name
                           : name + " has type " + std::to_string(t->type) + ": this runtime takes " + (type == kQ8 ? "Q8_0 dense matrices" : "FP32 here");
        return nullptr;
    }
    uint8_t* d = nullptr;
    if (counting_) return (void) take(d, first + tail, name.c_str(), err), s_.file + t->offset;
    if (!take(d, first + tail, name.c_str(), err) || !good(cudaMemcpy(d, s_.file + t->offset, first, cudaMemcpyHostToDevice), name.c_str(), err) ||
        (tail > 0 && !good(cudaMemset(d + first, 0, tail), name.c_str(), err)))
        return nullptr;
    return d;
}

bool Stage::f32(const std::string& name, int64_t n, const float*& out, std::string& err) {
    out = reinterpret_cast<const float*>(tensor(name, kF32, static_cast<uint64_t>(n) * 4, 0, err));
    return out != nullptr;
}

bool Stage::matrix(const std::string& name, int64_t n_out, int64_t n_in, Matrix& out, std::string& err, int64_t rows) {
    if (rows == 0) rows = n_out;
    out.type = kQ8;
    out.n_out = static_cast<int>(rows), out.n_in = static_cast<int>(n_in);
    out.tail = basalt::oldgpu::matrix_tail(out.type, n_in);
    out.w = tensor(name, out.type, matrix_bytes(out.type, n_out, n_in), out.tail, err, matrix_bytes(out.type, rows, n_in));
    if (out.w == nullptr) return false;
    if (!counting_) dense_.load(out);
    return true;
}

bool Stage::load(std::string& err) {
    const int64_t E = g_.n_embd, H = shape_.heads;
    const TensorRef* table = s_.pack->find("token_embd.weight");
    if (table == nullptr || table->type != kQ8) return err = "token_embd.weight is not Q8_0", false;
    table_ = s_.file + table->offset;
    for (int i = 0, moe = 0; i < s_.last; ++i) {
        const char kind = g_.kind(i);
        if (i < s_.first) {
            moe += kind == 'E';
            continue;
        }
        const std::string b = "blk." + std::to_string(i) + ".";
        Layer l;
        l.kind = kind;
        if (!f32(b + "attn_norm.weight", E, l.norm, err)) return false;
        if (kind == 'M') {
            l.state = n_mamba_++;
            if (!matrix(b + "ssm_in.weight", shape_.proj(), E, l.in, err) || !matrix(b + "ssm_out.weight", E, shape_.inner(), l.out, err) ||
                !f32(b + "ssm_conv1d.weight", static_cast<int64_t>(shape_.conv()) * kTaps, l.mamba.conv, err) ||
                !f32(b + "ssm_conv1d.bias", shape_.conv(), l.mamba.conv_bias, err) || !f32(b + "ssm_a", H, l.mamba.a, err) ||
                !f32(b + "ssm_d", H, l.mamba.d, err) || !f32(b + "ssm_dt.bias", H, l.mamba.dt_bias, err) ||
                !f32(b + "ssm_norm.weight", shape_.inner(), l.mamba.norm, err))
                return false;
        } else if (kind == '*') {
            l.state = n_attn_++;
            const int64_t q = static_cast<int64_t>(g_.n_head) * kAttnDim, kv = static_cast<int64_t>(g_.n_head_kv) * kAttnDim;
            if (!matrix(b + "attn_q.weight", q, E, l.q, err) || !matrix(b + "attn_k.weight", kv, E, l.k, err) ||
                !matrix(b + "attn_v.weight", kv, E, l.v, err) || !matrix(b + "attn_output.weight", E, q, l.out, err))
                return false;
        } else {
            if (n_moe_ == 0) first_moe_ = moe;
            l.state = n_moe_++, ++moe;
            if (!f32(b + "ffn_gate_inp.weight", static_cast<int64_t>(g_.n_expert) * E, l.router, err) || !f32(b + "exp_probs_b.bias", g_.n_expert, l.router_bias, err) ||
                !matrix(b + "ffn_up_shexp.weight", g_.n_ff_shexp, E, l.in, err) || !matrix(b + "ffn_down_shexp.weight", E, g_.n_ff_shexp, l.out, err))
                return false;
        }
        layers_.push_back(l);
    }
    if (s_.last != g_.n_layers) return true;
    return matrix("output.weight", g_.n_vocab, E, head_, err, s_.head_rows) && f32("output_norm.weight", E, output_norm_, err);
}

HeadPart::Head Stage::output_matrix(const Pack& p, const uint8_t* file, int window) {
    HeadPart::Head h;
    h.n_vocab = p.geo.n_vocab, h.n_embd = p.geo.n_embd, h.rows = window;
    if (const TensorRef* t = p.find("output.weight"); t != nullptr) h.type = t->type, h.host = file + t->offset, h.bytes = t->bytes;
    return h;
}

Stage::PieceWidth Stage::piece_width() const {
    const size_t q = static_cast<size_t>(g_.n_head) * kAttnDim, kv = static_cast<size_t>(g_.n_head_kv) * kAttnDim;
    return {std::max({static_cast<size_t>(shape_.proj()), q, static_cast<size_t>(g_.n_ff_shexp)}), std::max(static_cast<size_t>(shape_.conv()), 2 * kv),
            static_cast<size_t>(shape_.heads) * 2, std::max(static_cast<size_t>(shape_.inner()), q)};
}

bool Stage::buffers(std::string& err) {
    const size_t R = static_cast<size_t>(s_.chunk), P = std::min<size_t>(R, kPiece), F = std::min<size_t>(R, kFewRows), E = static_cast<size_t>(g_.n_embd);
    const size_t k = static_cast<size_t>(g_.n_used);
    const PieceWidth w = piece_width();
    const char* what = "the chunk's buffers";
    kv_bytes_ = static_cast<uint64_t>(n_attn_) * static_cast<uint64_t>(s_.context) * kv_row_values(g_.n_head_kv) * 2;
    if (!take(scan_, static_cast<size_t>(n_mamba_) * static_cast<size_t>(shape_.scan_floats()), "the recurrent state", err) ||
        !take(history_, static_cast<size_t>(n_mamba_) * static_cast<size_t>(shape_.conv_floats()), "the recurrent state", err) ||
        (n_attn_ > 0 && !take(kv_, kv_bytes_ / 2, "the KV cache", err)))
        return false;
    // most of a shared expert's hidden values are zero behind the squared ReLU, so its second matrix is read by columns:
    // where the run has no tensor cores, as the routed experts' (RowExperts)
    size_t other = 0;
    for (const Layer& l : layers_)
        if (l.kind == 'E' && has_columns(l.out)) other = std::max<size_t>(other, other_form_bytes(l.out));
    if (other > 0 && !(take(spare_, other, "room for a matrix's other form", err) && (counting_ || good(cudaMemset(spare_, 0, other), "room for a matrix's other form", err)))) return false;
    if (s_.window > 1 && !take(before_, static_cast<size_t>(n_mamba_) * static_cast<size_t>(shape_.scan_floats() + shape_.conv_floats()) * 4, "a window's state", err)) return false;
    // a window's rows of the projection, which keep() reads, lie in a piece's rows behind those a decoded feed uses: 23 mixers with
    // 16 rows each fit there
    const size_t window = static_cast<size_t>(s_.window), Q = s_.window > 1 ? std::max(P, window * static_cast<size_t>(n_mamba_ + 1)) : P;
    if (!(take(own_proj_, Q * w.proj, what, err) && take(own_in_, P * w.in, what, err) && take(own_steps_, P * w.steps, what, err) && take(own_mix_, P * w.mix, what, err))) return false;
    window_proj_ = own_proj_ + window * w.proj;
    if (n_attn_ > 0) {
        // a call's few rows, or as many as a fixed scratch holds of a long context
        const size_t row = attend_scratch_bytes(1, s_.context, g_.n_head_kv);
        attend_rows_ = static_cast<int>(std::clamp<size_t>((size_t{16} << 20) / row, 1, kFewRows));
        uint8_t* p = nullptr;
        if (!take(p, row * static_cast<size_t>(attend_rows_), what, err)) return false;
        parts_ = p;
        if (!s_.half_cores) attend_piece_ = attend_prompt_fp32_rows(kPiece, g_.n_head_kv, s_.device);
    }
    if (head_.w) {
        const size_t listed = static_cast<size_t>(basalt::oldgpu::top_room(basalt::oldgpu::kMostTop));
        if (!take(logits_, static_cast<size_t>(s_.window) * static_cast<size_t>(head_.n_out), what, err) || !take_host(logits_h_, static_cast<size_t>(g_.n_vocab), err) ||
            !take_host(normed_h_, static_cast<size_t>(s_.window) * E, err) || !take(list_.scratch, static_cast<size_t>(basalt::oldgpu::kTopScratch), what, err) ||
            !take(list_.card, listed, what, err) || !take_host(list_.host, listed, err))
            return false;
    }
    if (s_.first == 0 && !take_host(emb_h_, R * E, err)) return false;
    // the CPU computes experts for a few rows only
    return take_host(ids_h_, R * k, err) && take_host(off_h_, R * k, err) && take_host(h_h_, F * E, err) && take_host(pairs_h_, F * k * E, err);
}

Stage::ChunkRows Stage::chunk_rows(uint8_t* at, int rows) const {
    const size_t R = static_cast<size_t>(rows), E = static_cast<size_t>(g_.n_embd), k = static_cast<size_t>(g_.n_used);
    ChunkRows c;
    c.rows = rows;
    basalt::oldgpu::ChunkBuffers part(at);
    part(c.x, R * E), part(c.h, R * E), part(c.upd, R * E), part(c.routed, R * E);
    part(c.weights, R * k), part(c.pairs, R * k * E), part(c.rlog, R * static_cast<size_t>(g_.n_expert)), part(c.ids, R * k);
    c.piece = kPiece, c.proj = own_proj_, c.in = own_in_, c.steps = own_steps_, c.mix = own_mix_;
    if (s_.lends() && rows > kPiece) {
        const PieceWidth w = piece_width();
        const size_t P = static_cast<size_t>(c.piece = std::min(rows, s_.lent_piece));
        part(c.proj, P * w.proj), part(c.in, P * w.in), part(c.steps, P * w.steps), part(c.mix, P * w.mix);
    }
    c.bytes = part.bytes();
    return c;
}

void Stage::use_rows(const ChunkRows& c) {
    x_ = c.x, h_ = c.h, upd_ = c.upd, routed_ = c.routed, weights_ = c.weights, pairs_ = c.pairs, rlog_ = c.rlog, ids_ = c.ids;
    proj_ = c.proj, in_ = c.in, steps_ = c.steps, mix_ = c.mix;
    rows_ = c.rows, piece_ = c.piece;
}

bool Stage::ready(int rows, std::string& err) {
    // a chunk borrows the places its own rows need, in whole pieces: a turn of a chat takes few experts off the card
    const int held = rows > kPiece ? std::min(s_.chunk, (rows + kPiece - 1) / kPiece * kPiece) : kPiece;
    if (!lends_ || held == rows_) return true;
    if (!drain(err) || !experts_.ready(held, chunk_rows(nullptr, held).bytes, err)) return false;
    use_rows(chunk_rows(held > kPiece ? experts_.lent() : own_rows_, held));
    return true;
}

RoutedExperts::Setup Stage::experts_setup() {
    ExpertShape shape;
    shape.n_in = g_.n_embd, shape.n_ff = g_.n_ff_exp, shape.n_expert = g_.n_expert, shape.n_used = g_.n_used;
    for (int i = s_.first; i < s_.last; ++i) {
        if (g_.kind(i) != 'E') continue;
        const ExpertLayer& from = s_.pack->experts[static_cast<size_t>(i)];
        basalt::oldgpu::ExpertLayer l;
        l.up_type = from.up_type, l.down_type = from.down_type;
        l.file_at = from.offset, l.bytes = from.blob_bytes, l.down_at = from.up_bytes;
        l.tail = prefill::mmq::supported(l.down_type) ? prefill::mmq::read_past_bytes(l.down_type, g_.n_ff_exp) : 0;
        shape.layers.push_back(l);
    }
    if (n_moe_ > 0) model_ = std::make_unique<RowExperts>(std::move(shape), basalt::oldgpu::ExpertActivation{}, "nemotronh", s_.half_cores);
    RoutedExperts::Setup e;
    e.model = model_.get();
    e.blobs = s_.file + s_.pack->experts_range.offset;
    e.file = s_.pack->experts_range;
    e.all_layers = s_.last == g_.n_layers, e.divided = s_.first > 0 || !e.all_layers;
    e.log = "basalt nemotronh";
    e.max_rows = s_.chunk;
    e.ring = s_.ring;
    e.rounds = s_.least_cc >= prefill::mmq::kLeastCc;
    e.full_chunks = s_.context > s_.chunk;
    e.device = s_.device;
    e.stream = stream_;
    e.cpu_share = s_.cpu_share;
    e.half_life = kUseHalfLife;
    e.prompt_use = kPromptUse;
    for (const auto& [layer, expert] : s_.ranked)
        if (layer >= first_moe_ && layer < first_moe_ + n_moe_) e.ranked.emplace_back(layer - first_moe_, expert);
    if (s_.lends()) e.own_rows = kPiece, e.lent_bytes = chunk_rows(nullptr, s_.chunk).bytes;
    return e;
}

bool Stage::open_experts(std::string& err) {
    lends_ = s_.lends();
    const int own = lends_ ? kPiece : s_.chunk;
    if (!take(own_rows_, chunk_rows(nullptr, own).bytes, "the chunk's buffers", err)) return false;
    use_rows(chunk_rows(own_rows_, own));
    return experts_.open(experts_setup(), err);
}

Dense::Room Stage::dense_room() const {
    Dense::Room room;
    room.rows = s_.chunk;
    if (s_.lends()) room.piece = s_.lent_piece;
    room.need(kQ8, std::max({g_.n_embd, shape_.inner(), g_.n_ff_shexp, g_.n_head * kAttnDim}));
    room.codes = s_.least_cc >= prefill::mmq::kLeastCc;   // the weakest card decides for all
    room.columns_out = g_.n_shared > 0 ? g_.n_embd : 0;
    return room;
}

bool Stage::count(const Setup& s, std::string& err) {
    counting_ = true;
    s_ = s, g_ = s.pack->geo, shape_ = {g_.ssm_heads, g_.ssm_groups};
    return load(err);
}

bool Stage::need(const Setup& s, Need& n, std::string& err) {
    Stage t;
    if (!t.count(s, err)) return false;
    n.weights = t.counted_.bytes();
    if (!t.buffers(err)) return false;
    t.counted_.add(t.dense_room().bytes());
    t.counted_.add(t.chunk_rows(nullptr, s.lends() ? kPiece : s.chunk).bytes);
    n.kv = t.kv_bytes_;
    const RoutedExperts::Setup e = t.experts_setup();
    n.buffers = t.counted_.bytes() - n.weights - n.kv + backend::WeightMemory::kBlock + RoutedExperts::bytes(e, 0);
    n.experts = static_cast<int64_t>(e.ranked.size());
    for (const auto& [layer, expert] : e.ranked) n.expert_bytes += t.model_->shape().layers[static_cast<size_t>(layer)].bytes;
    return true;
}

bool Stage::residents(const Setup& s, uint64_t left, int64_t& n, uint64_t& bytes, std::string& err) {
    Stage t;
    if (!t.count(s, err)) return false;
    RoutedExperts::places(t.experts_setup(), 0, static_cast<int64_t>(left > core::ExpertCache::kReadPast ? left - core::ExpertCache::kReadPast : 0), n, bytes);
    return true;
}

bool Stage::open(const Setup& s, std::string& err) {
    s_ = s;
    g_ = s.pack->geo;
    shape_ = {g_.ssm_heads, g_.ssm_groups};
    const Dense::Room room = dense_room();
    const core::OnDevice on(s.device);
    return good(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "a stream", err) &&
           good(cudaEventCreateWithFlags(&routed_ev_, cudaEventDisableTiming), "an event", err) &&
           good(cudaEventCreateWithFlags(&normed_ev_, cudaEventDisableTiming), "an event", err) &&
           dense_.open(room, err) && load(err) && buffers(err) &&
           open_experts(err) && reset(err) && experts_.fill(s.keep_free, err) && experts_.hold(err);
}

bool Stage::reset(std::string& err) {
    const core::OnDevice on(s_.device);
    decoded_ = logit_rows_ = 0;
    std::vector<core::DeviceRegion> r;
    running_state(r);
    leaving_.before_write(r);
    for (const core::DeviceRegion& x : r)
        if (!good(cudaMemsetAsync(x.dev, 0, x.bytes, stream_), "clearing the state", err)) return false;
    return true;
}

void Stage::state_regions(float* scan, float* history, int n, const MambaShape& shape, std::vector<core::DeviceRegion>& r) {
    const size_t s = static_cast<size_t>(shape.scan_floats()), h = static_cast<size_t>(shape.conv_floats());
    for (size_t i = 0; i < static_cast<size_t>(n); ++i) r.push_back({scan + i * s, s * 4}), r.push_back({history + i * h, h * 4});
}

// ---- the forward ------------------------------------------------------------------------------------------------------

bool Stage::embed(const int32_t* tokens, int rows, std::string& err) {
    const core::OnDevice on(s_.device);
    const int E = g_.n_embd;
    if (!drain(err)) return false;   // the last chunk may still read emb_h_
    const basalt::oldgpu::TokenRows table{kQ8, table_, g_.n_vocab, E};
    for (int r = 0; r < rows; ++r) {
        if (tokens[r] < 0 || tokens[r] >= g_.n_vocab) return err = "token " + std::to_string(tokens[r]) + " is outside the vocabulary", false;
        table.row(tokens[r], 1.0f, emb_h_ + static_cast<size_t>(r) * static_cast<size_t>(E));
    }
    return take_rows(emb_h_, rows, err);
}

bool Stage::take_rows(const float* host, int rows, std::string& err) {
    const core::OnDevice on(s_.device);
    return ready(rows, err) && good(cudaMemcpyAsync(x_, host, static_cast<size_t>(rows) * static_cast<size_t>(g_.n_embd) * 4, cudaMemcpyHostToDevice, stream_), "the rows", err);
}
bool Stage::give_rows(float* host, int rows, std::string& err) {
    const core::OnDevice on(s_.device);
    return good(cudaMemcpyAsync(host, x_, static_cast<size_t>(rows) * static_cast<size_t>(g_.n_embd) * 4, cudaMemcpyDeviceToHost, stream_), "the rows", err) && drain(err);
}
bool Stage::drain(std::string& err) { return good(cudaStreamSynchronize(stream_), "the stage's work", err); }

bool Stage::mamba(const Layer& l, const float* x, float* out, int rows, bool cores, std::string& err) {
    float* scan = scan_ + static_cast<size_t>(l.state) * static_cast<size_t>(shape_.scan_floats());
    float* history = history_ + static_cast<size_t>(l.state) * static_cast<size_t>(shape_.conv_floats());
    leaving_.before_write(scan, static_cast<size_t>(shape_.scan_floats()) * 4);
    leaving_.before_write(history, static_cast<size_t>(shape_.conv_floats()) * 4);
    // a window's rows of the projection stay where keep() finds them
    float* proj = decoded_ > 1 ? window_proj_ + static_cast<size_t>(l.state) * static_cast<size_t>(s_.window) * static_cast<size_t>(shape_.proj()) : proj_;
    if (!dense_.run(stream_, l.in, x, proj, rows, cores, err)) return false;
    mamba_inputs(proj, l.mamba, shape_, history, rows, in_, steps_, stream_);
    mamba_scan(in_, steps_, l.mamba.d, shape_, scan, rows, mix_, stream_);
    mamba_gate_norm(mix_, proj, l.mamba.norm, g_.rms_eps, shape_, rows, stream_);
    return dense_.run(stream_, l.out, mix_, out, rows, cores, err);
}

bool Stage::attention(const Layer& l, const float* x, float* out, int rows, int64_t pos0, bool cores, std::string& err) {
    const int kv = g_.n_head_kv;
    const size_t q = static_cast<size_t>(g_.n_head) * kAttnDim;
    uint16_t* cells = this->cells(l.state);
    float *key = in_, *value = in_ + static_cast<size_t>(rows) * static_cast<size_t>(kv) * kAttnDim;
    if (!dense_.run(stream_, l.q, x, proj_, rows, cores, err) || !dense_.run(stream_, l.k, x, key, rows, cores, err, true) ||
        !dense_.run(stream_, l.v, x, value, rows, cores, err, true))
        return false;
    kv_store(key, value, kv, pos0, rows, cells, stream_);
    if (cores && s_.half_cores) {
        attend_prompt(proj_, kv, pos0, rows, cells, mix_, stream_);
    } else if (cores) {
        attend_prompt_fp32(proj_, kv, pos0, rows, cells, mix_, stream_);
    } else {
        for (int r = 0; r < rows; r += attend_rows_)
            attend(proj_ + static_cast<size_t>(r) * q, kv, pos0 + r, std::min(attend_rows_, rows - r), cells, parts_, mix_ + static_cast<size_t>(r) * q, stream_);
    }
    return dense_.run(stream_, l.out, mix_, out, rows, cores, err);
}

bool Stage::shared_expert(const Layer& l, const float* x, float* out, int rows, bool cores, std::string& err) {
    if (!dense_.run(stream_, l.in, x, proj_, rows, cores, err)) return false;
    relu2(proj_, static_cast<int64_t>(rows) * l.in.n_out, stream_);
    return dense_.run(stream_, l.out, proj_, out, rows, cores, err);
}

bool Stage::lay_downs(bool cores, std::string& err) {
    for (Layer& l : layers_)
        if (l.kind == 'E' && has_columns(l.out) && !lay(stream_, l.out, !(cores && l.out.int8), spare_, err)) return false;
    return true;
}

bool Stage::moe(const Layer& l, int rows, Rows how, std::string& err) {
    const bool prompt = how != Rows::decoded, cores = how == Rows::long_prompt;
    const size_t R = static_cast<size_t>(rows), E = static_cast<size_t>(g_.n_embd), k = static_cast<size_t>(g_.n_used);
    f32_rows(l.router, g_.n_expert, g_.n_embd, h_, rows, rlog_, stream_);
    // the kernels write a few rows' routes and inputs (forward) into host memory themselves: no copy stands between the router and the shared expert
    basalt::oldgpu::route(rlog_, l.router_bias, rows, g_.n_expert, g_.n_used, g_.expert_scale, cores ? ids_ : ids_h_, weights_, stream_);
    if ((cores && !good(cudaMemcpyAsync(ids_h_, ids_, R * k * 4, cudaMemcpyDeviceToHost, stream_), "the routes", err)) ||
        !good(cudaEventRecord(routed_ev_, stream_), "the routes", err))
        return false;
    for (int r = 0; r < rows; r += piece_)
        if (!shared_expert(l, h_ + static_cast<size_t>(r) * E, upd_ + static_cast<size_t>(r) * E, std::min(piece_, rows - r), cores, err)) return false;
    cudaError_t e;
    for (core::SpinWait wait; (e = cudaEventQuery(routed_ev_)) == cudaErrorNotReady;) wait();
    if (!good(e, "the routes", err)) return false;
    RoutedExperts::Call c;
    c.layer = l.state, c.rows = rows, c.prompt = prompt, c.rounded = cores;
    c.ids = ids_h_, c.x = h_, c.host_x = h_h_, c.out = pairs_, c.host_out = pairs_h_, c.off = off_h_;
    if (!experts_.run(c, err)) return false;
    // every block of the sum asks where its row's pairs are: for many rows that is asked on the card, where no block waits for the link
    const bool many = rows > kFewRows;
    uint8_t* off = reinterpret_cast<uint8_t*>(ids_);   // the routes are on the host by now
    if (many) basalt::oldgpu::fetch(off_h_, off, (R * k + 3) / 4 * 4, stream_);
    basalt::oldgpu::combine_pairs(pairs_, pairs_h_, many ? off : off_h_, weights_, rows, g_.n_used, g_.n_embd, routed_, stream_, !many);
    return true;
}

bool Stage::forward(int rows, int64_t pos0, Rows how, std::string& err) try {
    const core::OnDevice on(s_.device);
    if (rows < 1 || rows > rows_ || pos0 + rows > s_.context) return err = "rows outside the stage's chunk or context", false;
    const bool prompt = how != Rows::decoded, cores = how == Rows::long_prompt;
    if (!cores && rows > kFewRows) return err = "more rows than are computed one by one", false;
    if (!prompt && rows > s_.window) return err = "more decoded rows than the window holds", false;
    if (!drain(err) || !experts_.begin(prompt, cores, err) || !lay_downs(cores, err)) return false;
    decoded_ = prompt ? 0 : rows, logit_rows_ = 0;
    if (decoded_ > 1 && !copy_state(false, err)) return false;
    const size_t E = static_cast<size_t>(g_.n_embd);
    const int64_t values = static_cast<int64_t>(rows) * g_.n_embd;
    const auto ahead = [&](int moe) { return !prompt || moe >= n_moe_ || experts_.read_ahead(moe, rows, err); };
    if (!ahead(0)) return false;
    const float *last = nullptr, *last_too = nullptr;   // what the layer before gave, which the next norm adds to the rows
    for (const Layer& l : layers_) {
        add_norm(x_, last, last_too, l.norm, rows, g_.n_embd, g_.rms_eps, h_, stream_, l.kind == 'E' && !cores ? h_h_ : nullptr);   // for the CPU's experts
        last = upd_, last_too = l.kind == 'E' ? routed_ : nullptr;
        if (l.kind == 'E') {
            if (!moe(l, rows, how, err)) return false;
            if ((prompt && !stop_.go_on(stream_, err)) || !ahead(l.state + 1)) return false;   // before the next experts are sent
            continue;
        }
        const int piece = l.kind == 'M' ? piece_ : attend_piece_;
        for (int r = 0; r < rows; r += piece) {
            const size_t at = static_cast<size_t>(r) * E;
            const int n = std::min(piece, rows - r);
            if (!(l.kind == 'M' ? mamba(l, h_ + at, upd_ + at, n, cores, err) : attention(l, h_ + at, upd_ + at, n, pos0 + r, cores, err))) return false;
        }
    }
    if (last != nullptr) add(x_, last, last_too, values, stream_);
    experts_.end(rows);
    return good(cudaGetLastError(), "the forward", err);
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Stage::copy_state(bool back, std::string& err) {
    std::vector<core::DeviceRegion> now;
    state_regions(scan_, history_, n_mamba_, shape_, now);
    if (back) leaving_.before_write(now);   // the copy itself is in no checkpoint
    return good(basalt::oldgpu::copy_state(now, before_, back, stream_), "a window's state", err);
}

bool Stage::keep(int kept, std::string& err) try {
    if (kept < 1 || kept > decoded_) return err = "rows to keep that the last forward did not decode", false;
    if (kept == decoded_) return true;
    decoded_ = kept;
    const core::OnDevice on(s_.device);
    if (!copy_state(true, err)) return false;
    for (const Layer& l : layers_) {   // the kept rows again, from the projection's rows: the scan's bits do not depend on its calls
        if (l.kind != 'M') continue;
        const float* proj = window_proj_ + static_cast<size_t>(l.state) * static_cast<size_t>(s_.window) * static_cast<size_t>(shape_.proj());
        mamba_inputs(proj, l.mamba, shape_, history_ + static_cast<size_t>(l.state) * static_cast<size_t>(shape_.conv_floats()), kept, in_, steps_, stream_);
        mamba_scan(in_, steps_, l.mamba.d, shape_, scan_ + static_cast<size_t>(l.state) * static_cast<size_t>(shape_.scan_floats()), kept, mix_, stream_);
    }
    return good(cudaGetLastError(), "a window's state", err);
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

/// Starts the output head over a row of the last forward, or over a decoded window's rows, which share one read of the
/// matrix, unless their logits are on the cards.
bool Stage::head(int row, HeadPart* rest, std::string& err) {
    const int rows = decoded_ > 1 ? decoded_ : 1, first = decoded_ > 1 ? 0 : row;
    if (logit_first_ == first && logit_rows_ >= rows) return true;   // keep() left the first rows of a window
    const size_t E = static_cast<size_t>(g_.n_embd);
    rms_norm(x_ + static_cast<size_t>(first) * E, output_norm_, rows, g_.n_embd, g_.rms_eps, h_, stream_);
    if (rest != nullptr && (!good(cudaMemcpyAsync(normed_h_, h_, static_cast<size_t>(rows) * E * 4, cudaMemcpyDeviceToHost, stream_), "the logits", err) ||
                            !good(cudaEventRecord(normed_ev_, stream_), "the logits", err) || !rest->start(normed_h_, rows, normed_ev_, err)))
        return false;
    if (!dense_.run(stream_, head_, h_, logits_, rows, false, err)) return false;
    logit_first_ = first, logit_rows_ = rows;
    return true;
}

bool Stage::logits(int row, HeadPart* rest, float* host, std::string& err) try {
    const core::OnDevice on(s_.device);
    if (!head(row, rest, err)) return false;
    const size_t V = static_cast<size_t>(head_.n_out), at = static_cast<size_t>(row - logit_first_);
    if ((rest != nullptr && !rest->give(row - logit_first_, logits_h_, err)) ||
        !good(cudaMemcpyAsync(logits_h_, logits_ + at * V, V * 4, cudaMemcpyDeviceToHost, stream_), "the logits", err) || !drain(err) ||
        (rest != nullptr && !rest->wait(err)))
        return false;
    std::memcpy(host, logits_h_, static_cast<size_t>(g_.n_vocab) * 4);
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Stage::shortlist(int row, HeadPart* rest, int n, float temperature, model::ShortList& out, std::string& err) try {
    out = {};
    if (n > basalt::oldgpu::most_top(head_.n_out) || (rest != nullptr && n > basalt::oldgpu::most_top(rest->rows()))) return true;
    const core::OnDevice on(s_.device);
    if (!head(row, rest, err)) return false;
    const float* mine = logits_ + static_cast<size_t>(row - logit_first_) * static_cast<size_t>(head_.n_out);
    if ((rest != nullptr && !rest->list(row - logit_first_, n, temperature, err)) ||
        !good(list_.queue(mine, head_.n_out, n, temperature, stream_), "the highest logits", err) || !drain(err) || (rest != nullptr && !rest->wait(err)))
        return false;
    if (!basalt::oldgpu::add_listed(list_.host, n, 0, out) || (rest != nullptr && !rest->add_listed(n, out))) out = {};
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

}  // namespace basalt::models::nemotronh::oldgpu
