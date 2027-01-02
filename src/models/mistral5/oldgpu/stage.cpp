// src/models/mistral5/oldgpu/stage.cpp - see stage.hpp.
#include "models/mistral5/oldgpu/stage.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/backend/types.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/spin_wait.hpp"
#include "oldgpu/chunk_buffers.hpp"
#include "oldgpu/window.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace basalt::models::mistral5::oldgpu {

namespace {

constexpr int kF32 = 0;
constexpr size_t kListed = basalt::oldgpu::top_room(basalt::oldgpu::kMostTop);

bool good(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

/// Tokens. Replays of a code and a chat session: 106 and 83 of 280 experts missed a token, 126 and 107 with 300.
constexpr double kUseHalfLife = 80;

uint64_t quantized_bytes(int type, int64_t rows, int64_t cols) {
    int elems = 0, bytes = 0;
    if (!backend::quant_block_geometry(backend::quant_format_from_type(static_cast<uint16_t>(type)), elems, bytes) || cols % elems != 0) return 0;
    return static_cast<uint64_t>(rows * (cols / elems * bytes));
}

/// `n` of the pack's MoE layers.
basalt::oldgpu::ExpertShape expert_shape(const Geometry& g, const ExpertLayer* layers, int n) {
    basalt::oldgpu::ExpertShape s;
    s.n_in = g.n_latent, s.n_ff = g.n_ff_exp, s.n_expert = g.n_expert, s.n_used = g.n_used;
    for (int i = 0; i < n; ++i) {
        const size_t down_at = quantized_bytes(layers[i].gu_type, g.n_ff_exp, g.n_latent);
        s.layers.push_back({layers[i].gu_type, layers[i].d_type, layers[i].offset, static_cast<size_t>(layers[i].blob_bytes), 0, down_at, 0});
    }
    return s;
}

}  // namespace

bool check_experts(const Pack& p, std::string& err) {
    const Geometry& g = p.geo;
    for (const ExpertLayer& l : p.experts) {
        const uint64_t up = quantized_bytes(l.gu_type, g.n_ff_exp, g.n_latent), down = quantized_bytes(l.d_type, g.n_latent, g.n_ff_exp);
        const uint64_t all = l.blob_bytes * static_cast<uint64_t>(g.n_expert);
        if (up == 0 || down == 0 || l.blob_bytes != up + down || all > p.experts_range.bytes || l.offset > p.experts_range.bytes - all)
            return err = "experts.layout: experts of types " + std::to_string(l.gu_type) + " and " + std::to_string(l.d_type) + " do not fit their place", false;
    }
    return true;
}

Stage::~Stage() {
    experts_.close();   // its cards still use the stream and buffers below
    if (stream_ == nullptr) return;
    const core::OnDevice on(s_.device);
    cudaStreamSynchronize(stream_);
    for (cudaStream_t s : {beside_, expert_stream_})
        if (s != nullptr) cudaStreamSynchronize(s);
    for (void* p : owned_) backend::WeightMemory::instance().free(p);
    for (void* p : owned_host_) cudaFreeHost(p);
    for (cudaEvent_t e : {routed_ev_, computed_ev_, normed_ev_, piece_[0].ready, piece_[0].scanned, piece_[1].ready, piece_[1].scanned})
        if (e != nullptr) cudaEventDestroy(e);
    for (cudaStream_t s : {beside_, expert_stream_, stream_})
        if (s != nullptr) cudaStreamDestroy(s);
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

const uint8_t* Stage::tensor(const std::string& name, int type, uint64_t bytes, uint64_t load, uint64_t tail, std::string& err) {
    const TensorRef* t = s_.pack->find(name);
    if (t == nullptr || t->type != type || t->bytes != bytes) {
        err = t == nullptr ? "the pack lacks " + name
                           : name + " has type " + std::to_string(t->type) + " and " + std::to_string(t->bytes) + " bytes, not type " +
                                 std::to_string(type) + " and " + std::to_string(bytes);
        return nullptr;
    }
    uint8_t* d = nullptr;
    if (counting_) return (void) take(d, load + tail, name.c_str(), err), s_.file + t->offset;
    if (!take(d, load + tail, name.c_str(), err)) return nullptr;
    const bool scanned = type == kMxfp8 || type == kBf16;   // find_top reads it in host memory
    if (!scanned) {
        core::LoadItem item;
        item.file = plan_.file(s_.pack->experts_range.path);
        item.off = t->offset, item.bytes = load, item.dev = d, item.device = s_.device;
        plan_.add(item);
    }
    if ((scanned && !good(cudaMemcpy(d, s_.file + t->offset, load, cudaMemcpyHostToDevice), name.c_str(), err)) ||
        (tail > 0 && !good(cudaMemset(d + load, 0, tail), name.c_str(), err)))
        return nullptr;
    return d;
}

bool Stage::f32(const std::string& name, int64_t n, const float*& out, std::string& err) {
    out = reinterpret_cast<const float*>(tensor(name, kF32, static_cast<uint64_t>(n) * 4, static_cast<uint64_t>(n) * 4, 0, err));
    return out != nullptr;
}
bool Stage::matrix(const std::string& name, int64_t n_out, int64_t n_in, Matrix& out, std::string& err, int64_t rows) {
    if (rows == 0) rows = n_out;
    const TensorRef* t = s_.pack->find(name);
    out.type = t != nullptr && matrix_bytes(t->type, n_out, n_in) > 0 ? t->type : kMxfp8;
    out.n_out = static_cast<int>(rows), out.n_in = static_cast<int>(n_in);
    out.tail = matrix_tail(out.type, n_in);
    out.w = tensor(name, out.type, matrix_bytes(out.type, n_out, n_in), matrix_bytes(out.type, rows, n_in), out.tail, err);
    if (out.w == nullptr) return false;
    dense_room_.need(out.type, out.n_in);
    if (counting_ || find_top(s_.file + t->offset, out)) return true;
    err = name + ": its scales span more than the FP16 products hold";
    return false;
}
bool Stage::joined(const std::string& name, int64_t n_out, int64_t n_in, Joined& out, std::string& err) {
    out.n_out = static_cast<int>(n_out);
    if (s_.pack->find(name) != nullptr || s_.pack->find(name + ".0") == nullptr) return matrix(name, n_out, n_in, out.parts.emplace_back(), err);
    int64_t rows = 0;
    for (int i = 0; rows < n_out; ++i) {
        const std::string part = name + "." + std::to_string(i);
        const TensorRef* t = s_.pack->find(part);
        const int64_t n = t != nullptr && t->shape.size() == 2 ? static_cast<int64_t>(t->shape[1]) : 0;
        if (n <= 0 || rows + n > n_out) return err = part + " is missing, or has rows " + name + " does not", false;
        if (!matrix(part, n, n_in, out.parts.emplace_back(), err)) return false;
        rows += n;
    }
    return true;
}
bool Stage::port(const std::string& b, const char* what, Port& p, std::string& err) {
    return f32(b + what + "_read", kStreams, p.read, err) && f32(b + what + "_write", kStreams, p.write, err) &&
           f32(b + what + "_retain", kStreams, p.retain, err);
}

bool Stage::load(std::string& err) {
    const int64_t E = g_.n_embd;
    const GdpShape& d = g_.gdp;
    for (int i = s_.first; i < s_.last; ++i) {
        const mistral5::Block& src = g_.blocks[static_cast<size_t>(i)];
        const std::string b = "blk." + std::to_string(src.layer) + ".";
        Block w;
        w.kind = src.kind, w.layer = src.layer;
        if (w.kind != Kind::Mlp && (!f32(b + "attn_norm", E, w.attn_norm, err) || !port(b, "attn", w.attn, err))) return false;
        if (w.kind == Kind::Gdp) {
            w.state = n_gdp_++;
            if (!joined(b + "gdp_in", d.conv_cols() + d.out_cols(), E, w.gdp_in, err) || !matrix(b + "gdp_out", E, d.out_cols(), w.gdp_out, err) ||
                !matrix(b + "gdp_ab", static_cast<int64_t>(d.heads) * (1 + d.n), E, w.gdp_ab, err) ||
                !f32(b + "gdp_conv", static_cast<int64_t>(d.conv_cols()) * d.conv, w.gdp_conv, err) ||
                !f32(b + "gdp_a_log", d.heads, w.gdp_a_log, err) || !f32(b + "gdp_dt_bias", d.heads, w.gdp_dt_bias, err) ||
                !f32(b + "gdp_norm", d.out_cols(), w.gdp_norm, err))
                return false;
        } else if (w.kind == Kind::Sdsa) {
            w.state = n_sdsa_++;
            const int64_t q = static_cast<int64_t>(g_.n_head) * g_.head_dim;
            if (!joined(b + "attn_qkv", q + 2 * g_.head_dim, E, w.qkv, err) || !matrix(b + "attn_out", E, q, w.attn_out, err) ||
                !matrix(b + "idx_q", static_cast<int64_t>(g_.idx_heads) * g_.idx_dim, E, w.idx_q, err))
                return false;
            const TensorRef* kw = s_.pack->find(b + "idx_kw");
            const bool apart = kw == nullptr;
            idx_kw_cols_ = apart ? g_.idx_dim + g_.idx_heads : static_cast<int>(kw->bytes / 2 / static_cast<uint64_t>(E));
            if (idx_kw_cols_ < g_.idx_dim + g_.idx_heads) return err = b + "idx_kw is too small", false;
            if (apart ? !matrix(b + "idx_k", g_.idx_dim, E, w.idx_k, err) || !matrix(b + "idx_w", g_.idx_heads, E, w.idx_w, err)
                      : !matrix(b + "idx_kw", idx_kw_cols_, E, w.idx_kw, err))
                return false;
            if (!f32(b + "idx_q_norm", E, w.q_norm, err) ||
                !f32(b + "idx_q_norm_b", E, w.q_norm_b, err) || !f32(b + "idx_k_norm", g_.idx_dim, w.k_norm, err) ||
                !f32(b + "idx_k_norm_b", g_.idx_dim, w.k_norm_b, err))
                return false;
        }
        if (w.kind == Kind::Mlp || src.moe >= 0) {
            const std::string f = w.kind == Kind::Mlp ? "ffn" : "shexp";
            const int64_t ff = w.kind == Kind::Mlp ? g_.n_ff : g_.n_ff_exp;
            if (!f32(b + "ffn_norm", E, w.ffn_norm, err) || !port(b, "ffn", w.ffn, err) || !matrix(b + f + "_up", ff, E, w.up, err) ||
                !matrix(b + f + "_down", E, ff, w.down, err))
                return false;
        }
        if (src.moe >= 0) {
            if (first_moe_ < 0) first_moe_ = src.moe;
            w.moe = n_moe_++;
            if (!f32(b + "moe_read", kStreams, w.moe_read, err) || !f32(b + "moe_norm", E, w.moe_norm, err) ||
                !matrix(b + "moe_router", g_.n_expert, E, w.router, err) || !f32(b + "moe_router_bias", g_.n_expert, w.router_bias, err) ||
                !matrix(b + "moe_lat_down", g_.n_latent, E, w.lat_down, err) || !f32(b + "moe_lat_norm", g_.n_latent, w.lat_norm, err) ||
                !matrix(b + "moe_lat_up", E, g_.n_latent, w.lat_up, err))
                return false;
        }
        blocks_.push_back(w);
    }
    if (!has_last()) return true;
    return matrix("output", g_.n_vocab, E, head_, err, s_.head_rows) && f32("output_norm", E, output_norm_, err) && f32("readout", kStreams, readout_, err);
}

/// `rows` rows of a chunk from `at` on.
std::pair<size_t, size_t> Stage::second_piece() const {
    const GdpShape& d = g_.gdp;
    const size_t P = static_cast<size_t>(kPiece), cc = P * static_cast<size_t>(d.conv_cols()), out = P * static_cast<size_t>(d.out_cols()), ab = P * d.heads * (1 + d.n);
    return {cc + out, cc + ab + 2 * out};
}

Stage::ChunkRows Stage::lent_rows(uint8_t* at, int held) const {
    const auto [a, b] = second_piece();
    const auto holds = [&, most = std::max(a, b)](int rows) { return most <= static_cast<size_t>(rows) * static_cast<size_t>(g_.n_embd); };
    return chunk_rows(at, held, holds(s_.chunk) && !holds(held));
}

int Stage::held_rows(int rows) const {
    if (rows <= kPiece) return kPiece;
    const int held = std::min(s_.chunk, (rows + kPiece - 1) / kPiece * kPiece);
    return lent_rows(nullptr, held).bytes <= chunk_rows(nullptr, s_.chunk).bytes ? held : s_.chunk;
}

Stage::ChunkRows Stage::chunk_rows(uint8_t* at, int rows, bool second) const {
    const size_t R = static_cast<size_t>(rows), E = static_cast<size_t>(g_.n_embd), k = static_cast<size_t>(g_.n_used), L = static_cast<size_t>(g_.n_latent);
    ChunkRows c;
    c.rows = rows;
    basalt::oldgpu::ChunkBuffers part(at);
    part(c.streams, R * kStreams * E), part(c.upd, R * E), part(c.routed, R * E), part(c.xr, R * E), part(c.xa, R * E);
    part(c.lat, R * L), part(c.weights, R * k), part(c.pairs, R * k * L), part(c.rlog, R * static_cast<size_t>(g_.n_expert));
    part(c.pos, R), part(c.ids, R * k);
    if (second) part(c.second, second_piece().first + second_piece().second);
    c.bytes = part.bytes();
    return c;
}

void Stage::use_rows(const ChunkRows& c) {
    streams_ = c.streams, upd_ = c.upd, routed_ = c.routed, xr_ = c.xr, xa_ = c.xa;
    lat_ = c.lat, weights_ = c.weights, pairs_ = c.pairs, rlog_ = c.rlog, pos_ = c.pos, ids_ = c.ids;
    rows_ = c.rows;
    // the second piece lies in two buffers no block uses while its mixer runs: the experts' input and output. A borrowed
    // chunk too short for that has it apart (lent_rows).
    const GdpShape& d = g_.gdp;
    const size_t P = static_cast<size_t>(kPiece), cc = static_cast<size_t>(d.conv_cols()), out = P * static_cast<size_t>(d.out_cols()), ab = P * d.heads * (1 + d.n);
    const size_t each = static_cast<size_t>(c.rows) * static_cast<size_t>(g_.n_embd);
    Piece& p = piece_[1];
    p.proj = nullptr;
    const auto [first, rest] = second_piece();
    if (c.second == nullptr && std::max(first, rest) > each) return;
    p.proj = c.second != nullptr ? c.second : xr_, p.conv = c.second != nullptr ? c.second + first : routed_, p.ab = p.conv + P * cc;
    p.mix = p.ab + ab, p.codes = p.mix + out;
}

bool Stage::ready(int rows, std::string& err) {
    const int held = held_rows(rows);
    if (!s_.lends || held == rows_) return true;
    for (cudaStream_t s : {stream_, beside_, expert_stream_})
        if (!good(cudaStreamSynchronize(s), "the stage's work", err)) return false;
    if (!experts_.ready(held, lent_rows(nullptr, held).bytes, err)) return false;
    use_rows(held > kPiece ? lent_rows(experts_.lent(), held) : chunk_rows(own_rows_, kPiece));
    return true;
}

bool Stage::buffers(std::string& err) {
    const size_t R = static_cast<size_t>(s_.chunk), P = static_cast<size_t>(std::min(s_.chunk, kPiece)), E = static_cast<size_t>(g_.n_embd);
    const size_t k = static_cast<size_t>(g_.n_used), L = static_cast<size_t>(g_.n_latent);
    const GdpShape& d = g_.gdp;
    const size_t cc = static_cast<size_t>(d.conv_cols()), q = static_cast<size_t>(g_.n_head) * g_.head_dim, iq = static_cast<size_t>(g_.idx_heads) * g_.idx_dim;
    const size_t widest = std::max<size_t>({static_cast<size_t>(g_.n_ff), cc + static_cast<size_t>(d.out_cols()), q + 2 * static_cast<size_t>(g_.head_dim)});
    const char* what = "the chunk's buffers";
    dense_room_.rows = s_.chunk, dense_room_.half_cores = s_.half_cores;
    // most of an MLP's hidden values are zero, so its second matrix is read by columns, except on the tensor cores
    size_t largest[2] = {};
    for (const Block& b : blocks_) {
        if (!has_columns(b.down)) continue;
        size_t& n = largest[b.kind == Kind::Mlp ? 0 : 1];
        n = std::max<size_t>(n, other_form_bytes(b.down));
        dense_room_.columns_out = std::max(dense_room_.columns_out, b.down.n_out);
    }
    for (int i = 0; i < 2; ++i)
        if (largest[i] > 0 && !(take(spare_[i], largest[i], "room for a matrix's other form", err) &&
                                (counting_ || good(cudaMemset(spare_[i], 0, largest[i]), "room for a matrix's other form", err))))   // a count takes no memory
            return false;
    if (counting_) counted_.add(dense_room_.bytes());
    state_at_ = state_layout(d);
    const size_t state = static_cast<size_t>(n_gdp_) * state_at_.block();
    if (!take(gdp_state_, state, "the recurrent state", err) || !caches(kv_, caches_, true, err)) return false;
    chats_.resize(static_cast<size_t>(s_.chats > 1 ? s_.chats : 0));
    for (size_t i = 1; i < chats_.size(); ++i) {
        chats_[i] = std::make_unique<Chat>();
        Chat& chat = *chats_[i];
        if (!take(chat.state, state, "a further conversation's state", err) || !caches(chat.kv, chat.caches, false, err) ||
            (!counting_ && !good(cudaMemsetAsync(chat.state, 0, state * sizeof(float), stream_), "clearing a further conversation's state", err)))
            return false;
    }
    if (s_.window > 1 && !take(before_, static_cast<size_t>(n_gdp_) * state_at_.block() * sizeof(float), "a window's state", err)) return false;
    if (before_ != nullptr && s_.last - s_.first < static_cast<int>(g_.blocks.size())) {
        // of two cards: a second copy set aside, so that checkpoints at two chunk ends in a row both have one. need() counts
        // it; a card that refuses it all the same goes on with one.
        const size_t bytes = static_cast<size_t>(n_gdp_) * state_at_.block() * sizeof(float);
        void* v = nullptr;
        if (counting_) counted_.add(bytes);
        else if (backend::WeightMemory::instance().alloc(&v, bytes) == cudaSuccess) owned_.push_back(v), aside_ = static_cast<uint8_t*>(v);
        else (void) cudaGetLastError();
    }
    // the attention's rows: enough scores for one row over the whole context
    score_cap_ = std::max<int64_t>(s_.context, int64_t{4} << 20);
    const int own = s_.lends ? kPiece : s_.chunk;
    // what the recurrence read of a window (keep) lies in a piece's rows behind those a decoded feed uses: 32 mixers with 16 rows
    // each need 16 rows more than a piece has, the blocks of one of two cards none
    const size_t decoded = static_cast<size_t>(logit_rows(s_)), Q = s_.window > 1 ? std::max(P, decoded + static_cast<size_t>(n_gdp_) * s_.window) : P;
    if (!(take(own_rows_, chunk_rows(nullptr, own).bytes, what, err) && take(proj_, Q * widest, what, err) && take(conv_, Q * cc, what, err) &&
          take(ab_, Q * d.heads * (1 + d.n), what, err) && take(mix_, P * std::max(q, static_cast<size_t>(d.out_cols())) * 2, what, err) &&
          (counting_ || dense_.open(dense_room_, err))))
        return false;
    use_rows(chunk_rows(own_rows_, own));
    rec_in_ = conv_ + decoded * cc, rec_conv_ = proj_ + decoded * widest, rec_ab_ = ab_ + decoded * d.heads * (1 + d.n);
    codes_ = mix_ + P * std::max(q, static_cast<size_t>(d.out_cols()));
    piece_[0].proj = proj_, piece_[0].conv = conv_, piece_[0].ab = ab_, piece_[0].mix = mix_, piece_[0].codes = codes_;
    if (n_sdsa_ > 0) {
        uint8_t *a = nullptr, *b = nullptr;
        if (!(take(kw_, P * idx_kw_cols_, what, err) && take(xln_, P * E, what, err) && take(iq_, P * iq, what, err) && take(qf_, P * iq, what, err) &&
              take(qw_, P * g_.idx_heads, what, err) && take(scores_, static_cast<size_t>(score_cap_), what, err) &&
              take(sel_, static_cast<size_t>(kAttendRows) * g_.top_k, what, err) &&
              take(a, std::max<size_t>(idx_topk_scratch_bytes(kAttendRows, g_.top_k, s_.context), 16), what, err) &&
              take(b, attend_scratch_bytes(kAttendRows, g_.top_k), what, err)))
            return false;
        top_scratch_ = a, attend_scratch_ = b;
    }
    const size_t H = static_cast<size_t>(logit_rows(s_));
    if (head_.w && (!take(logits_, H * static_cast<size_t>(head_.n_out), what, err) || !take_host(logits_h_, static_cast<size_t>(g_.n_vocab), err) || !take_host(normed_h_, H * E, err) ||
                    !take(list_.scratch, basalt::oldgpu::kTopScratch, what, err) || !take(list_.card, kListed, what, err) || !take_host(list_.host, kListed, err)))
        return false;
    if (s_.first == 0 && !take_host(emb_h_, R * matrix_bytes(kBf16, 1, g_.n_embd), err)) return false;
    if (!take_host(pos_h_, R, err) || !take_host(ids_h_, R * k, err) || !take_host(lat_h_, R * L, err) || !take_host(pairs_h_, R * k * L, err) ||
        !take_host(off_h_, R * k, err))
        return false;
    return true;
}

bool Stage::caches(core::PooledKv& kv, std::vector<Cache>& list, bool first, std::string& err) {
    const uint64_t rows[] = {kv_row_bytes(s_.fp8_kv), kIdxRowBytes};
    const int64_t at_start = std::min(basalt::oldgpu::kKvStep, kv_positions());
    if (counting_) {
        constexpr uint64_t kPage = backend::WeightMemory::kPage;   // each cache ends on a page of its own
        const auto positions = static_cast<uint64_t>(first ? kv_positions() : at_start);
        for (const uint64_t row : rows) counted_.add(static_cast<uint64_t>(n_sdsa_) * ((positions * row + kPage - 1) / kPage * kPage));
        return true;
    }
    for (int l = 0; l < n_sdsa_; ++l) {
        void* at[2] = {};
        for (int i = 0; i < 2; ++i)
            if ((at[i] = kv.add(rows[i], kv_positions(), err)) == nullptr) return false;
        list.push_back({static_cast<uint8_t*>(at[0]), static_cast<uint8_t*>(at[1]), s_.fp8_kv});
    }
    if (kv.empty()) return true;
    bool refused = false;
    if (first) {
        kv_pool_.pool.set_budget(UINT64_MAX);
        std::string none;
        (void) kv_pool_.open_reservoir(none);   // without virtual memory the caches are whole from the start
    }
    return kv.back(at_start, kv_pool_, stream_, refused, err);
}

uint64_t Stage::kv_bytes() const {
    uint64_t n = kv_.backing();
    for (size_t i = 1; i < chats_.size(); ++i) n += chats_[i]->kv.backing();
    return n;
}

void Stage::select(int chat) {
    if (chat == chat_ || chats_.empty()) return;
    if (!chats_[static_cast<size_t>(chat_)]) chats_[static_cast<size_t>(chat_)] = std::make_unique<Chat>();
    Chat &from = *chats_[static_cast<size_t>(chat_)], &to = *chats_[static_cast<size_t>(chat)];
    from.state = gdp_state_, from.caches.swap(caches_);
    gdp_state_ = to.state, caches_.swap(to.caches);
    chat_ = chat;
    decoded_ = 0;   // the window's records are the other conversation's
}

bool Stage::hold_kv(int64_t positions, bool give_back, bool& refused, std::string& err, bool left) {
    const core::OnDevice on(s_.device);
    refused = false;
    if (!drain(err)) return false;
    if (experts_.hold_kv(positions, give_back, refused, err, &kv_now(), left)) return true;
    if (refused) err = "the K/V could not grow to " + std::to_string(positions) + " tokens on card " + std::to_string(s_.device) + ": " + err;
    return false;
}

RoutedExperts::Setup Stage::experts_setup() {
    RoutedExperts::Setup e;
    if (n_moe_ > 0)
        expert_model_ = std::make_unique<basalt::oldgpu::RowExperts>(expert_shape(g_, &s_.pack->experts[static_cast<size_t>(first_moe_)], n_moe_),
                                                                     basalt::oldgpu::ExpertActivation{0.0f, g_.clamp}, "mistral5", s_.half_cores);
    e.model = expert_model_.get();
    e.blobs = s_.file + s_.pack->experts_range.offset;
    e.file = s_.pack->experts_range;
    e.all_layers = n_moe_ == g_.n_moe, e.divided = !e.all_layers;
    e.log = "basalt mistral5";
    e.half_life = kUseHalfLife;
    e.max_rows = s_.chunk;
    e.later_bytes = drafter_bytes(false);
    e.helper_later_bytes = drafter_bytes(true);
    if (s_.lends) e.own_rows = kPiece, e.lent_bytes = chunk_rows(nullptr, s_.chunk).bytes;
    e.full_chunks = s_.context > s_.chunk;
    e.device = s_.device;
    e.helper = s_.helper;
    e.stream = expert_stream_;
    if (!kv_.empty()) e.kv = &kv_, e.kv_pool = &kv_pool_, e.kv_positions = kv_positions();
    for (size_t i = 1; i < chats_.size(); ++i)
        if (!chats_[i]->kv.empty()) e.more_kv.push_back(&chats_[i]->kv);
    e.cpu_share = s_.cpu_share;
    e.picture_bytes = s_.picture_bytes;
    for (const auto& [layer, expert] : s_.ranked)
        if (layer >= first_moe_ && layer < first_moe_ + n_moe_) e.ranked.emplace_back(layer - first_moe_, expert);
    return e;
}

bool Stage::need(const Setup& s, Need& n, std::string& err) {
    Stage t;
    t.counting_ = true;
    t.s_ = s, t.g_ = s.pack->geo;
    if (!t.load(err) || !t.buffers(err)) return false;
    const RoutedExperts::Setup e = t.experts_setup();
    n.main = t.counted_.bytes() + backend::WeightMemory::kBlock + RoutedExperts::bytes(e, 0), n.helper = RoutedExperts::bytes(e, 1) + e.helper_later_bytes;
    // the drafter, and what the driver rounds each of the tier's allocations up to. One conversation whose chunks do not
    // borrow is planned without that, as it always was: fill() takes it from the reserve
    constexpr uint64_t kRounding = 8 * backend::WeightMemory::kPage;
    n.main += e.later_bytes + (s.lends || s.chats > 1 ? kRounding : 0);
    return true;
}

bool Stage::open(const Setup& s, std::string& err) {
    s_ = s;
    g_ = s.pack->geo;
    const core::OnDevice on(s.device);
    if (!good(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "a stream", err) ||
        !good(cudaStreamCreateWithFlags(&beside_, cudaStreamNonBlocking), "a stream", err) ||
        !good(cudaStreamCreateWithFlags(&expert_stream_, cudaStreamNonBlocking), "a stream", err))
        return false;
    for (cudaEvent_t* e : {&routed_ev_, &computed_ev_, &normed_ev_, &piece_[0].ready, &piece_[0].scanned, &piece_[1].ready, &piece_[1].scanned})
        if (!good(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "an event", err)) return false;
    if (!load(err)) return false;
    if (core::Loader loader; !loader.run(plan_, err)) return false;
    plan_ = {};
    if (!buffers(err)) return false;
    for (Block& b : blocks_) {
        for (Joined* j : {&b.gdp_in, &b.qkv})
            for (Matrix& m : j->parts) dense_.load(m);
        for (Matrix* m : {&b.up, &b.down, &b.gdp_out, &b.gdp_ab, &b.attn_out, &b.idx_q, &b.idx_kw, &b.idx_k, &b.idx_w, &b.router, &b.lat_down, &b.lat_up})
            if (m->w != nullptr) dense_.load(*m);
    }
    return experts_.open(experts_setup(), err) && reset(err) && experts_.fill(s.keep_free, err) && experts_.hold(err);
}

bool Stage::reset(std::string& err) {
    const core::OnDevice on(s_.device);
    decoded_ = 0;
    std::vector<core::DeviceRegion> r;
    running_state(r);
    leaving_.before_write(r);
    for (const core::DeviceRegion& x : r)
        if (x.bytes > 0 && !good(cudaMemsetAsync(x.dev, 0, x.bytes, stream_), "clearing the state", err)) return false;
    return true;
}

void Stage::running_state(std::vector<core::DeviceRegion>& r) const {
    if (n_gdp_ == 0) return;
    r.push_back({gdp_state_, static_cast<size_t>(n_gdp_) * state_at_.block() * sizeof(float)});
}

// ---- the forward ------------------------------------------------------------------------------------------------------

uint8_t* Stage::lend_pictures(uint64_t bytes, std::string& err) {
    const core::OnDevice on(s_.device);
    for (cudaStream_t s : {stream_, beside_, expert_stream_})
        if (!good(cudaStreamSynchronize(s), "the stage's work", err)) return nullptr;
    return experts_.lend_pictures(bytes, err);
}

bool Stage::end_pictures(std::string& err) {
    const core::OnDevice on(s_.device);
    for (cudaStream_t s : {stream_, beside_, expert_stream_})
        if (!good(cudaStreamSynchronize(s), "the stage's work", err)) return false;
    return experts_.ready(rows_, lent_rows(nullptr, rows_).bytes, err);
}

bool Stage::token_row(int32_t id, float* out, std::string& err) const {
    const TensorRef* t = s_.pack->find("token_embd");
    const int E = g_.n_embd;
    const uint64_t row = t != nullptr ? matrix_bytes(t->type, 1, E) : 0;
    if (t == nullptr || (t->type != kQ8 && t->type != kBf16) || t->bytes != row * static_cast<uint64_t>(g_.n_vocab) || id < 0 || id >= g_.n_vocab)
        return err = "no token row " + std::to_string(id) + " in the pack's token_embd (Q8_0 or BF16 [n_vocab][n_embd])", false;
    const uint8_t* from = s_.file + t->offset + static_cast<uint64_t>(id) * row;
    if (t->type == kQ8)   // the values embed_coded gives
        for (int i = 0; i < E; i += 32, from += 34) basalt::dequantize_q8_0(from, out + i);
    else
        for (int i = 0; i < E; ++i, from += 2) out[i] = basalt::bf16_to_fp32(basalt::read_u16(from));
    return true;
}

bool Stage::embed(const int32_t* tokens, int rows, int64_t pos0, std::string& err) {
    const core::OnDevice on(s_.device);
    const TensorRef* t = s_.pack->find("token_embd");
    const int E = g_.n_embd;
    const uint64_t row = t != nullptr ? matrix_bytes(t->type, 1, E) : 0;
    if (t == nullptr || (t->type != kQ8 && t->type != kBf16) || t->bytes != row * static_cast<uint64_t>(g_.n_vocab))
        return err = "the pack's token_embd is neither Q8_0 nor BF16 [n_vocab][n_embd]", false;
    if (!good(cudaStreamSynchronize(stream_), "the stage's work", err) || !ready(rows, err)) return false;   // the last chunk may still read emb_h_
    for (int r = 0; r < rows; ++r) {
        if (tokens[r] < 0 || tokens[r] >= g_.n_vocab) return err = "token " + std::to_string(tokens[r]) + " is outside the vocabulary", false;
        std::memcpy(emb_h_ + static_cast<size_t>(r) * row, s_.file + t->offset + static_cast<uint64_t>(tokens[r]) * row, row);
    }
    // no block has written its update yet
    if (!good(cudaMemcpyAsync(upd_, emb_h_, static_cast<size_t>(rows) * row, cudaMemcpyHostToDevice, stream_), "the embeddings", err)) return false;
    embed_coded(reinterpret_cast<const uint8_t*>(upd_), t->type == kQ8, rows, E, streams_, stream_);
    // a picture's rows over the token rows of its cells, through a buffer no block has written yet
    for (const model::PrefillImageSpan& sp : spans_) {
        const int64_t from = std::max<int64_t>(sp.pos, pos0), to = std::min<int64_t>(sp.pos + sp.n_rows, pos0 + rows);
        if (sp.rows == nullptr || from >= to) continue;
        const size_t at = static_cast<size_t>(from - pos0), n = static_cast<size_t>(to - from);
        if (!good(cudaMemcpyAsync(xr_ + at * E, sp.rows + static_cast<size_t>(from - sp.pos) * E, n * E * 4, cudaMemcpyHostToDevice, stream_), "a picture's rows", err)) return false;
        embed_rows(xr_ + at * E, static_cast<int>(n), E, streams_ + at * kStreams * E, stream_);
    }
    return true;
}

bool Stage::take_streams(const float* host, int rows, std::string& err) {
    const core::OnDevice on(s_.device);
    return ready(rows, err) && good(cudaMemcpyAsync(streams_, host, static_cast<size_t>(rows) * kStreams * g_.n_embd * 4, cudaMemcpyHostToDevice, stream_), "the streams", err);
}
bool Stage::give_streams(float* host, int rows, std::string& err) {
    const core::OnDevice on(s_.device);
    return good(cudaMemcpyAsync(host, streams_, static_cast<size_t>(rows) * kStreams * g_.n_embd * 4, cudaMemcpyDeviceToHost, stream_), "the streams", err) && drain(err);
}
bool Stage::drain(std::string& err) { return good(cudaStreamSynchronize(stream_), "the stage's work", err); }

bool Stage::product(const Joined& m, const float* x, float* out, int rows, bool cores, std::string& err) {
    for (const Matrix& p : m.parts) {
        if (!dense_.run(stream_, p, x, out, rows, cores, err, &p != m.parts.data(), m.n_out)) return false;
        out += p.n_out;
    }
    return true;
}

bool Stage::lay_downs(bool cores, std::string& err) {
    for (Block& b : blocks_)
        if (has_columns(b.down) && !lay(stream_, b.down, !(cores && b.down.int8), spare_[b.kind == Kind::Mlp ? 0 : 1], err)) return false;
    return true;
}

bool Stage::mlp(const Block& b, const float* x, float* out, int rows, bool cores, std::string& err) {
    if (!dense_.run(stream_, b.up, x, proj_, rows, cores, err)) return false;
    relu2(proj_, proj_, static_cast<int64_t>(rows) * b.up.n_out, g_.clamp, stream_);
    return dense_.run(stream_, b.down, proj_, out, rows, cores, err);
}

bool Stage::gdp_in(const Block& b, const Piece& p, float* in_copy, const float* x, int rows, bool cores, std::string& err) {
    const GdpShape& d = g_.gdp;
    const int64_t width = b.gdp_in.n_out;
    float* conv = gdp_state_ + state_at_.history_at(b.state);
    leaving_.before_write(gdp_state_ + state_at_.scan_at(b.state), state_at_.block() * sizeof(float));   // the recurrence's part too
    if (!product(b.gdp_in, x, p.proj, rows, cores, err) ||
        !dense_.run(stream_, b.gdp_ab, x, p.ab, rows, cores, err, true))
        return false;
    gdp_conv_prep(p.proj, width, b.gdp_conv, conv, rows, d, p.conv, in_copy, p.ab, b.gdp_ab.n_out, b.gdp_a_log, b.gdp_dt_bias, stream_);
    gdp_conv_commit(p.proj, width, 0, conv, 1, rows, d, stream_);
    return true;
}
bool Stage::gdp_out(const Block& b, const Piece& p, float* out, int rows, bool cores, std::string& err) {
    gdp_gate_norm(p.mix, p.proj + g_.gdp.conv_cols(), b.gdp_in.n_out, b.gdp_norm, g_.rms_eps, rows, g_.gdp, p.conv, p.codes, GdpCodes::Q8_1, stream_);
    return dense_.run(stream_, b.gdp_out, p.conv, out, rows, cores, err);
}

bool Stage::gdp(const Block& b, const float* x, float* out, int rows, bool cores, std::string& err) {
    const GdpShape& d = g_.gdp;
    const Piece& p = piece_[0];
    float* state = gdp_state_ + state_at_.scan_at(b.state);
    Piece in = p;
    float* in_copy = nullptr;
    if (decoded_ > 1) {   // what the recurrence reads stays where keep() finds it
        const size_t at = static_cast<size_t>(b.state) * s_.window;
        in.conv = rec_conv_ + at * d.conv_cols(), in.ab = rec_ab_ + at * b.gdp_ab.n_out, in_copy = rec_in_ + at * d.conv_cols();
    }
    if (!gdp_in(b, in, in_copy, x, rows, cores, err)) return false;
    if (cores) prompt_scan(in.conv, in.ab, b.gdp_ab.n_out, state, rows, d, p.mix, stream_);
    else gdp_scan(in.conv, in.ab, b.gdp_ab.n_out, state, state, rows, d, p.mix, stream_);
    return gdp_out(b, p, out, rows, cores, err);
}

bool Stage::gdp_pieces(const Block& b, const float* x, float* out, int rows, std::string& err) {
    const size_t E = static_cast<size_t>(g_.n_embd);
    const char* what = "the recurrence";
    float* state = gdp_state_ + state_at_.scan_at(b.state);
    const auto end = [&](int r) {
        const Piece& p = piece_[r / kPiece % 2];
        return good(cudaStreamWaitEvent(stream_, p.scanned, 0), what, err) &&
               gdp_out(b, p, out + static_cast<size_t>(r) * E, std::min(kPiece, rows - r), true, err);
    };
    for (int r = 0; r < rows; r += kPiece) {
        const Piece& p = piece_[r / kPiece % 2];
        const int n = std::min(kPiece, rows - r);
        if (!gdp_in(b, p, nullptr, x + static_cast<size_t>(r) * E, n, true, err) || !good(cudaEventRecord(p.ready, stream_), what, err) ||
            !good(cudaStreamWaitEvent(beside_, p.ready, 0), what, err))
            return false;
        prompt_scan(p.conv, p.ab, b.gdp_ab.n_out, state, n, g_.gdp, p.mix, beside_);
        if (!good(cudaEventRecord(p.scanned, beside_), what, err) || (r > 0 && !end(r - kPiece))) return false;
    }
    return end((rows - 1) / kPiece * kPiece);
}

bool Stage::attention(const Block& b, const float* x, float* out, int rows, int64_t pos0, int row0, bool cores, std::string& err) {
    const int64_t q = static_cast<int64_t>(g_.n_head) * g_.head_dim, width = b.qkv.n_out;
    const Cache c = cache(b.state);
    layernorm(x, b.q_norm, b.q_norm_b, rows, g_.n_embd, g_.idx_eps, xln_, stream_);
    const bool apart = b.idx_kw.w == nullptr;
    const int64_t ld_k = apart ? g_.idx_dim : idx_kw_cols_, ld_w = apart ? g_.idx_heads : idx_kw_cols_;
    float* iw = kw_ + (apart ? static_cast<int64_t>(rows) * ld_k : g_.idx_dim);
    if (!product(b.qkv, x, proj_, rows, cores, err) || !dense_.run(stream_, apart ? b.idx_k : b.idx_kw, x, kw_, rows, cores, err, true) ||
        (apart && !dense_.run(stream_, b.idx_w, x, iw, rows, cores, err)) || !dense_.run(stream_, b.idx_q, xln_, iq_, rows, cores, err))
        return false;
    kv_store(proj_ + q, proj_ + q + g_.head_dim, width, pos0, rows, c, stream_);
    idx_prepare(iq_, kw_, ld_k, iw, ld_w, b.k_norm, b.k_norm_b, g_.idx_eps, pos0, rows, g_.idx_heads,
                1.0f / (std::sqrt(static_cast<float>(g_.idx_dim)) * std::sqrt(static_cast<float>(g_.idx_heads))), c, qf_, qw_, stream_);
    const float scale = 1.0f / std::sqrt(static_cast<float>(g_.head_dim));
    const bool half = cores && s_.half_cores;
    const int32_t* pos = pos_ + row0;
    for (int r = 0; r < rows;) {
        const int64_t room = std::max<int64_t>(1, score_cap_ / (pos0 + rows));
        const int n = static_cast<int>(std::min<int64_t>({kAttendRows, rows - r, room}));
        const int64_t keys = pos0 + r + n;
        if (keys > g_.top_k) {
            idx_scores(qf_ + static_cast<size_t>(r) * g_.idx_heads * g_.idx_dim, qw_ + static_cast<size_t>(r) * g_.idx_heads, pos + r, n, keys, c, scores_, keys, half, stream_);
            idx_topk(scores_, keys, pos + r, n, g_.top_k, keys, sel_, top_scratch_, stream_);
        }
        attend(proj_ + static_cast<size_t>(r) * static_cast<size_t>(width), width, pos + r, sel_, n, g_.top_k, scale, c, keys, attend_scratch_,
               mix_ + static_cast<size_t>(r) * static_cast<size_t>(q), half, stream_);
        r += n;
    }
    return dense_.run(stream_, b.attn_out, mix_, out, rows, cores, err);
}

/// The rows' experts, weights and latent inputs, and their copies on the way to the host. The experts' stream may read them then.
bool Stage::route_rows(const Block& b, int rows, bool cores, std::string& err) {
    if (!dense_.run(stream_, b.router, xr_, rlog_, rows, cores, err)) return false;
    route(rlog_, b.router_bias, rows, g_.n_expert, g_.n_used, g_.routed_scale, ids_, weights_, stream_);
    if (!dense_.run(stream_, b.lat_down, xr_, lat_, rows, cores, err)) return false;
    cudaStream_t s = stream_;
    if (cores) {   // a long chunk's copy takes as long as the mixer of a few pieces
        s = beside_;
        if (!good(cudaEventRecord(routed_ev_, stream_), "the routes", err) || !good(cudaStreamWaitEvent(s, routed_ev_, 0), "the routes", err)) return false;
    }
    return good(cudaMemcpyAsync(ids_h_, ids_, static_cast<size_t>(rows) * g_.n_used * 4, cudaMemcpyDeviceToHost, s), "the routes", err) &&
           good(cudaMemcpyAsync(lat_h_, lat_, static_cast<size_t>(rows) * g_.n_latent * 4, cudaMemcpyDeviceToHost, s), "the routes", err) &&
           good(cudaEventRecord(routed_ev_, s), "the routes", err) && good(cudaStreamWaitEvent(expert_stream_, routed_ev_, 0), "the routes", err);
}

bool Stage::experts_done(const Block& b, int rows, bool prompt, bool cores, std::string& err) {
    cudaError_t e;
    for (core::SpinWait wait; (e = cudaEventQuery(routed_ev_)) == cudaErrorNotReady;) wait();
    if (!good(e, "the routes", err)) return false;
    RoutedExperts::Call c;
    c.layer = b.moe, c.rows = rows, c.prompt = prompt, c.rounded = cores;
    c.ids = ids_h_, c.x = lat_, c.host_x = lat_h_, c.out = pairs_, c.host_out = pairs_h_, c.off = off_h_;
    if (!experts_.run(c, err) || !good(cudaEventRecord(computed_ev_, expert_stream_), "the experts' results", err) ||
        !good(cudaStreamWaitEvent(stream_, computed_ev_, 0), "the experts' results", err))
        return false;
    latent_combine_split(pairs_, pairs_h_, off_h_, weights_, rows, g_.n_used, g_.n_latent, b.lat_norm, g_.rms_eps, lat_, stream_);
    return dense_.run(stream_, b.lat_up, lat_, routed_, rows, cores, err);
}

bool Stage::forward(int rows, int64_t pos0, bool prompt, bool cores, std::string& err, bool stops, std::span<const ChatRows> chats, const Tap& tap) try {
    const core::OnDevice on(s_.device);
    if (rows < 1 || rows > rows_ || pos0 + rows > s_.context) return err = "rows outside the stage's chunk or context", false;
    int of_chats = 0;
    for (const ChatRows& c : chats) {
        if (c.rows < 1 || c.rows > s_.window || c.pos + c.rows > s_.context || c.chat < 0 || c.chat >= s_.chats) return err = "a conversation's rows outside its window, the context or the stage's conversations", false;
        of_chats += c.rows;
    }
    if (!chats.empty() && (of_chats != rows || prompt || cores || rows > kFewRows)) return err = "rows of several conversations are a few written ones", false;
    if (!prompt && chats.empty() && rows > s_.window) return err = "more decoded rows than the window holds", false;
    const size_t E = static_cast<size_t>(g_.n_embd);
    if (!good(cudaStreamSynchronize(stream_), "the stage's work", err) || !experts_.begin(prompt, cores, err)) return false;
    if (!lay_downs(cores, err)) return false;
    decoded_ = prompt || !chats.empty() ? 0 : rows;
    if (decoded_ > 1 && !copy_state(false, err)) return false;
    written_ = prompt ? 0 : rows, logit_rows_ = 0;
    for (int r = 0; r < rows; ++r) pos_h_[r] = static_cast<int32_t>(pos0 + r);
    for (int r = 0; const ChatRows& c : chats)
        for (int i = 0; i < c.rows; ++i) pos_h_[r++] = static_cast<int32_t>(c.pos + i);
    if (!good(cudaMemcpyAsync(pos_, pos_h_, static_cast<size_t>(rows) * 4, cudaMemcpyHostToDevice, stream_), "the positions", err)) return false;

    const float *upd = nullptr, *upd2 = nullptr;
    Port to;
    const auto step = [&](std::initializer_list<StreamRead> reads) {
        stream_step(streams_, upd, upd2, to.write, to.retain, g_.max_forget, reads.begin(), static_cast<int>(reads.size()), g_.rms_eps, rows, g_.n_embd, stream_);
        upd = upd2 = nullptr;
        to = {};
    };
    const auto pieces = [&](auto&& run) {
        for (int r = 0; r < rows; r += kPiece)
            if (!run(static_cast<size_t>(r) * E, std::min(kPiece, rows - r), pos0 + r)) return false;
        return true;
    };
    const auto read = [](const float* logit, const float* norm, float* out) {
        StreamRead r;
        r.logit = logit, r.norm = norm, r.out = out;
        return r;
    };
    for (const Block& b : blocks_) {
        if (prompt && stops && !stop_.go_on(stream_, err)) return false;
        if (prompt && b.moe >= 0 && !experts_.read_ahead(b.moe, rows, err)) return false;
        if (b.kind != Kind::Mlp) {
            if (b.moe >= 0) {
                step({read(b.moe_read, b.moe_norm, xr_), read(b.attn.read, b.attn_norm, xa_)});
                if (!route_rows(b, rows, cores, err)) return false;
            } else {
                step({read(b.attn.read, b.attn_norm, xa_)});
            }
            if (tap && !tap(b.layer, xa_, rows, err)) return false;
            const bool beside = b.kind == Kind::Gdp && cores && rows > kPiece && piece_[1].proj != nullptr;
            const auto mixer = [&](size_t at, int n, int64_t p) {
                return b.kind == Kind::Gdp ? gdp(b, xa_ + at, upd_ + at, n, cores, err) : attention(b, xa_ + at, upd_ + at, n, p, static_cast<int>(at / E), cores, err);
            };
            for (int r = 0; const ChatRows& c : chats) {   // each conversation's rows on its own state and caches
                select(c.chat);
                if (!mixer(static_cast<size_t>(r) * E, c.rows, c.pos)) return false;
                r += c.rows;
            }
            if (chats.empty() && (beside ? !gdp_pieces(b, xa_, upd_, rows, err) : !pieces(mixer))) return false;
            upd = upd_, to = b.attn;
            if (b.moe < 0) continue;
        }
        step({read(b.ffn.read, b.ffn_norm, xa_)});
        if (!pieces([&](size_t at, int n, int64_t) { return mlp(b, xa_ + at, upd_ + at, n, cores, err); })) return false;
        // the experts' input was read before the mixer: their products run beside it and the shared expert, on a stream of
        // their own, so that the link's next experts find room as soon as the first are computed
        if (b.moe >= 0 && !experts_done(b, rows, prompt, cores, err)) return false;
        upd = upd_, upd2 = b.moe >= 0 ? routed_ : nullptr, to = b.ffn;
    }
    if (tap && readout_ != nullptr) {
        step({read(readout_, output_norm_, xa_)});
        if (!tap(static_cast<int>(g_.pattern.size()), xa_, rows, err)) return false;
    } else if (upd != nullptr) {
        step({});
    }
    experts_.end(rows);
    return good(cudaGetLastError(), "the forward", err);
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Stage::copy_state(bool back, std::string& err) {
    std::vector<core::DeviceRegion> now;
    running_state(now);
    if (back) leaving_.before_write(now);
    else leaving_.before_write(before_, core::RunningState::sum(now));
    return good(basalt::oldgpu::copy_state(now, before_, back, stream_), "a window's state", err);
}

bool Stage::set_aside(int copy, std::string& err) {
    const core::OnDevice on(s_.device);
    std::vector<core::DeviceRegion> now;
    running_state(now);
    uint8_t* const to = copy == 0 ? before_ : aside_;
    leaving_.before_write(to, core::RunningState::sum(now));
    return good(basalt::oldgpu::copy_state(now, to, false, stream_), "a state set aside", err);
}

void Stage::aside_state(int copy, std::vector<core::DeviceRegion>& r) const {
    if (n_gdp_ == 0) return;
    r.push_back({copy == 0 ? before_ : aside_, static_cast<size_t>(n_gdp_) * state_at_.block() * sizeof(float)});
}

bool Stage::keep(int kept, std::string& err) try {
    if (kept < 1 || kept > decoded_) return err = "rows to keep that the last forward did not decode", false;
    if (kept == decoded_) return true;
    decoded_ = written_ = kept;
    const core::OnDevice on(s_.device);
    const GdpShape& d = g_.gdp;
    if (!copy_state(true, err)) return false;
    for (int i = 0; i < n_gdp_; ++i) {   // the kept rows again, from what the recurrence read of them
        const size_t at = static_cast<size_t>(i) * s_.window;
        gdp_commit(rec_conv_ + at * d.conv_cols(), rec_ab_ + at * d.heads * (1 + d.n), gdp_state_ + state_at_.scan_at(i), 1, kept, d, stream_);
        gdp_conv_commit(rec_in_ + at * d.conv_cols(), d.conv_cols(), 0, gdp_state_ + state_at_.history_at(i), 1, kept, d, stream_);
    }
    return good(cudaGetLastError(), "a window's state", err);
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

/// Starts the output head over a row of the last forward, or over the written rows around it, which share one read of the
/// matrix, unless their logits are on the cards.
bool Stage::head(int row, HeadPart* rest, std::string& err) {
    if (row >= logit_first_ && row < logit_first_ + logit_rows_) return true;
    const int most = logit_rows(s_), first = row < written_ ? row / most * most : row, rows = row < written_ ? std::min(most, written_ - first) : 1;
    const size_t at = static_cast<size_t>(first) * g_.n_embd;
    StreamRead r;
    r.logit = readout_, r.norm = output_norm_, r.out = xa_;
    stream_step(streams_ + at * kStreams, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &r, 1, g_.rms_eps, rows, g_.n_embd, stream_);
    if (rest != nullptr && (!good(cudaMemcpyAsync(normed_h_, xa_, static_cast<size_t>(rows) * g_.n_embd * 4, cudaMemcpyDeviceToHost, stream_), "the logits", err) ||
                            !good(cudaEventRecord(normed_ev_, stream_), "the logits", err) || !rest->start(normed_h_, rows, normed_ev_, err)))
        return false;
    if (!dense_.run(stream_, head_, xa_, logits_, rows, false, err)) return false;
    logit_first_ = first, logit_rows_ = rows;
    return true;
}

bool Stage::logits(int row, HeadPart* rest, float* host, std::string& err) try {
    const core::OnDevice on(s_.device);
    if (!head(row, rest, err)) return false;
    const size_t V = static_cast<size_t>(head_.n_out), at = static_cast<size_t>(row - logit_first_);
    if ((rest != nullptr && !rest->give(row - logit_first_, logits_h_, err)) ||
        !good(cudaMemcpyAsync(logits_h_, logits_ + at * V, V * 4, cudaMemcpyDeviceToHost, stream_), "the logits", err) ||
        !good(cudaStreamSynchronize(stream_), "the logits", err) || (rest != nullptr && !rest->wait(err)))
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
        !good(list_.queue(mine, head_.n_out, n, temperature, stream_), "the highest logits", err) ||
        !good(cudaStreamSynchronize(stream_), "the highest logits", err) || (rest != nullptr && !rest->wait(err)))
        return false;
    if (!basalt::oldgpu::add_listed(list_.host, n, 0, out) || (rest != nullptr && !rest->add_listed(n, out))) out = {};
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

}  // namespace basalt::models::mistral5::oldgpu
