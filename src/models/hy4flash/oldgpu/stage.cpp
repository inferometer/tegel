// src/models/hy4flash/oldgpu/stage.cpp - see stage.hpp.
#include "models/hy4flash/oldgpu/stage.hpp"

#include "backend/common/weight_memory.hpp"
#include "basalt/backend/types.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/spin_wait.hpp"
#include "models/hy4flash/oldgpu/kernels.hpp"
#include "oldgpu/blocks.hpp"
#include "oldgpu/cells.hpp"
#include "oldgpu/chunk_buffers.hpp"
#include "oldgpu/experts_layout.hpp"
#include "oldgpu/routing.hpp"
#include "oldgpu/staged_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace basalt::models::hy4flash::oldgpu {

namespace hyper = basalt::oldgpu::hyper;
namespace mla = basalt::oldgpu::mla;
namespace index = basalt::oldgpu::index;
using basalt::oldgpu::add_norm, basalt::oldgpu::good;

namespace {

constexpr int kRawRing = Stage::kAttend + 8;   ///< positions of the indexer's value and gate rows: a piece and the open group before it
constexpr size_t kListed = basalt::oldgpu::top_room(basalt::oldgpu::kMostTop);
/// Tokens in which a use of an expert loses half its weight. NemoChonk's, from replays of its sessions: borrowed, not
/// measured for this model.
constexpr double kUseHalfLife = 80;
constexpr int kF32 = static_cast<int>(backend::QuantFormat::F32), kBf16 = static_cast<int>(backend::QuantFormat::BF16);

basalt::oldgpu::Tensors tensors(const Pack& pack, const uint8_t* file) {
    return [&pack, file](const std::string& name, basalt::oldgpu::PackTensor& out) {
        const TensorRef* t = pack.find(name);
        if (t == nullptr) return false;
        out.type = t->type, out.at = file + t->offset, out.bytes = t->bytes;
        return true;
    };
}

int engram_cols(const Pack& p) { return p.engram.n_cols() * p.engram.row_values; }

}  // namespace

bool expert_shape(const Pack& p, int first, int n, basalt::oldgpu::ExpertShape& out, std::string& err) {
    const Geometry& g = p.geo;
    out = {};
    out.n_in = g.n_latent, out.n_ff = g.n_ff_exp, out.n_expert = g.n_expert, out.n_used = g.n_used, out.gated = true;
    for (int l = first; l < first + n; ++l) {
        const ExpertLayer& x = p.experts[static_cast<size_t>(l)];
        const std::string layer = "experts.layout: layer " + std::to_string(l);
        if (!x.present) return err = layer + " has no experts", false;
        if (!basalt::oldgpu::add_expert_layer(out, l, x.gu_type, x.d_type, x.offset, x.blob_bytes, err)) return err = "experts.layout: " + err, false;
        const uint64_t all = x.blob_bytes * static_cast<uint64_t>(g.n_expert);
        if (all > p.experts_range.bytes || x.offset > p.experts_range.bytes - all) return err = layer + " reaches past the experts section", false;
    }
    return true;
}

Stage::~Stage() {
    experts_.close();   // its cards still use the streams and buffers below
    if (stream_ == nullptr) return;
    const core::OnDevice on(s_.device);
    cudaStreamSynchronize(stream_);
    if (expert_stream_ != nullptr) cudaStreamSynchronize(expert_stream_);
    for (cudaEvent_t e : {routed_ev_, computed_ev_})
        if (e != nullptr) cudaEventDestroy(e);
    for (cudaStream_t s : {expert_stream_, stream_})
        if (s != nullptr) cudaStreamDestroy(s);
}

size_t Stage::engram_floats(const Pack& p, int chunk) {
    return p.engram.present ? p.engram.layers.size() * static_cast<size_t>(chunk) * (static_cast<size_t>(engram_cols(p)) + 1) : 0;
}
size_t Stage::across_floats(const Pack& p, int chunk) {
    return static_cast<size_t>(chunk) * hyper::kStreams * static_cast<size_t>(p.geo.n_embd) + engram_floats(p, chunk);
}
int Stage::sparse_cells(const Geometry& g) { return index::most_cells(keep_groups(g), g.idx_pool); }
uint64_t Stage::sparse_kv_bytes(const Geometry& g, bool fp8, int64_t context) {
    return static_cast<uint64_t>(context + basalt::oldgpu::kKvPast) * (mla::row_bytes(fp8 ? mla::Row::fp8 : mla::Row::fp16, g.kv_lora, g.rope_dim) + kPooledBytes);
}
size_t Stage::kv_row_bytes() const { return mla::row_bytes(s_.fp8_kv ? mla::Row::fp8 : mla::Row::fp16, g_.kv_lora, g_.rope_dim); }

mla::Shape Stage::mla_shape(const Layer& l) const {
    mla::Shape s;
    s.heads = l.heads, s.plain = g_.qk_dim - g_.rope_dim, s.rot = g_.rope_dim, s.rank = g_.kv_lora;
    s.base = l.sparse ? g_.rope_base : g_.rope_base_swa;
    s.scale = 1.0f / std::sqrt(static_cast<float>(g_.qk_dim));
    s.eps = g_.rms_eps;
    return s;
}
index::Shape Stage::index_shape() const {
    index::Shape s;
    s.heads = g_.idx_heads, s.dim = g_.idx_dim, s.rot = g_.rope_dim, s.pool = g_.idx_pool, s.base = g_.rope_base, s.eps = g_.rms_eps;
    return s;
}

// ---- weights ----------------------------------------------------------------------------------------------------------

bool Stage::laned(const std::string& name, int heads, int n_out, int n_in, LanedMatrix& out, std::string& err) {
    const TensorRef* t = s_.pack->find(name);
    const int from = t != nullptr ? static_cast<int>(t->type) : -1;
    const uint64_t values = static_cast<uint64_t>(heads) * static_cast<uint64_t>(n_out) * static_cast<uint64_t>(n_in);
    if (t == nullptr || (from != kF32 && from != kBf16) || t->bytes != values * (from == kBf16 ? 2 : 4))
        return err = t == nullptr ? "the pack lacks " + name : name + " (type " + std::to_string(from) + ") is not F32 or BF16 of " + std::to_string(values) + " values", false;
    out.type = from == kBf16 || s_.exact_bf16.count(name) != 0 ? kBf16 : kF32, out.heads = heads, out.n_out = n_out, out.n_in = n_in;
    const uint64_t bytes = basalt::oldgpu::laned_bytes(out.type, heads, n_out, n_in);
    if (bytes == 0) return err = name + ": rows of " + std::to_string(n_in) + " values are not in whole 64s", false;
    uint8_t* d = nullptr;
    if (!mem_.take(d, bytes, name, err)) return false;
    out.w = d;
    if (mem_.counting) return true;
    std::vector<uint8_t> lanes(bytes);
    basalt::oldgpu::lay_lanes(from, s_.file + t->offset, out, lanes.data());
    return good(cudaMemcpy(d, lanes.data(), bytes, cudaMemcpyHostToDevice), name.c_str(), err);
}

bool Stage::head_weights(const std::string& name, int heads, int n_out, int n_in, HeadWeights& to, std::string& err) {
    const TensorRef* t = s_.pack->find(name);
    if (t != nullptr && static_cast<int>(t->type) == kBf16) return laned(name, heads, n_out, n_in, to.lanes, err);
    HeadsMatrix& out = to.rows;
    const uint64_t bytes = t != nullptr ? basalt::oldgpu::heads_matrix_bytes(t->type, heads, n_out, n_in) : 0;
    if (t == nullptr || bytes == 0 || bytes != t->bytes)
        return err = t == nullptr ? "the pack lacks " + name : name + " (type " + std::to_string(t->type) + ") is not F32, BF16 or Q8_0 of [" + std::to_string(heads) + "][" + std::to_string(n_out) + "][" + std::to_string(n_in) + "]", false;
    uint8_t* d = nullptr;
    if (!mem_.take(d, bytes, name, err)) return false;
    out.type = t->type, out.w = d, out.heads = heads, out.n_out = n_out, out.n_in = n_in;
    return mem_.counting || good(cudaMemcpy(d, s_.file + t->offset, bytes, cudaMemcpyHostToDevice), name.c_str(), err);
}

bool Stage::load(std::string& err) {
    const basalt::oldgpu::Tensors pack = tensors(*s_.pack, s_.file);
    const int64_t E = g_.n_embd, S = hyper::kStreams;
    const int64_t plain = g_.qk_dim - g_.rope_dim, kv = g_.kv_lora + g_.rope_dim;
    for (int i = s_.first; i < s_.last; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        Layer l;
        l.index = i, l.sparse = !g_.swa[static_cast<size_t>(i)], l.heads = g_.heads[static_cast<size_t>(i)];
        l.state = l.sparse ? n_sparse_++ : n_window_++;
        most_heads_ = std::max(most_heads_, l.heads);
        const auto f = [&](const char* name, int64_t n, const float*& to) { return mem_.f32(pack, b + name, n, to, err); };
        const auto m = [&](const char* name, int64_t n_out, int64_t n_in, Matrix& to) { return mem_.matrix(pack, b + name + ".weight", n_out, n_in, to, err); };
        const int64_t q = static_cast<int64_t>(l.heads) * g_.qk_dim, v = static_cast<int64_t>(l.heads) * g_.v_dim;
        if (!f("hc_attn_fn.weight", 2 * S * S * E, l.hc_attn_fn) || !f("hc_attn_scale.weight", 2, l.hc_attn_scale) || !f("hc_attn_base.weight", 2 * S, l.hc_attn_base) ||
            !f("hc_ffn_fn.weight", 2 * S * S * E, l.hc_ffn_fn) || !f("hc_ffn_scale.weight", 2, l.hc_ffn_scale) || !f("hc_ffn_base.weight", 2 * S, l.hc_ffn_base) ||
            !f("attn_norm.weight", E, l.attn_norm) || !f("post_attention_norm.weight", E, l.post_attn_norm) || !f("ffn_norm.weight", E, l.ffn_norm) ||
            !f("post_ffw_norm.weight", E, l.post_ffn_norm) || !f("attn_q_a_norm.weight", g_.q_lora, l.q_a_norm) || !f("attn_kv_a_norm.weight", g_.kv_lora, l.kv_a_norm) ||
            !f("attn_sinks.weight", l.heads, l.sinks) || !m("attn_q_a", g_.q_lora, E, l.q_a) || !m("attn_q_b", q, g_.q_lora, l.q_b) || !m("attn_kv_a_mqa", kv, E, l.kv_a) ||
            !m("attn_gate", v, E, l.gate) || !m("attn_output", E, v, l.out) ||
            !head_weights(b + "attn_k_b.weight", l.heads, g_.kv_lora, static_cast<int>(plain), l.k_b, err) ||
            !head_weights(b + "attn_v_b.weight", l.heads, g_.v_dim, g_.kv_lora, l.v_b, err))
            return false;
        if (l.sparse) {
            const int64_t D = g_.idx_dim;
            if (!m("indexer.attn_k", D, E, l.idx_k) || !m("indexer.attn_q_b", static_cast<int64_t>(g_.idx_heads) * D, g_.q_lora, l.idx_q) ||
                !f("indexer.k_norm.weight", D, l.idx_k_norm) || !laned(b + "indexer.proj.weight", 1, g_.idx_heads, g_.n_embd, l.idx_proj, err) ||
                !f("indexer_compressor_value.weight", D * D, l.cmp_value) || !f("indexer_compressor_gate.weight", D * D, l.cmp_gate) ||
                !f("indexer_compressor_ape.weight", g_.idx_pool * D, l.cmp_ape) || !f("indexer_compressor_norm.weight", D, l.cmp_norm))
                return false;
        }
        if (i < g_.n_dense) {
            most_ff_ = std::max(most_ff_, g_.n_ff);
            if (!m("ffn_gate", g_.n_ff, E, l.ff_gate) || !m("ffn_up", g_.n_ff, E, l.ff_up) || !m("ffn_down", E, g_.n_ff, l.ff_down)) return false;
        } else {
            if (first_moe_ < 0) first_moe_ = i;
            l.moe = n_moe_++;
            most_ff_ = std::max(most_ff_, g_.n_ff_exp);
            if (!m("ffn_gate_shexp", g_.n_ff_exp, E, l.ff_gate) || !m("ffn_up_shexp", g_.n_ff_exp, E, l.ff_up) || !m("ffn_down_shexp", E, g_.n_ff_exp, l.ff_down) ||
                !laned(b + "ffn_gate_inp.weight", 1, g_.n_expert, g_.n_embd, l.router, err) || !f("exp_probs_b.bias", g_.n_expert, l.router_bias) ||
                !m("ffn_routed_down", g_.n_latent, E, l.lat_down) || !m("ffn_routed_up", E, g_.n_latent, l.lat_up))
                return false;
        }
        const EngramInfo& en = s_.pack->engram;
        for (size_t e = 0; en.present && e < en.layers.size(); ++e)
            if (en.layers[e] == i) l.engram = static_cast<int>(e);
        if (l.engram >= 0) {
            has_engram_ = true;
            if (!m("engram_kv", (S + 1) * E, engram_cols(*s_.pack), l.eng_kv) || !f("engram_kv_b.weight", (S + 1) * E, l.eng_kv_b) ||
                !f("engram_gate.weight", S * E, l.eng_gate) || !f("engram_pre_gamma.weight", E, l.eng_pre_gamma) || !f("engram_hc_scale.weight", S * E, l.eng_hc_scale))
                return false;
        }
        layers_.push_back(l);
    }
    if (s_.first == 0) {   // the token table stays in the mapped file: a row a token, decoded on the host
        const TensorRef* t = s_.pack->find("token_embd.weight");
        if (t == nullptr) return err = "the pack lacks token_embd.weight", false;
        table_ = {static_cast<int>(t->type), s_.file != nullptr ? s_.file + t->offset : nullptr, g_.n_vocab, static_cast<int>(E)};
        if (!table_.known(t->bytes, err)) return false;
    }
    if (s_.last != g_.n_layers) return true;
    return mem_.matrix(pack, "output.weight", g_.n_vocab, E, head_, err) && mem_.f32(pack, "output_norm.weight", E, output_norm_, err) &&
           mem_.f32(pack, "output_hc_fn.weight", S * S * E, out_hc_fn_, err) && mem_.f32(pack, "output_hc_scale.weight", 1, out_hc_scale_, err) &&
           mem_.f32(pack, "output_hc_base.weight", S, out_hc_base_, err);
}

Stage::ChunkRows Stage::chunk_rows(uint8_t* at, int rows) const {
    const size_t R = static_cast<size_t>(rows), E = static_cast<size_t>(g_.n_embd), k = static_cast<size_t>(g_.n_used), L = static_cast<size_t>(g_.n_latent);
    ChunkRows c;
    c.rows = rows;
    basalt::oldgpu::ChunkBuffers part(at);
    part(c.x, R * hyper::kStreams * E), part(c.xn, R * E), part(c.y, R * E), part(c.f, R * E), part(c.sh, R * E), part(c.coef, R * hyper::kCoef);
    part(c.rlog, R * static_cast<size_t>(g_.n_expert)), part(c.lat, R * L), part(c.weights, R * k), part(c.pairs, R * k * L), part(c.ids, R * k);
    part(c.pos, R), part(c.win_first, R), part(c.win_count, R), part(c.sp_first, R), part(c.sp_count, R), part(c.meta, R * 3);
    c.bytes = part.bytes();
    return c;
}

void Stage::use_rows(const ChunkRows& c) { c_ = c; }

bool Stage::ready(int rows, std::string& err) {
    if (!s_.lends || (rows > kPiece) == (c_.rows > kPiece)) return true;
    for (cudaStream_t s : {stream_, expert_stream_})
        if (!good(cudaStreamSynchronize(s), "the stage's work", err)) return false;
    if (!experts_.ready(rows, chunk_rows(nullptr, s_.chunk).bytes, err)) return false;
    use_rows(rows > kPiece ? chunk_rows(experts_.lent(), s_.chunk) : chunk_rows(own_rows_, kPiece));
    return true;
}

bool Stage::caches(std::string& err) {
    const uint64_t rows[] = {kv_row_bytes(), kPooledBytes};
    if (mem_.counting) {
        constexpr uint64_t kPage = backend::WeightMemory::kPage;   // each cache ends on a page of its own
        for (const uint64_t row : rows) extra_ += static_cast<uint64_t>(n_sparse_) * ((static_cast<uint64_t>(kv_positions()) * row + kPage - 1) / kPage * kPage);
        return true;
    }
    for (int l = 0; l < n_sparse_; ++l) {
        void* at[2] = {};
        for (int i = 0; i < 2; ++i)
            if ((at[i] = kv_.add(rows[i], kv_positions(), err)) == nullptr) return false;
        caches_.push_back({static_cast<uint8_t*>(at[0]), static_cast<uint8_t*>(at[1])});
    }
    if (kv_.empty()) return true;
    kv_pool_.pool.set_budget(UINT64_MAX);
    std::string none;
    bool refused = false;
    (void) kv_pool_.open_reservoir(none);   // without virtual memory the caches are whole from the start
    return kv_.back(std::min(basalt::oldgpu::kKvStep, kv_positions()), kv_pool_, stream_, refused, err);
}

bool Stage::buffers(std::string& err) {
    const size_t R = static_cast<size_t>(s_.chunk), P = static_cast<size_t>(std::min(s_.chunk, kPiece)), A = static_cast<size_t>(std::min(s_.chunk, kAttend));
    const size_t E = static_cast<size_t>(g_.n_embd), k = static_cast<size_t>(g_.n_used), L = static_cast<size_t>(g_.n_latent), H = static_cast<size_t>(most_heads_);
    const size_t W = static_cast<size_t>(g_.kv_lora + g_.rope_dim), D = static_cast<size_t>(g_.idx_dim);
    const char* what = "the chunk's buffers";
    mem_.room.rows = static_cast<int>(P), mem_.room.half_cores = s_.half_cores;
    if (!caches(err)) return false;
    // the conversation's rings
    const size_t ring = static_cast<size_t>(n_window_) * ring_cells() * mla::row_bytes(mla::Row::fp16, g_.kv_lora, g_.rope_dim);
    if (!mem_.take(rings_, std::max<size_t>(ring, 16), "the window layers' rings", err) ||
        !mem_.take(raw_values_, std::max<size_t>(static_cast<size_t>(n_sparse_) * kRawRing * D, 4), "the indexer's rows", err) ||
        !mem_.take(raw_gates_, std::max<size_t>(static_cast<size_t>(n_sparse_) * kRawRing * D, 4), "the indexer's rows", err))
        return false;
    // a row reads at most keep groups and its own: idx_top_k cells where the tail counts among the top_k, idx_pool more where not
    cells_stride_ = sparse_cells(g_);
    score_cap_ = std::max<int64_t>(s_.context / g_.idx_pool + 8, int64_t{4} << 20);
    const size_t most_cells = static_cast<size_t>(std::max(g_.window, cells_stride_));
    const size_t big1 = std::max<size_t>({2 * static_cast<size_t>(most_ff_), has_engram_ ? (hyper::kStreams + 1) * E : 0, E});
    const int own = s_.lends ? kPiece : s_.chunk;
    uint8_t* work = nullptr;
    if (!(mem_.take(own_rows_, chunk_rows(nullptr, own).bytes, what, err) && mem_.take(few_mixes_, hyper::kFewFloats, what, err) &&
          mem_.take(qa_, A * g_.q_lora, what, err) && mem_.take(qan_, A * g_.q_lora, what, err) &&
          mem_.take(qb_, A * H * g_.qk_dim, what, err) && mem_.take(gate_, A * H * g_.v_dim, what, err) && mem_.take(kva_, A * W, what, err) &&
          mem_.take(qcur_, A * H * W, what, err) && mem_.take(osum_, A * H * g_.kv_lora, what, err) &&
          mem_.take(work, mla::attend_work_bytes(static_cast<int>(H), static_cast<int>(most_cells), static_cast<int>(A)), what, err) &&
          mem_.take(big1_, P * big1, what, err) && mem_.take(big2_, P * static_cast<size_t>(most_ff_), what, err)))
        return false;
    attend_work_ = work;
    if (n_sparse_ > 0 && !(mem_.take(ik_, A * D, what, err) && mem_.take(iq_, A * g_.idx_heads * D, what, err) && mem_.take(iw_, A * g_.idx_heads, what, err) &&
                           mem_.take(scores_, static_cast<size_t>(score_cap_), what, err) && mem_.take(cells_, A * cells_stride_, what, err)))
        return false;
    if (has_engram_ && !(mem_.take(eng_, P * engram_cols(*s_.pack), what, err) && mem_.take(valid_, P, what, err))) return false;
    if (!mem_.counting) use_rows(chunk_rows(own_rows_, own));
    if (head_.w != nullptr || (mem_.counting && s_.last == g_.n_layers)) {
        if (!mem_.take(hcoef_, hyper::kCoef, what, err) || !mem_.take(hy_, E, what, err) || !mem_.take(hn_, E, what, err) ||
            !mem_.take(logits_, static_cast<size_t>(g_.n_vocab), what, err) || !mem_.take_host(logits_h_, static_cast<size_t>(g_.n_vocab), err) ||
            !mem_.take(list_.scratch, basalt::oldgpu::kTopScratch, what, err) || !mem_.take(list_.card, kListed, what, err) || !mem_.take_host(list_.host, kListed, err))
            return false;
    }
    if (s_.first == 0 && !mem_.take_host(emb_h_, R * E, err)) return false;
    const size_t eng = engram_floats(*s_.pack, s_.chunk);
    return (eng == 0 || mem_.take_host(eng_h_, eng, err)) && mem_.take_host(ints_h_, R * 8, err) && mem_.take_host(ids_h_, R * k, err) &&
           mem_.take_host(lat_h_, R * L, err) && mem_.take_host(pairs_h_, R * k * L, err) && mem_.take_host(off_h_, R * k, err);
}

RoutedExperts::Setup Stage::experts_setup() {
    RoutedExperts::Setup e;
    e.model = expert_model_.get();
    e.blobs = s_.file + s_.pack->experts_range.offset;
    e.file = s_.pack->experts_range;
    e.all_layers = n_moe_ == g_.n_layers - g_.n_dense;
    e.log = "basalt hy4flash";
    e.half_life = kUseHalfLife;
    e.max_rows = s_.chunk;
    if (s_.lends) e.own_rows = kPiece, e.lent_bytes = chunk_rows(nullptr, s_.chunk).bytes;
    e.full_chunks = s_.context > s_.chunk;
    e.long_ring = s_.lends ? s_.long_ring : 0;
    e.link[0] = s_.link;
    e.device = s_.device;
    e.helper = s_.helper;
    e.stream = expert_stream_;
    if (!kv_.empty()) e.kv = &kv_, e.kv_pool = &kv_pool_, e.kv_positions = kv_positions();
    e.cpu_share = s_.cpu_share;
    for (const auto& [layer, expert] : s_.ranked)   // the model counts its MoE layers from the first that has experts
        if (layer + g_.n_dense >= first_moe_ && layer + g_.n_dense < first_moe_ + n_moe_) e.ranked.emplace_back(layer + g_.n_dense - first_moe_, expert);
    return e;
}

bool Stage::need(const Setup& s, Need& n, std::string& err) {
    Stage t;
    t.mem_.counting = true;
    t.s_ = s, t.g_ = s.pack->geo;
    if (!t.load(err) || !t.buffers(err)) return false;
    basalt::oldgpu::ExpertShape shape;
    if (t.n_moe_ > 0) {
        if (!expert_shape(*s.pack, t.first_moe_, t.n_moe_, shape, err)) return false;
        const float c = t.g_.clamp_exp[static_cast<size_t>(t.first_moe_)];
        t.expert_model_ = std::make_unique<basalt::oldgpu::RowExperts>(shape, basalt::oldgpu::ExpertActivation{0.0f, 0.0f, c, c, false}, "hy4flash", s.half_cores);
    }
    const RoutedExperts::Setup e = t.experts_setup();
    n.main = t.mem_.counted() + t.extra_ + t.mem_.room.bytes() + 2 * backend::WeightMemory::kBlock + RoutedExperts::bytes(e, 0);
    n.helper = RoutedExperts::bytes(e, 1), n.later = e.later_bytes, n.lent = RoutedExperts::borrowed(e, 0);
    return true;
}

bool Stage::open(const Setup& s, std::string& err) try {
    s_ = s;
    g_ = s.pack->geo;
    const core::OnDevice on(s.device);
    mem_.device = s.device;
    for (int l = std::max(s.first, g_.n_dense); l < s.last; ++l)
        if (g_.clamp_exp[static_cast<size_t>(l)] != g_.clamp_exp[static_cast<size_t>(std::max(s.first, g_.n_dense))] || g_.clamp_exp[static_cast<size_t>(l)] <= 0.0f)
            return err = "the experts' limit differs between layers, or a layer has none: this runtime has one for a card's layers", false;
    // lending takes rows of the stage's own beside a long chunk's: a card without room for both keeps the chunk's alone
    constexpr uint64_t kRounding = 8 * backend::WeightMemory::kPage;
    size_t room = 0, all = 0;
    Need n;
    s_.lends = s.chunk > kPiece, s_.long_ring = 0;
    if (!good(cudaMemGetInfo(&room, &all), "free memory", err) || !need(s_, n, err)) return false;
    s_.lends = s_.lends && n.main + n.later + kRounding + s.keep_free <= room;
    // the ring, as long as the model asks for and the card has the room for; it lies in places of experts too
    for (s_.long_ring = s.long_ring; s_.lends && s_.long_ring > RoutedExperts::kRing; --s_.long_ring)
        if (!need(s_, n, err)) return false;
        else if (n.main + n.later + kRounding + s.keep_free <= room) break;
    if (!good(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "a stream", err) ||
        !good(cudaStreamCreateWithFlags(&expert_stream_, cudaStreamNonBlocking), "a stream", err))
        return false;
    for (cudaEvent_t* e : {&routed_ev_, &computed_ev_})
        if (!good(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "an event", err)) return false;
    if (!load(err) || !buffers(err) || !dense_.open(mem_.room, err)) return false;
    mem_.made.clear();
    for (Layer& l : layers_)
        for (Matrix* m : {&l.q_a, &l.q_b, &l.kv_a, &l.gate, &l.out, &l.idx_k, &l.idx_q, &l.ff_gate, &l.ff_up, &l.ff_down, &l.lat_down, &l.lat_up, &l.eng_kv})
            if (m->w != nullptr) dense_.load(*m);
    if (head_.w != nullptr) dense_.load(head_);
    if (n_moe_ > 0) {
        basalt::oldgpu::ExpertShape shape;
        if (!expert_shape(*s.pack, first_moe_, n_moe_, shape, err)) return false;
        const float c = g_.clamp_exp[static_cast<size_t>(first_moe_)];
        expert_model_ = std::make_unique<basalt::oldgpu::RowExperts>(shape, basalt::oldgpu::ExpertActivation{0.0f, 0.0f, c, c, false}, "hy4flash", s.half_cores);
    }
    return experts_.open(experts_setup(), err) && reset(err) && experts_.fill(s.keep_free, err) && experts_.hold(err);
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Stage::reset(std::string& err) {
    const core::OnDevice on(s_.device);
    decoded_ = last_rows_ = 0;
    logits_row_ = -1;
    std::vector<core::DeviceRegion> r;
    running_state(r);
    leaving_.before_write(r);
    for (const core::DeviceRegion& x : r)
        if (!good(cudaMemsetAsync(x.dev, 0, x.bytes, stream_), "clearing the state", err)) return false;
    return true;
}

std::array<core::DeviceRegion, 2> Stage::state_of(const Layer& l) const {
    const size_t at = static_cast<size_t>(l.state), raw = static_cast<size_t>(kRawRing) * g_.idx_dim;
    if (l.sparse) return {{{raw_values_ + at * raw, raw * sizeof(float)}, {raw_gates_ + at * raw, raw * sizeof(float)}}};
    const size_t ring = static_cast<size_t>(ring_cells()) * mla::row_bytes(mla::Row::fp16, g_.kv_lora, g_.rope_dim);
    return {{{rings_ + at * ring, ring}, {nullptr, 0}}};
}

void Stage::running_state(std::vector<core::DeviceRegion>& r) const {
    for (const Layer& l : layers_)   // layer by layer, so that its bytes do not depend on where the cards divide the model
        for (const core::DeviceRegion& x : state_of(l))
            if (x.bytes > 0) r.push_back(x);
}

basalt::oldgpu::ExpertTally Stage::tally() const { return basalt::oldgpu::tally_of(experts_); }

bool Stage::hold_kv(int64_t positions, bool give_back, bool& refused, std::string& err) {
    const core::OnDevice on(s_.device);
    refused = false;
    if (!drain(err)) return false;
    if (experts_.hold_kv(positions, give_back, refused, err)) return true;
    if (refused) err = "the K/V could not grow to " + std::to_string(positions) + " tokens on card " + std::to_string(s_.device) + ": " + err;
    return false;
}

bool Stage::copy_cells(void* to, const void* from, size_t bytes, bool to_host) const { return basalt::oldgpu::copy_cells(s_.device, stream_, to, from, bytes, to_host); }

// ---- the forward ------------------------------------------------------------------------------------------------------

bool Stage::drain(std::string& err) {
    const core::OnDevice on(s_.device);
    return good(cudaStreamSynchronize(stream_), "the stage's work", err);
}

bool Stage::embed(const int32_t* tokens, int rows, int64_t pos0, std::string& err) try {
    const core::OnDevice on(s_.device);
    const int E = g_.n_embd;
    if (table_.at == nullptr) return err = "the stage does not hold the model's first layers", false;
    if (rows < 1 || rows > s_.chunk) return err = "rows outside the stage's chunk", false;
    if (!good(cudaStreamSynchronize(stream_), "the stage's work", err) || !ready(rows, err)) return false;   // the last chunk may still read the host rows
    for (int r = 0; r < rows; ++r) {
        if (tokens[r] < 0 || tokens[r] >= g_.n_vocab) return err = "token " + std::to_string(tokens[r]) + " is outside the vocabulary", false;
        table_.row(tokens[r], 1.0f, emb_h_ + static_cast<size_t>(r) * E);
    }
    if (eng_h_ != nullptr && (!s_.engram || !s_.engram(tokens, rows, pos0, eng_h_, err))) return err.empty() ? (err = "the Engram rows have no reader", false) : false;
    if (!good(cudaMemcpyAsync(c_.y, emb_h_, static_cast<size_t>(rows) * E * 4, cudaMemcpyHostToDevice, stream_), "the embeddings", err)) return false;
    hyper::spread(c_.y, rows, E, c_.x, stream_);
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

/// The first `rows` rows of every Engram layer between two buffers laid as engram_floats() says: a decoded row moves its own
/// floats, not a chunk's.
void Stage::copy_engram(float* to, const float* from, int rows) const {
    const size_t cols = static_cast<size_t>(engram_cols(*s_.pack)), block = static_cast<size_t>(s_.chunk) * (cols + 1), R = static_cast<size_t>(rows);
    for (size_t e = 0; e < s_.pack->engram.layers.size(); ++e) {
        std::memcpy(to + e * block, from + e * block, R * cols * sizeof(float));
        std::memcpy(to + e * block + static_cast<size_t>(s_.chunk) * cols, from + e * block + static_cast<size_t>(s_.chunk) * cols, R * sizeof(float));
    }
}

bool Stage::take_rows(const float* host, int rows, std::string& err) {
    const core::OnDevice on(s_.device);
    if (rows < 1 || rows > s_.chunk) return err = "rows outside the stage's chunk", false;
    if (!good(cudaStreamSynchronize(stream_), "the stage's work", err) || !ready(rows, err)) return false;
    const size_t streams = static_cast<size_t>(s_.chunk) * hyper::kStreams * g_.n_embd;
    if (eng_h_ != nullptr) copy_engram(eng_h_, host + streams, rows);
    return good(cudaMemcpyAsync(c_.x, host, static_cast<size_t>(rows) * hyper::kStreams * g_.n_embd * 4, cudaMemcpyHostToDevice, stream_), "the streams", err);
}

bool Stage::give_rows(float* host, int rows, std::string& err) {
    const core::OnDevice on(s_.device);
    const size_t streams = static_cast<size_t>(s_.chunk) * hyper::kStreams * g_.n_embd;
    if (eng_h_ != nullptr) copy_engram(host + streams, eng_h_, rows);
    return good(cudaMemcpyAsync(host, c_.x, static_cast<size_t>(rows) * hyper::kStreams * g_.n_embd * 4, cudaMemcpyDeviceToHost, stream_), "the streams", err) && drain(err);
}

bool Stage::engram(const Layer& l, int rows, bool cores, std::string& err) {
    const size_t cols = static_cast<size_t>(engram_cols(*s_.pack)), E = static_cast<size_t>(g_.n_embd);
    const float* host = eng_h_ + static_cast<size_t>(l.engram) * static_cast<size_t>(s_.chunk) * (cols + 1);
    const float* valid = host + static_cast<size_t>(s_.chunk) * cols;
    for (int r = 0; r < rows; r += kPiece) {
        const int n = std::min(kPiece, rows - r);
        if (!good(cudaMemcpyAsync(eng_, host + static_cast<size_t>(r) * cols, static_cast<size_t>(n) * cols * 4, cudaMemcpyHostToDevice, stream_), "the Engram rows", err) ||
            !good(cudaMemcpyAsync(valid_, valid + r, static_cast<size_t>(n) * 4, cudaMemcpyHostToDevice, stream_), "the Engram rows", err) ||
            !dense_.run(stream_, l.eng_kv, eng_, big1_, n, cores, err))
            return false;
        engram_apply(big1_, l.eng_kv_b, l.eng_gate, l.eng_pre_gamma, l.eng_hc_scale, valid_, n, g_.n_embd, 1.1920929e-07f,
                     c_.x + static_cast<size_t>(r) * hyper::kStreams * E, stream_);
    }
    return true;
}

/// The cells of the piece's rows that select: the best groups by the indexer and each row's own.
bool Stage::select(const Layer& l, int r0, int rows, int64_t pos0, std::string&) {
    const index::Shape is = index_shape();
    const Cache c = cache(l.state);
    const int keep = keep_groups();
    const size_t HD = static_cast<size_t>(g_.idx_heads) * g_.idx_dim;
    for (int r = 0; r < rows;) {
        // rows in a launch share the stride of the last one's groups
        int n = 1;
        const auto stride_of = [&](int m) { return ((pos0 + r + m - 1) / g_.idx_pool + 3) / 4 * 4; };
        while (r + n < rows && stride_of(n + 1) * (n + 1) <= score_cap_) ++n;
        const int64_t stride = stride_of(n);
        if ((pos0 + r + n - 1) / g_.idx_pool > keep) {   // the last row's groups: a launch whose rows all read every cell has nothing to select
            index::scores(is, iq_ + static_cast<size_t>(r) * HD, iw_ + static_cast<size_t>(r) * g_.idx_heads, 1.0f, reinterpret_cast<const uint16_t*>(c.pooled),
                          c_.meta + static_cast<size_t>(r0 + r) * 3, n, keep, scores_, stride, stream_);
            index::select(scores_, stride, c_.meta + static_cast<size_t>(r0 + r) * 3, n, keep, g_.idx_pool, cells_ + static_cast<size_t>(r) * cells_stride_, cells_stride_, stream_);
        }
        r += n;
    }
    return true;
}

bool Stage::attention(const Layer& l, int r0, int rows, int64_t pos0, bool cores, std::string& err) {
    const size_t E = static_cast<size_t>(g_.n_embd);
    const float* x = c_.xn + static_cast<size_t>(r0) * E;
    const int32_t* pos = c_.pos + r0;
    const mla::Shape ms = mla_shape(l);
    const int W = g_.kv_lora + g_.rope_dim, Q = g_.qk_dim, plain = Q - g_.rope_dim;
    const int64_t q = static_cast<int64_t>(l.heads) * Q, v = static_cast<int64_t>(l.heads) * g_.v_dim;
    const auto per_head = [&](const HeadWeights& m, const float* in, int64_t in_head, int64_t in_row, float* out, int64_t out_head, int64_t out_row) {
        if (m.lanes.w != nullptr) basalt::oldgpu::laned_product(m.lanes, 1.0f, in, in_head, in_row, out, out_head, out_row, rows, stream_);
        else basalt::oldgpu::heads_product(m.rows, in, in_head, in_row, out, out_head, out_row, rows, stream_);
    };
    // the products of the normed rows one behind the other: a long prompt rounds the rows once for all of them
    if (!dense_.run(stream_, l.q_a, x, qa_, rows, cores, err) || !dense_.run(stream_, l.kv_a, x, kva_, rows, cores, err, true) ||
        !dense_.run(stream_, l.gate, x, gate_, rows, cores, err, true) || (l.sparse && !dense_.run(stream_, l.idx_k, x, ik_, rows, cores, err, true)))
        return false;
    add_norm(qa_, nullptr, l.q_a_norm, rows, g_.q_lora, g_.rms_eps, qan_, stream_);
    if (!dense_.run(stream_, l.q_b, qan_, qb_, rows, cores, err)) return false;
    // the rows' cells first: a row attends itself, and the rows of its piece before it
    for (const core::DeviceRegion& x : state_of(l)) leaving_.before_write(x.dev, x.bytes);
    mla::Cache cache;
    if (l.sparse) cache = {this->cache(l.state).kv, s_.fp8_kv ? mla::Row::fp8 : mla::Row::fp16, 0};
    else cache = {rings_ + static_cast<size_t>(l.state) * ring_cells() * mla::row_bytes(mla::Row::fp16, g_.kv_lora, g_.rope_dim), mla::Row::fp16, ring_cells()};
    mla::store(ms, kva_, W, l.kv_a_norm, pos, rows, cache, stream_);
    // a head's query: its plain values through the key matrix into the latent, its rotated ones turned
    per_head(l.k_b, qb_, Q, q, qcur_, W, static_cast<int64_t>(l.heads) * W);
    mla::rotate(ms, qb_ + plain, Q, q, pos, rows, qcur_ + g_.kv_lora, W, static_cast<int64_t>(l.heads) * W, stream_);
    mla::Cells cl;
    int most = 0;
    if (l.sparse) {
        const index::Shape is = index_shape();
        const int D = g_.idx_dim;
        const size_t st = static_cast<size_t>(l.state) * kRawRing * D;
        index::raw_rows(is, ik_, l.idx_k_norm, l.cmp_value, l.cmp_gate, pos, rows, kRawRing, raw_values_ + st, raw_gates_ + st, stream_);
        const int64_t last = pos0 + rows - 1, P = g_.idx_pool;
        const int64_t g0 = pos0 >= P - 1 ? (pos0 - (P - 1) + P - 1) / P : 0, g1 = last >= P - 1 ? (last - (P - 1)) / P : -1;   // groups whose last position is among the rows
        if (g1 >= g0)
            index::pool(is, raw_values_ + st, raw_gates_ + st, l.cmp_ape, l.cmp_norm, kRawRing, static_cast<int>(g0 * P), static_cast<int>(g1 - g0 + 1),
                        reinterpret_cast<uint16_t*>(this->cache(l.state).pooled), stream_);
        const int keep = keep_groups();
        if (last / P > keep) {   // some row has more groups before its own than it keeps
            if (!dense_.run(stream_, l.idx_q, qan_, iq_, rows, cores, err)) return false;
            mla::Shape turn;
            turn.heads = g_.idx_heads, turn.rot = g_.rope_dim, turn.base = g_.rope_base;
            mla::rotate(turn, iq_ + (D - g_.rope_dim), D, static_cast<int64_t>(g_.idx_heads) * D, pos, rows, iq_ + (D - g_.rope_dim), D, static_cast<int64_t>(g_.idx_heads) * D, stream_);
            basalt::oldgpu::laned_product(l.idx_proj, 1.0f / std::sqrt(static_cast<float>(D) * static_cast<float>(g_.idx_heads)), x, 0, g_.n_embd, iw_, 0, g_.idx_heads, rows, stream_);
            if (!select(l, r0, rows, pos0, err)) return false;
        }
        cl = {c_.sp_first + r0, c_.sp_count + r0, cells_, cells_stride_};
        most = static_cast<int>(std::min<int64_t>(last + 1, cells_stride_));
    } else {
        cl = {c_.win_first + r0, c_.win_count + r0, nullptr, 0};
        most = static_cast<int>(std::min<int64_t>(pos0 + rows, g_.window));
    }
    // a long prompt's rows on the FP16 tensor cores where every card of the run has them and the rows are FP16 (the
    // window layers' always are); else, and for decoded rows and short prompts, the exact FP32 sums
    if (cores && s_.half_cores && mla::attend_cores_ok(cache)) mla::attend_cores(ms, cache, qcur_, cl, l.sinks, rows, most, attend_work_, osum_, stream_);
    else mla::attend(ms, cache, qcur_, cl, l.sinks, rows, most, attend_work_, osum_, stream_);
    // the latent sums through each head's value matrix, gated, and out
    per_head(l.v_b, osum_, g_.kv_lora, static_cast<int64_t>(l.heads) * g_.kv_lora, qb_, g_.v_dim, v);
    gate_sigmoid(gate_, qb_, static_cast<int64_t>(rows) * v, stream_);
    return dense_.run(stream_, l.out, qb_, c_.y + static_cast<size_t>(r0) * E, rows, cores, err);
}

/// Block 0's FFN or the shared expert of the chunk's rows: xn -> to.
bool Stage::ffn(const Layer& l, int rows, bool cores, std::string& err) {
    const size_t E = static_cast<size_t>(g_.n_embd);
    const int ff = l.ff_gate.n_out;
    float* to = l.moe >= 0 ? c_.sh : c_.y;
    for (int r = 0; r < rows; r += kPiece) {
        const int n = std::min(kPiece, rows - r);
        const float* x = c_.xn + static_cast<size_t>(r) * E;
        if (!dense_.run(stream_, l.ff_gate, x, big1_, n, cores, err, false, 2 * ff) || !dense_.run(stream_, l.ff_up, x, big1_ + ff, n, cores, err, true, 2 * ff)) return false;
        basalt::oldgpu::swiglu_rows(big1_, n, ff, big2_, stream_);
        if (!dense_.run(stream_, l.ff_down, big2_, to + static_cast<size_t>(r) * E, n, cores, err)) return false;
    }
    return true;
}

/// The rows' experts, weights and latent inputs, and their copies on the way to the host. The experts' stream may read them then.
bool Stage::route(const Layer& l, int rows, bool cores, std::string& err) {
    const size_t E = static_cast<size_t>(g_.n_embd), L = static_cast<size_t>(g_.n_latent);
    basalt::oldgpu::laned_product(l.router, 1.0f, c_.xn, 0, g_.n_embd, c_.rlog, 0, g_.n_expert, rows, stream_);
    basalt::oldgpu::RouteRule rule;
    rule.gate = basalt::oldgpu::RouteRule::Gate::sigmoid, rule.n_expert = g_.n_expert, rule.k = g_.n_used, rule.scale = g_.expert_scale, rule.bias = l.router_bias;
    basalt::oldgpu::route_rows(rule, c_.rlog, rows, c_.ids, c_.weights, stream_);
    for (int r = 0; r < rows; r += kPiece)
        if (!dense_.run(stream_, l.lat_down, c_.xn + static_cast<size_t>(r) * E, c_.lat + static_cast<size_t>(r) * L, std::min(kPiece, rows - r), cores, err)) return false;
    return good(cudaMemcpyAsync(ids_h_, c_.ids, static_cast<size_t>(rows) * g_.n_used * 4, cudaMemcpyDeviceToHost, stream_), "the routes", err) &&
           good(cudaMemcpyAsync(lat_h_, c_.lat, static_cast<size_t>(rows) * L * 4, cudaMemcpyDeviceToHost, stream_), "the routes", err) &&
           good(cudaEventRecord(routed_ev_, stream_), "the routes", err) && good(cudaStreamWaitEvent(expert_stream_, routed_ev_, 0), "the routes", err);
}

bool Stage::experts_done(const Layer& l, int rows, bool prompt, bool cores, std::string& err) {
    const size_t E = static_cast<size_t>(g_.n_embd), L = static_cast<size_t>(g_.n_latent);
    cudaError_t e;
    for (core::SpinWait wait; (e = cudaEventQuery(routed_ev_)) == cudaErrorNotReady;) wait();
    if (!good(e, "the routes", err)) return false;
    RoutedExperts::Call c;
    c.layer = l.moe, c.rows = rows, c.prompt = prompt, c.rounded = cores;
    c.ids = ids_h_, c.x = c_.lat, c.host_x = lat_h_, c.out = c_.pairs, c.host_out = pairs_h_, c.off = off_h_;
    if (!experts_.run(c, err) || !good(cudaEventRecord(computed_ev_, expert_stream_), "the experts' results", err) ||
        !good(cudaStreamWaitEvent(stream_, computed_ev_, 0), "the experts' results", err))
        return false;
    // the weighted sum in the latent (its inputs are read), then up into the model's width
    basalt::oldgpu::combine_pairs(c_.pairs, pairs_h_, off_h_, c_.weights, rows, g_.n_used, g_.n_latent, c_.lat, stream_);
    for (int r = 0; r < rows; r += kPiece)
        if (!dense_.run(stream_, l.lat_up, c_.lat + static_cast<size_t>(r) * L, c_.y + static_cast<size_t>(r) * E, std::min(kPiece, rows - r), cores, err)) return false;
    return true;
}

bool Stage::forward(int rows, int64_t pos0, Rows how, std::string& err) try {
    const core::OnDevice on(s_.device);
    const bool prompt = how != Rows::decoded, cores = how == Rows::long_prompt;
    if (rows < 1 || rows > c_.rows || pos0 + rows > s_.context) return err = "rows outside the stage's chunk or context", false;
    if (!prompt && rows > s_.window) return err = "more decoded rows than the window holds", false;
    const int E = g_.n_embd;
    if (!good(cudaStreamSynchronize(stream_), "the stage's work", err) || !experts_.begin(prompt, cores, err)) return false;
    decoded_ = prompt ? 0 : rows;
    last_rows_ = rows;
    chunk_pos_ = pos0;
    logits_row_ = -1;
    // the rows' positions and the cells they attend, once for all layers
    const int keep = keep_groups();
    int32_t* h = ints_h_;
    const size_t R = static_cast<size_t>(rows);
    for (int r = 0; r < rows; ++r) {
        const int64_t p = pos0 + r, first = std::max<int64_t>(0, p + 1 - g_.window);
        const index::RowCells sp = index::row_cells(p, keep, g_.idx_pool);
        h[r] = static_cast<int32_t>(p);
        h[R + r] = static_cast<int32_t>(first), h[2 * R + r] = static_cast<int32_t>(p + 1 - first);
        h[3 * R + r] = sp.selects ? -1 : 0, h[4 * R + r] = sp.count;
        h[5 * R + 3 * r] = sp.groups, h[5 * R + 3 * r + 1] = sp.tail0, h[5 * R + 3 * r + 2] = sp.tail_n;
    }
    const std::pair<int32_t*, size_t> ints[] = {{c_.pos, 0}, {c_.win_first, R}, {c_.win_count, 2 * R}, {c_.sp_first, 3 * R}, {c_.sp_count, 4 * R}};
    for (const auto& [to, at] : ints)
        if (!good(cudaMemcpyAsync(to, h + at, R * 4, cudaMemcpyHostToDevice, stream_), "the positions", err)) return false;
    if (!good(cudaMemcpyAsync(c_.meta, h + 5 * R, R * 12, cudaMemcpyHostToDevice, stream_), "the positions", err)) return false;

    hyper::Shape hs;
    hs.n = E, hs.rms_eps = g_.rms_eps, hs.eps = g_.hc_eps, hs.sinkhorn = 0, hs.magnitude = g_.hc_magnitude, hs.mixes = 2 * hyper::kStreams;
    for (const Layer& l : layers_) {
        if (prompt && !stop_.go_on(stream_, err)) return false;
        if (prompt && l.moe >= 0 && !experts_.read_ahead(l.moe, rows, err)) return false;
        if (l.engram >= 0 && !engram(l, rows, cores, err)) return false;
        // the attention sublayer
        hyper::mixes(hs, c_.x, l.hc_attn_fn, l.hc_attn_scale, l.hc_attn_base, rows, c_.coef, stream_, few_mixes_);
        hyper::collapse(c_.x, c_.coef, hyper::kCoef, rows, E, c_.y, stream_);
        add_norm(c_.y, nullptr, l.attn_norm, rows, E, g_.rms_eps, c_.xn, stream_);
        for (int r = 0; r < rows; r += kAttend)
            if (!attention(l, r, std::min(kAttend, rows - r), pos0 + r, cores, err)) return false;
        add_norm(c_.y, nullptr, l.post_attn_norm, rows, E, g_.rms_eps, c_.f, stream_);
        hyper::expand(c_.f, c_.x, c_.coef, rows, E, c_.x, stream_);
        // the FFN, or the shared expert beside the routed ones
        hyper::mixes(hs, c_.x, l.hc_ffn_fn, l.hc_ffn_scale, l.hc_ffn_base, rows, c_.coef, stream_, few_mixes_);
        hyper::collapse(c_.x, c_.coef, hyper::kCoef, rows, E, c_.y, stream_);
        add_norm(c_.y, nullptr, l.ffn_norm, rows, E, g_.rms_eps, c_.xn, stream_);
        if (l.moe >= 0) {
            // the routes leave for the host first: the experts' products run on a stream of their own beside the shared expert
            if (!route(l, rows, cores, err) || !ffn(l, rows, cores, err) || !experts_done(l, rows, prompt, cores, err)) return false;
            add_norm(c_.y, c_.sh, l.post_ffn_norm, rows, E, g_.rms_eps, c_.f, stream_);
        } else {
            if (!ffn(l, rows, cores, err)) return false;
            add_norm(c_.y, nullptr, l.post_ffn_norm, rows, E, g_.rms_eps, c_.f, stream_);
        }
        hyper::expand(c_.f, c_.x, c_.coef, rows, E, c_.x, stream_);
    }
    experts_.end(rows);
    return good(cudaGetLastError(), "the forward", err);
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Stage::keep(int kept, std::string& err) {
    if (kept < 1 || kept > decoded_) return err = "rows to keep that the last forward did not decode", false;
    // every cell belongs to a position and the rows that come write theirs before any row reads them: nothing to put back
    decoded_ = last_rows_ = kept;
    return true;
}

/// Starts the output head over a row of the last forward, unless its logits are on the card.
bool Stage::head(int row, std::string& err) {
    if (head_.w == nullptr) return err = "the stage does not hold the model's last layers", false;
    if (row < 0 || row >= last_rows_) return err = "logits of a row that was not fed", false;
    if (logits_row_ == row) return true;
    const int E = g_.n_embd;
    hyper::Shape hs;
    hs.n = E, hs.rms_eps = g_.rms_eps, hs.eps = g_.hc_eps, hs.sinkhorn = 0, hs.magnitude = g_.hc_magnitude, hs.mixes = hyper::kStreams;
    const float* x = c_.x + static_cast<size_t>(row) * hyper::kStreams * E;
    hyper::mixes(hs, x, out_hc_fn_, out_hc_scale_, out_hc_base_, 1, hcoef_, stream_, few_mixes_);
    hyper::collapse(x, hcoef_, hyper::coef_stride(hs), 1, E, hy_, stream_);
    add_norm(hy_, nullptr, output_norm_, 1, E, g_.rms_eps, hn_, stream_);
    if (!dense_.run(stream_, head_, hn_, logits_, 1, false, err)) return false;
    logits_row_ = row;
    return true;
}

bool Stage::logits(int row, HeadPart* rest, float* host, std::string& err) try {
    const core::OnDevice on(s_.device);
    if (rest != nullptr) return err = "this runtime keeps the whole output matrix on one card", false;
    if (!head(row, err) || !good(cudaMemcpyAsync(logits_h_, logits_, static_cast<size_t>(g_.n_vocab) * 4, cudaMemcpyDeviceToHost, stream_), "the logits", err) ||
        !good(cudaStreamSynchronize(stream_), "the logits", err))
        return false;
    std::memcpy(host, logits_h_, static_cast<size_t>(g_.n_vocab) * 4);
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Stage::shortlist(int row, HeadPart* rest, int n, float temperature, model::ShortList& out, std::string& err) try {
    out = {};
    if (rest != nullptr) return err = "this runtime keeps the whole output matrix on one card", false;
    if (n > basalt::oldgpu::most_top(g_.n_vocab)) return true;
    const core::OnDevice on(s_.device);
    if (!head(row, err) || !good(list_.queue(logits_, g_.n_vocab, n, temperature, stream_), "the highest logits", err) ||
        !good(cudaStreamSynchronize(stream_), "the highest logits", err))
        return false;
    if (!basalt::oldgpu::add_listed(list_.host, n, 0, out)) out = {};
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

}  // namespace basalt::models::hy4flash::oldgpu
