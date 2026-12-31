// src/models/gemma4/oldgpu/stage.cpp - see stage.hpp.
#include "models/gemma4/oldgpu/stage.hpp"

#include "backend/common/weight_memory.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/spin_wait.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/gemma4/oldgpu/row_math.hpp"
#include "oldgpu/chunk_buffers.hpp"
#include "oldgpu/experts_layout.hpp"
#include "oldgpu/gqa_cores.hpp"
#include "oldgpu/growing_kv.hpp"
#include "oldgpu/routing.hpp"
#include "oldgpu/rows.hpp"
#include "oldgpu/staged_model.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace basalt::models::gemma4::oldgpu {
using basalt::oldgpu::good;

namespace {

basalt::oldgpu::Tensors tensors(const Pack& pack, const uint8_t* file) {
    return [&pack, file](const std::string& name, basalt::oldgpu::PackTensor& out) {
        const TensorRef* t = pack.find(name);
        if (t != nullptr) out = {t->type, file + t->offset, t->bytes};
        return t != nullptr;
    };
}

/// A layer's scalar: Basalt's packs name it layer_scalar, a GGUF layer_output_scale.weight.
std::string scalar_name(const Pack& pack, const std::string& layer) {
    return pack.find(layer + "layer_scalar") != nullptr ? layer + "layer_scalar" : layer + "layer_output_scale.weight";
}

constexpr uint64_t kPage = uint64_t{2} << 20;   // what a growing cache rounds a layer's cells up to


/// Matrices that read the same input and lie one behind the other in one type are one matrix with the rows of all: a single
/// row then takes one launch where it took one a matrix, and each output's sum is the same sum. Empty where they are not so.
Matrix as_one(const std::vector<Matrix>& parts) {
    Matrix one = parts.front();
    const uint8_t* next = one.w;
    for (const Matrix& m : parts) {
        if (m.type != one.type || m.n_in != one.n_in || m.scale != one.scale || m.scales != nullptr || m.by_column || m.on_cpu || m.w != next) return {};
        if (m.w != nullptr) next = m.w + basalt::oldgpu::matrix_bytes(m.type, m.n_out, m.n_in);
        if (&m != &parts.front()) one.n_out += m.n_out, one.top = std::max(one.top, m.top);
    }
    one.int8 = false, one.tail = 0;
    return one;
}
}  // namespace

std::string Stage::refusal(const Pack& pack) {
    const Geometry& g = pack.geo;
    if (g.n_embd % 256 != 0) return "this card's runtime takes rows of a multiple of 256 values";
    for (int l = 0; l < g.n_layers; ++l) {
        const char* why = nullptr;
        if (!shape_known(g.shape(l), why)) return "layer " + std::to_string(l) + "'s attention: this card's runtime has " + why;
        if (g.shape(l).window > 0 && g.shape(l).one) return "this card's runtime keeps a window layer's keys and values apart";
    }
    if (g.moe()) {
        if (g.n_expert > 512 || g.n_used > 16) return "this card's runtime routes up to 16 of 512 experts";
        for (int l = 0; l < g.n_layers; ++l) {
            const ExpertLayer& e = pack.experts[static_cast<size_t>(l)];
            if (const std::string why = basalt::oldgpu::experts_refused(e.gu_type, e.d_type, true); !why.empty()) return "layer " + std::to_string(l) + "'s experts: " + why;
        }
    }
    const TensorRef* table = pack.find("token_embd.weight");
    if (table == nullptr) return "the pack lacks token_embd.weight";
    basalt::oldgpu::TokenRows rows{table->type, nullptr, g.n_vocab, g.n_embd};
    std::string err;
    if (!rows.known(table->bytes, err)) return err;
    return {};
}

Stage::~Stage() {
    experts_.close();
    if (stream_ == nullptr) return;
    const core::OnDevice on(s_.device);
    cudaStreamSynchronize(stream_);
    side_.close();
    if (routed_ev_ != nullptr) cudaEventDestroy(routed_ev_);
    cudaStreamDestroy(stream_);
}

// ---- weights and memory -------------------------------------------------------------------------------------------------

bool Stage::rope(int hd, int rot, double base, Rope& out, std::string& err) {
    const char* what = "the rotary tables";
    float *lo = nullptr, *hi = nullptr;
    const size_t lo_n = basalt::oldgpu::gqa::rope_lo_floats(hd), hi_n = basalt::oldgpu::gqa::rope_hi_floats(hd, s_.context + basalt::oldgpu::kKvPast);
    if (!mem_.take(lo, lo_n, what, err) || !mem_.take(hi, hi_n, what, err)) return false;
    out = {lo, hi};
    if (mem_.counting) return true;
    std::vector<float> a(lo_n), b(hi_n);
    basalt::oldgpu::gqa::rope_tables(hd, rot, base, s_.context + basalt::oldgpu::kKvPast, a.data(), b.data());
    return good(cudaMemcpy(lo, a.data(), lo_n * 4, cudaMemcpyHostToDevice), what, err) && good(cudaMemcpy(hi, b.data(), hi_n * 4, cudaMemcpyHostToDevice), what, err);
}

bool Stage::load(std::string& err) {
    const Pack& p = *s_.pack;
    const int64_t E = g_.n_embd, F = g_.n_ff;
    const TensorRef* table = p.find("token_embd.weight");
    if (table == nullptr) return err = "the pack lacks token_embd.weight", false;
    table_ = {table->type, s_.file != nullptr ? s_.file + table->offset : nullptr, g_.n_vocab, g_.n_embd};
    if (!table_.known(table->bytes, err)) return false;
    for (int i = s_.first; i < s_.last; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        Layer l;
        l.sh = g_.shape(i);
        const int64_t qd = static_cast<int64_t>(l.sh.n_head) * l.sh.hd, kd = static_cast<int64_t>(l.sh.n_kv) * l.sh.hd;
        const auto m = [&](const char* name, int64_t n_out, int64_t n_in, Matrix& to) { return mem_.matrix(pack_, b + name + ".weight", n_out, n_in, to, err); };
        const auto n = [&](const char* name, int64_t count, const float*& to) { return f32(b + name + ".weight", count, to, err); };
        // q, k and v read the same rows, and so do gate and up: each group lies one behind the other for as_one()
        std::vector<basalt::oldgpu::MatrixName> names = {{b + "attn_q.weight", qd}, {b + "attn_k.weight", kd}};
        if (!l.sh.one) names.push_back({b + "attn_v.weight", kd});
        std::vector<Matrix> qkv, gate_up;
        if (!mem_.join(pack_, names, E, qkv, err) || !m("attn_output", E, qd, l.o) ||
            !mem_.join(pack_, {{b + "ffn_gate.weight", F}, {b + "ffn_up.weight", F}}, E, gate_up, err))
            return false;
        l.q = qkv[0], l.k = qkv[1], l.gate = gate_up[0], l.up = gate_up[1];
        if (!l.sh.one) l.v = qkv[2];
        if (!mem_.counting) l.qkv = as_one(qkv), l.gate_up = as_one(gate_up);
        if (!m("ffn_down", E, F, l.down) || !n("attn_norm", E, l.attn_norm) ||
            !n("attn_q_norm", l.sh.hd, l.q_norm) || !n("attn_k_norm", l.sh.hd, l.k_norm) || !n("post_attention_norm", E, l.post_attn) ||
            !n("ffn_norm", E, l.ffn_norm) || !n("post_ffw_norm", E, l.post_ffw) || !f32(scalar_name(p, b), 1, l.scalar, err))
            return false;
        if (g_.moe()) {
            l.moe = n_moe_++;
            if (!n("post_ffw_norm_1", E, l.post_ffw1) || !n("post_ffw_norm_2", E, l.post_ffw2) || !n("pre_ffw_norm_2", E, l.pre_ffw2) ||
                !n("ffn_gate_inp", static_cast<int64_t>(g_.n_expert) * E, l.router))
                return false;
            // a GGUF keeps each expert's output scale apart; Basalt's own packs have it in the down rows' scale
            if (p.find(b + "ffn_down_exps.scale") != nullptr && !f32(b + "ffn_down_exps.scale", g_.n_expert, l.expert_scale, err)) return false;
        }
        layers_.push_back(l);
    }
    if (s_.last != g_.n_layers) return true;
    // the output matrix is the token table (tied): a second copy of it on the card, in its stored type
    return mem_.matrix(pack_, "token_embd.weight", g_.n_vocab, E, head_, err) && f32("output_norm.weight", E, output_norm_, err);
}

bool Stage::buffers(std::string& err) {
    const size_t R = static_cast<size_t>(s_.chunk), P = std::min(R, static_cast<size_t>(kPiece)), F = std::min(R, static_cast<size_t>(kFewRows));
    const size_t E = static_cast<size_t>(g_.n_embd), k = static_cast<size_t>(g_.n_used);
    const char* what = "the chunk's buffers";
    kv_positions_ = s_.context + basalt::oldgpu::kKvPast;
    bool window = false, full = false;
    size_t qd = 0, kd = 0;
    for (const Layer& l : layers_) {
        (l.sh.window > 0 ? window : full) = true;
        qd = std::max(qd, static_cast<size_t>(l.sh.n_head) * l.sh.hd), kd = std::max(kd, static_cast<size_t>(l.sh.n_kv) * l.sh.hd);
    }
    if (window && !rope(g_.hd_swa, g_.hd_swa / 2, g_.rope_base_swa, rope_window_, err)) return false;
    if (full && !rope(g_.hd_full, static_cast<int>(g_.partial_rotary * static_cast<float>(g_.hd_full) / 2.0f), g_.rope_base, rope_full_, err)) return false;
    const bool grows = n_moe_ > 0;   // the full layers' cells take the experts' last places as the conversation grows
    const int nchats = std::max(1, s_.chats);
    if (nchats > 1) {
        chats_.resize(static_cast<size_t>(nchats));
        for (auto& c : chats_) c = std::make_unique<Chat>();
        for (int c = 0; c < nchats; ++c) chats_[static_cast<size_t>(c)]->layers.resize(layers_.size());
    }
    const auto take_full = [&](Cells& kv, core::PooledKv* pool, const LayerShape& sh, size_t cell, bool first, std::string& e) {
        kv.cap = kv_positions_;
        for (void** c : {&kv.k, &kv.v}) {
            if (c == &kv.k && sh.one) continue;
            const uint64_t bytes = static_cast<uint64_t>(kv_positions_) * cell * 2;
            if (first) whole_kv_bytes_ += bytes;
            if (grows && mem_.counting) {
                const uint64_t at = (static_cast<uint64_t>(std::min(basalt::oldgpu::kKvStep, kv_positions_)) * cell * 2 + kPage - 1) / kPage * kPage;
                if (first) {
                    counted_kv_ += (bytes + kPage - 1) / kPage * kPage;
                    counted_kv_start_ += at;
                } else {
                    counted_kv_start_ += at;
                }
            } else if (grows) {
                if ((*c = pool->add(cell * 2, kv_positions_, e)) == nullptr) return false;
            } else {
                uint16_t* whole = nullptr;
                if (!mem_.take(whole, bytes / 2, "the KV cache", e)) return false;
                *c = whole;
            }
        }
        return true;
    };
    for (size_t idx = 0; idx < layers_.size(); ++idx) {
        Layer& l = layers_[idx];
        const size_t cell = static_cast<size_t>(l.sh.n_kv) * l.sh.hd;
        l.rope = l.sh.window > 0 ? rope_window_ : rope_full_;
        if (l.sh.window > 0) {
            const int64_t cap = l.sh.window + kRingPast;
            if (!mem_.cells(l.kv, cap, cell, err)) return false;
            ring_bytes_ += 4 * static_cast<uint64_t>(cap) * cell;
            for (int c = 1; c < nchats; ++c)
                if (!mem_.cells(chats_[static_cast<size_t>(c)]->layers[idx], cap, cell, err)) return false;
            continue;
        }
        if (!take_full(l.kv, &kv_, l.sh, cell, true, err)) return false;
        for (int c = 1; c < nchats; ++c)
            if (!take_full(chats_[static_cast<size_t>(c)]->layers[idx], &chats_[static_cast<size_t>(c)]->kv, l.sh, cell, false, err)) return false;
    }
    bool any_kv = !kv_.empty();
    for (int c = 1; c < nchats; ++c) any_kv = any_kv || !chats_[static_cast<size_t>(c)]->kv.empty();
    if (any_kv) {
        kv_pool_.pool.set_budget(UINT64_MAX);
        std::string none;
        bool refused = false;
        (void) kv_pool_.open_reservoir(none);   // without virtual memory the caches are whole from the start
        const int64_t start = std::min(basalt::oldgpu::kKvStep, kv_positions_);
        for (int c = 1; c < nchats; ++c) {
            core::PooledKv& kv = chats_[static_cast<size_t>(c)]->kv;
            if (!kv.empty() && !kv.back(start, kv_pool_, stream_, refused, err)) return false;
        }
        if (!kv_.empty() && !kv_.back(start, kv_pool_, stream_, refused, err)) return false;
    }
    if (!(mem_.take(q_, P * qd, what, err) && mem_.take(qp_, P * qd, what, err) && mem_.take(k_, P * kd, what, err) && mem_.take(v_, P * kd, what, err) &&
          mem_.take(gate_, P * static_cast<size_t>(g_.n_ff), what, err) && mem_.take(up_, P * static_cast<size_t>(g_.n_ff), what, err) &&
          mem_.take(one_, std::max(qd + 2 * kd, 2 * static_cast<size_t>(g_.n_ff)), what, err) && mem_.take(scratch_, kScratch / 4, what, err)))
        return false;
    if (head_.w != nullptr || (mem_.counting && s_.last == g_.n_layers)) {
        const size_t listed = static_cast<size_t>(basalt::oldgpu::top_room(basalt::oldgpu::kMostTop));
        const size_t logit_rows = static_cast<size_t>(std::max(s_.window, std::max(1, s_.chats)));
        if (!mem_.take(logits_, logit_rows * static_cast<size_t>(g_.n_vocab), "the logits", err) || !mem_.take_host(logits_h_, static_cast<size_t>(g_.n_vocab), err) ||
            !mem_.take(list_.scratch, static_cast<size_t>(basalt::oldgpu::kTopScratch), "the logits", err) || !mem_.take(list_.card, listed, "the logits", err) ||
            !mem_.take_host(list_.host, listed, err))
            return false;
    }
    mem_.room.rows = static_cast<int>(P);
    if (s_.first == 0 && !mem_.take_host(emb_h_, R * E, err)) return false;
    if (n_moe_ == 0) return true;
    const size_t H = s_.helper >= 0 ? R : F;   // rows whose experts may run off the main card
    return mem_.take_host(ids_h_, R * k, err) && mem_.take_host(off_h_, R * k, err) && mem_.take_host(h_h_, H * E, err) && mem_.take_host(pairs_h_, H * k * E, err);
}

Stage::ChunkRows Stage::chunk_rows(uint8_t* at, int rows) const {
    const size_t R = static_cast<size_t>(rows), E = static_cast<size_t>(g_.n_embd), k = static_cast<size_t>(g_.n_used);
    ChunkRows c;
    c.rows = rows;
    basalt::oldgpu::ChunkBuffers part(at);
    part(c.x, R * E), part(c.in, R * E), part(c.y, R * E);
    if (g_.moe()) {
        part(c.expert_in, R * E), part(c.routed, R * E), part(c.weights, R * k), part(c.pairs, R * k * E);
        part(c.rlog, R * static_cast<size_t>(g_.n_expert)), part(c.ids, R * k);
    }
    c.bytes = part.bytes();
    return c;
}

void Stage::use_rows(const ChunkRows& c) {
    x_ = c.x, in_ = c.in, y_ = c.y, expert_in_ = c.expert_in, routed_ = c.routed, weights_ = c.weights, pairs_ = c.pairs, rlog_ = c.rlog, ids_ = c.ids;
    rows_ = c.rows;
}

bool Stage::ready(int rows, std::string& err) {
    if (!lends_ || (rows > kPiece) == (rows_ > kPiece)) return true;
    if (!drain(err) || !experts_.ready(rows, chunk_rows(nullptr, s_.chunk).bytes, err)) return false;
    use_rows(rows > kPiece ? chunk_rows(experts_.lent(), s_.chunk) : chunk_rows(own_rows_, kPiece));
    return true;
}

bool Stage::experts_setup(RoutedExperts::Setup& e, std::string& err) {
    if (n_moe_ > 0) {
        basalt::oldgpu::ExpertShape shape;
        shape.n_in = g_.n_embd, shape.n_ff = g_.n_ff_exp, shape.n_expert = g_.n_expert, shape.n_used = g_.n_used, shape.gated = true;
        for (int i = s_.first; i < s_.last; ++i) {
            const ExpertLayer& p = s_.pack->experts[static_cast<size_t>(i)];
            if (!basalt::oldgpu::add_expert_layer(shape, i, p.gu_type, p.d_type, p.offset, p.blob_bytes, err)) return false;
        }
        basalt::oldgpu::ExpertActivation act;
        act.gelu = true;
        expert_model_ = std::make_unique<basalt::oldgpu::RowExperts>(std::move(shape), act, "gemma4", s_.half_cores);
    }
    e.model = expert_model_.get();
    e.blobs = s_.file != nullptr ? s_.file + s_.pack->experts_range.offset : nullptr;
    e.file = s_.pack->experts_range;
    e.all_layers = s_.last == g_.n_layers;   // the stage behind a cut opens after the one before it
    e.divided = s_.first > 0 || !e.all_layers;
    e.log = "basalt gemma4";
    e.max_rows = s_.chunk;
    e.ring = s_.ring;
    e.later_bytes = ring_bytes_ * static_cast<uint64_t>(std::max(1, s_.chats));   // the server's own copy of the rings, which a checkpoint leaves by
    e.rounds = s_.least_cc >= prefill::mmq::kLeastCc;
    e.full_chunks = s_.context > s_.chunk;
    e.device = s_.device;
    e.helper = s_.helper;
    e.stream = stream_;
    e.cpu_share = s_.cpu_share;
    for (const auto& [layer, expert] : s_.ranked)
        if (layer >= s_.first && layer < s_.last) e.ranked.emplace_back(layer - s_.first, expert);
    lends_ = n_moe_ > 0 && s_.chunk > kPiece;
    if (lends_) e.own_rows = kPiece, e.lent_bytes = chunk_rows(nullptr, s_.chunk).bytes;
    return true;
}

bool Stage::count(const Setup& s, std::string& err) {
    mem_.counting = true;
    s_ = s, g_ = s.pack->geo, pack_ = tensors(*s.pack, s.file);
    return load(err);
}

bool Stage::need(const Setup& s, Need& n, std::string& err) {
    Stage t;
    if (!t.count(s, err)) return false;
    n.weights = t.mem_.counted();
    if (!t.buffers(err)) return false;
    RoutedExperts::Setup e;
    if (!t.experts_setup(e, err)) return false;
    const uint64_t chats = static_cast<uint64_t>(std::max(1, s.chats));
    const uint64_t rings = t.ring_bytes_ * chats, whole = (t.n_moe_ > 0 ? 0 : t.whole_kv_bytes_ * chats);   // what take() counted of the K/V
    n.kv = rings + whole + t.counted_kv_;
    n.kv_start = rings + whole + t.counted_kv_start_;
    n.kv_token = t.kv_positions_ > 0 ? t.whole_kv_bytes_ / static_cast<uint64_t>(t.kv_positions_) * (t.n_moe_ > 0 ? 1 : chats) : 0;
    n.buffers = t.mem_.counted() - n.weights - rings - whole + t.mem_.room.bytes() + t.chunk_rows(nullptr, t.lends_ ? kPiece : s.chunk).bytes +
                2 * backend::WeightMemory::kBlock + RoutedExperts::bytes(e, 0);
    n.later = e.later_bytes;
    n.experts = static_cast<int64_t>(e.ranked.size());
    for (const auto& [layer, expert] : e.ranked) n.expert_bytes += t.expert_model_->shape().layers[static_cast<size_t>(layer)].bytes;
    return true;
}

bool Stage::residents(const Setup& s, uint64_t left, uint64_t helper_free, Residents& r, std::string& err) {
    Stage t;
    RoutedExperts::Setup e;
    r = {};
    // buffers() counts the rings, which experts_setup() hands the tier as what the server takes later
    if (!t.count(s, err) || !t.buffers(err) || !t.experts_setup(e, err)) return false;
    if (t.n_moe_ == 0) return true;
    const auto room = [](uint64_t bytes) { return static_cast<int64_t>(bytes > core::ExpertCache::kReadPast ? bytes - core::ExpertCache::kReadPast : 0); };
    RoutedExperts::places(e, 0, room(left), r.n, r.bytes);
    if (s.helper < 0) return true;
    r.helper_fixed = RoutedExperts::bytes(e, 1);
    const uint64_t taken = r.helper_fixed + s.keep_free;
    RoutedExperts::places(e, r.n, room(helper_free > taken ? helper_free - taken : 0), r.helper_n, r.helper_bytes);
    return true;
}

bool Stage::open(const Setup& s, std::string& err) {
    s_ = s;
    g_ = s.pack->geo, pack_ = tensors(*s.pack, s.file);
    mem_.device = s.device, mem_.room.half_cores = s.half_cores;
    const core::OnDevice on(s.device);
    if (!good(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "a stream", err) || (s.side_queues && !good(side_.open(), "the side queues", err)) ||
        !good(cudaEventCreateWithFlags(&routed_ev_, cudaEventDisableTiming), "an event", err) || !load(err) || !buffers(err))
        return false;
    mem_.room.codes = mem_.room.codes && s.least_cc >= prefill::mmq::kLeastCc;   // the weakest card decides for all
    cores_ = s.half_cores;
    for (const Layer& l : layers_) {
        basalt::oldgpu::gqa::Cores c;
        const char* why = nullptr;
        c.sh.n_head = l.sh.n_head, c.sh.n_kv = l.sh.n_kv, c.sh.hd = l.sh.hd, c.sh.rot = l.sh.rot, c.sh.window = l.sh.window, c.kv = l.kv;
        c.k_weight = l.k_norm, c.rope = l.rope;
        if (cores_ && !basalt::oldgpu::gqa::cores_can(c, why)) {   // never silently: FP32 attention reads a long prompt several times slower
            basalt::log::warn("basalt gemma4", "card %d: the attention stays FP32 though the card has tensor cores: %s", s.device, why);
            cores_ = false;
        }
    }
    if (!dense_.open(mem_.room, err)) return false;
    for (Layer& l : layers_)
        for (Matrix* m : {&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down})
            if (m->w != nullptr) dense_.load(*m);
    if (head_.w != nullptr) dense_.load(head_);
    RoutedExperts::Setup e;
    if (!experts_setup(e, err)) return false;
    if (!kv_.empty()) e.kv = &kv_, e.kv_pool = &kv_pool_, e.kv_positions = kv_positions_;
    for (size_t c = 1; c < chats_.size(); ++c)
        if (!chats_[c]->kv.empty()) e.more_kv.push_back(&chats_[c]->kv);
    const int own = lends_ ? kPiece : s_.chunk;
    if (!mem_.take(own_rows_, chunk_rows(nullptr, own).bytes, "the chunk's buffers", err)) return false;
    use_rows(chunk_rows(own_rows_, own));
    return experts_.open(e, err) && reset(err) && experts_.fill(s.keep_free, err) && experts_.hold(err);
}

bool Stage::reset(std::string& err) {
    const core::OnDevice on(s_.device);
    decoded_ = logit_rows_ = 0, fused_row_ = -1;
    std::vector<core::DeviceRegion> r;
    running_state(r);
    for (const core::DeviceRegion& x : r)
        if (!good(cudaMemsetAsync(x.dev, 0, x.bytes, stream_), "clearing the state", err)) return false;
    return true;
}

void Stage::running_state(std::vector<core::DeviceRegion>& r) const {
    for (const Layer& l : layers_) {
        if (l.sh.window == 0) continue;
        const size_t bytes = static_cast<size_t>(l.kv.cap) * static_cast<size_t>(l.sh.n_kv) * static_cast<size_t>(l.sh.hd) * 2;
        r.push_back({l.kv.k, bytes}), r.push_back({l.kv.v, bytes});
    }
}

std::vector<Stage::FullCells> Stage::full_cells() const {
    std::vector<FullCells> all;
    for (const Layer& l : layers_)
        if (l.sh.window == 0) all.push_back({l.kv.k, l.kv.v, l.sh.n_kv, l.sh.hd});
    return all;
}

bool Stage::hold_kv(int64_t positions, bool give_back, bool& refused, std::string& err) {
    const core::OnDevice on(s_.device);
    core::PooledKv* kv = cur_kv();
    if (experts_.hold_kv(positions, give_back, refused, err, kv->empty() ? nullptr : kv)) return true;
    if (refused) err = "the K/V could not grow to " + std::to_string(positions) + " tokens on CUDA" + std::to_string(s_.device) + ": " + err;
    return false;
}

void Stage::select(int chat) {
    if (chat == chat_ || chats_.empty()) return;
    Chat& from = *chats_[static_cast<size_t>(chat_)];
    Chat& to = *chats_[static_cast<size_t>(chat)];
    from.decoded = decoded_, from.logit_first = logit_first_, from.logit_rows = logit_rows_, from.fused_row = fused_row_;
    if (from.layers.size() != layers_.size()) from.layers.resize(layers_.size());
    for (size_t i = 0; i < layers_.size(); ++i) from.layers[i] = layers_[i].kv;
    decoded_ = to.decoded, logit_first_ = to.logit_first, logit_rows_ = to.logit_rows, fused_row_ = to.fused_row;
    for (size_t i = 0; i < layers_.size(); ++i) layers_[i].kv = to.layers[i];
    chat_ = chat;
}

basalt::oldgpu::gqa::Cells& Stage::cells_for(int slot, size_t layer_index) {
    if (slot == chat_) return layers_[layer_index].kv;
    return chats_[static_cast<size_t>(slot)]->layers[layer_index];
}

bool Stage::copy_cells(void* to, const void* from, size_t bytes, bool to_host) const { return basalt::oldgpu::copy_cells(s_.device, stream_, to, from, bytes, to_host); }

// ---- the forward --------------------------------------------------------------------------------------------------------

bool Stage::embed(const int32_t* tokens, int rows, int64_t, std::string& err) {
    const core::OnDevice on(s_.device);
    if (!drain(err)) return false;   // the last chunk may still read emb_h_
    const size_t E = static_cast<size_t>(g_.n_embd);
    for (int r = 0; r < rows; ++r) {
        if (tokens[r] < 0 || tokens[r] >= g_.n_vocab) return err = "token " + std::to_string(tokens[r]) + " is outside the vocabulary", false;
        table_.row(tokens[r], g_.embed_scale, emb_h_ + static_cast<size_t>(r) * E);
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

bool Stage::attention(const Layer& l, int rows, int64_t pos0, bool cores, std::string& err) {
    const LayerShape& sh = l.sh;
    const size_t E = static_cast<size_t>(g_.n_embd), qd = static_cast<size_t>(sh.n_head) * sh.hd, kd = static_cast<size_t>(sh.n_kv) * sh.hd;
    // Where every card of the run has FP16 tensor cores (a run's cards round alike) the attention runs on them: a long
    // prompt's rows share one pass over their keys, rounded once; every other row takes two FP16 terms, within FP32's
    // error of the FP32 kernel, which is every row's on a GTX card.
    const bool one_pass = cores && cores_;
    for (int r0 = 0; r0 < rows; r0 += kPiece) {
        const int n = std::min(kPiece, rows - r0);
        const float* x = in_ + static_cast<size_t>(r0) * E;
        // a single row in FP32: one launch for q, k and v, each output the sum its own matrix gives
        const bool one = rows == 1 && !cores && l.qkv.w != nullptr;
        float *q = one ? one_ : q_, *k = one ? one_ + qd : k_, *v = one ? one_ + qd + kd : v_;
        if (one ? !dense_.run(stream_, l.qkv, x, one_, 1, false, err)
                : !dense_.run(stream_, l.q, x, q_, n, cores, err) || !dense_.run(stream_, l.k, x, k_, n, cores, err, true) ||
                      (!sh.one && !dense_.run(stream_, l.v, x, v_, n, cores, err, true)))
            return false;
        for (int at = 0; at < n;) {
            Attend a;
            a.pos0 = pos0 + r0 + at, a.k_norm = l.k_norm, a.rope = l.rope, a.sh = sh, a.kv = l.kv;
            // as many rows as the scratch holds of their parts; a window layer's ring holds kRingPast rows beyond the window
            int group = std::min(n - at, sh.window > 0 ? kRingPast : n);
            a.q = qp_ + static_cast<size_t>(at) * qd;
            basalt::oldgpu::gqa::Cores c;
            c.q = a.q, c.pos0 = a.pos0, c.k_weight = a.k_norm, c.rope = a.rope, c.kv = a.kv;
            c.sh.n_head = sh.n_head, c.sh.n_kv = sh.n_kv, c.sh.hd = sh.hd, c.sh.rot = sh.rot, c.sh.window = sh.window;
            if (!one_pass) {   // one pass has no scratch
                const size_t a_row = cores_ ? basalt::oldgpu::gqa::cores_scratch_floats(c, 1) : attend_scratch_floats(1, sh.n_head, sh.hd, attend_parts(a, group));
                group = static_cast<int>(std::clamp<size_t>(kScratch / 4 / a_row, 1, static_cast<size_t>(group)));
            }
            Prepare p;
            p.q = q + static_cast<size_t>(at) * qd, p.k = k + static_cast<size_t>(at) * kd, p.v = v + static_cast<size_t>(at) * kd;
            p.q_norm = l.q_norm, p.k_norm = l.k_norm, p.eps = g_.rms_eps, p.pos0 = a.pos0, p.rope = l.rope, p.sh = sh, p.kv = l.kv;
            p.q_out = qp_ + static_cast<size_t>(at) * qd;
            prepare(p, group, stream_);
            a.out = q + static_cast<size_t>(at) * qd;   // over the projection's rows, which prepare() has read
            c.out = a.out;
            if (one_pass) basalt::oldgpu::gqa::attend_on_cores(c, group, !s_.prompt_once, stream_);
            else if (cores_) basalt::oldgpu::gqa::attend_few_on_cores(c, group, scratch_, stream_);
            else attend(a, group, scratch_, stream_);
            at += group;
        }
        if (!dense_.run(stream_, l.o, q, y_ + static_cast<size_t>(r0) * E, n, cores, err)) return false;
    }
    return true;
}

bool Stage::attention_slots(const Layer& l, size_t layer_index, int rows, const int* slots, const int64_t* positions, std::string& err) {
    const LayerShape& sh = l.sh;
    const size_t qd = static_cast<size_t>(sh.n_head) * sh.hd, kd = static_cast<size_t>(sh.n_kv) * sh.hd;
    if (!dense_.run(stream_, l.q, in_, q_, rows, false, err) || !dense_.run(stream_, l.k, in_, k_, rows, false, err, true) ||
        (!sh.one && !dense_.run(stream_, l.v, in_, v_, rows, false, err, true)))
        return false;
    for (int r = 0; r < rows; ++r) {
        Cells kv = cells_for(slots[r], layer_index);
        Attend a;
        a.pos0 = positions[r], a.k_norm = l.k_norm, a.rope = l.rope, a.sh = sh, a.kv = kv;
        a.q = qp_ + static_cast<size_t>(r) * qd;
        basalt::oldgpu::gqa::Cores c;
        c.q = a.q, c.pos0 = a.pos0, c.k_weight = a.k_norm, c.rope = a.rope, c.kv = kv;
        c.sh.n_head = sh.n_head, c.sh.n_kv = sh.n_kv, c.sh.hd = sh.hd, c.sh.rot = sh.rot, c.sh.window = sh.window;
        Prepare p;
        p.q = q_ + static_cast<size_t>(r) * qd, p.k = k_ + static_cast<size_t>(r) * kd, p.v = v_ + static_cast<size_t>(r) * kd;
        p.q_norm = l.q_norm, p.k_norm = l.k_norm, p.eps = g_.rms_eps, p.pos0 = a.pos0, p.rope = l.rope, p.sh = sh, p.kv = kv;
        p.q_out = qp_ + static_cast<size_t>(r) * qd;
        prepare(p, 1, stream_);
        a.out = q_ + static_cast<size_t>(r) * qd;
        c.out = a.out;
        if (cores_) basalt::oldgpu::gqa::attend_few_on_cores(c, 1, scratch_, stream_);
        else attend(a, 1, scratch_, stream_);
    }
    return dense_.run(stream_, l.o, q_, y_, rows, false, err);
}

bool Stage::mlp(const Layer& l, int rows, bool cores, cudaStream_t s, std::string& err) {
    const size_t E = static_cast<size_t>(g_.n_embd);
    for (int r0 = 0; r0 < rows; r0 += kPiece) {
        const int n = std::min(kPiece, rows - r0);
        const float* x = in_ + static_cast<size_t>(r0) * E;
        const bool one = rows == 1 && !cores && l.gate_up.w != nullptr;   // as q, k and v of the attention
        float *gate = one ? one_ : gate_, *up = one ? one_ + g_.n_ff : up_;
        if (one ? !dense_.run(s, l.gate_up, x, one_, 1, false, err)
                : !dense_.run(s, l.gate, x, gate_, n, cores, err) || !dense_.run(s, l.up, x, up_, n, cores, err, true))
            return false;
        gelu_mul(gate, up, static_cast<int64_t>(n) * g_.n_ff, gate, s);
        if (!dense_.run(s, l.down, gate, y_ + static_cast<size_t>(r0) * E, n, cores, err)) return false;
    }
    return true;
}

bool Stage::route(const Layer& l, int rows, bool cores, std::string& err) {
    const size_t R = static_cast<size_t>(rows), E = static_cast<size_t>(g_.n_embd), k = static_cast<size_t>(g_.n_used);
    // routed_ holds the router's input until the experts' sum is written there
    router_logits(l.router, routed_, rows, g_.n_expert, g_.n_embd, rlog_, stream_);
    basalt::oldgpu::RouteRule rule;
    rule.gate = basalt::oldgpu::RouteRule::Gate::softmax, rule.n_expert = g_.n_expert, rule.k = g_.n_used, rule.expert_scale = l.expert_scale;
    basalt::oldgpu::route_rows(rule, rlog_, rows, ids_, weights_, stream_);
    const bool off_card = s_.helper >= 0 || !cores;   // a long read's experts all run on the cards
    return good(cudaMemcpyAsync(ids_h_, ids_, R * k * 4, cudaMemcpyDeviceToHost, stream_), "the routes", err) &&
           (!off_card || good(cudaMemcpyAsync(h_h_, expert_in_, R * E * 4, cudaMemcpyDeviceToHost, stream_), "the routes", err)) &&
           good(cudaEventRecord(routed_ev_, stream_), "the routes", err);
}

bool Stage::run_experts(const Layer& l, int rows, Rows how, std::string& err) {
    cudaError_t e;
    for (core::SpinWait wait; (e = cudaEventQuery(routed_ev_)) == cudaErrorNotReady;) wait();
    if (!good(e, "the routes", err)) return false;
    RoutedExperts::Call c;
    c.layer = l.moe, c.rows = rows, c.prompt = how != Rows::decoded, c.rounded = how == Rows::long_prompt;
    c.ids = ids_h_, c.x = expert_in_, c.host_x = h_h_, c.out = pairs_, c.host_out = pairs_h_, c.off = off_h_;
    if (!experts_.run(c, err)) return false;
    // every block of the sum asks where its row's pairs are: for many rows that is asked on the card, where no block waits for the link
    const bool many = rows > kFewRows;
    uint8_t* off = reinterpret_cast<uint8_t*>(ids_);   // the routes are on the host by now
    if (many) basalt::oldgpu::fetch(off_h_, off, (static_cast<size_t>(rows) * g_.n_used + 3) / 4 * 4, stream_);
    basalt::oldgpu::combine_pairs(pairs_, pairs_h_, many ? off : off_h_, weights_, rows, g_.n_used, g_.n_embd, routed_, stream_);
    return true;
}

bool Stage::forward(int rows, int64_t pos0, Rows how, std::string& err) {
    return forward_impl(rows, pos0, nullptr, nullptr, how, err);
}

bool Stage::forward_slots(int rows, const int* slots, const int64_t* positions, std::string& err) try {
    if (rows < 1 || rows > rows_) return err = "rows outside the stage's chunk", false;
    if (chats_.empty()) return err = "this runtime has one conversation", false;
    for (int r = 0; r < rows; ++r) {
        if (slots[r] < 0 || slots[r] >= static_cast<int>(chats_.size())) return err = "no such conversation", false;
        if (positions[r] < 0 || positions[r] + 1 > s_.context) return err = "a feed outside the context", false;
    }
    return forward_impl(rows, 0, slots, positions, Rows::decoded, err);
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Stage::forward_impl(int rows, int64_t pos0, const int* slots, const int64_t* positions, Rows how, std::string& err) try {
    const core::OnDevice on(s_.device);
    if (rows < 1 || rows > rows_ || (slots == nullptr && pos0 + rows > s_.context)) return err = "rows outside the stage's chunk or context", false;
    const bool prompt = how != Rows::decoded, cores = how == Rows::long_prompt;
    if (!cores && rows > kFewRows) return err = "more rows than are computed one by one", false;
    if (slots == nullptr && !prompt && rows > s_.window) return err = "more decoded rows than the window holds", false;
    if (!drain(err) || !experts_.begin(prompt, cores, err)) return false;
    decoded_ = prompt ? 0 : rows, logit_rows_ = 0, fused_row_ = -1;
    for (auto& c : chats_)
        if (c) c->fused_row = -1;
    const auto ahead = [&](int moe) { return !prompt || moe >= n_moe_ || experts_.read_ahead(moe, rows, err); };
    if (!ahead(0)) return false;
    norm_rows(x_, layers_.front().attn_norm, rows, g_.n_embd, g_.rms_eps, in_, stream_);
    for (size_t i = 0; i < layers_.size(); ++i) {
        const Layer& l = layers_[i];
        if (slots == nullptr) {
            if (!attention(l, rows, pos0, cores, err)) return false;
        } else {
            if (!attention_slots(l, i, rows, slots, positions, err)) return false;
        }
        AfterAttention a;
        a.x = x_, a.y = y_, a.w_post = l.post_attn, a.ffn_norm = l.ffn_norm, a.mlp_in = in_, a.eps = g_.rms_eps;
        if (l.moe >= 0) a.pre_ffw2 = l.pre_ffw2, a.router_in = routed_, a.expert_in = expert_in_;
        after_attention(a, rows, g_.n_embd, stream_);
        // The router and the dense MLP read the same x. The routes go to the host first, and the MLP's three products are
        // queued behind them: the card computes them while the host divides the experts and the CPU and the link start on
        // those the card lacks. With beside() they are in a queue of their own, and the card computes them while it routes
        // and runs its experts too: a few rows' launches are short of blocks, and one queue has them wait for each other.
        const bool beside = l.moe >= 0 && !cores && (rows == 1 ? beside_one_ : beside_few_);
        if (beside && !good(side_.fork(stream_, 1), "the side queue", err)) return false;
        if (l.moe >= 0 && !route(l, rows, cores, err)) return false;
        if (!mlp(l, rows, cores, beside ? side_[0] : stream_, err)) return false;
        if (l.moe >= 0 && !run_experts(l, rows, how, err)) return false;
        if (beside && !good(side_.join(stream_, 0), "the side queue", err)) return false;
        FfnEnd f;
        f.x = x_, f.mlp = y_, f.n_post = l.post_ffw, f.scalar = l.scalar, f.eps = g_.rms_eps;
        if (l.moe >= 0) f.routed = routed_, f.n1 = l.post_ffw1, f.n2 = l.post_ffw2;
        // the next layer's attention input, or the head's; a stage that ends before the model leaves it to the next stage
        f.next_w = i + 1 < layers_.size() ? layers_[i + 1].attn_norm : output_norm_;
        f.next = f.next_w != nullptr ? in_ : nullptr;
        ffn_end(f, rows, g_.n_embd, stream_);
        if (prompt && !stop_.go_on(stream_, err)) return false;   // before the next experts are sent
        if (l.moe >= 0 && !ahead(l.moe + 1)) return false;
    }
    experts_.end(rows);
    return good(cudaGetLastError(), "the forward", err);
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Stage::keep(int kept, std::string& err) {
    if (kept < 1 || kept > decoded_) return err = "rows to keep that the last forward did not decode", false;
    // Nothing moves: a dropped row's cells in the full layers lie past the kept position and are written again before
    // they are read, and a ring keeps every cell a kept row reads (kRingPast).
    static_assert(kRingPast >= basalt::models::gemma4::kRows, "a decode window fits in what a ring keeps beyond its window");
    decoded_ = kept;
    return true;
}

/// Starts the output head over a row of the last forward, or over a decoded window's rows, which share one read of the
/// matrix: logits = cap * tanh(W rms(x) / cap).
bool Stage::fused_head(int rows, std::string& err) {
    if (head_.w == nullptr) return err = "the logits of a stage without the last layers", false;
    if (rows < 1 || rows > std::max(s_.window, std::max(1, s_.chats))) return err = "head rows outside its buffer", false;
    if (!dense_.run(stream_, head_, in_, logits_, rows, false, err)) return false;
    softcap_values(logits_, static_cast<int64_t>(rows) * g_.n_vocab, g_.softcap, stream_);
    logit_first_ = 0, logit_rows_ = rows;
    return true;
}

void Stage::record_fused(int slot, int row, bool has_head) {
    const int first = 0, rows = has_head ? 1 : 0, fused = has_head ? row : -1;
    if (slot == chat_) {
        decoded_ = 1, logit_first_ = first, logit_rows_ = rows, fused_row_ = fused;
        return;
    }
    Chat& c = *chats_[static_cast<size_t>(slot)];
    c.decoded = 1, c.logit_first = first, c.logit_rows = rows, c.fused_row = fused;
}

bool Stage::head(int row, std::string& err) {
    if (head_.w == nullptr) return err = "the logits of a stage without the last layers", false;
    if (fused_row_ >= 0) {
        if (row != 0) return err = "logits of a row that was not fed", false;
        return true;
    }
    const int rows = decoded_ > 1 ? decoded_ : 1, first = decoded_ > 1 ? 0 : row;
    if (logit_first_ == first && logit_rows_ >= rows) return true;   // keep() left the first rows of a window
    if (!dense_.run(stream_, head_, in_ + static_cast<size_t>(first) * static_cast<size_t>(g_.n_embd), logits_, rows, false, err)) return false;
    softcap_values(logits_, static_cast<int64_t>(rows) * g_.n_vocab, g_.softcap, stream_);
    logit_first_ = first, logit_rows_ = rows;
    return true;
}

bool Stage::logits(int row, HeadPart*, float* host, std::string& err) try {
    const core::OnDevice on(s_.device);
    if (!head(row, err)) return false;
    const size_t V = static_cast<size_t>(g_.n_vocab);
    const size_t at = static_cast<size_t>(fused_row_ >= 0 ? fused_row_ : row - logit_first_);
    if (!good(cudaMemcpyAsync(logits_h_, logits_ + at * V, V * 4, cudaMemcpyDeviceToHost, stream_), "the logits", err) || !drain(err)) return false;
    std::memcpy(host, logits_h_, V * 4);
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Stage::shortlist(int row, HeadPart*, int n, float temperature, model::ShortList& out, std::string& err) try {
    out = {};
    if (n > basalt::oldgpu::most_top(g_.n_vocab)) return true;
    const core::OnDevice on(s_.device);
    if (!head(row, err)) return false;
    const size_t at = static_cast<size_t>(fused_row_ >= 0 ? fused_row_ : row - logit_first_);
    const float* mine = logits_ + at * static_cast<size_t>(g_.n_vocab);
    if (!good(list_.queue(mine, g_.n_vocab, n, temperature, stream_), "the highest logits", err) || !drain(err)) return false;
    if (!basalt::oldgpu::add_listed(list_.host, n, 0, out)) out = {};
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

}  // namespace basalt::models::gemma4::oldgpu
