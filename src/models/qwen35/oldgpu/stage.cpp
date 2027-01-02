// src/models/qwen35/oldgpu/stage.cpp - see stage.hpp.
#include "models/qwen35/oldgpu/stage.hpp"

#include "backend/common/weight_memory.hpp"
#include "basalt/core/on_device.hpp"
#include "oldgpu/blocks.hpp"
#include "oldgpu/pack_form.hpp"
#include "oldgpu/rows.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>

namespace basalt::models::qwen35::oldgpu {
namespace {

namespace gdn = basalt::oldgpu::gdn;
namespace attention_ops = basalt::oldgpu::attention;
using basalt::oldgpu::add, basalt::oldgpu::add_norm, basalt::oldgpu::matrix_bytes, basalt::oldgpu::matrix_tail;

constexpr uint32_t kF32 = 0;

bool good(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

}  // namespace

Stage::~Stage() {
    experts_.close();   // its cards still use the stream and the buffers below
    if (stream_ == nullptr) return;
    const core::OnDevice on(s_.device);
    cudaStreamSynchronize(stream_);
    cudaFree(arena_);
    for (void* p : owned_host_) cudaFreeHost(p);
    if (routed_ev_ != nullptr) cudaEventDestroy(routed_ev_);
    cudaStreamDestroy(stream_);
}

// ---- weights ----------------------------------------------------------------------------------------------------------

bool Stage::floats(const std::string& name, int64_t n, const float*& out, std::string& err) {
    const TensorInfo* t = s_.pack->find(name);
    if (t == nullptr || t->type != kF32 || t->elements() != static_cast<uint64_t>(n))
        return err = name + (t == nullptr ? " is missing" : " is not F32[" + std::to_string(n) + "]"), false;
    float* d = nullptr;
    if (!room(d, static_cast<size_t>(n), name.c_str(), err)) return false;
    out = d;
    return counting_ || good(cudaMemcpy(d, s_.pack->file->tensor_data(*t), static_cast<size_t>(n) * 4, cudaMemcpyHostToDevice), name.c_str(), err);
}

/// The FP32 scale of every row of `names`' matrices in a newer card's form, one matrix below another: the pack has one
/// beside each matrix, or one a row.
bool Stage::row_scales(std::initializer_list<std::string> names, std::vector<float>& out, std::string& err) {
    for (const std::string& matrix : names) {
        const std::string name = matrix.substr(0, matrix.rfind('.')) + ".scale";
        const TensorInfo *t = s_.pack->find(name), *m = s_.pack->find(matrix);
        if (t == nullptr || t->type != kF32 || m == nullptr || m->shape.size() != 2 || (t->elements() != 1 && t->elements() != m->shape[1]))
            return err = name + " is missing, or not F32 with one value or one a row", false;
        const float* v = reinterpret_cast<const float*>(s_.pack->file->tensor_data(*t));
        for (uint64_t r = 0; r < m->shape[1]; ++r) out.push_back(v[t->elements() == 1 ? 0 : r]);
    }
    return true;
}

/// `out`'s scale from row_scales: one where the rows agree, else one a row on the card.
bool Stage::scales(std::initializer_list<std::string> names, Matrix& out, std::string& err) {
    std::vector<float> v;
    if (!row_scales(names, v, err)) return false;
    if (std::all_of(v.begin(), v.end(), [&](float x) { return x == v[0]; })) return out.scale = v[0], true;
    float* d = nullptr;
    if (!room(d, v.size(), names.begin()->c_str(), err)) return false;
    out.scales = d;
    return counting_ || good(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice), names.begin()->c_str(), err);
}

bool Stage::matrix(std::initializer_list<std::string> names, int64_t n_out, int64_t n_in, Matrix& out, std::string& err, bool card) {
    const TensorInfo* first = s_.pack->find(*names.begin());
    const int stored = first == nullptr ? -1 : static_cast<int>(first->type);   // which may be a form that becomes blocks first
    const int64_t rows = n_out / static_cast<int64_t>(names.size());
    out.type = basalt::oldgpu::block_type(stored);
    out.n_out = static_cast<int>(n_out), out.n_in = static_cast<int>(n_in);
    out.tail = matrix_tail(out.type, n_in);
    const uint64_t part = basalt::oldgpu::has_blocks(stored, rows, n_in) ? matrix_bytes(out.type, rows, n_in) : 0;
    for (const std::string& name : names) {
        const TensorInfo* t = s_.pack->find(name);
        if (t == nullptr) return err = name + " is missing", false;
        if (t->type != first->type || t->shape.size() != 2 || static_cast<int64_t>(t->shape[0]) != n_in ||
            static_cast<int64_t>(t->shape[1] * names.size()) != n_out || part == 0)
            return err = name + " of type " + t->type_name() + " is no matrix this card's products take", false;
    }
    if (stored != out.type && !scales(names, out, err)) return false;
    dense_room_.need(out.type, out.n_in);
    const uint8_t* host = s_.pack->file->tensor_data(*first);
    uint8_t* d = nullptr;
    if (card && !room(d, part * names.size() + out.tail, names.begin()->c_str(), err)) return false;
    out.w = card ? d : host;
    if (counting_) return true;
    std::vector<uint8_t> made;
    if (names.size() > 1 || stored != out.type) {
        made.resize(part * names.size());
        uint8_t* to = made.data();
        for (const std::string& name : names) basalt::oldgpu::to_blocks(stored, s_.pack->file->tensor_data(*s_.pack->find(name)), rows, n_in, 0, rows, to), to += part;
        host = made.data();
    }
    if (!basalt::oldgpu::find_top(host, out)) return err = *names.begin() + ": its scales span more than the FP16 products hold", false;
    if (!card) {
        if (!made.empty()) made_.push_back(std::move(made)), out.w = made_.back().data();
        return true;
    }
    return good(cudaMemcpy(d, host, part * names.size(), cudaMemcpyHostToDevice), names.begin()->c_str(), err) &&
           (out.tail == 0 || good(cudaMemset(d + part * names.size(), 0, out.tail), names.begin()->c_str(), err));
}

bool Stage::as_one(std::initializer_list<std::string> names, std::initializer_list<const Matrix*> parts, Matrix& out, std::string& err) {
    const Matrix& first = **parts.begin();
    for (const Matrix* m : parts)
        if (m->type != static_cast<int>(backend::QuantFormat::NVFP4) || m->n_in != first.n_in || m->tail != 0 ||
            matrix_bytes(m->type, m->n_out, m->n_in) % backend::WeightMemory::kAlign != 0)
            return true;
    std::vector<float> each;
    float* d = nullptr;
    if (!row_scales(names, each, err) || !room(d, each.size(), names.begin()->c_str(), err)) return false;
    out = first;
    out.n_out = static_cast<int>(each.size()), out.scale = 1.0f, out.scales = d, out.int8 = false, out.on_cpu = false;
    if (counting_) return true;
    const uint8_t* next = first.w;
    for (const Matrix* m : parts) {
        if (m->w != next) return err = *names.begin() + ": the matrices to read as one do not lie one after the other", false;
        next += matrix_bytes(m->type, m->n_out, m->n_in);
    }
    return good(cudaMemcpy(d, each.data(), each.size() * 4, cudaMemcpyHostToDevice), names.begin()->c_str(), err);
}

bool Stage::attention_weights(const std::string& p, Layer& l, std::string& err) {
    const dense::Geometry& g = s_.pack->geo;
    const int64_t E = g.n_embd, D = g.head_dim, q = g.n_head * D, kv = g.n_kv * D;
    l.state = n_attention_++;
    return matrix({p + "attn_k.weight"}, kv, E, l.k, err) && matrix({p + "attn_v.weight"}, kv, E, l.v, err) && matrix({p + "attn_q.weight"}, 2 * q, E, l.q, err) &&
           as_one({p + "attn_k.weight", p + "attn_v.weight", p + "attn_q.weight"}, {&l.k, &l.v, &l.q}, l.kvq, err) && matrix({p + "attn_output.weight"}, E, q, l.o, err) && floats(p + "attn_q_norm.weight", D, l.q_norm, err) && floats(p + "attn_k_norm.weight", D, l.k_norm, err);
}

bool Stage::mlp_weights(const std::string& p, Layer& l, bool card, std::string& err) {
    const int64_t E = s_.pack->geo.n_embd, F = s_.pack->geo.n_ff;
    return floats(p + "attn_norm.weight", E, l.attn_norm, err) && floats(p + "post_attention_norm.weight", E, l.ffn_norm, err) &&
           matrix({p + "ffn_gate.weight"}, F, E, l.mlp.gate, err, card) && matrix({p + "ffn_up.weight"}, F, E, l.mlp.up, err, card) &&
           matrix({p + "ffn_down.weight"}, E, F, l.mlp.down, err, card);
}

bool Stage::load(std::string& err) {
    const dense::Geometry& g = s_.pack->geo;
    const int64_t E = g.n_embd, HV = g.gdn_v_heads;
    for (int i = s_.first; i < s_.last; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        Layer l;
        l.recurrent = g.kinds[static_cast<size_t>(i)] == dense::Mixer::Gdn;
        const int at = i - s_.first, all = s_.last - s_.first;
        if (at * s_.hosted / all != (at + 1) * s_.hosted / all) l.hosted = at * s_.hosted / all;
        if (moe()) {
            l.tier = at;
            if (!routed_weights(p, l, err)) return false;
        } else {
            if (!mlp_weights(p, l, l.hosted < 0, err)) return false;
            share_with_cpu(l.mlp);
        }
        if (l.hosted >= 0) {
            host_place_ = std::max(host_place_, basalt::oldgpu::HostMlps::bytes(l.mlp));
            if (!counting_ && !host_.add(l.mlp, err)) return false;
            made_.clear();
        }
        if (!l.recurrent) {
            if (!attention_weights(p, l, err)) return false;
        } else {
            l.state = n_recurrent_++;
            if (!matrix({p + "attn_qkv.weight"}, gdn_.channels(), E, l.qkv, err) || !matrix({p + "attn_gate.weight"}, gdn_.width(), E, l.z, err) ||
                !as_one({p + "attn_qkv.weight", p + "attn_gate.weight"}, {&l.qkv, &l.z}, l.qkv_z, err) ||
                !matrix({p + "ssm_alpha.weight", p + "ssm_beta.weight"}, 2 * HV, E, l.ab, err) || !matrix({p + "ssm_out.weight"}, E, gdn_.width(), l.out, err) ||
                !floats(p + "ssm_conv1d.weight", static_cast<int64_t>(gdn_.channels()) * gdn::kTaps, l.gdn.taps, err) || !floats(p + "ssm_dt.bias", HV, l.gdn.dt, err) ||
                !floats(p + "ssm_a", HV, l.gdn.ssm_a, err) || !floats(p + "ssm_norm.weight", gdn::kDim, l.gdn.norm, err))
                return false;
        }
        layers_.push_back(l);
    }
    if (!last()) return true;
    if (!matrix({"output.weight"}, g.n_vocab, E, head_, err) || !floats("output_norm.weight", E, output_norm_, err)) return false;
    if (!s_.mtp) return true;
    draft_head_ = head_;
    draft_head_.n_out = std::min(g.n_vocab, kDraftVocab);
    if (moe()) draft_.tier = s_.last - s_.first;   // behind the stage's layers (drafter_tier)
    return matrix({"mtp.fc.weight"}, E, 2 * E, fc_, err) && (moe() ? routed_weights("mtp.", draft_, err) : mlp_weights("mtp.", draft_, true, err)) && attention_weights("mtp.", draft_, err) &&
           floats("mtp.pre_fc_norm_embedding.weight", E, token_norm_, err) && floats("mtp.pre_fc_norm_hidden.weight", E, hidden_norm_, err) &&
           floats("mtp.norm.weight", E, draft_norm_, err);
}

bool Stage::buffers(std::string& err) {
    const dense::Geometry& g = s_.pack->geo;
    const size_t E = static_cast<size_t>(g.n_embd), R = static_cast<size_t>(s_.chunk), P = std::min<size_t>(R, kPiece), W = static_cast<size_t>(s_.window);
    const size_t C = static_cast<size_t>(gdn_.channels()), V = static_cast<size_t>(gdn_.width()), HV = static_cast<size_t>(gdn_.v_heads), N = static_cast<size_t>(n_recurrent_);
    const size_t q = static_cast<size_t>(g.n_head) * static_cast<size_t>(g.head_dim), kv = static_cast<size_t>(g.n_kv) * static_cast<size_t>(g.head_dim);
    const size_t work = std::max({2 * static_cast<size_t>(g.n_ff), 2 * C + 2 * V + 2 * HV, 4 * q + 2 * kv, 2 * E});
    const size_t nchats = std::max<size_t>(1, static_cast<size_t>(s_.chats));
    // a long prompt's recurrence in chunks of 16 rows on the FP16 tensor cores, where every card of the run has them
    if (s_.half_cores && n_recurrent_ > 0 && basalt::oldgpu::gdn_chunk_covers(gdn::kDim, gdn_.k_heads, gdn_.v_heads)) {
        if (!room(gdn_chunks_, static_cast<size_t>(basalt::oldgpu::gdn_chunk_bytes(static_cast<int64_t>(P), gdn_.k_heads, gdn_.v_heads)), "the recurrence's chunks", err)) return false;
        basalt::oldgpu::load_gdn_chunk();
    }
    const size_t state_n = N * gdn_.state_floats(), history_n = N * gdn_.history_floats();
    for (int i = 0; i < (windows() ? 2 : 1); ++i)
        if (!room(gdn_state_[i], nchats * state_n, "the recurrent state", err) || !room(gdn_history_[i], nchats * history_n, "the recurrent state", err)) return false;
    // the conversations beside the first: a state each from the start; their K/V is allocated here (dense) or by caches_room
    chats_.clear();
    if (nchats > 1) {
        chats_.resize(nchats);
        for (size_t c = 1; c < nchats; ++c) {
            chats_[c] = std::make_unique<Chat>();
            if (counting_) continue;
            for (int i = 0; i < (windows() ? 2 : 1); ++i) {
                chats_[c]->gdn_state[i] = gdn_state_[i] + c * state_n;
                chats_[c]->gdn_history[i] = gdn_history_[i] + c * history_n;
                if (!good(cudaMemsetAsync(chats_[c]->gdn_state[i], 0, state_n * 4, stream_), "clearing a further conversation's state", err) ||
                    !good(cudaMemsetAsync(chats_[c]->gdn_history[i], 0, history_n * 4, stream_), "clearing a further conversation's state", err))
                    return false;
            }
        }
    }
    const size_t cells = static_cast<size_t>(n_attention_) * attention_ops::Cache::values(g.n_kv, s_.context, cells_form());
    kv_bytes_ = 4 * cells;
    if (moe()) {
        if (!caches_room(err) || !routed_buffers(err)) return false;
    } else {
        if (!room(kv_k_, nchats * cells, "the KV cache", err) || !room(kv_v_, nchats * cells, "the KV cache", err)) return false;
        if (!counting_)
            for (size_t c = 1; c < nchats; ++c) chats_[c]->kv_k = kv_k_ + c * cells, chats_[c]->kv_v = kv_v_ + c * cells;
    }
    const char* what = "the rows' buffers";
    uint8_t* scratch = nullptr;
    if (!room(x_, R * E, what, err) || !room(update_, R * E, what, err) || !room(normed_, P * E, what, err) || !room(work_, P * work, what, err) ||
        !room(turns_, static_cast<size_t>(s_.context) * static_cast<size_t>(attn_.rot), what, err) || !room(scratch, attention_ops::scratch_bytes(attn_, s_.context), what, err))
        return false;
    attend_scratch_ = scratch;
    if (windows() && (!room(raw_log_, N * W * C, what, err) || !room(h_log_, N * W * C, what, err) || !room(ab_log_, N * W * 2 * HV, what, err))) return false;
    dense_room_.rows = s_.chunk, dense_room_.few = s_.few_codes ? model::Conversation::kExactRows : 0;
    dense_room_.few_types = kInt8Types;
    if (s_.few_fine) dense_room_.few_fine = true, dense_room_.few_types = basalt::oldgpu::kFewAll;   // without NVFP4: no run measured it in 16 bits
    beside_ += dense_room_.bytes() + backend::WeightMemory::kBlock;
    dense_room_.half_cores = s_.half_cores;
    if (!counting_ && !dense_.open(dense_room_, err)) return false;
    if (last()) {
        const size_t vocab = static_cast<size_t>(g.n_vocab);
        const size_t H = std::max(W, nchats);   // a fused pass's one row a conversation; W for one conversation
        if (!room(hidden_, R * E, what, err) || !room(logits_, H * vocab, what, err) || !room(best_, H, what, err) || !room(log_chance_, H, what, err) ||
            !host_room(logits_h_, vocab, err) || !host_room(best_h_, H, err) || !host_room(log_chance_h_, W, err))
            return false;
        if (s_.mtp && (!room(carried_, E, what, err) || !room(next_, P * E, what, err) || !room(draft_x_, P * E, what, err) || !room(draft_update_, W * E, what, err) ||
                          !room(draft_out_, E, what, err) || !room(draft_logits_, static_cast<size_t>(draft_head_.n_out), what, err)))
            return false;
    }
    if (host_place_ > 0) {
        beside_ += 2 * (host_place_ + backend::WeightMemory::kPage);
        if (!host_room(mlp_h_, std::max(W, nchats) * E, err)) return false;
    }
    if (counting_) return true;
    // each position's angles
    std::vector<float> turns(static_cast<size_t>(s_.context) * static_cast<size_t>(attn_.rot));
    const int half = attn_.rot / 2;
    for (int i = 0; i < half; ++i) {
        const double step = std::pow(static_cast<double>(g.rope.theta), -static_cast<double>(i) / half);
        for (int64_t p = 0; p < s_.context; ++p) {
            float* at = turns.data() + (static_cast<size_t>(p) * static_cast<size_t>(half) + static_cast<size_t>(i)) * 2;
            at[0] = static_cast<float>(std::cos(static_cast<double>(p) * step)), at[1] = static_cast<float>(std::sin(static_cast<double>(p) * step));
        }
    }
    attn_.turn = turns_;
    return good(cudaMemcpy(turns_, turns.data(), turns.size() * 4, cudaMemcpyHostToDevice), what, err);
}

/// The arena's bytes: the driver's whole pages, and room for the kernels' last loads, which may run past a piece.
size_t Stage::arena_need() const {
    constexpr size_t kPage = backend::WeightMemory::kPage;
    return (used_ + backend::WeightMemory::kReadPast + kPage - 1) / kPage * kPage;
}

uint64_t Stage::need(const Setup& s, std::string& err) {
    Stage t;
    t.counting_ = true;
    return t.open(s, err) ? t.arena_need() + t.beside_ : 0;
}

bool Stage::open(const Setup& s, std::string& err) {
    s_ = s;
    const dense::Geometry& g = s.pack->geo;
    if (const std::string why = refusal(g); !why.empty()) return err = why, false;
    if (moe() && s.hosted > 0) return err = "a model with routed experts keeps its shared experts on the card", false;
    gdn_ = {g.gdn_k_heads, g.gdn_v_heads, g.eps};
    attn_.heads = g.n_head, attn_.kv_heads = g.n_kv, attn_.eps = g.eps, attn_.rot = g.rope.rot;
    if (counting_) return load(err) && buffers(err);
    Stage plan;
    plan.counting_ = true;
    if (!plan.open(s, err)) return false;
    arena_bytes_ = plan.arena_need();
    const core::OnDevice on(s.device);
    if (!good(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "a stream", err) || !good(invalid_.open(), "a flag", err) ||
        !good(cudaMalloc(reinterpret_cast<void**>(&arena_), arena_bytes_), "the layers' memory", err) || !load(err) || !buffers(err))
        return false;
    const auto ready = [&](Layer& l) {
        for (Matrix* m : {&l.qkv, &l.z, &l.ab, &l.out, &l.q, &l.k, &l.v, &l.o, &l.router})
            if (m->w != nullptr) dense_.load(*m);
        for (Matrix* m : {&l.mlp.gate, &l.mlp.up, &l.mlp.down})
            if (l.hosted < 0 && m->w != nullptr) dense_.load(*m);
    };
    for (Layer& l : layers_) ready(l);
    ready(draft_);
    if (fc_.w != nullptr) dense_.load(fc_);
    if (!host_.open(dense_, host_place_, err)) return false;
    if (!moe()) return reset(err);
    // the experts take what the card has left: after everything else has its memory
    return good(cudaEventCreateWithFlags(&routed_ev_, cudaEventDisableTiming), "an event", err) && good(side_.open(), "the side queues", err) && experts_.open(experts_setup(), err) && reset(err) &&
           experts_.fill(s.keep_free, err) && experts_.hold(err);
}

std::string Stage::refusal(const dense::Geometry& g) {
    if (g.head_dim != attention_ops::kDim || g.gdn_state != gdn::kDim || g.gdn_conv != gdn::kTaps || g.gdn_gate != kernels::GdnGate::Silu)
        return "a geometry this card's runtime does not run";
    if (g.moe_experts == 0) return {};
    if (g.moe_experts > 512 || g.moe_used > 16 || g.moe_used > g.moe_experts) return "this card's router takes up to 16 of up to 512 experts a row";
    if (g.n_kv > 2) return "this card's runtime grows the K/V of at most two key/value heads a layer";
    return {};
}

bool Stage::reset(std::string& err) {
    const core::OnDevice on(s_.device);
    restored(0);
    std::vector<core::DeviceRegion> r;
    running_state(r);
    leaving_.before_write(r);
    for (const core::DeviceRegion& x : r)
        if (!good(cudaMemsetAsync(x.dev, 0, x.bytes, stream_), "clearing the state", err)) return false;
    return true;
}

void Stage::running_state(std::vector<core::DeviceRegion>& r) const {
    for (const Layer& l : layers_)
        if (l.recurrent) {
            r.push_back({state(l, now_), gdn_.state_floats() * 4});
            r.push_back({history(l, now_), gdn_.history_floats() * 4});
        }
    if (carried_ != nullptr) r.push_back({carried_, static_cast<size_t>(s_.pack->geo.n_embd) * 4});
}

std::vector<attention_ops::Cache> Stage::caches() const {
    std::vector<attention_ops::Cache> all;
    const int64_t head = static_cast<int64_t>(attention_ops::Cache::values(1, s_.context, cells_form()));
    for (int i = 0; i < n_attention_; ++i) {
        const attention_ops::Cache c = cache(i);
        for (int64_t h = 0; h < attn_.kv_heads; ++h)
            all.push_back({c.k + h * (c.k_next != 0 ? c.k_next : head), c.v + h * (c.v_next != 0 ? c.v_next : head), s_.context, 0, 0, c.form});
    }
    return all;
}

attention_ops::Cache Stage::cache(int i) const {
    if (!grows_) {
        const size_t at = static_cast<size_t>(i) * attention_ops::Cache::values(attn_.kv_heads, s_.context, cells_form());
        return {kv_k_ + at, kv_v_ + at, s_.context, 0, 0, cells_form()};
    }
    // the heads were reserved one by one: the way from the first to the second, in words of 16 bits
    const size_t h = static_cast<size_t>(i) * static_cast<size_t>(attn_.kv_heads);
    attention_ops::Cache c{head_k_[h], head_v_[h], s_.context, 0, 0, cells_form()};
    const auto apart = [](const uint16_t* a, const uint16_t* b) { return (reinterpret_cast<intptr_t>(b) - reinterpret_cast<intptr_t>(a)) / static_cast<intptr_t>(sizeof(uint16_t)); };
    if (attn_.kv_heads > 1) c.k_next = apart(head_k_[h], head_k_[h + 1]), c.v_next = apart(head_v_[h], head_v_[h + 1]);
    return c;
}

// ---- pictures ----------------------------------------------------------------------------------------------------------

uint8_t* Stage::lend(uint64_t bytes, uint64_t spare, int64_t positions) {
    const core::OnDevice on(s_.device);
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return nullptr;
    if (uint8_t* at = lent_.plain(bytes, spare)) return at;
    if (moe()) return nullptr;   // the routed-expert variant's K/V grows head by head: it has no end to lend
    std::vector<basalt::oldgpu::Held> held;
    const size_t used = static_cast<size_t>(std::clamp<int64_t>(positions, 0, s_.context)) * static_cast<size_t>(attention_ops::cell_words(cells_form())) * sizeof(uint16_t);
    for (const attention_ops::Cache& c : caches()) {
        held.push_back({reinterpret_cast<uint8_t*>(c.k), used});
        held.push_back({reinterpret_cast<uint8_t*>(c.v), used});
    }
    const size_t cells = static_cast<size_t>(n_attention_) * attention_ops::Cache::values(s_.pack->geo.n_kv, s_.context, cells_form());
    return lent_.lend(reinterpret_cast<uint8_t*>(kv_k_), reinterpret_cast<uint8_t*>(kv_v_ + cells), bytes, held, stream_);
}

bool Stage::give_back(std::string& err) {
    const core::OnDevice on(s_.device);
    return lent_.give_back(stream_, err);
}

bool Stage::turns(int64_t from, int64_t end, const float* rows, std::string& err) {
    const core::OnDevice on(s_.device);
    const size_t row = static_cast<size_t>(attn_.rot);   // rot / 2 pairs of a cosine and a sine
    return good(cudaMemcpyAsync(turns_ + static_cast<size_t>(from) * row, rows, static_cast<size_t>(end - from) * row * 4, cudaMemcpyHostToDevice, stream_), "the positions' angles", err);
}

void Stage::select(int chat) {
    if (chat == chat_ || chats_.empty()) return;
    if (!chats_[static_cast<size_t>(chat_)]) chats_[static_cast<size_t>(chat_)] = std::make_unique<Chat>();
    Chat& from = *chats_[static_cast<size_t>(chat_)];
    Chat& to = *chats_[static_cast<size_t>(chat)];
    for (int i = 0; i < 2; ++i) {
        from.gdn_state[i] = gdn_state_[i], gdn_state_[i] = to.gdn_state[i], to.gdn_state[i] = from.gdn_state[i];
        from.gdn_history[i] = gdn_history_[i], gdn_history_[i] = to.gdn_history[i], to.gdn_history[i] = from.gdn_history[i];
    }
    from.now = now_, now_ = to.now, to.now = from.now;
    from.kv_k = kv_k_, kv_k_ = to.kv_k, to.kv_k = from.kv_k;
    from.kv_v = kv_v_, kv_v_ = to.kv_v, to.kv_v = from.kv_v;
    from.head_k.swap(head_k_), head_k_.swap(to.head_k);
    from.head_v.swap(head_v_), head_v_.swap(to.head_v);
    from.forward_pos = forward_pos_, forward_pos_ = to.forward_pos, to.forward_pos = from.forward_pos;
    from.forward_rows = forward_rows_, forward_rows_ = to.forward_rows, to.forward_rows = from.forward_rows;
    from.followed = followed_, followed_ = to.followed, to.followed = from.followed;
    chat_ = chat;
}

// ---- the forward ------------------------------------------------------------------------------------------------------

bool Stage::take(const float* host, int rows, std::string& err) {
    const core::OnDevice on(s_.device);
    return good(cudaMemcpyAsync(x_, host, static_cast<size_t>(rows) * static_cast<size_t>(s_.pack->geo.n_embd) * 4, cudaMemcpyHostToDevice, stream_), "the rows", err);
}
bool Stage::give(float* host, int rows, std::string& err) {
    const core::OnDevice on(s_.device);
    return good(cudaMemcpyAsync(host, x_, static_cast<size_t>(rows) * static_cast<size_t>(s_.pack->geo.n_embd) * 4, cudaMemcpyDeviceToHost, stream_), "the rows", err) && drain(err);
}
bool Stage::drain(std::string& err) { return good(cudaStreamSynchronize(stream_), "the stage's work", err) && invalid_.none(err); }

bool Stage::recurrent(const Layer& l, float* out, int rows, bool window, bool cores, std::string& err) {
    const size_t n = static_cast<size_t>(rows), C = static_cast<size_t>(gdn_.channels()), V = static_cast<size_t>(gdn_.width()), HV = static_cast<size_t>(gdn_.v_heads);
    const size_t log = static_cast<size_t>(l.state) * static_cast<size_t>(s_.window);
    float *raw = work_, *z = raw + n * C, *o = z + n * V, *h = o + n * V, *ab = h + n * C;
    const bool one = rows == 1 && !cores && !window && l.qkv_z.n_out != 0;   // raw and z are its row
    if (window) raw = raw_log_ + log * C, h = h_log_ + log * C, ab = ab_log_ + log * 2 * HV;
    const int before = now_, after = window ? now_ ^ 1 : now_;
    leaving_.before_write(state(l, after), gdn_.state_floats() * 4);
    leaving_.before_write(history(l, after), gdn_.history_floats() * 4);
    if (one ? !dense_.run(stream_, l.qkv_z, normed_, raw, 1, false, err)
            : !dense_.run(stream_, l.qkv, normed_, raw, rows, cores, err) || !dense_.run(stream_, l.z, normed_, z, rows, cores, err, true))
        return false;
    if (!dense_.run(stream_, l.ab, normed_, ab, rows, cores, err, true)) return false;
    if (cores && !window && gdn_chunks_ != nullptr) {   // a prompt's rows, in place: the convolution, the norm of q and k and the history inside
        basalt::oldgpu::gdn_chunk_solve(stream_, {raw, reinterpret_cast<const uint8_t*>(l.gdn.taps), backend::QuantFormat::F32, gdn::kTaps * 4, history(l, now_), gdn_.eps, ab,
                                                  ab + HV, l.gdn.dt, l.gdn.ssm_a, state(l, now_), o, gdn_chunks_, rows, gdn_.k_heads, gdn_.v_heads, static_cast<int>(2 * HV), true});
    } else {
        gdn::inputs(gdn_, l.gdn, raw, history(l, before), rows, h, stream_);
        gdn::history(gdn_, raw, history(l, before), rows, history(l, after), stream_);
        gdn::scan(gdn_, l.gdn, h, ab, state(l, before), state(l, after), rows, o, stream_);
    }
    gdn::close(gdn_, l.gdn, z, rows, o, stream_);
    return dense_.run(stream_, l.out, o, out, rows, cores, err);
}

bool Stage::attention(const Layer& l, float* out, int rows, int64_t pos0, bool cores, std::string& err) {
    const size_t n = static_cast<size_t>(rows), width = static_cast<size_t>(attn_.heads) * attention_ops::kDim, kv = static_cast<size_t>(attn_.kv_heads) * attention_ops::kDim;
    float *k = work_, *v = k + n * kv, *qg = v + n * kv, *q = qg + n * 2 * width, *o = q + n * width;
    const attention_ops::Cache cache = this->cache(l.state);
    const bool one = rows == 1 && !cores && out != nullptr && l.kvq.n_out != 0;   // k, v and qg are its row
    if (one ? !dense_.run(stream_, l.kvq, normed_, k, 1, false, err)
            : !dense_.run(stream_, l.k, normed_, k, rows, cores, err) || !dense_.run(stream_, l.v, normed_, v, rows, cores, err, true))
        return false;
    attention_ops::store(attn_, cache, k, v, l.k_norm, pos0, rows, stream_);
    if (out == nullptr) return true;
    if (!one && !dense_.run(stream_, l.q, normed_, qg, rows, cores, err, true)) return false;
    attention_ops::queries(attn_, qg, l.q_norm, pos0, rows, q, stream_);
    attention_ops::attend(attn_, cache, q, qg, pos0, rows, cores && s_.half_cores, attend_scratch_, o, stream_);
    return dense_.run(stream_, l.o, o, out, rows, cores, err);
}

float* Stage::state_slot(int slot, const Layer& l) const {
    const int which = slot == chat_ ? now_ : chats_[static_cast<size_t>(slot)]->now;
    const float* base = slot == chat_ ? gdn_state_[which] : chats_[static_cast<size_t>(slot)]->gdn_state[which];
    return const_cast<float*>(base) + static_cast<size_t>(l.state) * gdn_.state_floats();
}

float* Stage::history_slot(int slot, const Layer& l) const {
    const int which = slot == chat_ ? now_ : chats_[static_cast<size_t>(slot)]->now;
    const float* base = slot == chat_ ? gdn_history_[which] : chats_[static_cast<size_t>(slot)]->gdn_history[which];
    return const_cast<float*>(base) + static_cast<size_t>(l.state) * gdn_.history_floats();
}

attention_ops::Cache Stage::cache_slot(int slot, int i) const {
    if (!grows_) {
        const size_t at = static_cast<size_t>(i) * attention_ops::Cache::values(attn_.kv_heads, s_.context, cells_form());
        uint16_t* base_k = slot == chat_ ? kv_k_ : chats_[static_cast<size_t>(slot)]->kv_k;
        uint16_t* base_v = slot == chat_ ? kv_v_ : chats_[static_cast<size_t>(slot)]->kv_v;
        return {base_k + at, base_v + at, s_.context, 0, 0, cells_form()};
    }
    const size_t h = static_cast<size_t>(i) * static_cast<size_t>(attn_.kv_heads);
    const std::vector<uint16_t*>& keys = slot == chat_ ? head_k_ : chats_[static_cast<size_t>(slot)]->head_k;
    const std::vector<uint16_t*>& values = slot == chat_ ? head_v_ : chats_[static_cast<size_t>(slot)]->head_v;
    attention_ops::Cache c{keys[h], values[h], s_.context, 0, 0, cells_form()};
    const auto apart = [](const uint16_t* a, const uint16_t* b) { return (reinterpret_cast<intptr_t>(b) - reinterpret_cast<intptr_t>(a)) / static_cast<intptr_t>(sizeof(uint16_t)); };
    if (attn_.kv_heads > 1) c.k_next = apart(keys[h], keys[h + 1]), c.v_next = apart(values[h], values[h + 1]);
    return c;
}

bool Stage::recurrent_slots(const Layer& l, float* out, int rows, const SlotRow* at, std::string& err) {
    const size_t n = static_cast<size_t>(rows), C = static_cast<size_t>(gdn_.channels()), V = static_cast<size_t>(gdn_.width()), HV = static_cast<size_t>(gdn_.v_heads);
    float* raw = work_;
    float* z = raw + n * C;
    float* o = z + n * V;
    float* h = o + n * V;
    float* ab = h + n * C;
    if (!dense_.run(stream_, l.qkv, normed_, raw, rows, false, err) || !dense_.run(stream_, l.z, normed_, z, rows, false, err, true) ||
        !dense_.run(stream_, l.ab, normed_, ab, rows, false, err, true))
        return false;
    for (int r = 0; r < rows; ++r) {
        const int slot = at[r].slot;
        float* raw_r = raw + static_cast<size_t>(r) * C;
        float* z_r = z + static_cast<size_t>(r) * V;
        float* o_r = o + static_cast<size_t>(r) * V;
        float* h_r = h + static_cast<size_t>(r) * C;
        float* ab_r = ab + static_cast<size_t>(r) * 2 * HV;
        float* st = state_slot(slot, l);
        float* hi = history_slot(slot, l);
        leaving_.before_write(st, gdn_.state_floats() * 4);
        leaving_.before_write(hi, gdn_.history_floats() * 4);
        gdn::inputs(gdn_, l.gdn, raw_r, hi, 1, h_r, stream_);
        gdn::history(gdn_, raw_r, hi, 1, hi, stream_);
        gdn::scan(gdn_, l.gdn, h_r, ab_r, st, st, 1, o_r, stream_);
        gdn::close(gdn_, l.gdn, z_r, 1, o_r, stream_);
    }
    return dense_.run(stream_, l.out, o, out, rows, false, err);
}

bool Stage::attention_slots(const Layer& l, float* out, int rows, const SlotRow* at, std::string& err) {
    const size_t n = static_cast<size_t>(rows), width = static_cast<size_t>(attn_.heads) * attention_ops::kDim, kv = static_cast<size_t>(attn_.kv_heads) * attention_ops::kDim;
    float* k = work_;
    float* v = k + n * kv;
    float* qg = v + n * kv;
    float* q = qg + n * 2 * width;
    float* o = q + n * width;
    if (!dense_.run(stream_, l.k, normed_, k, rows, false, err) || !dense_.run(stream_, l.v, normed_, v, rows, false, err, true) ||
        !dense_.run(stream_, l.q, normed_, qg, rows, false, err, true))
        return false;
    for (int r = 0; r < rows; ++r) {
        const int slot = at[r].slot;
        const int64_t pos = at[r].pos;
        const attention_ops::Cache cache = cache_slot(slot, l.state);
        attention_ops::store(attn_, cache, k + static_cast<size_t>(r) * kv, v + static_cast<size_t>(r) * kv, l.k_norm, pos, 1, stream_);
        attention_ops::queries(attn_, qg + static_cast<size_t>(r) * 2 * width, l.q_norm, pos, 1, q + static_cast<size_t>(r) * width, stream_);
        attention_ops::attend(attn_, cache, q + static_cast<size_t>(r) * width, qg + static_cast<size_t>(r) * 2 * width, pos, 1, false, attend_scratch_,
                              o + static_cast<size_t>(r) * width, stream_);
    }
    return dense_.run(stream_, l.o, o, out, rows, false, err);
}

bool Stage::mlp(const Layer& l, float* out, int rows, bool cores, std::string& err) {
    Mlp m = l.mlp;
    if (l.hosted >= 0 && !cores && rows <= std::max(s_.window, s_.chats)) {
        bool card = false;
        if (!host_.few(l.hosted, rows, stream_, m, card, err)) return false;
        if (!card) {   // kernels move the rows: a copy would wait behind the MLP on the link
            basalt::oldgpu::move_rows(normed_, mlp_h_, nullptr, rows, s_.pack->geo.n_embd, stream_);
            if (!drain(err) || !host_.run(l.hosted, mlp_h_, mlp_h_, rows, s_.threads, err)) return false;
            basalt::oldgpu::move_rows(mlp_h_, out, nullptr, rows, s_.pack->geo.n_embd, stream_);
            return true;
        }
    } else if (l.hosted >= 0 && !host_.on_card(l.hosted, stream_, m, err)) {
        return false;
    }
    const int64_t values = static_cast<int64_t>(rows) * m.up.n_out;
    float *up = work_, *gate = work_ + values;
    if (!dense_.run(stream_, m.up, normed_, up, rows, cores, err) || !dense_.run(stream_, m.gate, normed_, gate, rows, cores, err, true)) return false;
    basalt::oldgpu::swiglu(gate, up, values, stream_);
    return dense_.run(stream_, m.down, up, out, rows, cores, err) && (l.hosted < 0 || host_.used(l.hosted, stream_, err));
}

bool Stage::forward(int rows, int64_t pos0, Rows how, const Tap& tap, bool unread, std::string& err) try {
    const core::OnDevice on(s_.device);
    const dense::Geometry& g = s_.pack->geo;
    if (rows < 1 || rows > s_.chunk || (how == Rows::window && rows > s_.window) || pos0 + rows > s_.context)
        return err = "rows outside the stage's chunk or context", false;
    const bool cores = how == Rows::long_prompt, window = how == Rows::window && windows(), prompt = how != Rows::window, routes = moe();
    if (routes && !cores && rows > kFewRows) return err = "more rows than are computed one by one", false;
    const size_t E = static_cast<size_t>(g.n_embd);
    // the experts that decoded tokens missed take their places now, and a prompt's first layer sends its experts ahead
    if (routes && (!drain(err) || !ready(rows, err) || !experts_.begin(prompt, cores, err) || (prompt && !experts_.read_ahead(0, rows, err)))) return false;
    if (!invalid_.none(err)) return false;   // what an earlier chunk's rows have shown by now
    // nothing reads the rows after the model's last layer: it leaves what later tokens read, its mixer's cells or state
    const bool cells = unread && last() && !routes && !s_.mtp && std::find(s_.taps.begin(), s_.taps.end(), s_.last - 1) == s_.taps.end();
    bool owed = false;   // update_ holds a sublayer's rows that x_ lacks
    for (size_t i = 0; i < layers_.size(); ++i) {
        const Layer& l = layers_[i];
        const int layer = s_.first + static_cast<int>(i);
        if (!routes && prompt && !stop_.go_on(stream_, err)) return false;
        for (int r = 0; r < rows; r += kPiece) {
            const int n = std::min(kPiece, rows - r);
            float *x = x_ + static_cast<size_t>(r) * E, *update = update_ + static_cast<size_t>(r) * E;
            add_norm(x, owed ? update : nullptr, l.attn_norm, n, g.n_embd, g.eps, normed_, stream_, 0, invalid_.card());
            const bool ends = cells && i + 1 == layers_.size();
            if (!(l.recurrent ? recurrent(l, update, n, window, cores, err) : attention(l, ends ? nullptr : update, n, pos0 + r, cores, err))) return false;
            if (routes || ends) continue;
            add_norm(x, update, l.ffn_norm, n, g.n_embd, g.eps, normed_, stream_, 0, invalid_.card());
            if (!mlp(l, update, n, cores, err)) return false;
        }
        if (routes) {   // the routed FFN takes the chunk's rows at once: an expert's rows share its upload and its product
            add_norm(x_, update_, l.ffn_norm, rows, g.n_embd, g.eps, h_, stream_, 0, invalid_.card());
            if (!routed(l, update_, rows, how, err)) return false;
            if (prompt && (!stop_.go_on(stream_, err) || (l.tier + 1 < layers() && !experts_.read_ahead(l.tier + 1, rows, err)))) return false;   // before the next experts are sent
        }
        owed = true;
        if (tap && std::find(s_.taps.begin(), s_.taps.end(), layer) != s_.taps.end()) {
            add(x_, update_, static_cast<int64_t>(rows) * g.n_embd, stream_);
            owed = false;
            if (!tap(layer, x_, rows, err)) return false;
        }
    }
    if (routes) experts_.end(rows);
    if (window) now_ ^= 1;
    if (!last()) {
        if (owed) add(x_, update_, static_cast<int64_t>(rows) * g.n_embd, stream_);
        return true;
    }
    if (cells) return forward_rows_ = 0, true;
    add_norm(x_, owed ? update_ : nullptr, output_norm_, rows, g.n_embd, g.eps, hidden_, stream_, 0, invalid_.card());
    forward_pos_ = pos0, forward_rows_ = rows;
    if (carried_ != nullptr) leaving_.before_write(carried_, E * 4);
    return carried_ == nullptr || good(cudaMemcpyAsync(carried_, hidden_ + static_cast<size_t>(rows - 1) * E, E * 4, cudaMemcpyDeviceToDevice, stream_), "the last row", err);
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Stage::forward_slots(int rows, const SlotRow* at, std::string& err) try {
    const core::OnDevice on(s_.device);
    const dense::Geometry& g = s_.pack->geo;
    if (rows < 1 || rows > static_cast<int>(chats_.size()) || rows > kFewRows || rows > s_.chunk) return err = "a fused pass outside its conversations, rows or chunk", false;
    if (windows()) return err = "fused written passes run without decoded windows", false;
    for (int r = 0; r < rows; ++r)
        if (at[r].slot < 0 || at[r].slot >= static_cast<int>(chats_.size()) || at[r].pos < 0 || at[r].pos + 1 > s_.context)
            return err = "a fused row outside its conversation or context", false;
    const bool routes = moe();
    // the experts decoded tokens missed take their places now (no prompt's read-ahead for written rows)
    if (routes && (!drain(err) || !ready(rows, err) || !experts_.begin(false, false, err))) return false;
    if (!invalid_.none(err)) return false;
    bool owed = false;
    for (size_t i = 0; i < layers_.size(); ++i) {
        const Layer& l = layers_[i];
        for (int r = 0; r < rows; r += kPiece) {
            const int n = std::min(kPiece, rows - r);
            float* x = x_ + static_cast<size_t>(r) * g.n_embd;
            float* update = update_ + static_cast<size_t>(r) * g.n_embd;
            add_norm(x, owed ? update : nullptr, l.attn_norm, n, g.n_embd, g.eps, normed_, stream_, 0, invalid_.card());
            // the rows are a few written ones: exact arithmetic; a fused pass has rows <= 8
            if (!(l.recurrent ? recurrent_slots(l, update, n, at + r, err) : attention_slots(l, update, n, at + r, err))) return false;
            if (routes) continue;
            add_norm(x, update, l.ffn_norm, n, g.n_embd, g.eps, normed_, stream_, 0, invalid_.card());
            if (!mlp(l, update, n, false, err)) return false;
        }
        if (routes) {
            add_norm(x_, update_, l.ffn_norm, rows, g.n_embd, g.eps, h_, stream_, 0, invalid_.card());
            if (!routed(l, update_, rows, Rows::window, err)) return false;
        }
        owed = true;
    }
    if (routes) experts_.end(rows);
    add_norm(x_, owed ? update_ : nullptr, output_norm_, rows, g.n_embd, g.eps, hidden_, stream_, 0, invalid_.card());
    forward_pos_ = at[0].pos, forward_rows_ = rows;
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Stage::keep(int rows, std::string& err) try {
    const core::OnDevice on(s_.device);
    const size_t W = static_cast<size_t>(s_.window), C = static_cast<size_t>(gdn_.channels()), HV = static_cast<size_t>(gdn_.v_heads), E = static_cast<size_t>(s_.pack->geo.n_embd);
    std::vector<core::DeviceRegion> state_now;
    running_state(state_now);
    leaving_.before_write(state_now);
    for (const Layer& l : layers_) {
        if (!l.recurrent) continue;
        const size_t log = static_cast<size_t>(l.state) * W;
        gdn::history(gdn_, raw_log_ + log * C, history(l, now_ ^ 1), rows, history(l, now_), stream_);
        gdn::scan(gdn_, l.gdn, h_log_ + log * C, ab_log_ + log * 2 * HV, state(l, now_ ^ 1), state(l, now_), rows, nullptr, stream_);
    }
    if (carried_ == nullptr) return true;
    forward_rows_ = rows, followed_ = std::min(followed_, forward_pos_ + rows - 1);
    return good(cudaMemcpyAsync(carried_, hidden_ + static_cast<size_t>(rows - 1) * E, E * 4, cudaMemcpyDeviceToDevice, stream_), "the last row", err);
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

// ---- the head and the drafter -----------------------------------------------------------------------------------------

bool Stage::heads(int32_t* best, std::string& err) try {
    const core::OnDevice on(s_.device);
    const size_t n = static_cast<size_t>(forward_rows_);
    if (!dense_.run(stream_, head_, hidden_, logits_, forward_rows_, false, err)) return false;
    basalt::oldgpu::likeliest(logits_, forward_rows_, head_.n_out, best_, log_chance_, stream_);
    if (!good(cudaMemcpyAsync(best_h_, best_, n * 4, cudaMemcpyDeviceToHost, stream_), "the tokens", err) || !drain(err)) return false;
    std::copy_n(best_h_, n, best);
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Stage::logits(int row, bool prompt, float* host, std::string& err) {
    const core::OnDevice on(s_.device);
    const size_t vocab = static_cast<size_t>(head_.n_out);
    if (prompt && forward_rows_ == 0) return err = "logits of a prompt's rows that were read without them", false;
    if (prompt && !dense_.run(stream_, head_, hidden_ + static_cast<size_t>(row) * static_cast<size_t>(head_.n_in), logits_, 1, false, err)) return false;
    if (!good(cudaMemcpyAsync(logits_h_, logits_ + (prompt ? 0 : static_cast<size_t>(row) * vocab), vocab * 4, cudaMemcpyDeviceToHost, stream_), "the logits", err) || !drain(err))
        return false;
    std::memcpy(host, logits_h_, vocab * 4);
    return true;
}

bool Stage::draft_rows(float* hidden, const float* next, int64_t cell0, int rows, bool answer, bool cores, std::string& err) {
    const dense::Geometry& g = s_.pack->geo;
    const int E = g.n_embd;
    if (!good(cudaMemcpyAsync(next_, next, static_cast<size_t>(rows) * static_cast<size_t>(E) * 4, cudaMemcpyHostToDevice, stream_), "the drafter's tokens", err)) return false;
    float* joined = work_;
    add_norm(next_, nullptr, token_norm_, rows, E, g.eps, joined, stream_, 2 * E);
    add_norm(hidden, nullptr, hidden_norm_, rows, E, g.eps, joined + E, stream_, 2 * E);
    if (!dense_.run(stream_, fc_, joined, draft_x_, rows, cores, err)) return false;
    add_norm(draft_x_, nullptr, draft_.attn_norm, rows, E, g.eps, normed_, stream_);
    if (!attention(draft_, answer ? draft_update_ : nullptr, rows, cell0, cores, err)) return false;
    if (!answer) return true;
    const size_t tail = static_cast<size_t>(rows - 1) * static_cast<size_t>(E);   // only the last row answers
    if (moe() && (!drain(err) || !ready(1, err))) return false;   // its one row has the stage's own buffers, as a written token's
    add_norm(draft_x_ + tail, draft_update_ + tail, draft_.ffn_norm, 1, E, g.eps, moe() ? h_ : normed_, stream_);
    if (moe()) {   // the drafter's experts are the tier's last layer; a draft is no token of the conversation, so their use ages nothing
        if (!drain(err) || !experts_.begin(false, false, err) || !routed(draft_, draft_update_, 1, Rows::window, err)) return false;
        experts_.end(0);
    } else if (!mlp(draft_, draft_update_, 1, cores, err)) {
        return false;
    }
    add_norm(draft_x_ + tail, draft_update_, draft_norm_, 1, E, g.eps, draft_out_, stream_);
    return true;
}

bool Stage::follow(const float* next, int rows, Rows how, std::string& err) try {
    const core::OnDevice on(s_.device);
    const size_t E = static_cast<size_t>(s_.pack->geo.n_embd);
    const bool held = followed_ >= forward_pos_ && followed_ + rows <= forward_pos_ + forward_rows_;
    if (!held && rows != 1) return err = "the drafter lacks the rows it follows", false;
    float* hidden = held ? hidden_ + static_cast<size_t>(followed_ - forward_pos_) * E : carried_;
    for (int r = 0; r < rows; r += kPiece) {
        const int n = std::min(kPiece, rows - r);
        const size_t at = static_cast<size_t>(r) * E;
        if (!draft_rows(hidden + at, next + at, followed_ + r, n, how == Rows::window, how == Rows::long_prompt, err)) return false;
    }
    followed_ += rows;
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Stage::chain(const float* next, int64_t cell, std::string& err) try {
    const core::OnDevice on(s_.device);
    return draft_rows(draft_out_, next, cell, 1, true, false, err);
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Stage::drafted(int32_t& id, float& chance, std::string& err) try {
    const core::OnDevice on(s_.device);
    if (!dense_.run(stream_, draft_head_, draft_out_, draft_logits_, 1, false, err)) return false;
    basalt::oldgpu::likeliest(draft_logits_, 1, draft_head_.n_out, best_, log_chance_, stream_);
    if (!good(cudaMemcpyAsync(best_h_, best_, 4, cudaMemcpyDeviceToHost, stream_), "a draft", err) ||
        !good(cudaMemcpyAsync(log_chance_h_, log_chance_, 4, cudaMemcpyDeviceToHost, stream_), "a draft", err) || !drain(err))
        return false;
    id = *best_h_, chance = std::exp(*log_chance_h_);
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

}  // namespace basalt::models::qwen35::oldgpu
