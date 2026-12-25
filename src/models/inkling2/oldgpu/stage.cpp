// src/models/inkling2/oldgpu/stage.cpp - see stage.hpp.
#include "models/inkling2/oldgpu/stage.hpp"

#include "backend/common/weight_memory.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/spin_wait.hpp"
#include "oldgpu/rows.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace basalt::models::inkling2::oldgpu {

namespace {

constexpr int kF32 = 0;
constexpr float kDepthEps = 1e-6f;   // of the norms inside the depth mix and the controllers

bool good(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

}  // namespace

Stage::~Stage() {
    if (stream_ == nullptr) return;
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
    if (counting_) return counted_ += count * sizeof(T) + backend::WeightMemory::kAlign, true;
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

/// FP32 values, stored so or in BF16.
bool Stage::f32(const std::string& name, int64_t n, const float*& out, std::string& err) {
    const TensorRef* t = s_.pack->find(name);
    const uint64_t size = t != nullptr && t->type == basalt::oldgpu::kBf16 ? 2 : 4;
    if (t == nullptr || (t->type != kF32 && t->type != basalt::oldgpu::kBf16) || t->bytes != static_cast<uint64_t>(n) * size)
        return err = t == nullptr ? "the pack lacks " + name : name + " is not FP32 or BF16 of " + std::to_string(n) + " values", false;
    float* d = nullptr;
    if (!take(d, static_cast<size_t>(n), name.c_str(), err)) return false;
    if (counting_) return true;
    const uint8_t* from = s_.file + t->offset;
    std::vector<float> wide;
    if (size == 2) {
        for (int64_t i = 0; i < n; ++i) wide.push_back(bf16_to_fp32(read_u16(from + 2 * i)));
        from = reinterpret_cast<const uint8_t*>(wide.data());
    }
    out = d;
    return good(cudaMemcpy(d, from, static_cast<size_t>(n) * 4, cudaMemcpyHostToDevice), name.c_str(), err);
}

bool Stage::matrix(const std::string& name, int64_t n_out, int64_t n_in, Matrix& out, std::string& err) {
    const TensorRef* t = s_.pack->find(name);
    const uint64_t bytes = t != nullptr ? basalt::oldgpu::matrix_bytes(t->type, n_out, n_in) : 0;
    if (bytes == 0 || t->bytes != bytes) return err = t == nullptr ? "the pack lacks " + name : name + " has type " + std::to_string(t->type) + ", or another shape than expected", false;
    out.type = t->type, out.n_out = static_cast<int>(n_out), out.n_in = static_cast<int>(n_in);
    uint8_t* d = nullptr;
    if (!take(d, bytes, name.c_str(), err)) return false;
    if (counting_) return true;
    if (!good(cudaMemcpy(d, s_.file + t->offset, bytes, cudaMemcpyHostToDevice), name.c_str(), err)) return false;
    out.w = d;
    if (basalt::oldgpu::find_top(s_.file + t->offset, out)) return true;
    return err = name + ": its scales span more than the FP16 products hold", false;
}

bool Stage::load(std::string& err) {
    const int64_t E = g_.n_embd, heads = g_.n_head, kv = static_cast<int64_t>(g_.n_head_kv) * g_.head_dim, qd = heads * g_.head_dim, rank = g_.gate_rank;
    for (int i = 0; i < g_.n_layers; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        Layer w;
        w.full = !g_.swa[static_cast<size_t>(i)], w.boundary = g_.boundary(i);
        if (w.full) {
            if (!f32(b + "attn_q_inp_norm.weight", E, w.norm[0], err) || !f32(b + "attn_k_inp_norm.weight", E, w.norm[1], err) ||
                !f32(b + "attn_v_inp_norm.weight", E, w.norm[2], err) || !matrix(b + "attn_k_conv_proj.weight", kTaps * g_.n_head_kv, E, w.k_taps, err) ||
                !matrix(b + "attn_v_conv_proj.weight", kTaps * g_.n_head_kv, E, w.v_taps, err))
                return false;
        } else {
            if (!f32(b + "attn_norm.weight", E, w.norm[0], err)) return false;
            w.norm[1] = w.norm[2] = w.norm[0];
        }
        if (i > 0 && !f32(b + "attn_res_query.weight", (w.full ? 3 : 1) * E, w.mix, err)) return false;
        if (!matrix(b + "attn_q.weight", qd, E, w.q, err) || !matrix(b + "attn_k.weight", kv, E, w.k, err) || !matrix(b + "attn_v.weight", kv, E, w.v, err) ||
            !matrix(b + "attn_gate.weight", qd, E, w.gate, err) || !matrix(b + "attn_rel.weight", heads * g_.rel, E, w.rel, err) ||
            !matrix(b + "attn_sink.weight", heads, E, w.sink, err) || !matrix(b + "attn_output.weight", E, qd, w.out, err) ||
            !f32(b + "attn_q_clip.weight", qd, w.q_clip, err) || !f32(b + "attn_rel_clip.weight", heads * g_.rel, w.rel_clip, err) ||
            !f32(b + "attn_rel_bias.weight", static_cast<int64_t>(g_.rel) * g_.extent, w.rel_table, err) ||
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
        layers_.push_back(w);
    }
    return f32("token_embd_norm.weight", E, embed_norm_, err) && f32("output_norm.weight", E, output_norm_, err) &&
           f32("output_res_query.weight", E, output_mix_, err) && matrix("output.weight", g_.n_vocab, E, head_, err);
}

bool Stage::buffers(std::string& err) {
    const size_t R = static_cast<size_t>(s_.chunk), P = std::min(R, static_cast<size_t>(kPiece)), E = static_cast<size_t>(g_.n_embd);
    const size_t kv = static_cast<size_t>(g_.n_head_kv) * g_.head_dim, qd = static_cast<size_t>(g_.n_head) * g_.head_dim, k = static_cast<size_t>(g_.n_used);
    const size_t ring = static_cast<size_t>(std::min<int64_t>(g_.window + static_cast<int64_t>(P), s_.context));
    const size_t conv = 2 * (kv + E) * (kTaps - 1);
    // the convolutions' inputs, then the windows' rings: what a conversation's copy needs beside the cells before it
    size_t full = 0, window = 0;
    for (const Visit& v : g_.visits) (g_.swa[static_cast<size_t>(v.layer)] ? window : full) += 1;
    state_bytes_ = g_.visits.size() * conv * 4 + window * ring * kv * 4;
    uint16_t* cells = nullptr;
    if (!take(state_, state_bytes_, "the conversation's state", err) || !take(cells, full * static_cast<size_t>(s_.context) * kv * 2, "the KV cache", err)) return false;
    kv_bytes_ = window * ring * kv * 4 + full * static_cast<uint64_t>(s_.context) * kv * 4;
    if (!counting_) {
        slots_.resize(g_.visits.size());
        auto* c = reinterpret_cast<float*>(state_);
        auto* w = reinterpret_cast<uint16_t*>(c + g_.visits.size() * conv);
        for (const Visit& v : g_.visits) {
            Slot& s = slots_[static_cast<size_t>(v.slot)];
            s.k_conv = c, s.v_conv = c + kv * (kTaps - 1), s.out_conv = s.v_conv + kv * (kTaps - 1), s.ffn_conv = s.out_conv + E * (kTaps - 1);
            c += conv;
            const bool swa = g_.swa[static_cast<size_t>(v.layer)];
            uint16_t*& from = swa ? w : cells;
            const size_t n = (swa ? ring : static_cast<size_t>(s_.context)) * kv;
            s.k = from, s.v = from + n, from += 2 * n;
            s.ring = swa ? static_cast<int>(ring) : 0;
        }
    }
    const char* what = "the chunk's buffers";
    for (float*& r : rows_)
        if (!take(r, R * E, what, err)) return false;
    for (int i = 0; i < 4; ++i)
        if (!take(in_[i], P * E, what, err) || !take(msg_[i], P * E, what, err) || !take(ctl_[i], P * E, what, err)) return false;
    const int widest = static_cast<int>(std::max(E, qd));
    counted_ += counting_ ? Dense::bytes(s_.chunk, widest, true) : 0;
    return take(ffn_in_, R * E, what, err) && take(ffn_out_, R * E, what, err) && take(logit_, R * g_.n_expert, what, err) && take(weights_, R * k, what, err) &&
           take(ids_, R * k, what, err) && take(pairs_, R * k * E, what, err) && take(control_work_, 4 * P * g_.gate_rank, what, err) &&
           take(q_, P * qd, what, err) && take(k_, P * kv, what, err) && take(v_, P * kv, what, err) && take(gate_, P * qd, what, err) &&
           take(rel_, P * g_.n_head * g_.rel, what, err) && take(sink_, P * g_.n_head, what, err) && take(k_taps_, P * kTaps * g_.n_head_kv, what, err) &&
           take(v_taps_, P * kTaps * g_.n_head_kv, what, err) && take(heads_, P * qd, what, err) && take(mixed_, P * E, what, err) &&
           take(attend_work_, attend_work_floats(kAttendRows, g_.n_head), what, err) && take(logits_, static_cast<size_t>(g_.n_vocab), what, err) &&
           (counting_ || dense_.open(s_.chunk, widest, true, err)) && take_host(emb_h_, R * E, err) && take_host(x_h_, R * E, err) &&
           take_host(pairs_h_, R * k * E, err) && take_host(logits_h_, static_cast<size_t>(g_.n_vocab), err) && take_host(ids_h_, R * k, err) &&
           take_host(off_h_, R * k, err);
}

RoutedExperts::Setup Stage::experts_setup() {
    expert_model_ = std::make_unique<GatedExperts>(*s_.pack);
    RoutedExperts::Setup e;
    e.model = expert_model_.get();
    e.blobs = s_.file + s_.pack->experts_range.offset;
    e.file = s_.pack->experts_range;
    e.all_layers = true;
    e.log = "basalt inkling2";
    e.max_rows = s_.chunk;
    e.full_chunks = s_.context > s_.chunk;
    e.device = s_.device;
    e.helper = s_.helper;
    e.stream = stream_;
    e.ranked = s_.ranked;
    return e;
}

bool Stage::need(const Setup& s, Need& n, std::string& err) {
    Stage t;
    t.counting_ = true;
    t.s_ = s, t.g_ = s.pack->geo;
    if (!t.load(err) || !t.buffers(err)) return false;
    const RoutedExperts::Setup e = t.experts_setup();
    n.main = t.counted_ + backend::WeightMemory::kBlock + RoutedExperts::bytes(e, 0), n.helper = RoutedExperts::bytes(e, 1);
    return true;
}

bool Stage::open(const Setup& s, std::string& err) {
    s_ = s;
    g_ = s.pack->geo;
    const core::OnDevice on(s.device);
    if (!good(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "a stream", err) ||
        !good(cudaEventCreateWithFlags(&routed_ev_, cudaEventDisableTiming), "an event", err) || !load(err) || !buffers(err))
        return false;
    for (Layer& w : layers_)
        for (Matrix* m : {&w.q, &w.k, &w.v, &w.gate, &w.rel, &w.sink, &w.out, &w.k_taps, &w.v_taps})
            if (m->w != nullptr) dense_.load(*m);
    return experts_.open(experts_setup(), err) && reset(err) && experts_.fill(s.keep_free, err) && experts_.hold(err);
}

bool Stage::reset(std::string& err) {
    const core::OnDevice on(s_.device);
    return good(cudaMemsetAsync(state_, 0, state_bytes_, stream_), "clearing the state", err);
}
void Stage::running_state(std::vector<core::DeviceRegion>& r) const { r.push_back({state_, state_bytes_}); }

// ---- the forward ------------------------------------------------------------------------------------------------------

float* Stage::fresh() {
    for (int i = 0; i < kRows; ++i)
        if (!used_[i]) return used_[i] = true, rows_[i];
    throw std::runtime_error("inkling2: more residual streams than the model has");
}
void Stage::release(const float* p) {
    for (int i = 0; i < kRows; ++i)
        if (rows_[i] == p) used_[i] = false;
}

bool Stage::embed(const int32_t* tokens, int rows, std::string& err) {
    const TensorRef* t = s_.pack->find("token_embd.weight");
    const int E = g_.n_embd;
    const uint64_t row = t != nullptr ? basalt::oldgpu::matrix_bytes(t->type, 1, E) : 0;
    if (t == nullptr || (t->type != basalt::oldgpu::kQ8 && t->type != basalt::oldgpu::kBf16) || t->bytes != row * static_cast<uint64_t>(g_.n_vocab))
        return err = "the pack's token_embd is neither Q8_0 nor BF16 [n_vocab][n_embd]", false;
    for (int r = 0; r < rows; ++r) {
        if (tokens[r] < 0 || tokens[r] >= g_.n_vocab) return err = "token " + std::to_string(tokens[r]) + " is outside the vocabulary", false;
        const uint8_t* from = s_.file + t->offset + static_cast<uint64_t>(tokens[r]) * row;
        float* to = emb_h_ + static_cast<size_t>(r) * E;
        if (t->type == basalt::oldgpu::kQ8)
            for (int i = 0; i < E; i += 32, from += 34) dequantize_q8_0(from, to + i);
        else
            for (int i = 0; i < E; ++i, from += 2) to[i] = bf16_to_fp32(read_u16(from));
    }
    if (!good(cudaMemcpyAsync(ffn_in_, emb_h_, static_cast<size_t>(rows) * E * 4, cudaMemcpyHostToDevice, stream_), "the embeddings", err)) return false;
    norm_rows(ffn_in_, embed_norm_, rows, E, g_.rms_eps, cur_, stream_);
    return true;
}

Mix Stage::states(const float* query, int n_query, size_t at) const {
    Mix m;
    for (const float* b : blocks_) m.state[m.n_state++] = b + at;
    m.state[m.n_state++] = cur_ + at;
    m.query = query, m.n_query = n_query;
    return m;
}

void Stage::control(const Layer& w, int first, int n, const float* const* cur, float* const* out, int rows, size_t at) {
    Mix m;
    for (const float* b : bank_) m.state[m.n_state++] = b + at;
    m.query = w.messages + static_cast<size_t>(first) * g_.n_embd, m.n_query = n;
    for (int j = 0; j < n; ++j) m.out[j] = msg_[j];
    mix_rows(m, rows, g_.n_embd, kDepthEps, stream_);
    Control c[kStreams];
    for (int j = 0; j < n; ++j) c[j] = {cur[j], msg_[j], w.down[first + j], w.gain[first + j], w.forget[first + j], out[j]};
    control_rows(c, n, rows, g_.n_embd, g_.gate_rank, kDepthEps, control_work_, stream_);
}

bool Stage::attention(const Layer& w, const Visit& v, float* to, int rows, int64_t pos0, size_t at, bool cores, std::string& err) {
    const int E = g_.n_embd, heads = g_.n_head, kv = g_.n_head_kv, qd = heads * g_.head_dim;
    const Slot& slot = slots_[static_cast<size_t>(v.slot)];
    // the inputs of Q, K and V: one row over depth for all three, or in a full layer one each
    const float* x[3] = {cur_ + at, cur_ + at, cur_ + at};
    if (w.mix != nullptr) {
        Mix m = states(w.mix, w.full ? 3 : 1, at);
        for (int j = 0; j < m.n_query; ++j) m.out[j] = in_[j];
        mix_rows(m, rows, E, kDepthEps, stream_);
        for (int j = 0; j < 3; ++j) x[j] = in_[w.full ? j : 0];
    }
    if (v.pass > 0) {
        control(w, kQ, 3, x, ctl_, rows, at);
        for (int j = 0; j < 3; ++j) x[j] = ctl_[j];
    }
    const bool apart = w.full || v.pass > 0;
    for (int j = 0; j < (apart ? 3 : 1); ++j) norm_rows(x[j], w.norm[j], rows, E, g_.rms_eps, in_[j], stream_);
    const float *xq = in_[0], *xk = in_[apart ? 1 : 0], *xv = in_[apart ? 2 : 0];
    if (!dense_.run(stream_, w.q, xq, q_, rows, cores, err) || !dense_.run(stream_, w.gate, xq, gate_, rows, cores, err, true) ||
        !dense_.run(stream_, w.rel, xq, rel_, rows, cores, err, true) || !dense_.run(stream_, w.sink, xq, sink_, rows, cores, err, true) ||
        !dense_.run(stream_, w.k, xk, k_, rows, cores, err, !apart) || (w.full && !dense_.run(stream_, w.k_taps, xk, k_taps_, rows, cores, err, true)) ||
        !dense_.run(stream_, w.v, xv, v_, rows, cores, err, !apart) || (w.full && !dense_.run(stream_, w.v_taps, xv, v_taps_, rows, cores, err, true)))
        return false;
    const float alpha = w.full ? g_.log_alpha : 0.0f, floor = w.full ? g_.log_floor : 0.0f;
    clip_rows(q_, {w.q_clip, g_.head_dim, heads, g_.qk_clip, alpha, floor}, pos0, rows, q_, stream_);
    clip_rows(rel_, {w.rel_clip, g_.rel, heads, g_.rel_clip, alpha, floor}, pos0, rows, rel_, stream_);
    Attend a;
    a.k = slot.k, a.v = slot.v, a.n_head = heads, a.kv_heads = kv, a.window = w.full ? 0 : g_.window, a.ring = slot.ring;
    KvStore s;
    s.k = k_, s.v = v_, s.k_conv = w.k_conv, s.v_conv = w.v_conv, s.k_state = slot.k_conv, s.v_state = slot.v_conv;
    if (w.full) s.k_taps = k_taps_, s.v_taps = v_taps_;
    s.limit = g_.qk_clip, s.eps = g_.rms_eps;
    store_kv(s, a, pos0, rows, stream_);
    const RelBias rel{rel_, w.rel_table, g_.rel, g_.extent};
    for (int r = 0, n = 0; r < rows; r += n) {
        n = cores ? rows : std::min(kAttendRows, rows - r);
        const size_t h = static_cast<size_t>(r) * qd;
        attend(a, q_ + h, {rel_ + static_cast<size_t>(r) * heads * g_.rel, rel.table, rel.n_rel, rel.extent}, sink_ + static_cast<size_t>(r) * heads, gate_ + h, pos0 + r, n,
               heads_ + h, attend_work_, cores, stream_);
    }
    if (!dense_.run(stream_, w.out, heads_, mixed_, rows, cores, err)) return false;
    conv_rows(mixed_, w.out_conv, slot.out_conv, rows, E, w.boundary, to + at, stream_);
    return true;
}

bool Stage::moe(const Layer& w, const Visit& v, int rows, bool prompt, bool cores, std::string& err) {
    const size_t E = static_cast<size_t>(g_.n_embd), k = static_cast<size_t>(g_.n_used), n = static_cast<size_t>(rows);
    for (int r = 0; r < rows; r += kPiece) {
        const int m = std::min(kPiece, rows - r);
        const size_t at = static_cast<size_t>(r) * E;
        Mix d = states(w.ffn_mix, 1, at);
        d.out[0] = in_[3];
        mix_rows(d, m, g_.n_embd, kDepthEps, stream_);
        const float* x = in_[3];
        if (v.pass > 0) control(w, kFfn, 1, &x, &ctl_[3], m, at), x = ctl_[3];
        norm_rows(x, w.ffn_norm, m, g_.n_embd, g_.rms_eps, ffn_in_ + at, stream_);
    }
    f32_rows(w.router, ffn_in_, logit_, g_.n_embd, g_.n_expert, rows, stream_);
    basalt::oldgpu::route(logit_, w.router_bias, rows, g_.n_expert, g_.n_used, g_.expert_scale, ids_, weights_, stream_);
    cudaError_t e;
    if (!good(cudaMemcpyAsync(ids_h_, ids_, n * k * 4, cudaMemcpyDeviceToHost, stream_), "the routes", err) ||
        !good(cudaMemcpyAsync(x_h_, ffn_in_, n * E * 4, cudaMemcpyDeviceToHost, stream_), "the routes", err) ||
        !good(cudaEventRecord(routed_ev_, stream_), "the routes", err))
        return false;
    for (core::SpinWait wait; (e = cudaEventQuery(routed_ev_)) == cudaErrorNotReady;) wait();
    if (!good(e, "the routes", err)) return false;
    RoutedExperts::Call c;
    c.layer = v.layer, c.rows = rows, c.prompt = prompt;
    c.ids = ids_h_, c.x = ffn_in_, c.host_x = x_h_, c.out = pairs_, c.host_out = pairs_h_, c.off = off_h_;
    if (!experts_.run(c, err)) return false;
    combine_rows(pairs_, pairs_h_, off_h_, weights_, rows, g_.n_used, g_.n_embd, ffn_out_, stream_);
    conv_rows(ffn_out_, w.ffn_conv, slots_[static_cast<size_t>(v.slot)].ffn_conv, rows, g_.n_embd, false, cur_, stream_);
    // the CPU's results and the flags are read by the sum just queued, and the next visit writes them again
    return good(cudaStreamSynchronize(stream_), "the experts' sum", err);
}

bool Stage::forward(const int32_t* tokens, int rows, int64_t pos0, bool prompt, std::string& err) try {
    const core::OnDevice on(s_.device);
    if (rows < 1 || rows > s_.chunk || pos0 + rows > s_.context) return err = "rows outside the stage's chunk or context", false;
    if (!good(cudaStreamSynchronize(stream_), "the stage's work", err) || !experts_.begin(prompt, err)) return false;
    const bool cores = prompt && rows > kFewRows;   // the tensor-core products, whose sums round otherwise than a row's
    blocks_.clear(), bank_.clear();
    std::fill(std::begin(used_), std::end(used_), false);
    cur_ = fresh();
    if (!embed(tokens, rows, err)) return false;

    size_t before_core = 0;         // blocks the prelude leaves
    for (const Visit& v : g_.visits) {
        const Layer& w = layers_[static_cast<size_t>(v.layer)];
        if (v.layer == g_.loop_start) {
            if (v.pass == 0) {
                before_core = blocks_.size();
            } else {   // the pass starts from the prelude again, its first block, and reads what the last one left
                if (!experts_.settle(err)) return false;
                for (const float* b : bank_) release(b);
                bank_.assign(blocks_.begin() + static_cast<std::ptrdiff_t>(before_core) + 1, blocks_.end());
                bank_.push_back(cur_);
                cur_ = const_cast<float*>(blocks_[before_core]);
                blocks_.resize(before_core);
            }
        } else if (v.layer == g_.loop_end) {
            for (const float* b : bank_) release(b);
            bank_.clear();
        }
        if (prompt && !experts_.read_ahead(v.layer, rows, err)) return false;
        float* to = w.boundary ? fresh() : cur_;
        for (int r = 0; r < rows; r += kPiece)
            if (!attention(w, v, to, std::min(kPiece, rows - r), pos0 + r, static_cast<size_t>(r) * g_.n_embd, cores, err)) return false;
        if (w.boundary) blocks_.push_back(std::exchange(cur_, to));
        if (!moe(w, v, rows, prompt, cores, err)) return false;
    }
    experts_.end(rows);
    return good(cudaGetLastError(), "the forward", err);
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Stage::logits(int row, float* host, std::string& err) try {
    const core::OnDevice on(s_.device);
    Mix m = states(output_mix_, 1, static_cast<size_t>(row) * g_.n_embd);
    m.out[0] = in_[0];
    mix_rows(m, 1, g_.n_embd, kDepthEps, stream_);
    norm_rows(in_[0], output_norm_, 1, g_.n_embd, g_.rms_eps, in_[1], stream_);
    if (!dense_.run(stream_, head_, in_[1], logits_, 1, false, err)) return false;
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
