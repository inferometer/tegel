// src/models/museglimmer/oldgpu/stage.cpp - see stage.hpp.
#include "models/museglimmer/oldgpu/stage.hpp"

#include "backend/common/weight_memory.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/core/on_device.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace basalt::models::museglimmer::oldgpu {

namespace {
constexpr int kF32 = 0, kBf16 = 30;
constexpr size_t kScratch = size_t{32} << 20;   ///< the attention's scratch, or one row's where that is more
}  // namespace

bool good(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

// ---- memory -----------------------------------------------------------------------------------------------------------

Memory::~Memory() {
    if (owned_.empty() && owned_host_.empty()) return;
    const core::OnDevice on(device);
    for (void* p : owned_) backend::WeightMemory::instance().free(p);
    for (void* p : owned_host_) cudaFreeHost(p);
}

bool Memory::bytes(void*& p, size_t n, const std::string& what, std::string& err) {
    if (counting) return counted_ += n + backend::WeightMemory::kAlign, true;
    if (!good(backend::WeightMemory::instance().alloc(&p, n), what.c_str(), err)) return false;
    owned_.push_back(p);
    return true;
}

bool Memory::host_bytes(void*& p, size_t n, std::string& err) {
    if (counting) return true;
    if (!good(cudaHostAlloc(&p, n, cudaHostAllocMapped | cudaHostAllocPortable), "page-locked memory", err)) return false;
    owned_host_.push_back(p);
    return true;
}

const uint8_t* Memory::upload(const TensorRef& t, const uint8_t* file, std::string& err) {
    uint8_t* d = nullptr;
    if (!take(d, t.bytes, t.name, err)) return nullptr;
    if (counting) return file + t.offset;
    return good(cudaMemcpy(d, file + t.offset, t.bytes, cudaMemcpyHostToDevice), t.name.c_str(), err) ? d : nullptr;
}

bool Memory::f32(const Pack& pack, const uint8_t* file, const std::string& name, int64_t n, const float*& out, std::string& err) {
    const TensorRef* t = pack.find(name);
    if (t == nullptr || t->type != kF32 || t->bytes != static_cast<uint64_t>(n) * 4)
        return err = t == nullptr ? "the pack lacks " + name : name + " is not F32 of " + std::to_string(n) + " values", false;
    out = reinterpret_cast<const float*>(upload(*t, file, err));
    return out != nullptr;
}

bool Memory::matrix(const Pack& pack, const uint8_t* file, const std::string& name, int64_t n_out, int64_t n_in, Matrix& out, std::string& err) {
    const TensorRef* t = pack.find(name);
    const uint64_t want = t != nullptr ? basalt::oldgpu::matrix_bytes(t->type, n_out, n_in) : 0;
    if (t == nullptr || want == 0 || t->bytes != want)
        return err = t == nullptr ? "the pack lacks " + name
                                  : name + " (type " + std::to_string(t->type) + ", " + std::to_string(t->bytes) + " bytes) has no products as [" +
                                        std::to_string(n_out) + "][" + std::to_string(n_in) + "]", false;
    out.type = t->type, out.n_out = static_cast<int>(n_out), out.n_in = static_cast<int>(n_in);
    out.w = upload(*t, file, err);
    if (out.w == nullptr) return false;
    room.need(out.type, out.n_in);
    if (counting || basalt::oldgpu::find_top(file + t->offset, out)) return true;
    return err = name + ": its values span more than the FP16 products hold", false;
}

bool take_rope(Memory& m, int head_dim, float base, int64_t positions, RopeTab& out, std::string& err) {
    const char* what = "the rotary tables";
    float *lo = nullptr, *hi = nullptr;
    const size_t lo_n = rope_lo_floats(head_dim), hi_n = rope_hi_floats(head_dim, positions);
    if (!m.take(lo, lo_n, what, err) || !m.take(hi, hi_n, what, err)) return false;
    out = {lo, hi};
    if (m.counting) return true;
    std::vector<float> a(lo_n), b(hi_n);
    rope_tables(head_dim, head_dim / 2, base, positions, a.data(), b.data());
    return good(cudaMemcpy(lo, a.data(), lo_n * 4, cudaMemcpyHostToDevice), what, err) &&
           good(cudaMemcpy(hi, b.data(), hi_n * 4, cudaMemcpyHostToDevice), what, err);
}

// ---- the stage --------------------------------------------------------------------------------------------------------

Stage::~Stage() {
    if (stream_ == nullptr) return;
    const core::OnDevice on(s_.device);
    cudaStreamSynchronize(stream_);
    for (cudaEvent_t e : emb_ev_)
        if (e) cudaEventDestroy(e);
    cudaStreamDestroy(stream_);
}

bool Stage::load(std::string& err) {
    const Pack& p = *s_.pack;
    const int64_t E = g_.n_embd, q = static_cast<int64_t>(g_.n_head) * g_.hd, kv = static_cast<int64_t>(g_.n_kv) * g_.hd;
    for (int i = s_.first; i < s_.last; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        Layer l;
        l.sh = g_.shape(i);
        const auto m = [&](const char* name, int64_t n_out, int64_t n_in, Matrix& to) { return mem_.matrix(p, s_.file, b + name + ".weight", n_out, n_in, to, err); };
        const auto n = [&](const char* name, const float*& to) { return mem_.f32(p, s_.file, b + name + ".weight", E, to, err); };
        if (!m("attn_q", q, E, l.q) || !m("attn_gate", q, E, l.gate) || !m("attn_k", kv, E, l.k) || !m("attn_v", kv, E, l.v) ||
            !m("attn_output", E, q, l.o) || !m("ffn_gate", g_.n_ff, E, l.ffn_gate) || !m("ffn_up", g_.n_ff, E, l.up) ||
            !m("ffn_down", E, g_.n_ff, l.down) || !n("attn_norm", l.attn_norm) || !n("post_attention_norm", l.post_attn) ||
            !n("ffn_norm", l.ffn_norm) || !n("post_ffw_norm", l.post_ffw))
            return false;
        layers_.push_back(l);
    }
    return s_.last < g_.n_layers || (mem_.matrix(p, s_.file, "output.weight", g_.n_vocab, E, head_, err) &&
                                     mem_.f32(p, s_.file, "output_norm.weight", E, output_norm_, err));
}

bool Stage::buffers(std::string& err) {
    const size_t R = static_cast<size_t>(s_.chunk), P = std::min(R, static_cast<size_t>(kPiece)), E = static_cast<size_t>(g_.n_embd);
    const size_t q = static_cast<size_t>(g_.n_head) * g_.hd, kv = static_cast<size_t>(g_.n_kv) * g_.hd, ff = static_cast<size_t>(g_.n_ff);
    const int64_t global = (s_.context + kKeys - 1) / kKeys * kKeys;
    for (Layer& l : layers_) {
        l.kv.cap = l.sh.window > 0 ? std::min(s_.ring, global) : global;
        uint16_t *k = nullptr, *v = nullptr;
        const size_t cells = static_cast<size_t>(l.kv.cap) * kv;
        if (!mem_.take(k, cells, "the KV cache", err) || !mem_.take(v, cells, "the KV cache", err)) return false;
        l.kv.k = k, l.kv.v = v;
        kv_bytes_ += 4 * cells;
    }
    const std::string what = "the chunk's buffers";
    if (!take_rope(mem_, g_.hd, g_.rope_base, s_.context, rope_, err)) return false;
    // the attention's output lies over its gate; gate_ and up_ serve the MLP once the attention is done
    uint8_t* scratch = nullptr;
    scratch_bytes_ = std::max(kScratch, attend_scratch_bytes(1, s_.context, g_.n_kv));
    if (!(mem_.take(x_, R * E, what, err) && mem_.take(xn_, R * E, what, err) && mem_.take(y_, R * E, what, err) && mem_.take(q_, P * q, what, err) &&
          mem_.take(gate_, P * std::max(q, ff), what, err) && mem_.take(k_, P * kv, what, err) && mem_.take(v_, P * kv, what, err) &&
          mem_.take(up_, P * ff, what, err) && mem_.take(scratch, scratch_bytes_, what, err)))
        return false;
    scratch_ = scratch;
    for (float*& h : emb_h_)
        if (s_.first == 0 && !mem_.take_host(h, R * E, err)) return false;
    if (head_.w != nullptr) {
        const size_t W = static_cast<size_t>(s_.window), V = static_cast<size_t>(g_.n_vocab), parts = static_cast<size_t>(top_parts(g_.n_vocab));
        if (!mem_.take(logits_, W * V, "the logits", err) || !mem_.take(top_, W * parts, "the logits", err) || !mem_.take_host(top_h_, W * parts, err) ||
            !mem_.take_host(logits_h_, V, err))
            return false;
    }
    mem_.room.rows = static_cast<int>(P);
    return true;
}

bool Stage::need(const Setup& s, uint64_t& bytes, std::string& err) {
    Stage t;
    t.mem_.counting = true;
    t.s_ = s, t.g_ = s.pack->geo;
    if (!t.load(err) || !t.buffers(err)) return false;
    bytes = t.mem_.counted() + t.mem_.room.bytes() + 2 * backend::WeightMemory::kBlock;
    return true;
}

bool Stage::open(const Setup& s, std::string& err) {
    s_ = s;
    g_ = s.pack->geo;
    mem_.device = s.device;
    const core::OnDevice on(s.device);
    if (!good(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "a stream", err) || !load(err) || !buffers(err) || !dense_.open(mem_.room, err)) return false;
    for (cudaEvent_t& e : emb_ev_)
        if (!good(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "an event", err)) return false;
    for (Layer& l : layers_)
        for (Matrix* m : {&l.q, &l.gate, &l.k, &l.v, &l.o, &l.ffn_gate, &l.up, &l.down}) dense_.load(*m);
    if (head_.w != nullptr) dense_.load(head_);
    return true;
}

void Stage::rings(int64_t position, std::vector<core::DeviceRegion>& r) const {
    const size_t cell = static_cast<size_t>(g_.n_kv) * g_.hd * 2;
    for (const Layer& l : layers_) {
        if (l.sh.window == 0) continue;
        // the window's cells in two runs, the second empty where the first does not reach the ring's end
        const int64_t n = std::min<int64_t>(position, l.sh.window), first = (position - n) % l.kv.cap, run = std::min(n, l.kv.cap - first);
        for (void* p : {l.kv.k, l.kv.v}) {
            r.push_back({static_cast<uint8_t*>(p) + static_cast<size_t>(first) * cell, static_cast<size_t>(run) * cell});
            r.push_back({p, static_cast<size_t>(n - run) * cell});
        }
    }
}

// ---- the forward ------------------------------------------------------------------------------------------------------

bool embedding_rows(const Pack& pack, const uint8_t* file, const int32_t* tokens, int rows, float* out, std::string& err) {
    const TensorRef* t = pack.find("token_embd.weight");
    const Geometry& g = pack.geo;
    const size_t E = static_cast<size_t>(g.n_embd);
    if (t == nullptr || t->type != kBf16 || t->bytes != static_cast<uint64_t>(g.n_vocab) * E * 2) return err = "the pack's token_embd.weight is not BF16 [n_vocab][n_embd]", false;
    for (int r = 0; r < rows; ++r) {
        if (tokens[r] < 0 || tokens[r] >= g.n_vocab) return err = "token " + std::to_string(tokens[r]) + " is outside the vocabulary", false;
        const uint8_t* from = file + t->offset + static_cast<size_t>(tokens[r]) * E * 2;
        for (size_t i = 0; i < E; ++i) out[static_cast<size_t>(r) * E + i] = bf16_to_fp32(read_u16(from + 2 * i));
    }
    return true;
}

bool Stage::embed(const int32_t* tokens, int rows, std::string& err) {
    const core::OnDevice on(s_.device);
    const int i = embeds_++ % 2;
    if (!good(cudaEventSynchronize(emb_ev_[i]), "the embeddings", err) || !embedding_rows(*s_.pack, s_.file, tokens, rows, emb_h_[i], err) ||
        !good(cudaMemcpyAsync(x_, emb_h_[i], static_cast<size_t>(rows) * g_.n_embd * 4, cudaMemcpyHostToDevice, stream_), "the embeddings", err) ||
        !good(cudaEventRecord(emb_ev_[i], stream_), "the embeddings", err))
        return false;
    rms_rows(x_, nullptr, g_.rms_eps, rows, g_.n_embd, x_, stream_);
    return true;
}

bool Stage::take(const float* from, int rows, cudaEvent_t after, std::string& err) {
    const core::OnDevice on(s_.device);
    return good(cudaStreamWaitEvent(stream_, after, 0), "the residual", err) &&
           good(cudaMemcpyAsync(x_, from, static_cast<size_t>(rows) * g_.n_embd * 4, cudaMemcpyHostToDevice, stream_), "the residual", err);
}
bool Stage::give(float* to, int rows, cudaEvent_t done, std::string& err) {
    const core::OnDevice on(s_.device);
    return good(cudaMemcpyAsync(to, x_, static_cast<size_t>(rows) * g_.n_embd * 4, cudaMemcpyDeviceToHost, stream_), "the residual", err) &&
           good(cudaEventRecord(done, stream_), "the residual", err);
}
bool Stage::drain(std::string& err) { return good(cudaStreamSynchronize(stream_), "the stage's work", err); }

bool Stage::attention(const Layer& l, const float* x, float* out, int rows, int64_t pos0, bool cores, std::string& err) {
    if (!dense_.run(stream_, l.q, x, q_, rows, cores, err) || !dense_.run(stream_, l.gate, x, gate_, rows, cores, err, true) ||
        !dense_.run(stream_, l.k, x, k_, rows, cores, err, true) || !dense_.run(stream_, l.v, x, v_, rows, cores, err, true))
        return false;
    Prepare p;
    p.q = q_, p.k = k_, p.v = v_, p.q_out = q_;
    p.q_scale = g_.q_scale / std::sqrt(static_cast<float>(g_.hd)), p.eps = g_.rms_eps;
    p.pos0 = pos0, p.rope = rope_, p.adjacent = true, p.sh = l.sh, p.kv = l.kv;
    prepare(p, rows, stream_);
    Attend a;
    a.q = q_, a.pos0 = pos0, a.gate = gate_, a.sh = l.sh, a.kv = l.kv, a.out = gate_;
    if (cores && attend_cores()) {
        attend_chunk(a, rows, stream_);
    } else {
        const int64_t keys = l.sh.window > 0 ? std::min<int64_t>(l.sh.window, pos0 + rows) : pos0 + rows;
        const int most = std::max(1, static_cast<int>(scratch_bytes_ / attend_scratch_bytes(1, keys + rows, g_.n_kv)));
        const size_t width = static_cast<size_t>(g_.n_head) * g_.hd;
        for (int r = 0; r < rows; r += most) {
            Attend part = a;
            part.q += static_cast<size_t>(r) * width, part.gate += static_cast<size_t>(r) * width, part.out += static_cast<size_t>(r) * width;
            part.pos0 += r;
            attend_rows(part, std::min(most, rows - r), scratch_, stream_);
        }
    }
    return dense_.run(stream_, l.o, gate_, out, rows, cores, err);
}

bool Stage::mlp(const Layer& l, const float* x, float* out, int rows, bool cores, std::string& err) {
    if (!dense_.run(stream_, l.ffn_gate, x, gate_, rows, cores, err) || !dense_.run(stream_, l.up, x, up_, rows, cores, err, true)) return false;
    swiglu(gate_, up_, static_cast<int64_t>(rows) * g_.n_ff, stream_);
    return dense_.run(stream_, l.down, gate_, out, rows, cores, err);
}

bool Stage::forward(int rows, int64_t pos0, bool prompt, const Tap& tap, std::string& err) try {
    const core::OnDevice on(s_.device);
    if (rows < 1 || rows > s_.chunk || pos0 + rows > s_.context) return err = "rows outside the stage's chunk or context", false;
    const size_t E = static_cast<size_t>(g_.n_embd);
    const bool cores = prompt && rows > kFewRows;
    const auto pieces = [&](auto&& run) {
        for (int r = 0; r < rows; r += kPiece)
            if (!run(static_cast<size_t>(r) * E, std::min(kPiece, rows - r), pos0 + r)) return false;
        return true;
    };
    // x += rms(y) * post, then the next sublayer's input
    const auto end = [&](const float* post, const float* next) {
        FfnEnd f;
        f.x = x_, f.mlp = y_, f.n_post = post, f.eps_post = g_.post_eps, f.eps = g_.rms_eps, f.next_w = next, f.xn = xn_;
        ffn_end(f, rows, g_.n_embd, stream_);
    };
    rms_rows(x_, layers_.front().attn_norm, g_.rms_eps, rows, g_.n_embd, xn_, stream_);
    for (size_t i = 0; i < layers_.size(); ++i) {
        const Layer& l = layers_[i];
        if (!pieces([&](size_t at, int n, int64_t p) { return attention(l, xn_ + at, y_ + at, n, p, cores, err); })) return false;
        end(l.post_attn, l.ffn_norm);
        if (!pieces([&](size_t at, int n, int64_t) { return mlp(l, xn_ + at, y_ + at, n, cores, err); })) return false;
        end(l.post_ffw, i + 1 < layers_.size() ? layers_[i + 1].attn_norm : output_norm_);
        if (tap && !tap(s_.first + static_cast<int>(i), x_, rows, err)) return false;
    }
    return good(cudaGetLastError(), "the forward", err);
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Stage::head(int row, int n, std::string& err) try {
    const core::OnDevice on(s_.device);
    if (n < 1 || n > s_.window) return err = "more rows than a window has", false;
    const size_t V = static_cast<size_t>(g_.n_vocab), parts = static_cast<size_t>(top_parts(g_.n_vocab));
    if (!dense_.run(stream_, head_, xn_ + static_cast<size_t>(row) * g_.n_embd, logits_, n, false, err)) return false;
    softcap_rows(logits_, g_.n_vocab, n, g_.n_vocab, g_.out_mult, g_.softcap, logits_, stream_);
    top_rows(logits_, static_cast<int64_t>(V), n, g_.n_vocab, top_, stream_);
    return good(cudaMemcpyAsync(top_h_, top_, static_cast<size_t>(n) * parts * sizeof(TopPart), cudaMemcpyDeviceToHost, stream_), "the best tokens", err);
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Stage::likeliest(int i, int32_t& token, std::string& err) {
    if (!drain(err)) return false;
    const int parts = top_parts(g_.n_vocab);
    const TopPart* p = top_h_ + static_cast<size_t>(i) * static_cast<size_t>(parts);
    const TopPart* best = std::max_element(p, p + parts, [](const TopPart& a, const TopPart& b) { return a.value[0] < b.value[0]; });
    token = best->id[0];
    return true;
}

bool Stage::logits(int i, float* host, std::string& err) {
    const core::OnDevice on(s_.device);
    const size_t V = static_cast<size_t>(g_.n_vocab);
    if (!good(cudaMemcpyAsync(logits_h_, logits_ + static_cast<size_t>(i) * V, V * 4, cudaMemcpyDeviceToHost, stream_), "the logits", err) || !drain(err)) return false;
    std::memcpy(host, logits_h_, V * 4);
    return true;
}

}  // namespace basalt::models::museglimmer::oldgpu
