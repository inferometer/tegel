// src/models/museglimmer/oldgpu/stage.cpp - see stage.hpp.
#include "models/museglimmer/oldgpu/stage.hpp"

#include "backend/common/weight_memory.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/core/on_device.hpp"
#include "backend/common/lowbit_decode.hpp"
#include "oldgpu/blocks.hpp"
#include "oldgpu/pack_form.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <numeric>
#include <stdexcept>

namespace basalt::models::museglimmer::oldgpu {

using basalt::oldgpu::add_norm, basalt::oldgpu::swiglu, basalt::oldgpu::find_top, basalt::oldgpu::matrix_bytes, basalt::oldgpu::matrix_tail;

namespace {
constexpr int kF32 = 0;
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

bool Memory::cells(SegKv& kv, int64_t cap, size_t width, std::string& err) {
    const size_t n = static_cast<size_t>(cap) * width;
    uint16_t *k = nullptr, *v = nullptr;
    if (!take(k, n, "the KV cache", err) || !take(v, n, "the KV cache", err)) return false;
    kv.k = k, kv.v = v, kv.cap = cap;
    return counting || (good(cudaMemset(k, 0, 2 * n), "the KV cache", err) && good(cudaMemset(v, 0, 2 * n), "the KV cache", err));
}

bool Memory::f32(const Pack& pack, const uint8_t* file, const std::string& name, int64_t n, const float*& out, std::string& err, float plus) {
    const TensorRef* t = pack.find(name);
    const bool halves = t != nullptr && t->type == basalt::oldgpu::kBf16;
    if (t == nullptr || (t->type != kF32 && !halves) || t->bytes != static_cast<uint64_t>(n) * (halves ? 2 : 4))
        return err = t == nullptr ? "the pack lacks " + name : name + " is not F32 or BF16 of " + std::to_string(n) + " values", false;
    float* d = nullptr;
    if (!take(d, static_cast<size_t>(n), name, err)) return false;
    out = d;
    if (counting) return true;
    std::vector<float> wide(static_cast<size_t>(n));
    if (!halves) std::memcpy(wide.data(), file + t->offset, wide.size() * 4);
    for (size_t i = 0; i < wide.size(); ++i) wide[i] = (halves ? bf16_to_fp32(read_u16(file + t->offset + 2 * i)) : wide[i]) + plus;
    return good(cudaMemcpy(d, wide.data(), static_cast<size_t>(n) * 4, cudaMemcpyHostToDevice), name.c_str(), err);
}

/// The NVFP4 release's own layout: a layer's norms hold w of the factor 1 + w, and the pairs that rotate lie 64 values apart.
/// A GGUF holds the factor, and the pairs side by side.
static bool as_released(const Pack& p) { return p.find("blk.0.attn_qgkv.weight") != nullptr; }

static bool newer_form(const TensorRef* t) { return t != nullptr && basalt::oldgpu::block_type(t->type) != t->type; }

/// The rows of the embedding or the head: NVFP4 planes fill the vocabulary's up to whole tiles.
static int64_t vocab_rows(const Pack& pack, const std::string& name) {
    const TensorRef* t = pack.find(name + ".weight");
    const uint64_t n = static_cast<uint64_t>(pack.geo.n_vocab);
    return static_cast<int64_t>(newer_form(t) && t->shape.size() == 2 && t->shape[1] > n && t->shape[1] - n < 128 ? t->shape[1] : n);
}

/// A matrix in a newer card's form and the FP32 scale beside it.
static const TensorRef* find_form(const Pack& pack, const uint8_t* file, const std::string& name, int64_t rows, int64_t n_in, float& scale, std::string& err) {
    const TensorRef *t = pack.find(name + ".weight"), *s = pack.find(name + ".scale");
    if (t == nullptr || !basalt::oldgpu::has_blocks(t->type, rows, n_in) || t->bytes != basalt::oldgpu::form_bytes(t->type, rows, n_in))
        return err = t == nullptr ? "the pack lacks " + name + ".weight" : name + ".weight (type " + std::to_string(t->type) + ") is no matrix of " + std::to_string(rows) + " x " + std::to_string(n_in) + " with products here", nullptr;
    if (s == nullptr || s->type != kF32 || s->bytes != 4) return err = name + ".scale is missing or not one F32", nullptr;
    std::memcpy(&scale, file + s->offset, 4);
    return t;
}

bool Memory::rows(const Pack& pack, const uint8_t* file, const std::string& name, int64_t rows, int64_t first, int64_t n_out, int64_t n_in, bool card, Matrix& out, std::string& err) {
    const TensorRef* t = find_form(pack, file, name, rows, n_in, out.scale, err);
    if (t == nullptr) return false;
    out.type = basalt::oldgpu::block_type(t->type), out.n_out = static_cast<int>(n_out), out.n_in = static_cast<int>(n_in);
    out.tail = matrix_tail(out.type, n_in);
    room.need(out.type, out.n_in);
    const size_t held = matrix_bytes(out.type, n_out, n_in);
    uint8_t* d = nullptr;
    if (card && !take(d, held + out.tail, name, err)) return false;
    out.w = d;
    if (counting) return true;
    std::vector<uint8_t> blocks(held);
    basalt::oldgpu::to_blocks(t->type, file + t->offset, rows, n_in, first, n_out, blocks.data());
    if (!find_top(blocks.data(), out)) return err = name + ": its values span more than the FP16 products hold", false;
    if (!card) return made.push_back(std::move(blocks)), out.w = made.back().data(), true;
    return good(cudaMemcpy(d, blocks.data(), held, cudaMemcpyHostToDevice), name.c_str(), err) && (out.tail == 0 || good(cudaMemset(d + held, 0, out.tail), name.c_str(), err));
}

bool Memory::find(const Pack& pack, const uint8_t* file, const std::string& name, int64_t n_out, int64_t n_in, Matrix& out, std::string& err, int parts) {
    const TensorRef* t = pack.find(name);
    if (t == nullptr) return err = "the pack lacks " + name, false;
    const uint64_t held = matrix_bytes(t->type, n_out, n_in), stored = matrix_bytes(t->type, n_out, n_in * parts);
    if (held == 0 || held * static_cast<uint64_t>(parts) != stored || t->bytes != stored)
        return err = name + " (type " + std::to_string(t->type) + ", " + std::to_string(t->bytes) + " bytes) has no products as [" + std::to_string(n_out) + "][" +
                     std::to_string(n_in * parts) + "]", false;
    out.type = t->type, out.n_out = static_cast<int>(n_out), out.n_in = static_cast<int>(n_in);
    out.tail = matrix_tail(t->type, n_in);
    out.w = file + t->offset;
    room.need(out.type, out.n_in);
    return true;
}

bool Memory::matrix(const Pack& pack, const uint8_t* file, const std::string& name, int64_t n_out, int64_t n_in, Matrix& out, std::string& err, int part, int parts) {
    if (parts == 1 && newer_form(pack.find(name))) return rows(pack, file, name.substr(0, name.rfind('.')), n_out, 0, n_out, n_in, true, out, err);
    if (!find(pack, file, name, n_out, n_in, out, err, parts)) return false;
    const size_t held = matrix_bytes(out.type, n_out, n_in);
    const uint8_t* from = out.w;
    uint8_t* d = nullptr;
    if (!take(d, held + out.tail, name, err)) return false;
    out.w = d;
    if (counting) return true;
    std::vector<uint8_t> cut;
    if (parts > 1) {
        const size_t row = held / static_cast<size_t>(n_out);
        cut.resize(held);
        for (size_t r = 0; r < static_cast<size_t>(n_out); ++r)
            std::memcpy(cut.data() + r * row, from + (r * static_cast<size_t>(parts) + static_cast<size_t>(part)) * row, row);
        from = cut.data();
    }
    if (!good(cudaMemcpy(d, from, held, cudaMemcpyHostToDevice), name.c_str(), err) ||
        (out.tail > 0 && !good(cudaMemset(d + held, 0, out.tail), name.c_str(), err)))
        return false;
    return find_top(from, out) || (err = name + ": its values span more than the FP16 products hold", false);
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
    cudaStreamDestroy(stream_);
    for (cudaEvent_t e : emb_ev_)
        if (e) cudaEventDestroy(e);
}

bool Stage::load(std::string& err) {
    const Pack& p = *s_.pack;
    const int64_t E = g_.n_embd, q = static_cast<int64_t>(g_.n_head) * g_.hd, kv = static_cast<int64_t>(g_.n_kv) * g_.hd;
    const float centered = as_released(p) ? 1.0f : 0.0f;
    for (int i = s_.first; i < s_.last; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        const int at = i - s_.first;
        Layer l;
        l.sh = g_.shape(i);
        if (at * s_.hosted / layers() != (at + 1) * s_.hosted / layers()) l.hosted = at * s_.hosted / layers();
        const auto m = [&](const char* name, int64_t n_out, int64_t n_in, Matrix& to, bool card = true) {
            if (card) return mem_.matrix(p, s_.file, b + name + ".weight", n_out, n_in, to, err);
            if (newer_form(p.find(b + name + ".weight"))) return mem_.rows(p, s_.file, b + name, n_out, 0, n_out, n_in, false, to, err);
            return mem_.find(p, s_.file, b + name + ".weight", n_out, n_in, to, err);
        };
        const auto mlp = [&](const char* name, int64_t n_out, int64_t n_in, Matrix& to) { return m(name, n_out, n_in, to, l.hosted < 0); };
        const auto attention = [&] {
            if (p.find(b + "attn_qgkv.weight") == nullptr) return m("attn_q", q, E, l.q) && m("attn_gate", q, E, l.gate) && m("attn_k", kv, E, l.k) && m("attn_v", kv, E, l.v);
            const auto part = [&](int64_t first, int64_t n_out, Matrix& to) { return mem_.rows(p, s_.file, b + "attn_qgkv", 2 * (q + kv), first, n_out, E, true, to, err); };
            return part(0, q, l.q) && part(q, q, l.gate) && part(2 * q, kv, l.k) && part(2 * q + kv, kv, l.v);
        };
        const auto n = [&](const char* name, const float*& to) { return mem_.f32(p, s_.file, b + name + ".weight", E, to, err, centered); };
        if (!attention() || !m("attn_output", E, q, l.o) || !mlp("ffn_gate", g_.n_ff, E, l.mlp.gate) || !mlp("ffn_up", g_.n_ff, E, l.mlp.up) ||
            !mlp("ffn_down", E, g_.n_ff, l.mlp.down) || !n("attn_norm", l.attn_norm) || !n("post_attention_norm", l.post_attn) ||
            !n("ffn_norm", l.ffn_norm) || !n("post_ffw_norm", l.post_ffw))
            return false;
        basalt::oldgpu::share_with_cpu(l.mlp);
        if (l.hosted >= 0) {
            host_place_ = std::max(host_place_, basalt::oldgpu::HostMlps::bytes(l.mlp));
            if (!mem_.counting && !host_.add(l.mlp, err)) return false;
            mem_.made.clear();
        }
        layers_.push_back(l);
    }
    const bool ends = s_.last == g_.n_layers;
    return mem_.f32(p, s_.file, ends ? "output_norm.weight" : "blk." + std::to_string(s_.last) + ".attn_norm.weight", E, next_norm_, err, ends ? 0.0f : centered) &&
           (!ends || (newer_form(p.find("output.weight")) ? mem_.rows(p, s_.file, "output", vocab_rows(p, "output"), 0, g_.n_vocab, E, true, head_, err)
                                                          : mem_.matrix(p, s_.file, "output.weight", g_.n_vocab, E, head_, err)));
}

bool Stage::buffers(std::string& err) {
    const size_t R = static_cast<size_t>(s_.chunk), P = std::min(R, static_cast<size_t>(kPiece)), E = static_cast<size_t>(g_.n_embd);
    const size_t q = static_cast<size_t>(g_.n_head) * g_.hd, kv = static_cast<size_t>(g_.n_kv) * g_.hd, ff = static_cast<size_t>(g_.n_ff);
    const int64_t global = (s_.context + kKeys - 1) / kKeys * kKeys;
    for (Layer& l : layers_) {
        const int64_t cap = l.sh.window > 0 ? std::min((l.sh.window + s_.chunk + kKeys - 1) / kKeys * static_cast<int64_t>(kKeys), global) : global;
        if (!mem_.cells(l.kv, cap, kv, err)) return false;
        kv_bytes_ += 4 * static_cast<uint64_t>(cap) * kv;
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
    return s_.hosted == 0 || mem_.take_host(host_rows_, static_cast<size_t>(few_rows()) * E, err);
}

bool Stage::need(const Setup& s, uint64_t& bytes, std::string& err) {
    Stage t;
    t.mem_.counting = true;
    t.s_ = s, t.g_ = s.pack->geo;
    if (!t.load(err) || !t.buffers(err)) return false;
    std::vector<core::DeviceRegion> state;   // the server takes as much again after the load: a checkpoint leaves the card through it
    t.rings(state);
    bytes = t.mem_.counted() + 2 * t.host_place_ + t.mem_.room.bytes() + 2 * backend::WeightMemory::kBlock + core::RunningState::sum(state);
    return true;
}

bool Stage::open(const Setup& s, std::string& err) {
    s_ = s;
    g_ = s.pack->geo;
    mem_.device = s.device, mem_.room.half_cores = s.half_cores;
    const core::OnDevice on(s.device);
    if (!good(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "a stream", err) || !load(err) || !buffers(err) || !dense_.open(mem_.room, err)) return false;
    for (cudaEvent_t& e : emb_ev_)
        if (!good(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "an event", err)) return false;
    for (Layer& l : layers_)
        for (Matrix* m : {&l.q, &l.gate, &l.k, &l.v, &l.o, &l.mlp.gate, &l.mlp.up, &l.mlp.down}) dense_.load(*m);
    if (head_.w != nullptr) dense_.load(head_);
    return host_.open(dense_, host_place_, err);
}

void Stage::rings(std::vector<core::DeviceRegion>& r) const {
    for (const Layer& l : layers_)
        if (l.sh.window > 0)
            for (void* p : {l.kv.k, l.kv.v}) r.push_back({p, static_cast<size_t>(l.kv.cap) * static_cast<size_t>(g_.n_kv) * static_cast<size_t>(g_.hd) * 2});
}

// ---- the forward ------------------------------------------------------------------------------------------------------

bool embedding_known(const Pack& pack, const uint8_t* file, std::string& err) {
    const TensorRef* t = pack.find("token_embd.weight");
    const Geometry& g = pack.geo;
    float scale = 1.0f;
    if (newer_form(t)) return find_form(pack, file, "token_embd", vocab_rows(pack, "token_embd"), g.n_embd, scale, err) != nullptr;
    if (t != nullptr && t->type == basalt::oldgpu::kBf16 && t->bytes == basalt::oldgpu::form_bytes(t->type, g.n_vocab, g.n_embd)) return true;
    return err = "this card's runtime reads token_embd.weight in BF16, or in NVFP4 planes, FP8 or int8 rows with one FP32 scale", false;
}

bool embedding_rows(const Pack& pack, const uint8_t* file, const int32_t* tokens, int rows, float* out, std::string& err) {
    const TensorRef* t = pack.find("token_embd.weight");
    const Geometry& g = pack.geo;
    const size_t E = static_cast<size_t>(g.n_embd);
    if (newer_form(t)) {
        float scale = 1.0f;
        const int64_t held = vocab_rows(pack, "token_embd");
        if (find_form(pack, file, "token_embd", held, g.n_embd, scale, err) == nullptr) return false;
        const auto type = static_cast<backend::QuantFormat>(basalt::oldgpu::block_type(t->type));
        const size_t values = static_cast<size_t>(backend::lowbit::block_elems(type)), bytes = static_cast<size_t>(backend::lowbit::block_bytes(type));
        std::vector<uint8_t> blocks(E / values * bytes);
        for (int r = 0; r < rows; ++r) {
            if (tokens[r] < 0 || tokens[r] >= g.n_vocab) return err = "token " + std::to_string(tokens[r]) + " is outside the vocabulary", false;
            basalt::oldgpu::to_blocks(t->type, file + t->offset, held, g.n_embd, tokens[r], 1, blocks.data());
            for (size_t i = 0; i < E; ++i) out[static_cast<size_t>(r) * E + i] = scale * backend::lowbit::decode_elem(type, blocks.data() + i / values * bytes, static_cast<int>(i % values));
        }
        return true;
    }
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
    float* const held = emb_h_[i];
    if (!good(cudaEventSynchronize(emb_ev_[i]), "the embeddings", err) || !embedding_rows(*s_.pack, s_.file, tokens, rows, held, err)) return false;
    const size_t E = static_cast<size_t>(g_.n_embd);
    for (size_t r = 0; r < static_cast<size_t>(rows); ++r) {
        float* const v = held + r * E;
        const double mean = std::transform_reduce(v, v + E, 0.0, std::plus<>(), [](float a) { return static_cast<double>(a) * a; }) / static_cast<double>(E);
        const float to = static_cast<float>(1.0 / std::sqrt(mean + g_.rms_eps));
        for (size_t c = 0; c < E; ++c) v[c] *= to;
    }
    return good(cudaMemcpyAsync(x_, held, static_cast<size_t>(rows) * E * 4, cudaMemcpyHostToDevice, stream_), "the embeddings", err) &&
           good(cudaEventRecord(emb_ev_[i], stream_), "the embeddings", err);
}

bool Stage::take(const float* from, int rows, cudaEvent_t after, std::string& err) {
    const core::OnDevice on(s_.device);
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(g_.n_embd);
    return good(cudaStreamWaitEvent(stream_, after, 0), "the residual", err) &&
           good(cudaMemcpyAsync(x_, from, n * 4, cudaMemcpyHostToDevice, stream_), "the residual", err) &&
           good(cudaMemcpyAsync(xn_, from + n, n * 4, cudaMemcpyHostToDevice, stream_), "the residual", err);
}
bool Stage::give(float* to, int rows, cudaEvent_t done, std::string& err) {
    const core::OnDevice on(s_.device);
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(g_.n_embd);
    return good(cudaMemcpyAsync(to, x_, n * 4, cudaMemcpyDeviceToHost, stream_), "the residual", err) &&
           good(cudaMemcpyAsync(to + n, xn_, n * 4, cudaMemcpyDeviceToHost, stream_), "the residual", err) &&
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
    p.pos0 = pos0, p.rope = rope_, p.adjacent = !as_released(*s_.pack), p.sh = l.sh, p.kv = l.kv;
    prepare(p, rows, stream_);
    Attend a;
    a.q = q_, a.pos0 = pos0, a.gate = gate_, a.sh = l.sh, a.kv = l.kv, a.out = gate_;
    if (cores && s_.half_cores) {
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
    basalt::oldgpu::Mlp m = l.mlp;
    if (l.hosted >= 0 && !cores && rows <= few_rows()) {
        bool card = false;
        if (!host_.few(l.hosted, rows, stream_, m, card, err)) return false;
        const size_t bytes = static_cast<size_t>(rows) * static_cast<size_t>(g_.n_embd) * 4;
        if (!card)
            return good(cudaMemcpyAsync(host_rows_, x, bytes, cudaMemcpyDeviceToHost, stream_), "an MLP's rows", err) && drain(err) &&
                   host_.run(l.hosted, host_rows_, host_rows_, rows, s_.threads, err) &&
                   good(cudaMemcpyAsync(out, host_rows_, bytes, cudaMemcpyHostToDevice, stream_), "an MLP's rows", err);
    } else if (l.hosted >= 0 && !host_.on_card(l.hosted, stream_, m, err)) {
        return false;
    }
    if (!dense_.run(stream_, m.gate, x, gate_, rows, cores, err) || !dense_.run(stream_, m.up, x, up_, rows, cores, err, true)) return false;
    swiglu(gate_, up_, static_cast<int64_t>(rows) * g_.n_ff, stream_);
    return dense_.run(stream_, m.down, up_, out, rows, cores, err) && (l.hosted < 0 || host_.used(l.hosted, stream_, err));
}

bool Stage::forward(int rows, int64_t pos0, bool cores, const Tap& tap, std::string& err) try {
    const core::OnDevice on(s_.device);
    if (rows < 1 || rows > s_.chunk || pos0 + rows > s_.context) return err = "rows outside the stage's chunk or context", false;
    const size_t E = static_cast<size_t>(g_.n_embd);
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
    if (s_.first == 0) add_norm(x_, nullptr, layers_.front().attn_norm, rows, g_.n_embd, g_.rms_eps, xn_, stream_);
    for (size_t i = 0; i < layers_.size(); ++i) {
        const Layer& l = layers_[i];
        if (!pieces([&](size_t at, int n, int64_t p) { return attention(l, xn_ + at, y_ + at, n, p, cores, err); })) return false;
        end(l.post_attn, l.ffn_norm);
        if (!pieces([&](size_t at, int n, int64_t) { return mlp(l, xn_ + at, y_ + at, n, cores, err); })) return false;
        end(l.post_ffw, i + 1 < layers_.size() ? layers_[i + 1].attn_norm : next_norm_);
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
