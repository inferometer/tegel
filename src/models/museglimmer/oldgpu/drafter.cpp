// src/models/museglimmer/oldgpu/drafter.cpp - see drafter.hpp.
#include "models/museglimmer/oldgpu/drafter.hpp"

#include "backend/common/weight_memory.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/core/on_device.hpp"
#include "oldgpu/blocks.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace basalt::models::museglimmer::oldgpu {

namespace {

using basalt::oldgpu::add, basalt::oldgpu::add_norm, basalt::oldgpu::swiglu;

constexpr int kQ4K = 12, kRank = 256;   ///< the selector's codebooks: a Q4_K block a token

int tap_of(int layer) {
    for (int j = 0; j < kTaps; ++j)
        if (kTapLayers[j] == layer) return j;
    return -1;
}

}  // namespace

bool Drafter::load(std::string& err) {
    const Pack& p = *s_.pack;
    const int64_t E = width_, q = static_cast<int64_t>(d_.n_head) * d_.hd, kv = static_cast<int64_t>(d_.n_kv) * d_.hd, dyn = 4 * E / d_.conv_group;
    const auto m = [&](const std::string& name, int64_t n_out, int64_t n_in, Matrix& to) { return mem_.matrix(p, s_.file, "dflash." + name, n_out, n_in, to, err); };
    const auto f = [&](const std::string& name, int64_t n, const float*& to) { return mem_.f32(p, s_.file, "dflash." + name, n, to, err); };
    for (int j = 0; j < kTaps; ++j)
        if (!mem_.matrix(p, s_.file, "dflash.fc.weight", E, E, fc_[j], err, j, kTaps)) return false;
    if (!f("hidden_norm.weight", E, hidden_norm_) || !f("norm.weight", E, norm_) || !m("selector.hidden.weight", d_.rank, E, select_)) return false;
    pred_ = p.find("dflash.selector.pred"), succ_ = p.find("dflash.selector.succ");
    for (const TensorRef* t : {pred_, succ_})
        if (t == nullptr || t->type != kQ4K || d_.rank != kRank || t->bytes != static_cast<uint64_t>(vocab_) * 144)
            return err = "the drafter's selector codebooks are not Q4_K of rank 256", false;
    for (int i = 0; i < d_.layers; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        Layer l;
        if (!m(b + "attn_q.weight", q, E, l.q) || !m(b + "attn_k.weight", kv, E, l.k) || !m(b + "attn_v.weight", kv, E, l.v) ||
            !m(b + "attn_output.weight", E, q, l.o) || !m(b + "ffn_gate.weight", d_.n_ff, E, l.gate) || !m(b + "ffn_up.weight", d_.n_ff, E, l.up) ||
            !m(b + "ffn_down.weight", E, d_.n_ff, l.down) || !m(b + "attn_conv.weight", dyn, E, l.conv_a) || !m(b + "ffn_conv.weight", dyn, E, l.conv_f) ||
            !f(b + "attn_norm.weight", E, l.attn_norm) || !f(b + "post_attention_norm.weight", E, l.ffn_norm) ||
            !f(b + "attn_q_norm.weight", d_.hd, l.q_norm) || !f(b + "attn_k_norm.weight", d_.hd, l.k_norm) ||
            !f(b + "attn_conv.base", 4 * E, l.base_a) || !f(b + "ffn_conv.base", 4 * E, l.base_f))
            return false;
        layers_.push_back(l);
    }
    return true;
}

bool Drafter::buffers(std::string& err) {
    const size_t R = static_cast<size_t>(s_.chunk), B = static_cast<size_t>(d_.block), E = static_cast<size_t>(width_);
    const size_t q = static_cast<size_t>(d_.n_head) * d_.hd, kv = static_cast<size_t>(d_.n_kv) * d_.hd, ff = static_cast<size_t>(d_.n_ff);
    const char* what = "the drafter's buffers";
    // a chunk's rows join before any of them is read, so the ring holds the window and a chunk
    const int64_t cap = (d_.window + std::max<int64_t>(s_.chunk, kKeys) + kKeys - 1) / kKeys * kKeys;
    for (Layer& l : layers_) {
        uint16_t *k = nullptr, *v = nullptr;
        if (!mem_.take(k, static_cast<size_t>(cap) * kv, what, err) || !mem_.take(v, static_cast<size_t>(cap) * kv, what, err)) return false;
        l.kv.cap = cap, l.kv.k = k, l.kv.v = v;
    }
    const size_t parts = static_cast<size_t>(top_parts(vocab_));
    uint8_t* scratch = nullptr;
    if (!take_rope(mem_, d_.hd, d_.rope_base, s_.context + d_.block, rope_, err) || !mem_.take(sum_, R * E, what, err) ||
        !mem_.take(tmp_, R * E, what, err) || !mem_.take(k_, std::max(R, B) * kv, what, err) || !mem_.take(v_, std::max(R, B) * kv, what, err) ||
        !mem_.take(x_, B * E, what, err) || !mem_.take(xn_, B * E, what, err) || !mem_.take(y_, B * E, what, err) || !mem_.take(b_, B * E, what, err) ||
        !mem_.take(dyn_, B * 4 * E / static_cast<size_t>(d_.conv_group), what, err) || !mem_.take(q_, B * q, what, err) || !mem_.take(gate_, B * std::max(ff, q), what, err) ||
        !mem_.take(up_, B * ff, what, err) || !mem_.take(logits_, B * static_cast<size_t>(vocab_), what, err) || !mem_.take(sel_, B * kRank, what, err) ||
        !mem_.take(scratch, attend_scratch_bytes(d_.block, d_.window + d_.block, d_.n_kv), what, err) || !mem_.take(top_, B * parts, what, err))
        return false;
    scratch_ = scratch;
    for (auto& slot : taps_h_)
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayers[j] < s_.last->first() && !mem_.take_host(slot[j], R * E, err)) return false;
    mem_.room.rows = std::max(s_.chunk, d_.block);
    return mem_.take_host(top_h_, B * parts, err) && mem_.take_host(emb_h_, B * E, err) && mem_.take_host(sel_h_, B * kRank, err);
}

bool Drafter::need(const Setup& s, uint64_t& bytes, std::string& err) {
    Drafter t;
    t.mem_.counting = true;
    t.s_ = s, t.d_ = s.pack->geo.draft, t.width_ = s.pack->geo.n_embd, t.vocab_ = s.pack->geo.n_vocab;
    Stage none;
    if (t.s_.last == nullptr) t.s_.last = &none;
    if (!t.load(err) || !t.buffers(err)) return false;
    bytes = t.mem_.counted() + t.mem_.room.bytes() + backend::WeightMemory::kBlock;
    return true;
}

bool Drafter::open(const Setup& s, std::string& err) {
    s_ = s, d_ = s.pack->geo.draft, width_ = s.pack->geo.n_embd, vocab_ = s.pack->geo.n_vocab;
    sh_.n_head = d_.n_head, sh_.n_kv = d_.n_kv, sh_.hd = d_.hd, sh_.rot = d_.hd / 2, sh_.window = d_.window;
    mem_.device = s.last->device();
    stream_ = s.last->stream();
    const core::OnDevice on(mem_.device);
    size_t before = 0, after = 0, all = 0;
    cudaMemGetInfo(&before, &all);
    if (!load(err) || !buffers(err) || !dense_.open(mem_.room, err)) return false;
    for (Matrix& m : fc_) dense_.load(m);
    dense_.load(select_);
    for (Layer& l : layers_)
        for (Matrix* m : {&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down, &l.conv_a, &l.conv_f}) dense_.load(*m);
    cudaMemGetInfo(&after, &all);
    bytes_ = before > after ? before - after : 0;
    return true;
}

// ---- the context ------------------------------------------------------------------------------------------------------

/// Tap j's rows through its block of the feature projection, into the sum.
bool Drafter::project(int j, const float* x, int rows, bool cores, std::string& err) {
    float* to = fresh_ ? sum_ : tmp_;
    if (!dense_.run(stream_, fc_[j], x, to, rows, cores, err)) return false;
    if (!fresh_) add(sum_, tmp_, static_cast<int64_t>(rows) * width_, stream_);
    fresh_ = false;
    return true;
}

bool Drafter::tap(const Stage& from, int l, const float* x, int rows, bool prompt, std::string& err) {
    const int j = tap_of(l);
    if (j < 0) return true;
    if (&from == s_.last) return project(j, x, rows, prompt && rows > Stage::kFewRows, err);
    crossed_ |= 1u << j;
    return good(cudaMemcpyAsync(taps_h_[crossing_][j], x, static_cast<size_t>(rows) * width_ * 4, cudaMemcpyDeviceToHost, from.stream()), "the drafter's rows", err);
}

bool Drafter::begin(int rows, bool prompt, cudaEvent_t after, std::string& err) try {
    fresh_ = true;
    if (after == nullptr) return true;
    const core::OnDevice on(mem_.device);
    if (!good(cudaStreamWaitEvent(stream_, after, 0), "the drafter's rows", err)) return false;
    for (int j = 0; j < kTaps; ++j) {
        if ((crossed_ >> j & 1u) == 0) continue;
        float* x = s_.last->spare_rows();
        if (!good(cudaMemcpyAsync(x, taps_h_[crossing_][j], static_cast<size_t>(rows) * width_ * 4, cudaMemcpyHostToDevice, stream_), "the drafter's rows", err) ||
            !project(j, x, rows, prompt && rows > Stage::kFewRows, err))
            return false;
    }
    crossed_ = 0;
    crossing_ ^= 1;
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Drafter::commit(int rows, int64_t pos0, bool prompt, std::string& err) try {
    const core::OnDevice on(mem_.device);
    const bool cores = prompt && rows > Stage::kFewRows;
    add_norm(sum_, nullptr, hidden_norm_, rows, width_, d_.eps, sum_, stream_);
    for (size_t i = 0; i < layers_.size(); ++i) {
        const Layer& l = layers_[i];
        if (!dense_.run(stream_, l.k, sum_, k_, rows, cores, err, i > 0) || !dense_.run(stream_, l.v, sum_, v_, rows, cores, err, true)) return false;
        Prepare p;
        p.k = k_, p.v = v_, p.k_weight = l.k_norm, p.eps = d_.eps, p.pos0 = pos0, p.rope = rope_, p.sh = sh_, p.kv = l.kv;
        prepare(p, rows, stream_);
    }
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

void Drafter::rings(std::vector<core::DeviceRegion>& r) const {
    for (const Layer& l : layers_)
        for (void* p : {l.kv.k, l.kv.v}) r.push_back({p, static_cast<size_t>(l.kv.cap) * static_cast<size_t>(d_.n_kv) * static_cast<size_t>(d_.hd) * 2});
}

// ---- a block ----------------------------------------------------------------------------------------------------------

bool Drafter::layer(const Layer& l, int64_t pos, std::string& err) {
    const int B = d_.block, E = width_, groups = E / d_.conv_group;
    const int64_t ld = 4 * static_cast<int64_t>(groups);
    add_norm(x_, nullptr, l.attn_norm, B, E, d_.eps, xn_, stream_);
    if (!dense_.run(stream_, l.conv_a, xn_, dyn_, B, false, err)) return false;
    block_conv(xn_, dyn_, ld, l.base_a, B, E, d_.conv_group, b_, stream_);
    if (!dense_.run(stream_, l.q, b_, q_, B, false, err) || !dense_.run(stream_, l.k, b_, k_, B, false, err, true) || !dense_.run(stream_, l.v, b_, v_, B, false, err, true))
        return false;
    Prepare p;
    p.q = q_, p.k = k_, p.v = v_, p.q_weight = l.q_norm, p.k_weight = l.k_norm, p.q_out = q_;
    p.q_scale = 1.0f / std::sqrt(static_cast<float>(d_.hd)), p.eps = d_.eps, p.pos0 = pos, p.rope = rope_, p.sh = sh_, p.kv = l.kv;
    prepare(p, B, stream_);
    Attend a;
    a.q = q_, a.pos0 = pos, a.sh = sh_, a.kv = l.kv, a.last = pos + B - 1, a.out = gate_;
    attend_rows(a, B, scratch_, stream_);
    if (!dense_.run(stream_, l.o, gate_, y_, B, false, err)) return false;
    block_conv(y_, dyn_ + 2 * groups, ld, l.base_a + 2 * E, B, E, d_.conv_group, b_, stream_);
    add_norm(x_, b_, l.ffn_norm, B, E, d_.eps, xn_, stream_);
    if (!dense_.run(stream_, l.conv_f, xn_, dyn_, B, false, err)) return false;
    block_conv(xn_, dyn_, ld, l.base_f, B, E, d_.conv_group, b_, stream_);
    if (!dense_.run(stream_, l.gate, b_, gate_, B, false, err) || !dense_.run(stream_, l.up, b_, up_, B, false, err, true)) return false;
    swiglu(gate_, up_, static_cast<int64_t>(B) * d_.n_ff, stream_);
    if (!dense_.run(stream_, l.down, up_, y_, B, false, err)) return false;
    block_conv(y_, dyn_ + 2 * groups, ld, l.base_f + 2 * E, B, E, d_.conv_group, b_, stream_);
    add(x_, b_, static_cast<int64_t>(B) * E, stream_);
    return true;
}

bool Drafter::draft(int32_t anchor, int64_t pos, int n, int32_t* ids, float* chance, int& made, std::string& err) try {
    made = 0;
    const core::OnDevice on(mem_.device);
    const int B = d_.block;
    const size_t E = static_cast<size_t>(width_), V = static_cast<size_t>(vocab_), parts = static_cast<size_t>(top_parts(vocab_));
    n = std::min(n, B - 1);
    if (n < 1) return true;
    std::vector<int32_t> tokens(static_cast<size_t>(B), d_.mask_id);
    tokens[0] = anchor;
    if (!embedding_rows(*s_.pack, s_.file, tokens.data(), B, emb_h_, err) ||
        !good(cudaMemcpyAsync(x_, emb_h_, static_cast<size_t>(B) * E * 4, cudaMemcpyHostToDevice, stream_), "a block", err))
        return false;
    for (const Layer& l : layers_)
        if (!layer(l, pos, err)) return false;
    // row t scores the token after row t - 1's
    add_norm(x_ + E, nullptr, norm_, n, width_, d_.eps, xn_, stream_);
    if (!dense_.run(stream_, s_.last->head_matrix(), xn_, logits_, n, false, err) || !dense_.run(stream_, select_, xn_, sel_, n, false, err)) return false;
    top_rows(logits_, static_cast<int64_t>(V), n, vocab_, top_, stream_);
    if (!good(cudaMemcpyAsync(top_h_, top_, static_cast<size_t>(n) * parts * sizeof(TopPart), cudaMemcpyDeviceToHost, stream_), "a block", err) ||
        !good(cudaMemcpyAsync(sel_h_, sel_, static_cast<size_t>(n) * kRank * 4, cudaMemcpyDeviceToHost, stream_), "a block", err) ||
        !good(cudaStreamSynchronize(stream_), "a block", err))
        return false;
    // the path: each row's best candidate by its logit and the selector's product with the token before it
    const auto code = [&](const TensorRef* t, int32_t id, float* row) { dequantize_q4_K(s_.file + t->offset + static_cast<size_t>(id) * 144, row); };
    const int top = std::min(d_.top_k, kTopRow);
    std::vector<std::pair<float, int32_t>> best;
    float before[kRank], after[kRank];
    for (int32_t at = anchor; made < n; ++made) {
        const TopPart* p = top_h_ + static_cast<size_t>(made) * parts;
        best.clear();
        for (size_t i = 0; i < parts; ++i)
            for (int k = 0; k < top; ++k)
                if (std::isfinite(p[i].value[k])) best.emplace_back(p[i].value[k], p[i].id[k]);
        const size_t held = std::min(best.size(), static_cast<size_t>(top));
        if (held == 0) break;
        std::partial_sort(best.begin(), best.begin() + static_cast<std::ptrdiff_t>(held), best.end(),
                          [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
        best.resize(held);
        code(pred_, at, before);
        const float* h = sel_h_ + static_cast<size_t>(made) * kRank;
        for (int i = 0; i < kRank; ++i) before[i] *= h[i];
        for (auto& [score, id] : best) {
            code(succ_, id, after);
            for (int i = 0; i < kRank; ++i) score += before[i] * after[i];
        }
        const auto pick = std::max_element(best.begin(), best.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        float all = 0.0f;
        for (const auto& c : best) all += std::exp(c.first - pick->first);
        ids[made] = at = pick->second;
        chance[made] = 1.0f / all;
    }
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

}  // namespace basalt::models::museglimmer::oldgpu
