// src/models/lfm3/oldgpu/stage.cpp - see stage.hpp.
#include "models/lfm3/oldgpu/stage.hpp"

#include "backend/common/lowbit_decode.hpp"
#include "backend/common/weight_memory.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/core/on_device.hpp"
#include "oldgpu/blocks.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace basalt::models::lfm3::oldgpu {

namespace {

constexpr int kQ6K = 14;
constexpr size_t kScratch = size_t{32} << 20;   ///< the attention's, or one row's where that is more

/// A token's row of an embedding in `type` on the host.
void embedding_row(int type, const uint8_t* from, int width, float* out) {
    if (type == kQ6K) {   // a super-block at a time
        for (int i = 0; i < width; i += 256, from += 210) dequantize_q6_K(from, out + i);
        return;
    }
    const auto f = static_cast<backend::QuantFormat>(type);
    const int values = backend::lowbit::block_elems(f), bytes = backend::lowbit::block_bytes(f);
    for (int i = 0; i < width; ++i) out[i] = backend::lowbit::decode_elem(f, from + static_cast<size_t>(i / values) * static_cast<size_t>(bytes), i % values);
}

}  // namespace

Stage::~Stage() {
    if (stream_ == nullptr) return;
    const core::OnDevice on(s_.device);
    cudaStreamSynchronize(stream_);
    cudaStreamDestroy(stream_);
    for (cudaEvent_t e : emb_ev_)
        if (e) cudaEventDestroy(e);
}

bool Stage::load(std::string& err) {
    const int64_t E = g_.n_embd, q = static_cast<int64_t>(g_.n_head) * g_.hd, kv = static_cast<int64_t>(g_.n_kv) * g_.hd;
    for (int i = 0; i < g_.n_layers; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        Layer l;
        l.mixer = g_.mixers[static_cast<size_t>(i)];
        const auto beside = [&](std::vector<basalt::oldgpu::MatrixName> names, Beside& to) {
            for (auto& n : names) n.name = b + n.name + ".weight", to.width += n.n_out;
            return mem_.stack(pack_, names, E, to.parts, to.at, err);
        };
        const auto norm = [&](const char* name, int64_t n, const float*& to) { return mem_.f32(pack_, b + name + ".weight", n, to, err); };
        if (l.mixer == Mixer::conv) {
            if (!beside({{"shortconv.in_proj", 3 * E}}, l.in) || !mem_.matrix(pack_, b + "shortconv.out_proj.weight", E, E, l.out, err) ||
                !norm("shortconv.conv", E * kTaps, l.taps) || !mem_.take(l.kept, static_cast<size_t>(kKept * E), "the convolutions' rows", err))
                return false;
        } else {
            l.sh.n_head = g_.n_head, l.sh.n_kv = g_.n_kv;
            l.sh.rot = l.mixer == Mixer::full ? g_.full_pairs : g_.hd / 2;
            l.sh.window = l.mixer == Mixer::full ? 0 : g_.window;
            if (!beside({{"attn_q", q}, {"attn_k", kv}, {"attn_v", kv}, {"attn_gate", g_.n_head}}, l.in) || !mem_.matrix(pack_, b + "attn_output.weight", E, q, l.out, err) ||
                !norm("attn_q_norm", g_.hd, l.q_norm) || !norm("attn_k_norm", g_.hd, l.k_norm))
                return false;
        }
        if (!beside({{"ffn_gate", g_.n_ff}, {"ffn_up", g_.n_ff}}, l.gate_up) || !mem_.matrix(pack_, b + "ffn_down.weight", E, g_.n_ff, l.down, err) ||
            !norm("attn_norm", E, l.norm) || !norm("post_attention_norm", E, l.post) || !norm("ffn_norm", E, l.ffn_norm) || !norm("post_ffw_norm", E, l.ffn_post))
            return false;
        layers_.push_back(std::move(l));
    }
    // the head is the embedding's matrix where the pack has no other
    const char* head = s_.pack->find("output.weight") != nullptr ? "output.weight" : "token_embd.weight";
    return mem_.f32(pack_, "output_norm.weight", E, out_norm_, err) && mem_.matrix(pack_, head, g_.n_vocab, E, head_, err);
}

bool Stage::buffers(std::string& err) {
    const size_t R = static_cast<size_t>(s_.chunk), P = std::min(R, static_cast<size_t>(kPiece)), E = static_cast<size_t>(g_.n_embd);
    const size_t q = static_cast<size_t>(g_.n_head) * static_cast<size_t>(g_.hd), kv = static_cast<size_t>(g_.n_kv) * static_cast<size_t>(g_.hd), ff = static_cast<size_t>(g_.n_ff);
    const auto whole = [](int64_t n) { return (n + gqa::kKeys - 1) / gqa::kKeys * gqa::kKeys; };
    size_t wide = 2 * ff;
    for (Layer& l : layers_) {
        wide = std::max(wide, static_cast<size_t>(l.in.width));
        if (l.mixer == Mixer::conv) continue;
        const int64_t cap = l.sh.window > 0 ? std::min(whole(l.sh.window + s_.chunk), whole(s_.context)) : whole(s_.context);
        if (!mem_.cells(l.kv, cap, kv, err)) return false;
        kv_bytes_ += 4 * static_cast<uint64_t>(cap) * kv;
    }
    const std::string what = "the chunk's buffers";
    scratch_bytes_ = std::max(kScratch, gqa::attend_scratch_bytes(1, s_.context, g_.n_kv));
    if (!mem_.rope(g_.hd, g_.full_base, s_.context, full_rope_, err) || !mem_.rope(g_.hd, g_.sliding_base, s_.context, sliding_rope_, err) ||
        !mem_.take(x_, R * E, what, err) || !mem_.take(xn_, R * E, what, err) || !mem_.take(y_, R * E, what, err) || !mem_.take(wide_, P * wide, what, err) ||
        !mem_.take(q_, P * q, what, err) || !mem_.take(mid_, P * std::max({ff, q, E}), what, err) || !mem_.take(scratch_, scratch_bytes_, what, err))
        return false;
    for (float*& h : emb_h_)
        if (!mem_.take_host(h, R * E, err)) return false;
    const size_t V = static_cast<size_t>(g_.n_vocab), listed = static_cast<size_t>(basalt::oldgpu::top_room(basalt::oldgpu::kMostTop));
    if (!mem_.take(logits_, static_cast<size_t>(s_.window) * V, "the logits", err) || !mem_.take_host(logits_h_, V, err) ||
        !mem_.take(list_.scratch, static_cast<size_t>(basalt::oldgpu::kTopScratch), "the logits", err) || !mem_.take(list_.card, listed, "the logits", err) ||
        !mem_.take_host(list_.host, listed, err))
        return false;
    mem_.room.rows = static_cast<int>(P);
    return true;
}

basalt::oldgpu::Tensors tensors(const Pack& pack, const uint8_t* file) {
    return [&pack, file](const std::string& name, basalt::oldgpu::PackTensor& out) {
        const TensorRef* t = pack.find(name);
        if (t != nullptr) out = {t->type, file + t->offset, t->bytes};
        return t != nullptr;
    };
}

bool Stage::need(const Setup& s, uint64_t& bytes, std::string& err) {
    Stage t;
    t.mem_.counting = true;
    t.s_ = s, t.g_ = s.pack->geo, t.pack_ = tensors(*s.pack, s.file);
    if (!t.load(err) || !t.buffers(err)) return false;
    std::vector<core::DeviceRegion> state;   // the server takes as much again: a checkpoint leaves the card through it
    t.rings(state);
    bytes = t.mem_.counted() + t.mem_.room.bytes() + 2 * backend::WeightMemory::kBlock + core::RunningState::sum(state);
    return true;
}

bool Stage::open(const Setup& s, std::string& err) {
    s_ = s;
    g_ = s.pack->geo, pack_ = tensors(*s.pack, s.file);
    mem_.device = s.device, mem_.room.half_cores = s.half_cores;
    const TensorRef* table = s.pack->find("token_embd.weight");
    if (table == nullptr || table->bytes != basalt::oldgpu::matrix_bytes(table->type, g_.n_vocab, g_.n_embd)) return err = "token_embd.weight has a type or a size this runtime does not read", false;
    const core::OnDevice on(s.device);
    if (!good(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "a stream", err) || !load(err) || !buffers(err) || !dense_.open(mem_.room, err)) return false;
    for (cudaEvent_t& e : emb_ev_)
        if (!good(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "an event", err)) return false;
    for (Layer& l : layers_) {
        for (Beside* b : {&l.in, &l.gate_up})
            for (Matrix& m : b->parts) dense_.load(m);
        dense_.load(l.out), dense_.load(l.down);
        if (l.kept != nullptr && !good(cudaMemset(l.kept, 0, static_cast<size_t>(kKept) * static_cast<size_t>(g_.n_embd) * 4), "the convolutions' rows", err)) return false;
    }
    dense_.load(head_);
    attend_chunk_ = attend_cores();
    return true;
}

void Stage::rings(std::vector<core::DeviceRegion>& r) const {
    for (const Layer& l : layers_) {
        if (l.mixer == Mixer::conv) r.push_back({l.kept, static_cast<size_t>(kKept) * static_cast<size_t>(g_.n_embd) * 4});
        if (l.mixer == Mixer::sliding)
            for (void* p : {l.kv.k, l.kv.v}) r.push_back({p, static_cast<size_t>(l.kv.cap) * static_cast<size_t>(g_.n_kv) * static_cast<size_t>(g_.hd) * 2});
    }
}

std::vector<gqa::Cells> Stage::full_cells() const {
    std::vector<gqa::Cells> all;
    for (const Layer& l : layers_)
        if (l.mixer == Mixer::full) all.push_back(l.kv);
    return all;
}

// ---- the forward ------------------------------------------------------------------------------------------------------

bool Stage::embedding(const Pack& pack, const uint8_t* file, const int32_t* tokens, int rows, float* out, std::string& err) {
    const TensorRef* t = pack.find("token_embd.weight");
    const size_t E = static_cast<size_t>(pack.geo.n_embd), row = t->bytes / static_cast<size_t>(pack.geo.n_vocab);
    for (int r = 0; r < rows; ++r) {
        if (tokens[r] < 0 || tokens[r] >= pack.geo.n_vocab) return err = "token " + std::to_string(tokens[r]) + " is outside the vocabulary", false;
        embedding_row(t->type, file + t->offset + static_cast<size_t>(tokens[r]) * row, pack.geo.n_embd, out + static_cast<size_t>(r) * E);
    }
    return true;
}

bool Stage::embed(const int32_t* tokens, int rows, std::string& err) {
    const int i = embeds_++ % 2;
    const size_t E = static_cast<size_t>(g_.n_embd);
    if (!good(cudaEventSynchronize(emb_ev_[i]), "the embeddings", err) || !embedding(*s_.pack, s_.file, tokens, rows, emb_h_[i], err)) return false;
    return good(cudaMemcpyAsync(x_, emb_h_[i], static_cast<size_t>(rows) * E * 4, cudaMemcpyHostToDevice, stream_), "the embeddings", err) &&
           good(cudaEventRecord(emb_ev_[i], stream_), "the embeddings", err);
}

bool Stage::run(const Beside& m, const float* x, float* out, int rows, bool cores, std::string& err) {
    for (size_t i = 0; i < m.parts.size(); ++i)
        if (!dense_.run(stream_, m.parts[i], x, out + m.at[i], rows, cores, err, i > 0, m.width)) return false;
    return true;
}

bool Stage::mix(const Layer& l, const float* x, float* out, int rows, int64_t pos0, bool cores, std::string& err) {
    if (!run(l.in, x, wide_, rows, cores, err)) return false;
    if (l.mixer == Mixer::conv) {
        ShortConv c;
        c.bcx = wide_, c.w = l.taps, c.kept = l.kept, c.pos0 = pos0, c.out = mid_;
        short_conv(c, rows, g_.n_embd, stream_);
        return dense_.run(stream_, l.out, mid_, out, rows, cores, err);
    }
    const size_t q = static_cast<size_t>(g_.n_head) * static_cast<size_t>(g_.hd), kv = static_cast<size_t>(g_.n_kv) * static_cast<size_t>(g_.hd);
    gqa::Prepare p;
    p.q = wide_, p.k = wide_ + q, p.v = p.k + kv, p.ld = l.in.width, p.q_out = q_;
    p.q_weight = l.q_norm, p.k_weight = l.k_norm, p.q_scale = 1.0f / std::sqrt(static_cast<float>(g_.hd)), p.eps = g_.eps;
    p.pos0 = pos0, p.rope = l.mixer == Mixer::full ? full_rope_ : sliding_rope_, p.sh = l.sh, p.kv = l.kv;
    gqa::prepare(p, rows, stream_);
    gqa::Attend a;
    a.q = q_, a.pos0 = pos0, a.sh = l.sh, a.kv = l.kv, a.out = mid_;
    const int64_t keys = l.sh.window > 0 ? std::min<int64_t>(l.sh.window, pos0 + rows) : pos0 + rows;
    const bool fast = cores && attend_chunk_ && attend_chunk_takes(l.sh);
    if (fast) attend_chunk(a, rows, stream_);
    const int most = std::max(1, static_cast<int>(scratch_bytes_ / gqa::attend_scratch_bytes(1, keys + rows, g_.n_kv)));
    for (int r = fast ? rows : 0; r < rows; r += most) {
        gqa::Attend part = a;
        part.q += static_cast<size_t>(r) * q, part.out += static_cast<size_t>(r) * q, part.pos0 += r;
        gqa::attend_rows(part, std::min(most, rows - r), scratch_, stream_);
    }
    gate_heads(mid_, wide_ + q + 2 * kv, l.in.width, rows, g_.n_head, g_.hd, stream_);
    return dense_.run(stream_, l.out, mid_, out, rows, cores, err);
}

bool Stage::mlp(const Layer& l, const float* x, float* out, int rows, bool cores, std::string& err) {
    if (!run(l.gate_up, x, wide_, rows, cores, err)) return false;
    basalt::oldgpu::swiglu_rows(wide_, rows, g_.n_ff, mid_, stream_);
    return dense_.run(stream_, l.down, mid_, out, rows, cores, err);
}

bool Stage::forward(const int32_t* tokens, int rows, int64_t pos0, bool cores, const Tap& tap, std::string& err) try {
    const core::OnDevice on(s_.device);
    if (rows < 1 || rows > s_.chunk || pos0 + rows > s_.context) return err = "rows outside the chunk or the context", false;
    if (!embed(tokens, rows, err)) return false;
    const size_t E = static_cast<size_t>(g_.n_embd);
    const auto pieces = [&](auto&& part) {
        for (int r = 0; r < rows; r += kPiece)
            if (!part(static_cast<size_t>(r) * E, std::min(kPiece, rows - r), pos0 + r)) return false;
        return true;
    };
    const auto end = [&](const float* post, const float* next) { end_sublayer(x_, y_, post, next, rows, g_.n_embd, g_.eps, xn_, stream_); };
    basalt::oldgpu::add_norm(x_, nullptr, layers_.front().norm, rows, g_.n_embd, g_.eps, xn_, stream_);
    for (size_t i = 0; i < layers_.size(); ++i) {
        const Layer& l = layers_[i];
        if (rows > s_.window && !stop_.go_on(stream_, err)) return false;
        if (!pieces([&](size_t at, int n, int64_t p) { return mix(l, xn_ + at, y_ + at, n, p, cores, err); })) return false;
        end(l.post, l.ffn_norm);
        if (!pieces([&](size_t at, int n, int64_t) { return mlp(l, xn_ + at, y_ + at, n, cores, err); })) return false;
        end(l.ffn_post, i + 1 < layers_.size() ? layers_[i + 1].norm : out_norm_);
        if (tap && !tap(static_cast<int>(i), x_, rows, err)) return false;
    }
    return good(cudaGetLastError(), "the forward", err);
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Stage::head(int row, int n, std::string& err, bool cores) {
    const core::OnDevice on(s_.device);
    if (n < 1 || n > s_.window) return err = "more rows than a window has", false;
    return dense_.run(stream_, head_, xn_ + static_cast<size_t>(row) * static_cast<size_t>(g_.n_embd), logits_, n, cores, err);
}

bool Stage::logits(int i, float* host, std::string& err) {
    const core::OnDevice on(s_.device);
    const size_t V = static_cast<size_t>(g_.n_vocab);
    if (!good(cudaMemcpyAsync(logits_h_, logits_ + static_cast<size_t>(i) * V, V * 4, cudaMemcpyDeviceToHost, stream_), "the logits", err) || !drain(err)) return false;
    std::memcpy(host, logits_h_, V * 4);
    return true;
}

bool Stage::shortlist(int i, int n, float temperature, model::ShortList& out, std::string& err) {
    out = {};
    if (n > basalt::oldgpu::most_top(g_.n_vocab)) return true;
    const core::OnDevice on(s_.device);
    if (!good(list_.queue(logits_ + static_cast<size_t>(i) * static_cast<size_t>(g_.n_vocab), g_.n_vocab, n, temperature, stream_), "the highest logits", err) || !drain(err)) return false;
    if (!basalt::oldgpu::add_listed(list_.host, n, 0, out)) out = {};
    return true;
}

}  // namespace basalt::models::lfm3::oldgpu
