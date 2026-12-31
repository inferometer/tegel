// src/oldgpu/dflash2.cpp - see dflash2.hpp.
#include "oldgpu/dflash2.hpp"

#include "backend/common/weight_memory.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "oldgpu/blocks.hpp"
#include "oldgpu/pack_form.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace basalt::oldgpu {

namespace {

constexpr int kRank = 256;        ///< the selector's
constexpr int kContextRows = 256;  ///< rows of the context whose keys and values are made at once
constexpr int kBlockColumns = 2048;   ///< of a down matrix's part

}  // namespace

bool Dflash2::load(std::string& err) {
    const int64_t E = width_, q = static_cast<int64_t>(d_.n_head) * d_.hd, kv = static_cast<int64_t>(d_.n_kv) * d_.hd, dyn = 4 * E / d_.conv_group;
    const auto m = [&](const std::string& name, int64_t n_out, int64_t n_in, Matrix& to) { return mem_.matrix(s_.pack, name, n_out, n_in, to, err); };
    const auto f = [&](const std::string& name, int64_t n, const float*& to) { return mem_.f32(s_.pack, name, n, to, err); };
    PackTensor one;
    const bool whole = !s_.pack("fc.0.weight", one);   // a pack may hold a matrix a tap
    std::vector<MatrixName> taps, all;
    for (int j = 0; j < d_.taps; ++j) taps.push_back(whole ? MatrixName{"fc.weight", E, j, d_.taps} : MatrixName{"fc." + std::to_string(j) + ".weight", E});
    if (!mem_.join(s_.pack, taps, E, fc_.parts, err)) return false;
    if (!f("hidden_norm.weight", E, hidden_norm_) || !f("norm.weight", E, norm_) || !m("selector.hidden.weight", d_.rank, E, select_)) return false;
    if (d_.rank != kRank) return err = "the drafter's selector has rank " + std::to_string(d_.rank) + ", not 256", false;
    if (!pred_.open(s_.pack, "selector.pred", vocab_, kRank, err) || !succ_.open(s_.pack, "selector.succ", vocab_, kRank, err)) return false;
    for (int i = 0; i < d_.layers; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        Layer l;
        // in parts only where one product takes them: else each row of each part would be a product of its own
        const bool cut = d_.n_ff > kBlockColumns && d_.n_ff % kBlockColumns == 0 && d_.n_ff / kBlockColumns <= kMostParts;
        const int parts = cut && s_.half_cores && s_.pack(b + "ffn_down.weight", one) && Dense::sums(block_type(one.type), width_) ? d_.n_ff / kBlockColumns : 1;
        std::vector<MatrixName> down;
        for (int j = 0; j < parts; ++j) down.push_back({b + "ffn_down.weight", E, j, parts});
        all.push_back({b + "attn_k.weight", kv}), all.push_back({b + "attn_v.weight", kv});
        if (!mem_.stack(s_.pack, {{b + "attn_q.weight", q}, {b + "attn_k.weight", kv}, {b + "attn_v.weight", kv}}, E, l.qkv, l.qkv_at, err) ||
            !mem_.stack(s_.pack, {{b + "ffn_gate.weight", d_.n_ff}, {b + "ffn_up.weight", d_.n_ff}}, E, l.gate_up, l.gate_up_at, err) ||
            !mem_.join(s_.pack, down, d_.n_ff / parts, l.down.parts, err) || !m(b + "attn_output.weight", E, q, l.o) ||
            !m(b + "attn_conv.weight", dyn, E, l.conv_a) || !m(b + "ffn_conv.weight", dyn, E, l.conv_f) ||
            !f(b + "attn_norm.weight", E, l.attn_norm) || !f(b + "post_attention_norm.weight", E, l.ffn_norm) ||
            !f(b + "attn_q_norm.weight", d_.hd, l.q_norm) || !f(b + "attn_k_norm.weight", d_.hd, l.k_norm) ||
            !f(b + "attn_conv.base", 4 * E, l.base_a) || !f(b + "ffn_conv.base", 4 * E, l.base_f))
            return false;
        layers_.push_back(l);
    }
    return mem_.stack(s_.pack, all, E, kv_, kv_at_, err);
}

bool Dflash2::buffers(std::string& err) {
    const size_t R = static_cast<size_t>(s_.chunk), P = static_cast<size_t>(s_.piece > 0 ? s_.piece : s_.chunk), B = static_cast<size_t>(d_.block), E = static_cast<size_t>(width_);
    const size_t q = static_cast<size_t>(d_.n_head) * d_.hd, kv = static_cast<size_t>(d_.n_kv) * d_.hd, ff = static_cast<size_t>(d_.n_ff);
    const char* what = "the drafter's buffers";
    // a chunk's rows join before any of them is read; behind the window a few more cells, for windows whose last rows are dropped
    const int64_t cap = (std::max<int64_t>(d_.window, s_.chunk) + 2 * gqa::kKeys - 1) / gqa::kKeys * gqa::kKeys;
    from_.assign(static_cast<size_t>(s_.chats), 0);
    for (Layer& l : layers_) {
        l.kv.resize(static_cast<size_t>(s_.chats));
        for (gqa::Cells& c : l.kv)
            if (!mem_.cells(c, cap, kv, err)) return false;
    }
    const size_t V = static_cast<size_t>(s_.head_rows > 0 ? s_.head_rows : vocab_), parts = static_cast<size_t>(gqa::top_parts(static_cast<int64_t>(V)));
    uint8_t* scratch = nullptr;
    if (!mem_.rope(d_.hd, d_.rope_base, s_.context + d_.block, rope_, err) || !mem_.take(sum_, R * E, what, err) ||
        !mem_.take(tmp_, P * E, what, err) || (s_.hold > 0 && !mem_.take(held_, fc_.parts.size() * static_cast<size_t>(s_.hold) * E, what, err)) ||
        !mem_.take(kvs_, std::min(R, static_cast<size_t>(kContextRows)) * layers_.size() * 2 * kv, what, err) || !mem_.take(qkv_, B * (q + 2 * kv), what, err) ||
        !mem_.take(each_, std::max(fc_.parts.size(), layers_.front().down.parts.size()) * static_cast<size_t>(Dense::kSumRows) * E, what, err) ||
        !mem_.take(x_, B * E, what, err) || !mem_.take(masks_, (B - 1) * E, what, err) || !mem_.take(xn_, B * E, what, err) || !mem_.take(y_, B * E, what, err) || !mem_.take(b_, B * E, what, err) ||
        !mem_.take(dyn_, B * 4 * E / static_cast<size_t>(d_.conv_group), what, err) || !mem_.take(q_, B * q, what, err) || !mem_.take(gate_, B * std::max(2 * ff, q), what, err) ||
        !mem_.take(up_, B * ff, what, err) || !mem_.take(logits_, B * V, what, err) || !mem_.take(sel_, B * kRank, what, err) ||
        !mem_.take(scratch, gqa::attend_scratch_bytes(d_.block, d_.window + d_.block, d_.n_kv), what, err) || !mem_.take(top_, B * parts, what, err))
        return false;
    scratch_ = scratch;
    for (auto& slot : taps_h_) {
        slot.assign(static_cast<size_t>(s_.crossing), nullptr);
        for (float*& rows : slot)
            if (!mem_.take_host(rows, R * E, err)) return false;
    }
    mem_.room.rows = std::max({s_.chunk, s_.piece, d_.block});
    if (s_.few_types != 0) mem_.room.few = d_.block, mem_.room.few_types = s_.few_types;
    return mem_.take_host(top_h_, B * parts, err) && mem_.take_host(emb_h_, B * E, err) && mem_.take_host(sel_h_, B * kRank, err);
}

bool Dflash2::need(const Setup& s, uint64_t& bytes, std::string& err, uint64_t* context) {
    Dflash2 t;
    t.mem_.counting = true;
    t.s_ = s, t.d_ = s.shape, t.width_ = s.shape.width, t.vocab_ = s.shape.vocab;
    if (!t.load(err) || !t.buffers(err)) return false;
    std::vector<core::DeviceRegion> state;
    t.rings(state);
    bytes = t.mem_.counted() + t.mem_.room.bytes() + backend::WeightMemory::kBlock;
    if (context != nullptr) *context = core::RunningState::sum(state);
    return true;
}

bool Dflash2::open(const Setup& s, std::string& err) {
    s_ = s, d_ = s.shape, width_ = s.shape.width, vocab_ = s.shape.vocab;
    sh_.n_head = d_.n_head, sh_.n_kv = d_.n_kv, sh_.hd = d_.hd, sh_.rot = d_.hd / 2, sh_.window = d_.window;
    mem_.device = s.device, mem_.room.half_cores = s.half_cores;
    stream_ = s.stream;
    const core::OnDevice on(mem_.device);
    size_t before = 0, after = 0, all = 0;
    cudaMemGetInfo(&before, &all);
    if (!load(err) || !buffers(err) || !dense_.open(mem_.room, err)) return false;
    const std::vector<int32_t> masks(static_cast<size_t>(d_.block - 1), d_.mask_id);   // a block's rows after the anchor's are always these
    if (!s_.embed(masks.data(), d_.block - 1, emb_h_ + width_, err) ||
        !good(cudaMemcpy(masks_, emb_h_ + width_, static_cast<size_t>(d_.block - 1) * static_cast<size_t>(width_) * 4, cudaMemcpyHostToDevice), "the drafter's rows", err))
        return false;
    dense_.load(fc_);
    for (Matrix& m : kv_) dense_.load(m);
    dense_.load(select_);
    for (Layer& l : layers_) {
        for (std::vector<Matrix>* ms : {&l.qkv, &l.gate_up})
            for (Matrix& m : *ms) dense_.load(m);
        dense_.load(l.down);
        for (Matrix* m : {&l.o, &l.conv_a, &l.conv_f}) dense_.load(*m);
    }
    cudaMemGetInfo(&after, &all);
    bytes_ = before > after ? before - after : 0;
    return true;
}

// ---- the context ------------------------------------------------------------------------------------------------------

/// Tap j's rows through its block of the feature projection, into the sum. tmp_ holds a piece of rows, a tap may bring more.
bool Dflash2::project(int j, const float* x, int row0, int rows, bool cores, std::string& err) {
    if (first_ < 0) first_ = j;
    const size_t E = static_cast<size_t>(width_);
    const int piece = s_.piece > 0 ? s_.piece : s_.chunk;
    for (int r = 0; r < rows; r += piece) {
        const int n = std::min(piece, rows - r);
        float* sum = sum_ + static_cast<size_t>(row0 + r) * E;
        if (!dense_.run(stream_, fc_.parts[static_cast<size_t>(j)], x + static_cast<size_t>(r) * E, j == first_ ? sum : tmp_, n, cores, err)) return false;
        if (j != first_) add(sum, tmp_, static_cast<int64_t>(n) * width_, stream_);
    }
    return true;
}

bool Dflash2::side_by_side(const std::vector<Matrix>& m, const std::vector<int64_t>& at, int64_t width, const float* x, float* out, int rows, bool of_block, bool cores, std::string& err) {
    for (size_t i = 0; i < m.size(); ++i)
        if (!dense_.run(stream_, m[i], x, out + at[i], rows, of_block ? this->cores(m[i]) : cores, err, i > 0, width)) return false;
    return true;
}

/// Rows of page-locked memory to the card. A block's worth at most is read in place by a kernel: a copy would wait behind
/// the weights that are on their way to the card.
bool Dflash2::from_host(float* to, const float* host, int rows, std::string& err) {
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(width_);
    if (rows > d_.block) return good(cudaMemcpyAsync(to, host, n * 4, cudaMemcpyHostToDevice, stream_), "the drafter's rows", err);
    if (!good(cudaMemsetAsync(to, 0, n * 4, stream_), "the drafter's rows", err)) return false;
    add(to, host, static_cast<int64_t>(n), stream_);
    return true;
}

bool Dflash2::tap(int j, const float* x, int row0, int rows, bool cores, cudaStream_t from, int slot, std::string& err) try {
    if (from == nullptr && holding_)
        return good(cudaMemcpyAsync(held(j) + static_cast<size_t>(row0) * static_cast<size_t>(width_), x, static_cast<size_t>(rows) * static_cast<size_t>(width_) * 4, cudaMemcpyDeviceToDevice, stream_),
                    "the drafter's rows", err);
    if (from == nullptr) return project(j, x, row0, rows, cores, err);
    crossed_[slot] |= 1u << j;
    const size_t E = static_cast<size_t>(width_);
    return good(cudaMemcpyAsync(taps_h_[slot][static_cast<size_t>(j)] + static_cast<size_t>(row0) * E, x, static_cast<size_t>(rows) * E * 4, cudaMemcpyDeviceToHost, from), "the drafter's rows", err);
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Dflash2::begin(int rows, bool cores, cudaEvent_t after, float* spare, int slot, std::string& err) try {
    holding_ = rows <= std::min(s_.hold, d_.block);
    if (held_n_ > 0 && (!holding_ || held_n_ + rows > s_.hold) && !settle(err)) return false;
    first_ = -1;
    if (crossed_[slot] == 0) return true;
    const core::OnDevice on(mem_.device);
    if (after != nullptr && !good(cudaStreamWaitEvent(stream_, after, 0), "the drafter's rows", err)) return false;
    // without room of the caller's, a long forward goes in pieces through the room of the rows that wait: none does now
    const int piece = holding_ || spare != nullptr ? rows : static_cast<int>(fc_.parts.size()) * s_.hold;
    if (piece < 1) return err = "the drafter has no room for rows of another card", false;
    for (int j = 0; j < s_.crossing; ++j) {
        if ((crossed_[slot] >> j & 1u) == 0) continue;
        float* const to = holding_ ? held(j) : spare != nullptr ? spare : held_;
        for (int r = 0; r < rows; r += piece) {
            const int n = std::min(piece, rows - r);
            if (!from_host(to, taps_h_[slot][static_cast<size_t>(j)] + static_cast<size_t>(r) * static_cast<size_t>(width_), n, err)) return false;
            if (!holding_ && !project(j, to, r, n, cores, err)) return false;
        }
    }
    crossed_[slot] = 0;
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Dflash2::settle(std::string& err) try {
    const core::OnDevice on(mem_.device);
    const std::vector<Held> waiting = std::move(waiting_);
    waiting_.clear(), held_n_ = 0, holding_ = false;
    for (size_t i = 0; i < waiting.size();) {   // forwards whose rows follow one another, in one pass
        size_t e = i + 1;
        int rows = waiting[i].rows;
        for (; e < waiting.size() && waiting[e].at == waiting[i].at + rows && waiting[e].cores == waiting[i].cores; ++e) rows += waiting[e].rows;
        const int64_t E = width_;
        for (int r = 0; r < rows; r += Dense::kSumRows)
            if (!dense_.run(stream_, fc_, held_ + (waiting[i].at + r) * E, s_.hold * E, E, each_, sum_ + r * E, std::min(Dense::kSumRows, rows - r), waiting[i].cores, err)) return false;
        if (rows > 0 && !join({waiting.begin() + static_cast<std::ptrdiff_t>(i), waiting.begin() + static_cast<std::ptrdiff_t>(e)}, rows, waiting[i].cores, err)) return false;
        i = e;
    }
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

void Dflash2::drop(int64_t pos) {
    for (Held& h : waiting_)
        if (h.chat == chat_) h.rows = static_cast<int>(std::clamp<int64_t>(pos - h.pos0, 0, h.rows));
}

bool Dflash2::commit(int rows, int64_t pos0, bool cores, std::string& err) try {
    if (!holding_) return join({{0, rows, chat_, pos0, cores}}, rows, cores, err);
    waiting_.push_back({held_n_, rows, chat_, pos0, cores});
    held_n_ += rows;
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Dflash2::commit(const std::vector<Place>& rows, bool cores, std::string& err) try {
    std::vector<Held> pieces;
    for (const Place& p : rows) pieces.push_back({(holding_ ? held_n_ : 0) + static_cast<int>(pieces.size()), 1, p.chat, p.pos, cores});
    if (!holding_) return join(pieces, static_cast<int>(rows.size()), cores, err);
    waiting_.insert(waiting_.end(), pieces.begin(), pieces.end());
    held_n_ += static_cast<int>(rows.size());
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Dflash2::join(const std::vector<Held>& pieces, int rows, bool cores, std::string& err) {
    const core::OnDevice on(mem_.device);
    add_norm(sum_, nullptr, hidden_norm_, rows, width_, d_.eps, sum_, stream_);
    const int64_t kv = static_cast<int64_t>(d_.n_kv) * d_.hd, all = static_cast<int64_t>(layers_.size()) * 2 * kv;
    for (int r = 0; r < rows; r += kContextRows) {
        const int n = std::min(kContextRows, rows - r);
        if (!side_by_side(kv_, kv_at_, all, sum_ + static_cast<int64_t>(r) * width_, kvs_, n, false, cores, err)) return false;
        int first = 0;   // of the piece, among all rows
        for (size_t i = 0; i < pieces.size();) {
            // pieces of one conversation that follow one another in its text are one
            int m = pieces[i].rows;
            size_t e = i + 1;
            for (; e < pieces.size() && pieces[e].chat == pieces[i].chat && pieces[e].pos0 == pieces[i].pos0 + m; ++e) m += pieces[e].rows;
            const int from = std::max(first, r), to = std::min(first + m, r + n);
            if (from < to) before_write(pieces[i].chat);
            for (size_t l = 0; from < to && l < layers_.size(); ++l) {
                gqa::Prepare p;
                p.k = kvs_ + (from - r) * all + static_cast<int64_t>(2 * l) * kv, p.v = p.k + kv, p.ld = all;
                p.k_weight = layers_[l].k_norm, p.eps = d_.eps, p.pos0 = pieces[i].pos0 + (from - first), p.rope = rope_, p.sh = sh_;
                p.kv = layers_[l].kv[static_cast<size_t>(pieces[i].chat)];
                gqa::prepare(p, to - from, stream_);
            }
            first += m, i = e;
        }
    }
    return true;
}

void Dflash2::before_write(int chat) {
    if (s_.leaving == nullptr) return;
    std::vector<core::DeviceRegion> r;
    rings(chat, r);
    s_.leaving->before_write(r);
}

void Dflash2::rings(int chat, std::vector<core::DeviceRegion>& r) const {
    for (const Layer& l : layers_)
        for (const gqa::Cells& c = l.kv[static_cast<size_t>(chat)]; void* p : {c.k, c.v}) r.push_back({p, static_cast<size_t>(c.cap) * static_cast<size_t>(d_.n_kv) * static_cast<size_t>(d_.hd) * 2});
}

// ---- a block ----------------------------------------------------------------------------------------------------------

bool Dflash2::cores(const Matrix& m) const { return s_.half_cores && m.type != kBf16; }
bool Dflash2::layer(const Layer& l, int64_t pos, int B, std::string& err) {
    const int E = width_, groups = E / d_.conv_group;
    const int64_t ld = 4 * static_cast<int64_t>(groups);
    add_norm(x_, nullptr, l.attn_norm, B, E, d_.eps, xn_, stream_);
    if (!dense_.run(stream_, l.conv_a, xn_, dyn_, B, cores(l.conv_a), err)) return false;
    gqa::block_conv(xn_, dyn_, ld, l.base_a, B, E, d_.conv_group, b_, stream_);
    const int64_t q = static_cast<int64_t>(d_.n_head) * d_.hd, kv = static_cast<int64_t>(d_.n_kv) * d_.hd;
    const gqa::Cells& cells = l.kv[static_cast<size_t>(chat_)];
    if (!side_by_side(l.qkv, l.qkv_at, q + 2 * kv, b_, qkv_, B, true, false, err)) return false;
    gqa::Prepare p;
    p.q = qkv_, p.k = qkv_ + q, p.v = p.k + kv, p.ld = q + 2 * kv, p.q_weight = l.q_norm, p.k_weight = l.k_norm, p.q_out = q_;
    p.q_scale = 1.0f / std::sqrt(static_cast<float>(d_.hd)), p.eps = d_.eps, p.pos0 = pos, p.rope = rope_, p.sh = sh_, p.kv = cells;
    gqa::prepare(p, B, stream_);
    gqa::Attend a;
    a.q = q_, a.pos0 = pos, a.sh = sh_, a.kv = cells, a.last = d_.causal ? -1 : pos + B - 1, a.first = std::min(from_[static_cast<size_t>(chat_)], pos), a.out = gate_;
    gqa::attend_rows(a, B, scratch_, stream_);
    if (!dense_.run(stream_, l.o, gate_, y_, B, cores(l.o), err)) return false;
    gqa::block_conv(y_, dyn_ + 2 * groups, ld, l.base_a + 2 * E, B, E, d_.conv_group, b_, stream_);
    add_norm(x_, b_, l.ffn_norm, B, E, d_.eps, xn_, stream_);
    if (!dense_.run(stream_, l.conv_f, xn_, dyn_, B, cores(l.conv_f), err)) return false;
    gqa::block_conv(xn_, dyn_, ld, l.base_f, B, E, d_.conv_group, b_, stream_);
    if (!side_by_side(l.gate_up, l.gate_up_at, 2 * d_.n_ff, b_, gate_, B, true, false, err)) return false;
    swiglu_rows(gate_, B, d_.n_ff, up_, stream_);
    if (!dense_.run(stream_, l.down, up_, l.down.parts.front().n_in, d_.n_ff, each_, y_, B, cores(l.down.parts.front()), err)) return false;
    gqa::block_conv(y_, dyn_ + 2 * groups, ld, l.base_f + 2 * E, B, E, d_.conv_group, b_, stream_);
    add(x_, b_, static_cast<int64_t>(B) * E, stream_);
    return true;
}

bool Dflash2::draft(int32_t anchor, int64_t pos, int n, int32_t* ids, float* chance, int& made, std::string& err) try {
    made = 0;
    const core::OnDevice on(mem_.device);
    const int B = d_.block;
    const size_t E = static_cast<size_t>(width_);
    n = std::min(n, B - 1);
    if (n < 1) return true;
    const int rows = d_.causal ? n + 1 : B;   // a causal block's rows do not go by those after them
    if (held_n_ > 0 && !settle(err)) return false;
    if (!s_.embed(&anchor, 1, emb_h_, err) || !from_host(x_, emb_h_, 1, err) ||
        !good(cudaMemcpyAsync(x_ + E, masks_, static_cast<size_t>(rows - 1) * E * 4, cudaMemcpyDeviceToDevice, stream_), "a block", err))
        return false;
    before_write(chat_);
    for (const Layer& l : layers_)
        if (!layer(l, pos, rows, err)) return false;
    // row t scores the token after row t - 1's
    add_norm(x_ + E, nullptr, norm_, n, width_, d_.eps, xn_, stream_);
    int64_t V = vocab_;
    const int32_t* token_of = nullptr;
    if (s_.head != nullptr ? !dense_.run(stream_, *s_.head, xn_, logits_, n, cores(*s_.head) && s_.head->int8, err) : !s_.score(xn_, n, logits_, V, token_of, err)) return false;
    if (!dense_.run(stream_, select_, xn_, sel_, n, cores(select_), err)) return false;
    const size_t parts = static_cast<size_t>(gqa::top_parts(V));
    gqa::top_rows(logits_, V, n, V, top_, stream_);
    if (!good(cudaMemcpyAsync(top_h_, top_, static_cast<size_t>(n) * parts * sizeof(gqa::TopPart), cudaMemcpyDeviceToHost, stream_), "a block", err) ||
        !good(cudaMemcpyAsync(sel_h_, sel_, static_cast<size_t>(n) * kRank * 4, cudaMemcpyDeviceToHost, stream_), "a block", err) ||
        !good(cudaStreamSynchronize(stream_), "a block", err))
        return false;
    // the path: each row's best candidate by its logit and the selector's product with the token before it
    const int top = std::min(d_.top_k, gqa::kTopRow);
    std::vector<std::pair<float, int32_t>> best;
    float before[kRank], after[kRank];
    for (int32_t at = anchor; made < n; ++made) {
        const gqa::TopPart* p = top_h_ + static_cast<size_t>(made) * parts;
        best.clear();
        for (size_t i = 0; i < parts; ++i)
            for (int k = 0; k < gqa::kTopRow; ++k)   // of a part all, since some may name no token
                if (const int32_t id = std::isfinite(p[i].value[k]) ? token_of != nullptr ? token_of[p[i].id[k]] : p[i].id[k] : -1; id >= 0) best.emplace_back(p[i].value[k], id);
        const size_t held = std::min(best.size(), static_cast<size_t>(top));
        if (held == 0) {   // it costs the rest of the draft alone
            if (!std::exchange(told_invalid_, true)) log::warn("basalt drafter", "%s", "the drafter's logits held an invalid number: replies go on without such drafts");
            break;
        }
        std::partial_sort(best.begin(), best.begin() + static_cast<std::ptrdiff_t>(held), best.end(),
                          [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
        best.resize(held);
        pred_.row(at, before);
        const float* h = sel_h_ + static_cast<size_t>(made) * kRank;
        for (int i = 0; i < kRank; ++i) before[i] *= h[i];
        for (auto& [score, id] : best) {
            succ_.row(id, after);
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

}  // namespace basalt::oldgpu
