// src/models/qwen35/oldgpu/stage_experts.cpp - the stage's part for the routed-expert variant (qwen35moe, Qwen3.6-35B-A3B):
// the router, the layer's experts in the shared tier, the gated shared expert, and a K/V that grows into the experts' places.
// See stage.hpp.
//
// A layer's FFN, for rows x through the layer's second norm (the model's definition: Qwen's qwen3_5_moe, as llama.cpp's
// qwen35moe graph and Basalt's dense/forward_ops.hpp moe_apply have it; both MIT):
//   logits = R x            R: [n_expert + 1][n_embd], the router's rows and behind them the shared expert's gate row
//   the n_used largest of the first n_expert logits, the lower index among equals; their weights softmax over all experts,
//   divided by the chosen ones' sum (oldgpu::route_rows, Gate::softmax with norm)
//   out = sum_j w_j down_j (silu(gate_j x) * up_j x)  +  sigmoid(logits[n_expert]) * down_s (silu(gate_s x) * up_s x)
// Basalt clamps the chosen sum at 2^-14 from below. With softmax over n experts the n_used largest sum to at least
// n_used / n (8 / 256 here), so the clamp is never reached and the rule without it is the same function.
//
// Arithmetic: as the dense model's. A decoded window and a prompt of up to 64 tokens: FP32 with the bits of single rows, an
// expert the same wherever it runs (card, helper card, CPU). A longer prompt: the products rounded as oldgpu::Dense and the
// tier's rounded products do it, the router's product among them, so a long prompt may choose another expert where two
// logits are close; that follows the read's length alone, never where an expert lies.
#include "models/qwen35/oldgpu/stage.hpp"

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/spin_wait.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "oldgpu/blocks.hpp"
#include "oldgpu/chunk_buffers.hpp"
#include "oldgpu/growing_kv.hpp"
#include "oldgpu/routing.hpp"
#include "oldgpu/staged_model.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::models::qwen35::oldgpu {
namespace {

namespace attention_ops = basalt::oldgpu::attention;
using basalt::oldgpu::kBf16, basalt::oldgpu::matrix_bytes, basalt::oldgpu::matrix_tail, basalt::oldgpu::RoutedExperts;

constexpr uint32_t kF32 = 0;

bool good(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

/// `n` values of a BF16 or FP32 tensor as BF16; false when an FP32 value has bits BF16 does not hold.
bool as_bf16(uint32_t type, const uint8_t* from, size_t n, uint8_t* to) {
    if (type == static_cast<uint32_t>(kBf16)) return std::memcpy(to, from, n * 2), true;
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, from + 4 * i, 4);
        if ((u & 0xFFFFu) != 0) return false;
        const uint16_t h = static_cast<uint16_t>(u >> 16);
        std::memcpy(to + 2 * i, &h, 2);
    }
    return true;
}

}  // namespace

// ---- weights ----------------------------------------------------------------------------------------------------------

/// The router's rows and the shared expert's gate row as one BF16 matrix: one product gives a row's logits and its gate.
/// The GGUFs store both in FP32; the model's checkpoint is BF16, so those values are BF16 widened, which is checked here
/// value by value: a file whose router holds other FP32 values is refused, not rounded.
bool Stage::router_matrix(const std::string& p, Matrix& out, std::string& err) {
    const dense::Geometry& g = s_.pack->geo;
    const size_t E = static_cast<size_t>(g.n_embd), N = static_cast<size_t>(g.moe_experts);
    const std::string names[2] = {p + "ffn_gate_inp.weight", p + "ffn_gate_inp_shexp.weight"};
    const TensorInfo* t[2] = {s_.pack->find(names[0]), s_.pack->find(names[1])};
    const size_t count[2] = {N * E, E};
    for (int i = 0; i < 2; ++i) {
        if (t[i] == nullptr) return err = names[i] + " is missing", false;
        if ((t[i]->type != kF32 && t[i]->type != static_cast<uint32_t>(kBf16)) || t[i]->elements() != count[i] || t[i]->shape.empty() || t[i]->shape[0] != E)
            return err = names[i] + " of type " + t[i]->type_name() + " is not " + (i == 0 ? "the router's [n_expert][n_embd]" : "the shared expert's gate [n_embd]") + " in F32 or BF16", false;
    }
    out.type = kBf16;
    out.n_out = static_cast<int>(N + 1), out.n_in = static_cast<int>(E);
    out.tail = matrix_tail(out.type, static_cast<int64_t>(E));
    const uint64_t bytes = matrix_bytes(out.type, static_cast<int64_t>(N + 1), static_cast<int64_t>(E));
    if (bytes != (N + 1) * E * 2) return err = names[0] + ": rows of " + std::to_string(E) + " values have no BF16 product here", false;
    dense_room_.need(out.type, out.n_in);
    uint8_t* d = nullptr;
    if (!room(d, bytes + out.tail, names[0].c_str(), err)) return false;
    out.w = d;
    if (counting_) return true;
    std::vector<uint8_t> rows(bytes);
    for (int i = 0; i < 2; ++i)
        if (!as_bf16(t[i]->type, s_.pack->file->tensor_data(*t[i]), count[i], rows.data() + (i == 0 ? 0 : N * E * 2)))
            return err = names[i] + " holds FP32 values that BF16 does not: this runtime's router product is BF16, as the model's checkpoint is", false;
    if (!basalt::oldgpu::find_top(rows.data(), out)) return err = names[0] + ": its values span more than the FP16 products hold", false;
    return good(cudaMemcpy(d, rows.data(), bytes, cudaMemcpyHostToDevice), names[0].c_str(), err) &&
           (out.tail == 0 || good(cudaMemset(d + bytes, 0, out.tail), names[0].c_str(), err));
}

bool Stage::routed_weights(const std::string& p, Layer& l, std::string& err) {
    const int64_t E = s_.pack->geo.n_embd, F = s_.pack->geo.n_ff;   // n_ff: the shared expert's width (meta.hpp)
    return floats(p + "attn_norm.weight", E, l.attn_norm, err) && floats(p + "post_attention_norm.weight", E, l.ffn_norm, err) &&
           matrix({p + "ffn_gate_shexp.weight"}, F, E, l.mlp.gate, err) && matrix({p + "ffn_up_shexp.weight"}, F, E, l.mlp.up, err) &&
           matrix({p + "ffn_down_shexp.weight"}, E, F, l.mlp.down, err) && router_matrix(p, l.router, err);
}

// ---- memory -----------------------------------------------------------------------------------------------------------

/// The attention layers' caches, the drafter's among them: a range of the whole context for each key/value head's keys and
/// for its values, backed for the first positions now and further as the conversation grows (RoutedExperts::hold_kv), out
/// of the experts' last places. FP16, the precision the model's authors give no other for, unless --kv int8 asks for codes
/// of 8 bits (Setup::int8_kv).
bool Stage::caches_room(std::string& err) {
    constexpr uint64_t kPage = backend::WeightMemory::kPage;
    const uint64_t kRow = static_cast<uint64_t>(attention_ops::cell_words(cells_form())) * sizeof(uint16_t);
    const uint64_t heads = static_cast<uint64_t>(n_attention_) * static_cast<uint64_t>(attn_.kv_heads);
    grows_ = heads > 0;
    // one whole context's room, which every conversation's K/V shares (RoutedExperts::hold_kv), and the first step each backs at start
    kv_pages_ = 2 * heads * ((static_cast<uint64_t>(s_.context) * kRow + kPage - 1) / kPage * kPage);   // each range ends on a page of its own
    const uint64_t first = static_cast<uint64_t>(std::min<int64_t>(basalt::oldgpu::kKvStep, s_.context));
    kv_step_pages_ = 2 * heads * ((first * kRow + kPage - 1) / kPage * kPage);
    if (counting_ || !grows_) return true;
    const size_t nchats = std::max<size_t>(1, static_cast<size_t>(s_.chats));
    for (size_t c = 0; c < nchats; ++c) {
        core::PooledKv& kv = c == 0 ? kv_ : chats_[c]->kv;
        std::vector<uint16_t*>& keys = c == 0 ? head_k_ : chats_[c]->head_k;
        std::vector<uint16_t*>& values = c == 0 ? head_v_ : chats_[c]->head_v;
        for (uint64_t i = 0; i < heads; ++i)
            for (std::vector<uint16_t*>* of : {&keys, &values}) {
                void* at = kv.add(kRow, s_.context, err);
                if (at == nullptr) return false;
                // the kernels read a cell in words of 16 bytes (attention::Cache)
                if (reinterpret_cast<uintptr_t>(at) % 16 != 0) return err = "the K/V's ranges do not begin on a 16-byte boundary", false;
                of->push_back(static_cast<uint16_t*>(at));
            }
    }
    kv_pool_.pool.set_budget(UINT64_MAX);
    std::string none;
    bool refused = false;
    (void) kv_pool_.open_reservoir(none);   // without virtual memory the caches stay whole from the start
    for (size_t c = 0; c < nchats; ++c) {
        core::PooledKv& kv = c == 0 ? kv_ : chats_[c]->kv;
        if (!kv.empty() && !kv.back(std::min<int64_t>(basalt::oldgpu::kKvStep, s_.context), kv_pool_, stream_, refused, err)) return false;
    }
    return true;
}

/// A chunk's rows for the routed FFN. The device buffers of a chunk over kPiece rows are not the stage's: they lie in the
/// experts' last places for as long as such a chunk runs (ready), so written tokens and short prompts have those places for
/// experts. At Qwen3.6-35B-A3B's shape and 2,048 rows they are 146 MiB, 128 of them the pairs (calculated: 2048 x 8 x 2048 x 4 B).
/// The CPU computes experts for a few rows only; a helper card reads every row from host memory and returns its pairs
/// there for a short chunk.
Stage::RoutedRows Stage::routed_rows(uint8_t* at, int rows) const {
    const dense::Geometry& g = s_.pack->geo;
    const size_t R = static_cast<size_t>(rows), E = static_cast<size_t>(g.n_embd), k = static_cast<size_t>(g.moe_used);
    RoutedRows r;
    basalt::oldgpu::ChunkBuffers part(at);
    part(r.h, R * E), part(r.rlog, R * static_cast<size_t>(g.moe_experts + 1)), part(r.weights, R * k), part(r.ids, R * k), part(r.pairs, R * k * E);
    r.bytes = part.bytes();
    return r;
}

bool Stage::routed_buffers(std::string& err) {
    const dense::Geometry& g = s_.pack->geo;
    const size_t R = static_cast<size_t>(s_.chunk), E = static_cast<size_t>(g.n_embd), k = static_cast<size_t>(g.moe_used);
    const size_t H = s_.helper >= 0 ? R : std::min<size_t>(R, kFewRows);
    lends_ = s_.chunk > kPiece;
    const int own = lends_ ? kPiece : s_.chunk;
    if (!room(own_routed_, routed_rows(nullptr, own).bytes, "the experts' rows", err)) return false;
    if (!counting_) use_rows(routed_rows(own_routed_, own));
    return host_room(ids_h_, R * k, err) && host_room(off_h_, R * k, err) && host_room(h_h_, H * E, err) && host_room(pairs_h_, H * k * E, err);
}

bool Stage::ready(int rows, std::string& err) {
    const bool lent = rows > kPiece;
    if (!lends_ || lent == lent_now_) return true;
    if (!drain(err) || !experts_.ready(rows, routed_rows(nullptr, s_.chunk).bytes, err)) return false;
    use_rows(lent ? routed_rows(experts_.lent(), s_.chunk) : routed_rows(own_routed_, kPiece));
    lent_now_ = lent;
    return true;
}

RoutedExperts::Setup Stage::experts_setup() {
    const dense::Geometry& g = s_.pack->geo;
    const basalt::oldgpu::ExpertShape& all = s_.pack->experts;
    basalt::oldgpu::ExpertShape shape = all;
    shape.layers.assign(all.layers.begin() + s_.first, all.layers.begin() + s_.last);
    if (drafter_tier()) shape.layers.push_back(all.layers[static_cast<size_t>(g.n_layers)]);
    model_ = std::make_unique<basalt::oldgpu::RowExperts>(std::move(shape), basalt::oldgpu::ExpertActivation{}, "qwen35", s_.half_cores);
    RoutedExperts::Setup e;
    e.model = model_.get();
    e.blobs = s_.file != nullptr ? s_.file + s_.pack->experts_range.offset : nullptr;
    e.file = s_.pack->experts_range;
    e.all_layers = last(), e.divided = s_.first > 0 || !last();
    e.log = "basalt qwen35";
    e.max_rows = s_.chunk;
    e.rounds = s_.least_cc >= prefill::mmq::kLeastCc;
    e.full_chunks = s_.context > s_.chunk;
    e.device = s_.device;
    e.helper = s_.helper;
    e.stream = stream_;
    e.cpu_share = s_.cpu_share;
    if (!kv_.empty()) e.kv = &kv_, e.kv_pool = &kv_pool_, e.kv_positions = s_.context;
    for (size_t i = 1; i < chats_.size(); ++i)
        if (!chats_[i]->kv.empty()) e.more_kv.push_back(&chats_[i]->kv);
    e.kv_whole = e.more_kv.empty();   // several conversations keep their first steps and share one conversation's growth (Stage::need counts it)
    if (lends_) e.own_rows = kPiece, e.lent_bytes = routed_rows(nullptr, s_.chunk).bytes;
    for (const auto& [layer, expert] : s_.ranked) {
        if (layer >= s_.first && layer < s_.last) e.ranked.emplace_back(layer - s_.first, expert);
        else if (layer == g.n_layers && drafter_tier()) e.ranked.emplace_back(s_.last - s_.first, expert);
    }
    return e;
}

bool Stage::need(const Setup& s, Need& n, std::string& err) {
    Stage t;
    t.counting_ = true;
    if (!t.open(s, err)) return false;
    n = {};
    const size_t chats = std::max<size_t>(1, static_cast<size_t>(s.chats));
    n.kv = t.kv_pages_ + (chats > 1 ? (chats - 1) * t.kv_step_pages_ : 0);   // one whole context's room, and every further conversation's first step
    n.main = t.arena_need() + t.beside_ + n.kv;
    if (!t.moe()) return true;
    const RoutedExperts::Setup e = t.experts_setup();
    n.main += RoutedExperts::bytes(e, 0), n.helper = RoutedExperts::bytes(e, 1);
    n.experts = static_cast<int64_t>(e.ranked.size());
    for (const auto& [layer, expert] : e.ranked) n.expert_bytes += t.model_->shape().layers[static_cast<size_t>(layer)].bytes;
    return true;
}

bool Stage::residents(const Setup& s, uint64_t left, int64_t& n, uint64_t& bytes, std::string& err) {
    Stage t;
    t.counting_ = true;
    n = 0, bytes = 0;
    if (!t.open(s, err)) return false;
    if (!t.moe()) return true;
    RoutedExperts::places(t.experts_setup(), 0, static_cast<int64_t>(left > core::ExpertCache::kReadPast ? left - core::ExpertCache::kReadPast : 0), n, bytes);
    return true;
}

bool Stage::holds_all(const Setup& s, uint64_t free, bool& all, uint64_t& bytes, std::string& err) {
    Need n;
    int64_t held = 0;
    all = false, bytes = 0;
    if (!need(s, n, err)) return false;
    const uint64_t takes = n.main + s.keep_free;
    if (takes > free) return true;
    if (!residents(s, free - takes, held, bytes, err)) return false;
    all = held == n.experts;
    return true;
}

basalt::oldgpu::ExpertTally Stage::tally() const { return moe() ? basalt::oldgpu::tally_of(experts_) : basalt::oldgpu::ExpertTally{}; }

bool Stage::moves_kv_at(int slot, int64_t positions, bool give_back, bool left) const {
    if (!grows_) return false;
    if (slot >= 0 && slot != 0 && slot >= static_cast<int>(chats_.size())) return false;
    const core::PooledKv& kv = slot < 0 ? kv_now() : slot == 0 ? kv_ : chats_[static_cast<size_t>(slot)]->kv;
    return experts_.moves_kv(positions, give_back, &kv, left);
}

bool Stage::hold_kv_at(int slot, int64_t positions, bool give_back, bool& refused, std::string& err, bool left) {
    refused = false;
    if (!grows_) return true;
    if (slot >= 0 && slot != 0 && slot >= static_cast<int>(chats_.size())) return err = "no such conversation's K/V", false;
    const core::OnDevice on(s_.device);
    if (!drain(err)) return false;
    core::PooledKv& kv = slot < 0 ? kv_now() : slot == 0 ? kv_ : chats_[static_cast<size_t>(slot)]->kv;
    if (experts_.hold_kv(positions, give_back, refused, err, &kv, left)) return true;
    if (refused) err = "the K/V could not grow to " + std::to_string(positions) + " tokens on card " + std::to_string(s_.device) + ": " + err;
    return false;
}

// ---- the forward ------------------------------------------------------------------------------------------------------

bool Stage::routed(const Layer& l, float* out, int rows, Rows how, std::string& err) {
    const dense::Geometry& g = s_.pack->geo;
    const bool prompt = how != Rows::window, cores = how == Rows::long_prompt;
    const size_t R = static_cast<size_t>(rows), E = static_cast<size_t>(g.n_embd), k = static_cast<size_t>(g.moe_used);
    const int logits = g.moe_experts + 1;
    for (int r = 0; r < rows; r += kPiece)
        if (!dense_.run(stream_, l.router, h_ + static_cast<size_t>(r) * E, rlog_ + static_cast<size_t>(r) * static_cast<size_t>(logits), std::min(kPiece, rows - r), cores, err)) return false;
    // The shared expert goes into `out`. For written rows it may have a queue of its own (beside()): the card then works on it
    // while the routes cross and beside the routed experts, whose launches are short of blocks as its own are. It starts behind
    // the router, whose product may use the same scratch of the dense rows.
    const bool beside = !prompt && (rows == 1 ? beside_one_ : beside_few_);
    const cudaStream_t shared = beside ? side_[basalt::oldgpu::SideQueues::kQueues - 1] : stream_;
    const auto shared_expert = [&] {
        for (int r = 0; r < rows; r += kPiece) {
            const int n = std::min(kPiece, rows - r);
            const float* x = h_ + static_cast<size_t>(r) * E;
            const int64_t values = static_cast<int64_t>(n) * l.mlp.up.n_out;
            float *up = work_, *gate = work_ + values;
            if (!dense_.run(shared, l.mlp.up, x, up, n, cores, err) || !dense_.run(shared, l.mlp.gate, x, gate, n, cores, err, true)) return false;
            basalt::oldgpu::swiglu(gate, up, values, shared);
            if (!dense_.run(shared, l.mlp.down, up, out + static_cast<size_t>(r) * E, n, cores, err)) return false;
        }
        return true;
    };
    if (beside && !(good(side_.fork(stream_, basalt::oldgpu::SideQueues::kQueues), "the shared expert's queue", err) && shared_expert())) return false;
    basalt::oldgpu::RouteRule rule;
    rule.gate = basalt::oldgpu::RouteRule::Gate::softmax, rule.n_expert = g.moe_experts, rule.k = g.moe_used, rule.stride = logits;
    basalt::oldgpu::route_rows(rule, rlog_, rows, ids_, weights_, stream_);
    // the routes cross to the host, and the rows with them where the CPU or a helper card may compute experts
    const bool host_rows = !cores || s_.helper >= 0;
    if (!good(cudaMemcpyAsync(ids_h_, ids_, R * k * 4, cudaMemcpyDeviceToHost, stream_), "the routes", err) ||
        (host_rows && !good(cudaMemcpyAsync(h_h_, h_, R * E * 4, cudaMemcpyDeviceToHost, stream_), "the routes", err)) ||
        !good(cudaEventRecord(routed_ev_, stream_), "the routes", err))
        return false;
    if (!beside && !shared_expert()) return false;   // meanwhile
    cudaError_t e;
    for (core::SpinWait wait; (e = cudaEventQuery(routed_ev_)) == cudaErrorNotReady;) wait();
    if (!good(e, "the routes", err)) return false;
    RoutedExperts::Call c;
    c.layer = l.tier, c.rows = rows, c.prompt = prompt, c.rounded = cores;
    c.ids = ids_h_, c.x = h_, c.host_x = h_h_, c.out = pairs_, c.host_out = pairs_h_, c.off = off_h_;
    if (!experts_.run(c, err)) return false;
    if (beside && !good(side_.join(stream_, basalt::oldgpu::SideQueues::kQueues - 1), "the shared expert's queue", err)) return false;
    basalt::oldgpu::combine_pairs_gated(pairs_, pairs_h_, off_h_, weights_, rlog_ + g.moe_experts, logits, out, rows, g.moe_used, g.n_embd, out, stream_);
    return true;
}

}  // namespace basalt::models::qwen35::oldgpu
