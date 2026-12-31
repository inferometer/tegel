// src/models/gemma4/oldgpu/stage.hpp - a range of Gemma 4's layers on one card without FP8 tensor cores: its weights in the
// types the pack stores, its part of the conversation (the sliding-window layers' rings, the full layers' cells, which
// grow into the experts' last places), and the forward over a prompt chunk's rows or a decode window's. One class for the
// 26B with routed experts and the dense models; stages hand each other the residual rows (oldgpu/staged.hpp).
//
// A layer, as Basalt's Session::body (src/models/gemma4/session_forward.cpp) has it:
//   q, k, v = products of rms(x) * attn_norm; prepare; attend; o;  x += rms(o) * post_attention_norm
//   dense MLP: down(gelu(gate(m)) * up(m)), m = rms(x) * ffn_norm
//   experts:   router logits W rms(x) -> softmax, the top k renormalised, times the expert's scale; each expert reads
//              rms(x) * pre_ffw_norm_2; their weighted sum
//   x = (x + rms(rms(mlp) * post_ffw_norm_1 + rms(experts) * post_ffw_norm_2) * post_ffw_norm) * layer_scalar
// Rows of a decode window and of prompts up to 64 tokens: exact FP32 products with the CPU's bits. Longer prompts: the
// dense and expert products rounded (Dense, RowExperts). Where every card of the run has FP16 tensor cores the attention
// runs on them (oldgpu/gqa_cores.hpp): a longer prompt's with queries and weights rounded to FP16, every other row's
// with two FP16 terms each, within FP32's error; on GTX cards it is the FP32 kernel. The norms and the router stay FP32.
#pragma once

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "models/gemma4/oldgpu/kernels.hpp"
#include "models/gemma4/pack.hpp"
#include "oldgpu/dense.hpp"
#include "oldgpu/experts.hpp"
#include "oldgpu/head_part.hpp"
#include "oldgpu/memory.hpp"
#include "oldgpu/read_stop.hpp"
#include "oldgpu/row_experts.hpp"
#include "oldgpu/side_queues.hpp"
#include "oldgpu/staged_model.hpp"
#include "oldgpu/token_rows.hpp"
#include "oldgpu/top_logits.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::gemma4::oldgpu {
using basalt::oldgpu::Dense, basalt::oldgpu::HeadPart, basalt::oldgpu::Matrix, basalt::oldgpu::RoutedExperts;

class Stage {
public:
    using Rows = basalt::oldgpu::Feed;
    static constexpr int kPiece = Dense::kPiece;   ///< rows a layer's dense products take at once
    static constexpr int kFewRows = 64;            ///< a prompt of at most this many has the bits of single rows
    /// Cells a window layer's ring has beyond its window. A window layer's rows are prepared and attended this many at a
    /// time: each such group writes its cells and reads its window before the next group writes over the oldest ones, so a
    /// chunk of any length needs no longer ring and no second place for its own keys. A decode window of up to so many rows
    /// can also be cut short (keep) without a copy: every cell a kept row reads is still there.
    /// As many as a piece of a prompt's rows: on the tensor cores a piece is then one launch that fills the card (64 rows
    /// were 16 blocks of the 26B's), for 8 KB a position and layer of the 26B.
    static constexpr int kRingPast = kPiece;
    static constexpr size_t kScratch = size_t{48} << 20;   ///< bytes of the attention's scratch

    struct Setup {
        const Pack* pack = nullptr;
        const uint8_t* file = nullptr;     ///< the pack in host memory
        int device = 0;
        int helper = -1;                   ///< a helper card for the experts (--gpu-mode peer), or -1
        int first = 0, last = 0;           ///< layers [first, last)
        int64_t context = 0;
        int chunk = 0;                     ///< rows a prompt chunk has at most
        int window = 1;                    ///< rows a decoded forward has at most
        int chats = 1;                     ///< conversations side by side (--max-running); slot 0 is the single conversation's
        uint64_t keep_free = 0;
        int ring = 0;                      ///< RoutedExperts::Setup::ring
        double cpu_share = -1.0;           ///< RoutedExperts::Setup::cpu_share
        bool half_cores = false;           ///< every card of the run has FP16 tensor cores
        bool side_queues = true;           ///< a queue beside the main one may be used (--side-queues other than off): beside()
        bool prompt_once = false;          ///< a long prompt's attention rounds to FP16 once (--prompt-attention fast); else two terms
        int least_cc = 0;                  ///< the lowest compute capability of the run's cards: it decides a long prompt's products
        std::vector<std::pair<int32_t, int32_t>> ranked;   ///< (layer, expert), most used first
    };
    Stage() = default;
    ~Stage();
    Stage(const Stage&) = delete;
    Stage& operator=(const Stage&) = delete;

    /// What the runtime lacks for this model; empty when it runs.
    static std::string refusal(const Pack& pack);
    /// Device bytes open() takes on its card: without the resident experts, with the K/V of the whole context.
    struct Need {
        uint64_t weights = 0, kv = 0, buffers = 0;
        uint64_t kv_start = 0;             ///< of kv: what open() backs (the rings and the full cells' first step); the rest grows into experts' places
        uint64_t kv_token = 0;             ///< what one more position of context adds: the full layers' cells
        uint64_t later = 0;                ///< what the server takes afterwards: its copy of the rings
        int64_t experts = 0;               ///< of the stage's layers
        uint64_t expert_bytes = 0;         ///< theirs in the pack
        uint64_t all() const { return weights + kv + buffers + later; }
    };
    static bool need(const Setup& s, Need& n, std::string& err);
    /// The experts that fill() finds room for, for a dry run: on the stage's card in `left` bytes beside a Need and
    /// keep_free, and on its helper card (s.helper), which has `helper_free` bytes free now, from the next of the
    /// ranking on. `helper_fixed`: what the helper holds beside its experts.
    struct Residents {
        int64_t n = 0, helper_n = 0;
        uint64_t bytes = 0, helper_bytes = 0, helper_fixed = 0;
    };
    static bool residents(const Setup& s, uint64_t left, uint64_t helper_free, Residents& r, std::string& err);

    // oldgpu::StageOfLayers
    bool open(const Setup& s, std::string& err);
    bool reset(std::string& err);
    void stop_when(const std::function<bool()>& stop) { stop_.when(stop); }
    bool embed(const int32_t* tokens, int rows, int64_t pos0, std::string& err);
    bool take_rows(const float* host, int rows, std::string& err);
    bool give_rows(float* host, int rows, std::string& err);
    bool forward(int rows, int64_t pos0, Rows how, std::string& err);
    /// One decoded row of each of several conversations in one pass through the layers: row r is conversation
    /// slots[r] at its position positions[r], with its own cells in the attention. The dense, MLP, router and expert
    /// products run once over all rows.
    bool forward_slots(int rows, const int* slots, const int64_t* positions, std::string& err);
    /// The output head over the rows of a forward_slots(), into logits_ [0, rows).
    bool fused_head(int rows, std::string& err);
    /// Stores what a fused feed leaves for conversation `slot`, whose row was `row` of the pass. `has_head`: this
    /// stage carries the output head.
    void record_fused(int slot, int row, bool has_head);
    bool drain(std::string& err);
    /// The dense MLP of a layer with experts goes into a queue of its own, beside the router and the experts, which need nothing
    /// of it: for a single row (`one`), for the other rows computed one by one (`few`). The sums and their order stay.
    void beside(bool one, bool few) { beside_one_ = one && side_.is_open(), beside_few_ = few && side_.is_open(); }
    /// While on, rows leave nothing in what the experts' tier learns from tokens (RoutedExperts::uncounted).
    void uncounted(bool on) { experts_.uncounted(on); }
    bool keep(int kept, std::string& err);
    /// `rest` is not used: the output matrix is whole on the last stage's card (see docs/oldgpu/GEMMA4.md, not written).
    bool logits(int row, HeadPart* rest, float* host, std::string& err);
    bool shortlist(int row, HeadPart* rest, int n, float temperature, model::ShortList& out, std::string& err);
    void running_state(std::vector<core::DeviceRegion>& r) const;
    cudaStream_t stream() const { return stream_; }
    int device() const { return s_.device; }
    /// All the conversations' K/V on the card: the rings each, and the full layers' cells of every slot.
    uint64_t kv_bytes() const {
        const size_t chats = std::max<size_t>(1, chats_.size());
        uint64_t n = ring_bytes_ * chats;
        if (kv_.empty()) return n + whole_kv_bytes_ * chats;
        n += kv_.cell_backing();
        for (size_t i = 1; i < chats_.size(); ++i) n += chats_[i]->kv.cell_backing();
        return n;
    }
    basalt::oldgpu::ExpertTally tally() const { return n_moe_ > 0 ? basalt::oldgpu::tally_of(experts_) : basalt::oldgpu::ExpertTally{}; }
    bool moves_kv(int64_t positions, bool give_back) const {
        const core::PooledKv* kv = cur_kv();
        return kv != nullptr && !kv->empty() && experts_.moves_kv(positions, give_back, kv);
    }
    bool hold_kv(int64_t positions, bool give_back, bool& refused, std::string& err);
    bool copy_cells(void* to, const void* from, size_t bytes, bool to_host) const;
    /// The stage works on conversation `chat` from here on: its rings and full layers' cells, and what its last forward
    /// left for logits and keep(). Nothing is copied; slot 0's fields stay the stage's own.
    void select(int chat);

    int layers() const { return s_.last - s_.first; }
    int chunk() const { return s_.chunk; }
    bool on_cores() const { return cores_; }   ///< the attention runs on FP16 tensor cores
    const RoutedExperts& experts() const { return experts_; }
    /// The full layers' caches, in layer order: V alone where the keys are the values.
    struct FullCells {
        void *k = nullptr, *v = nullptr;
        int n_kv = 0, hd = 0;
    };
    std::vector<FullCells> full_cells() const;
    /// The bytes of the rings: what running_state() gives.
    uint64_t ring_bytes() const { return ring_bytes_; }

private:
    struct Layer {
        LayerShape sh;
        Cells kv;
        Rope rope;
        Matrix q, k, v, o, gate, up, down;
        /// q, k and v, and gate and up, as one matrix each where they lie one behind the other in one type (as_one); w null: not so
        Matrix qkv, gate_up;
        const float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr, *post_ffw = nullptr;
        const float *post_ffw1 = nullptr, *post_ffw2 = nullptr, *pre_ffw2 = nullptr, *scalar = nullptr;
        const float *router = nullptr, *expert_scale = nullptr;
        int moe = -1;                      ///< its index among the stage's layers with experts
    };
    struct ChunkRows {
        float *x = nullptr, *in = nullptr, *y = nullptr, *expert_in = nullptr, *routed = nullptr;
        float *weights = nullptr, *pairs = nullptr, *rlog = nullptr;
        int32_t* ids = nullptr;
        int rows = 0;
        uint64_t bytes = 0;
    };
    bool f32(const std::string& name, int64_t n, const float*& out, std::string& err) { return mem_.f32(pack_, name, n, out, err); }
    bool load(std::string& err);
    bool buffers(std::string& err);
    bool rope(int hd, int rot, double base, Rope& out, std::string& err);
    /// The buffers of `rows` rows of a chunk from `at` on.
    ChunkRows chunk_rows(uint8_t* at, int rows) const;
    void use_rows(const ChunkRows& c);
    /// A chunk of `rows` rows comes: its buffers are the stage's own, or lent ones.
    bool ready(int rows, std::string& err);
    bool experts_setup(RoutedExperts::Setup& e, std::string& err);
    /// A stage that counts: what load() and buffers() would take.
    bool count(const Setup& s, std::string& err);

    bool attention(const Layer& l, int rows, int64_t pos0, bool cores, std::string& err);
    bool attention_slots(const Layer& l, size_t layer_index, int rows, const int* slots, const int64_t* positions, std::string& err);
    bool forward_impl(int rows, int64_t pos0, const int* slots, const int64_t* positions, Rows how, std::string& err);
    /// The cells of layer `layer_index` of conversation `slot`: the live layer's for the current one, else its stored cells.
    basalt::oldgpu::gqa::Cells& cells_for(int slot, size_t layer_index);
    /// In queue `s`: the caller ties it to the main one.
    bool mlp(const Layer& l, int rows, bool cores, cudaStream_t s, std::string& err);
    /// The router's choices on their way to the host; then, behind them, whatever the caller queues while the host waits.
    bool route(const Layer& l, int rows, bool cores, std::string& err);
    bool run_experts(const Layer& l, int rows, Rows how, std::string& err);
    bool head(int row, std::string& err);

    Setup s_;
    Geometry g_;
    basalt::oldgpu::Tensors pack_;
    basalt::oldgpu::Memory mem_;
    basalt::oldgpu::ReadStop stop_;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t routed_ev_ = nullptr;
    basalt::oldgpu::SideQueues side_;
    bool beside_one_ = false, beside_few_ = false;   ///< beside()
    std::vector<Layer> layers_;
    int n_moe_ = 0;
    basalt::oldgpu::TokenRows table_;
    Matrix head_;
    const float* output_norm_ = nullptr;
    Rope rope_window_, rope_full_;
    Dense dense_;
    std::unique_ptr<basalt::oldgpu::RowExperts> expert_model_;
    RoutedExperts experts_;

    // the conversation
    struct Chat {
        std::vector<Cells> layers;         ///< each layer's cells (a window layer's ring, a full layer's cache)
        core::PooledKv kv;                 ///< its own full layers' cells where they grow into the experts' places
        int decoded = 0, logit_first = 0, logit_rows = 0;
        int fused_row = -1;                ///< with a fused feed: this conversation's row in logits_
    };
    core::SharedKvPool kv_pool_;
    core::PooledKv kv_;                    ///< slot 0's full layers' cells, which take the experts' last places as they grow
    std::vector<std::unique_ptr<Chat>> chats_;   ///< slots 0..n-1 with several; slot 0's live state is below
    int chat_ = 0;                         ///< the conversation the fields below hold
    int64_t kv_positions_ = 0;
    uint64_t ring_bytes_ = 0, whole_kv_bytes_ = 0, counted_kv_ = 0, counted_kv_start_ = 0;
    int decoded_ = 0;                      ///< rows of the last forward, if it decoded them
    int logit_first_ = 0, logit_rows_ = 0; ///< the rows of the last forward whose logits logits_ holds
    int fused_row_ = -1;                   ///< with a fused feed: the current conversation's row in logits_
    /// The current conversation's full layers' pooled cells, null where the stage's K/V does not grow.
    core::PooledKv* cur_kv() { return chat_ == 0 ? &kv_ : &chats_[static_cast<size_t>(chat_)]->kv; }
    const core::PooledKv* cur_kv() const { return chat_ == 0 ? &kv_ : &chats_[static_cast<size_t>(chat_)]->kv; }

    // a chunk's rows (use_rows): the stage's own, or lent by the experts for chunks over kPiece rows
    uint8_t* own_rows_ = nullptr;
    bool lends_ = false;
    bool cores_ = false;                   ///< the attention runs on FP16 tensor cores (oldgpu/gqa_cores.hpp)
    int rows_ = 0;
    float *x_ = nullptr, *in_ = nullptr, *y_ = nullptr, *expert_in_ = nullptr, *routed_ = nullptr;
    float *weights_ = nullptr, *pairs_ = nullptr, *rlog_ = nullptr;
    int32_t* ids_ = nullptr;
    // a piece's rows
    float *q_ = nullptr, *qp_ = nullptr, *k_ = nullptr, *v_ = nullptr, *gate_ = nullptr, *up_ = nullptr;
    float* one_ = nullptr;   ///< a single row's outputs of a matrix made of several: [q | k | v], then [gate | up]
    float* scratch_ = nullptr;
    float* logits_ = nullptr;
    basalt::oldgpu::RowList list_;
    // host memory the card reads or writes
    float *emb_h_ = nullptr, *h_h_ = nullptr, *pairs_h_ = nullptr, *logits_h_ = nullptr;
    int32_t* ids_h_ = nullptr;
    uint8_t* off_h_ = nullptr;
};

}  // namespace basalt::models::gemma4::oldgpu
