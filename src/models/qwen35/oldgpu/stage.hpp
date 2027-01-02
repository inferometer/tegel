// src/models/qwen35/oldgpu/stage.hpp - a range of the model's layers on one card: their weights, their part of the
// conversation's state, and the forward over a prompt chunk's rows or a decoded window's. The last stage has the head and
// the pack's one-layer drafter. Stages hand each other the residual rows, and a block drafter those of its layers.
//
// A window keeps the recurrent state before it, so that keep() can drop its last rows.
//
// The routed-expert variant (qwen35moe, Qwen3.6-35B-A3B) has the same mixers and, where the dense model has an MLP, a
// router, the layer's experts in the shared tier (oldgpu/experts.hpp) and a gated shared expert (stage_experts.cpp). Its K/V
// grows with the conversation into the experts' last places, and the buffers that only a chunk over kPiece rows needs are
// lent from those places for that chunk, as Nemotron's and NemoChonk's stages do it (oldgpu/experts.hpp).
#pragma once

#include "backend/common/weight_memory.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/leaving_state.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/dense/model.hpp"
#include "oldgpu/invalid_flag.hpp"
#include "oldgpu/side_queues.hpp"
#include "oldgpu/attend.hpp"
#include "oldgpu/dense.hpp"
#include "oldgpu/experts.hpp"
#include "oldgpu/gdn.hpp"
#include "oldgpu/gdn_chunk.hpp"
#include "oldgpu/host_mlp.hpp"
#include "oldgpu/lent_cells.hpp"
#include "oldgpu/read_stop.hpp"
#include "oldgpu/row_experts.hpp"
#include "oldgpu/staged.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace basalt::models::qwen35::oldgpu {
using basalt::oldgpu::Dense, basalt::oldgpu::Matrix, basalt::oldgpu::Mlp;

/// The mapped pack and what it says of the model.
struct Pack {
    std::unique_ptr<GgufFile> file;
    std::unordered_map<std::string, const TensorInfo*> tensors;
    dense::Geometry geo;
    // the routed-expert variant: the pack's `experts` section and how each layer's experts lie in it, the model's layers and
    // behind them the drafter's layer, if the pack has its experts
    core::FileRange experts_range;
    basalt::oldgpu::ExpertShape experts;
    bool moe() const { return geo.moe_experts > 0; }
    /// Whether layer `tier` of the section is the drafter's.
    bool drafter_experts() const { return static_cast<int>(experts.layers.size()) > geo.n_layers; }
    const TensorInfo* find(const std::string& name) const {
        const auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : it->second;
    }
};

/// One row of a fused written pass: its conversation's slot and the position it is written at.
struct SlotRow {
    int slot = 0;
    int64_t pos = 0;
};

class Stage {
public:
    static constexpr int kWindow = 8;        ///< rows of a decoded window at most
    static constexpr int kLayerWindow = 4;   ///< with the one-layer drafter, where the MLPs may lie in host memory
    static constexpr int kFewRows = basalt::oldgpu::attention::kFewRows;   ///< a prompt of at most this many has the bits of single rows
    /// Called when a layer of Setup::taps has ended: its residual rows on the stage's card and stream.
    using Tap = std::function<bool(int layer, const float* x, int rows, std::string& err)>;
    struct Setup {
        const Pack* pack = nullptr;
        const uint8_t* file = nullptr;       ///< the pack in host memory, for the routed experts
        int device = 0;
        int first = 0, last = 0;             ///< layers [first, last)
        int64_t context = 0;
        int chunk = 0;                       ///< rows of a prompt chunk at most
        int window = 1;                      ///< rows of a decoded window at most
        bool mtp = false;                    ///< the last stage holds the pack's one-layer drafter
        std::vector<int> taps;               ///< the layers whose rows a forward's Tap gets
        int hosted = 0;                      ///< of its layers, spread over them, keep their MLP in host memory
        int threads = 0;                     ///< for those (0: as many as the CPU has cores)
        bool half_cores = false;             ///< every card of the run has FP16 tensor cores, for a long prompt
        bool int8_kv = false;                ///< --kv int8: the attention's cells as codes of 8 bits (attention::Cells::int8), off unless asked for
        bool few_codes = false;              ///< the other rows meet weights of the types IQ1 to IQ3 in 8 bits (Dense::Room::few), on every card
        bool few_fine = false;               ///< with few_codes: every type q16_rows.hpp has, in 16 bits instead (Dense::Room::few_fine)
        // the routed experts' (RoutedExperts::Setup)
        int helper = -1;                     ///< a card that holds and computes experts beside this one
        uint64_t keep_free = 0;              ///< device bytes the resident experts leave free
        double cpu_share = -1.0;
        int chats = 1;                       ///< conversations side by side (--max-running): a state and K/V each
        int least_cc = 0;                    ///< the lowest compute capability of the run's cards, which decides a long prompt's products
        std::vector<std::pair<int32_t, int32_t>> ranked;   ///< (layer of the tier, expert), most used first
    };
    /// What the runtime lacks for this model; empty when it runs.
    static std::string refusal(const dense::Geometry& g);
    Stage() = default;
    ~Stage();
    Stage(const Stage&) = delete;
    Stage& operator=(const Stage&) = delete;
    /// See Conversation::stop_when.
    void stop_when(const std::function<bool()>& stop) { stop_.when(stop); }
    bool open(const Setup& s, std::string& err);
    /// Device bytes open() takes; 0 with `err`.
    static uint64_t need(const Setup& s, std::string& err);
    /// The same in parts, for a model with routed experts: without the resident experts, which take what is left.
    struct Need {
        uint64_t main = 0, helper = 0;       ///< on the stage's card (the K/V of the whole context included) and on its helper
        uint64_t kv = 0;                     ///< of main, the K/V
        int64_t experts = 0;                 ///< of the stage's layers
        uint64_t expert_bytes = 0;           ///< theirs in the pack
    };
    static bool need(const Setup& s, Need& n, std::string& err);
    /// The experts fill() finds room for in `left` bytes of the stage's card, and their bytes there: a place is larger than
    /// the expert's bytes in the pack (RoutedExperts::places).
    static bool residents(const Setup& s, uint64_t left, int64_t& n, uint64_t& bytes, std::string& err);
    /// Whether a card with `free` bytes holds the stage and a place for every expert of its layers; `bytes`: the places'.
    /// What `--gpu-mode auto` asks before it divides the layers. False with `err` when the stage cannot be counted.
    static bool holds_all(const Setup& s, uint64_t free, bool& all, uint64_t& bytes, std::string& err);
    bool reset(std::string& err);

    /// The rows' residuals from host memory, and to it (which waits for the work queued).
    bool take(const float* host, int rows, std::string& err);
    bool give(float* host, int rows, std::string& err);
    bool drain(std::string& err);
    /// How a prompt's rows are computed: as a window's, or, in a long prompt, rounded to 8 and 16 bits for the integer and tensor cores.
    enum class Rows { window, prompt, long_prompt };
    /// The layers over `rows` rows from position pos0, moving the state past them. `tap` (may be empty): see Tap. `unread`:
    /// logits() is asked of none of the rows; where no drafter reads them either, the model's last layer leaves its cells alone.
    bool forward(int rows, int64_t pos0, Rows how, const Tap& tap, bool unread, std::string& err);
    /// One written token of each of `rows` distinct conversations in one pass: the projections, MLP, router and routed
    /// experts run over all rows together (exact few-row arithmetic), while each row's GDN scan and attention use its own
    /// conversation's state and K/V at its own position. One card, no windows: the fused path of several conversations.
    bool forward_slots(int rows, const SlotRow* at, std::string& err);
    /// Leaves the state as after the first `rows` rows of the last window.
    bool keep(int rows, std::string& err);
    /// The state was written over with that of another position.
    void restored(int64_t position) { forward_rows_ = 0, followed_ = position > 0 ? position - 1 : 0; }
    /// Conversation `chat` of Setup::chats becomes the one the stage works on: its recurrent state, its K/V and the
    /// last forward's position. Launches queued for the one before are expected to have settled (Model::select).
    void select(int chat);

    // the last stage
    /// Every row of the last window's logits; their likeliest tokens to `best`.
    bool heads(int32_t* best, std::string& err);
    /// The logits of row `row` of the last forward, a prompt's or, after heads(), a window's.
    bool logits(int row, bool prompt, float* host, std::string& err);
    /// The drafter's cell c holds the hidden row of position c joined with the token after it: `next` has the embeddings of the
    /// tokens after positions followed() .. followed() + rows - 1, each a row of the last forward or the one before it.
    bool follow(const float* next, int rows, Rows how, std::string& err);
    int64_t followed() const { return followed_; }
    /// The token expected after the last one followed or chained, with its chance.
    bool drafted(int32_t& id, float& chance, std::string& err);
    /// Goes on from drafted() with its token's embedding, in cell `cell`.
    bool chain(const float* next, int64_t cell, std::string& err);

    // pictures
    /// Memory of the card for a picture's encoder until give_back(): free memory that leaves `spare` free, else the end of
    /// the KV cache, whose cells below `positions` wait in host memory meanwhile. Null: neither has `bytes`.
    uint8_t* lend(uint64_t bytes, uint64_t spare, int64_t positions);
    bool lent() const { return lent_.lent(); }
    bool give_back(std::string& err);
    /// The angles of positions [from, end): `rows` [end - from][rot / 2][2], as buffers() makes them for a text.
    bool turns(int64_t from, int64_t end, const float* rows, std::string& err);

    /// Layer after layer, so that a saved state has the same bytes wherever the cards divide the layers.
    void running_state(std::vector<core::DeviceRegion>& r) const;
    core::LeavingState* leaving() const { return &leaving_; }
    /// The keys and values of each head of each attention layer, the one-layer drafter's last: a position after the other from 0 on.
    std::vector<basalt::oldgpu::attention::Cache> caches() const;
    cudaStream_t stream() const { return stream_; }
    int device() const { return s_.device; }
    /// Whether the run is on one RTX 20 card: sm_75 with tensor cores (a GTX 16 card is sm_75 without them), no second card.
    bool one_rtx20() const { return s_.least_cc == 75 && s_.half_cores && s_.helper < 0; }
    int first() const { return s_.first; }
    /// Room for a chunk's rows that nothing uses between take() and the forward.
    float* spare_rows() const { return update_; }
    int layers() const { return s_.last - s_.first; }
    const Matrix& head_matrix() const { return head_; }
    /// The types --row-inputs int8 rounds for: the K types, IQ4 and NVFP4 too, which this model's files were measured with
    /// (docs/oldgpu/QWEN38_27B.md).
    static constexpr uint64_t kInt8Types = basalt::oldgpu::kFewLow | basalt::oldgpu::kFewMore | basalt::oldgpu::few_types({backend::QuantFormat::NVFP4});
    const basalt::oldgpu::Dense::Room& dense_room() const { return dense_room_; }
    /// The K/V's bytes: with several conversations one context's room for the routed variant (they share it), and every
    /// conversation's own cells for the dense model.
    uint64_t kv_bytes() const { return kv_bytes_ * (grows_ ? 1 : std::max<size_t>(1, chats_.size())); }
    /// Of the MLPs in host memory.
    uint64_t hosted_bytes() const { return host_.held(); }
    /// The routed experts' places and counts; empty for the dense model.
    basalt::oldgpu::ExpertTally tally() const;
    const basalt::oldgpu::RoutedExperts& experts() const { return experts_; }
    /// While on, rows leave nothing in what the experts' tier learns from tokens (RoutedExperts::uncounted).
    void uncounted(bool on) { experts_.uncounted(on); }
    /// Whether prompt chunks over kPiece rows borrow experts' places for their buffers.
    bool lends() const { return lends_; }
    /// The shared expert of a single written row, and of a window's rows, in a queue of its own beside the router and the routed experts.
    void beside(bool one, bool few) { beside_one_ = one && side_.is_open(), beside_few_ = few && side_.is_open(); }
    /// Room in the K/V for the first `positions` positions (RoutedExperts::hold_kv), with nothing of the stage under way;
    /// moves_kv(): whether anything has to move for it. The dense model's K/V is whole from the start.
    bool moves_kv(int64_t positions, bool give_back, bool left = false) const { return moves_kv_at(-1, positions, give_back, left); }
    bool hold_kv(int64_t positions, bool give_back, bool& refused, std::string& err, bool left = false) { return hold_kv_at(-1, positions, give_back, refused, err, left); }
    /// The same for conversation `slot`'s K/V, whichever conversation the stage works on now (`slot` 0 is the first).
    bool hold_kv_slot(int slot, int64_t positions, bool give_back, bool& refused, std::string& err, bool left = false) {
        return hold_kv_at(slot, positions, give_back, refused, err, left);
    }
    bool moves_kv_slot(int slot, int64_t positions, bool give_back, bool left = false) const {
        return moves_kv_at(slot, positions, give_back, left);
    }

private:
    bool hold_kv_at(int slot, int64_t positions, bool give_back, bool& refused, std::string& err, bool left);
    bool moves_kv_at(int slot, int64_t positions, bool give_back, bool left) const;
    static constexpr int kPiece = Dense::kPiece;   ///< rows a layer takes at once
    static constexpr int kDraftVocab = 65536;      ///< the head's first rows, which a draft reads: ids run roughly by frequency

    struct Layer {
        bool recurrent = false;
        int state = -1;                      ///< its index among this stage's layers of its kind
        const float *attn_norm = nullptr, *ffn_norm = nullptr;
        Mlp mlp;                             ///< on the card, unless
        int hosted = -1;                     ///< its place in host_
        // gated delta net
        Matrix qkv, z, ab, out;              ///< ab: alpha's rows, then beta's
        Matrix qkv_z;                        ///< qkv's rows, then z's, as one (as_one())
        basalt::oldgpu::gdn::Weights gdn;
        // attention
        Matrix q, k, v, o;
        Matrix kvq;                          ///< k's rows, then v's and q's, as one (as_one())
        const float *q_norm = nullptr, *k_norm = nullptr;
        // routed experts: `mlp` is the shared expert
        Matrix router;                       ///< BF16 [n_expert + 1][n_embd]: the router's rows, then the shared expert's gate
        int tier = -1;                       ///< its layer in this stage's tier
    };

    template <class T>
    bool room(T*& p, size_t count, const char* what, std::string& err);
    template <class T>
    bool host_room(T*& p, size_t count, std::string& err);
    bool floats(const std::string& name, int64_t n, const float*& out, std::string& err);
    bool row_scales(std::initializer_list<std::string> names, std::vector<float>& out, std::string& err);
    bool scales(std::initializer_list<std::string> names, Matrix& out, std::string& err);
    /// The rows of `names`' matrices of n_in columns, one below another; without `card` where the pack is mapped.
    bool matrix(std::initializer_list<std::string> names, int64_t n_out, int64_t n_in, Matrix& out, std::string& err, bool card = true);
    /// `parts` (the matrices of `names`, just loaded one after the other, their rows where they stay) as one matrix with
    /// a scale a row: a written row then takes one launch for them. Only NVFP4, where the small launches left the card
    /// half idle; `out` keeps n_out 0 otherwise.
    bool as_one(std::initializer_list<std::string> names, std::initializer_list<const Matrix*> parts, Matrix& out, std::string& err);
    bool attention_weights(const std::string& p, Layer& l, std::string& err);
    bool mlp_weights(const std::string& p, Layer& l, bool card, std::string& err);
    /// A layer's router and shared expert (stage_experts.cpp).
    bool routed_weights(const std::string& p, Layer& l, std::string& err);
    bool router_matrix(const std::string& p, Matrix& out, std::string& err);
    bool caches_room(std::string& err);
    bool routed_buffers(std::string& err);
    /// The routed FFN's device buffers for chunks of `rows` rows, from `at` on (from null only their bytes).
    struct RoutedRows {
        float *h = nullptr, *rlog = nullptr, *weights = nullptr, *pairs = nullptr;
        int32_t* ids = nullptr;
        uint64_t bytes = 0;
    };
    RoutedRows routed_rows(uint8_t* at, int rows) const;
    void use_rows(const RoutedRows& r) { h_ = r.h, rlog_ = r.rlog, weights_ = r.weights, pairs_ = r.pairs, ids_ = r.ids; }
    /// Before the routed FFN of `rows` rows, with no work on the stage's stream: its buffers are the stage's own, or, for a
    /// chunk over kPiece rows, lie in the experts' last places (RoutedExperts::ready), which a shorter one gives back.
    bool ready(int rows, std::string& err);
    basalt::oldgpu::RoutedExperts::Setup experts_setup();
    /// The FFN of a layer with routed experts over the chunk's rows in h_: router, experts, the gated shared expert; their sum to `out`.
    bool routed(const Layer& l, float* out, int rows, Rows how, std::string& err);
    /// The cache of the stage's `i`-th attention layer, the drafter's last.
    basalt::oldgpu::attention::Cache cache(int i) const;
    bool load(std::string& err);
    bool buffers(std::string& err);
    size_t arena_need() const;

    // a piece's rows from normed_ to `out`; `cores`: see Dense::run
    bool recurrent(const Layer& l, float* out, int rows, bool window, bool cores, std::string& err);
    /// Without `out` the rows only leave their cells.
    bool attention(const Layer& l, float* out, int rows, int64_t pos0, bool cores, std::string& err);
    bool mlp(const Layer& l, float* out, int rows, bool cores, std::string& err);
    /// A fused pass's mixers: batched projections, per-row GDN state and attention over each row's conversation's cells.
    bool recurrent_slots(const Layer& l, float* out, int rows, const SlotRow* at, std::string& err);
    bool attention_slots(const Layer& l, float* out, int rows, const SlotRow* at, std::string& err);
    float* state_slot(int slot, const Layer& l) const;
    float* history_slot(int slot, const Layer& l) const;
    basalt::oldgpu::attention::Cache cache_slot(int slot, int i) const;
    /// The drafter over a piece's rows; without `answer` they only leave their cells.
    bool draft_rows(float* hidden, const float* next, int64_t cell0, int rows, bool answer, bool cores, std::string& err);
    float* state(const Layer& l, int which) const { return gdn_state_[which] + static_cast<size_t>(l.state) * gdn_.state_floats(); }
    float* history(const Layer& l, int which) const { return gdn_history_[which] + static_cast<size_t>(l.state) * gdn_.history_floats(); }
    bool windows() const { return s_.window > 1; }
    bool moe() const { return s_.pack->moe(); }
    /// Whether the last stage's tier has the drafter's experts as its last layer.
    bool drafter_tier() const { return moe() && last() && s_.mtp && s_.pack->drafter_experts(); }
    bool last() const { return s_.last == s_.pack->geo.n_layers; }

    Setup s_;
    bool counting_ = false;                  ///< room() counts and gives nothing
    uint8_t* arena_ = nullptr;               ///< every weight and buffer room() gives
    size_t arena_bytes_ = 0, used_ = 0;
    uint64_t beside_ = 0;                    ///< device bytes the parts below take themselves
    mutable core::LeavingState leaving_;     ///< running_state()'s way to the host
    basalt::oldgpu::ReadStop stop_;
    basalt::oldgpu::InvalidFlag invalid_;   ///< raised by a row of the residual
    cudaStream_t stream_ = nullptr;
    std::vector<void*> owned_host_;
    std::vector<Layer> layers_;
    int n_recurrent_ = 0, n_attention_ = 0;  ///< the one-layer drafter's among the latter
    basalt::oldgpu::gdn::Shape gdn_;
    basalt::oldgpu::attention::Shape attn_;
    Dense dense_;
    Dense::Room dense_room_;
    basalt::oldgpu::HostMlps host_;
    std::vector<std::vector<uint8_t>> made_; ///< matrices on their way into host_ that the pack holds in another form
    size_t host_place_ = 0;                  ///< the largest of them
    float* mlp_h_ = nullptr;                 ///< page-locked: a window's rows on the way to the CPU and back
    Matrix head_, draft_head_;
    const float* output_norm_ = nullptr;
    // the one-layer drafter
    Matrix fc_;
    Layer draft_;
    const float *token_norm_ = nullptr, *hidden_norm_ = nullptr, *draft_norm_ = nullptr;

    // the conversation
    float *gdn_state_[2] = {nullptr, nullptr}, *gdn_history_[2] = {nullptr, nullptr};   ///< the second pair with windows only
    int now_ = 0;                            ///< which pair holds the state
    basalt::oldgpu::attention::Cells cells_form() const { return s_.int8_kv ? basalt::oldgpu::attention::Cells::int8 : basalt::oldgpu::attention::Cells::fp16; }
    uint16_t *kv_k_ = nullptr, *kv_v_ = nullptr;
    uint64_t kv_bytes_ = 0;
    basalt::oldgpu::LentCells lent_;         ///< the cache's end with a picture's encoder
    // the routed-expert variant's K/V: a range a head, backed as the conversation grows
    bool grows_ = false;
    std::vector<uint16_t*> head_k_, head_v_;   ///< [attention layer][key/value head]
    uint64_t kv_pages_ = 0;                  ///< device bytes of the whole context's, which the arena does not hold
    uint64_t kv_step_pages_ = 0;             ///< of one conversation's first step, backed at start (each conversation has one)
    core::SharedKvPool kv_pool_;
    core::PooledKv kv_;                       ///< the first conversation's K/V; further ones in chats_[i]->kv
    /// A conversation that waits while another runs: its recurrent state, its K/V and the last forward's window fields.
    struct Chat {
        float *gdn_state = nullptr, *gdn_history = nullptr;   ///< one state per conversation: windows are for one conversation
        uint16_t *kv_k = nullptr, *kv_v = nullptr;          ///< dense model's cells
        core::PooledKv kv;                                  ///< routed model's K/V
        std::vector<uint16_t*> head_k, head_v;              ///< its key/value ranges by attention layer and head
        int64_t forward_pos = 0;
        int forward_rows = 0;
        int64_t followed = 0;
    };
    std::vector<std::unique_ptr<Chat>> chats_;  ///< by conversation where several; the first one's fields stay the members above
    int chat_ = 0;
    core::PooledKv& kv_now() { return chat_ == 0 ? kv_ : chats_[static_cast<size_t>(chat_)]->kv; }
    const core::PooledKv& kv_now() const { return chat_ == 0 ? kv_ : chats_[static_cast<size_t>(chat_)]->kv; }
    // routed experts
    std::unique_ptr<basalt::oldgpu::RowExperts> model_;
    basalt::oldgpu::RoutedExperts experts_;
    cudaEvent_t routed_ev_ = nullptr;
    basalt::oldgpu::SideQueues side_;   // the last one for the shared expert
    bool beside_one_ = false, beside_few_ = false;
    bool lends_ = false;                     ///< chunks over kPiece rows borrow experts' places for the buffers below
    bool lent_now_ = false;                  ///< they point into the lent places
    uint8_t* own_routed_ = nullptr;          ///< the stage's own: a chunk's, or kPiece rows' where the longer ones are lent
    float *h_ = nullptr;                     ///< a chunk's rows through the FFN's norm
    float *rlog_ = nullptr, *weights_ = nullptr, *pairs_ = nullptr;   ///< [rows][n_expert + 1], [rows][n_used], [rows * n_used][n_embd]
    int32_t* ids_ = nullptr;
    float *h_h_ = nullptr, *pairs_h_ = nullptr;   ///< page-locked: the rows whose experts the CPU or the helper computes
    int32_t* ids_h_ = nullptr;
    uint8_t* off_h_ = nullptr;
    float* carried_ = nullptr;               ///< the hidden row of the last position, for the drafter

    // rows
    float *x_ = nullptr, *update_ = nullptr;  ///< of a chunk
    float *normed_ = nullptr, *work_ = nullptr;   ///< of a piece
    float *raw_log_ = nullptr, *h_log_ = nullptr, *ab_log_ = nullptr;   ///< [recurrent layers][window rows]
    float *turns_ = nullptr;
    void* attend_scratch_ = nullptr;
    uint8_t* gdn_chunks_ = nullptr;   ///< the scratch of gdn_chunk.hpp for a piece; null: the row form reads prompts too
    float* hidden_ = nullptr;                ///< the last forward's rows through the output norm, the last stage's
    int64_t forward_pos_ = 0;
    int forward_rows_ = 0;                   ///< 0: hidden_ holds none
    int64_t followed_ = 0;                   ///< the drafter's cells filled
    float *next_ = nullptr, *draft_x_ = nullptr, *draft_update_ = nullptr;   ///< the drafter's, of a piece
    float* draft_out_ = nullptr;             ///< its last row, normed
    float *logits_ = nullptr, *draft_logits_ = nullptr, *log_chance_ = nullptr;
    int32_t* best_ = nullptr;
    float *logits_h_ = nullptr, *log_chance_h_ = nullptr;
    int32_t* best_h_ = nullptr;
};

template <class T>
bool Stage::room(T*& p, size_t count, const char* what, std::string& err) {
    constexpr size_t kAlign = backend::WeightMemory::kAlign;
    const size_t at = used_;
    used_ += (count * sizeof(T) + kAlign - 1) / kAlign * kAlign;
    if (counting_) return true;
    if (used_ > arena_bytes_) return err = std::string(what) + ": past the memory planned for the stage", false;
    p = reinterpret_cast<T*>(arena_ + at);
    return true;
}

template <class T>
bool Stage::host_room(T*& p, size_t count, std::string& err) {
    if (counting_) return true;
    void* v = nullptr;
    if (const cudaError_t e = cudaHostAlloc(&v, count * sizeof(T), cudaHostAllocMapped | cudaHostAllocPortable); e != cudaSuccess)
        return err = std::string("page-locked memory: ") + cudaGetErrorString(e), false;
    owned_host_.push_back(v);
    p = static_cast<T*>(v);
    return true;
}

}  // namespace basalt::models::qwen35::oldgpu
