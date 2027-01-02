// src/models/mistral5/oldgpu/stage.hpp - a range of the model's blocks on one card: its weights, its part of a
// conversation's state, and the forward over a prompt chunk's rows or one decoded row. Stages hand each other the
// residual streams.
#pragma once

#include "oldgpu/head_part.hpp"
#include "models/mistral5/oldgpu/kernels.hpp"
#include "models/mistral5/oldgpu/state_layout.hpp"
#include "models/mistral5/pack.hpp"
#include "oldgpu/dense.hpp"
#include "oldgpu/experts.hpp"
#include "oldgpu/growing_kv.hpp"
#include "oldgpu/read_stop.hpp"
#include "oldgpu/routing.hpp"
#include "oldgpu/row_experts.hpp"
#include "oldgpu/top_logits.hpp"

#include "backend/common/weight_memory.hpp"
#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/leaving_state.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/model/adapter.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace basalt::models::mistral5::oldgpu {
using basalt::oldgpu::Dense, basalt::oldgpu::HeadPart, basalt::oldgpu::Matrix, basalt::oldgpu::RoutedExperts;
using basalt::oldgpu::find_top, basalt::oldgpu::has_columns, basalt::oldgpu::lay, basalt::oldgpu::matrix_bytes, basalt::oldgpu::matrix_tail, basalt::oldgpu::route, basalt::oldgpu::kBf16, basalt::oldgpu::kMxfp8, basalt::oldgpu::kQ8;

/// Every expert is as large as its two matrices' types say and lies inside the section.
bool check_experts(const Pack& p, std::string& err);

/// How a stage and a checkpoint lay out the state of the recurrent blocks.
inline StateLayout state_layout(const GdpShape& d) {
    return {static_cast<size_t>(d.heads) * kGdpV * kGdpK, static_cast<size_t>(d.conv - 1) * static_cast<size_t>(d.conv_cols())};
}

class Stage {
public:
    struct Setup {
        const Pack* pack = nullptr;
        const uint8_t* file = nullptr;     ///< the pack in host memory
        int device = 0;
        int helper = -1;                   ///< a card that computes routed experts for this one
        int first = 0, last = 0;           ///< blocks [first, last)
        int64_t context = 0;
        bool fp8_kv = false;               ///< the K/V in the release's FP8 rows, else FP16
        int chunk = 0;                     ///< rows a prompt chunk has at most
        int window = 1;                    ///< rows a decoded forward has at most; keep() drops all but the first
        int chats = 1;                     ///< conversations side by side: a recurrent state each, and caches that grow each for itself
        uint64_t keep_free = 0;
        uint64_t drafter = 0;              ///< what a drafter takes after open(): on the helper, or else on the card with the last block
        double cpu_share = -1.0;           ///< RoutedExperts::Setup's
        uint64_t picture_bytes = 0;        ///< RoutedExperts::Setup's: what a picture encoder may borrow of this card
        bool lends = false;                ///< chunks over kPiece rows borrow places of experts; for a longer `chunk` only
        bool half_cores = true;            ///< every card of the run has FP16 tensor cores, so its long prompts may use them
        int64_t head_rows = 0;             ///< of the output matrix, the first ones; 0: all
        std::vector<std::pair<int32_t, int32_t>> ranked;   ///< (MoE layer of the model, expert), most used first
    };
    ~Stage();
    /// See Conversation::stop_when.
    void stop_when(const std::function<bool()>& stop) { stop_.when(stop); }
    bool open(const Setup& s, std::string& err);
    /// Device bytes open() takes on the stage's card, and on the helper, without the experts it keeps there.
    struct Need {
        uint64_t main = 0, helper = 0;     ///< with Setup::lends what long chunks borrow; with it or with several chats also what the driver rounds up
    };
    static bool need(const Setup& s, Need& n, std::string& err);
    bool reset(std::string& err);

    /// The rows' streams from their tokens, or as the stage before left them (host memory). They begin a chunk.
    bool embed(const int32_t* tokens, int rows, int64_t pos0, std::string& err);
    /// Conversation::pictures(): embed() takes a picture's rows in place of the token rows of its cells.
    void pictures(std::span<const model::PrefillImageSpan> spans) { spans_ = spans; }
    /// With no feed under way: the experts' last places for a picture encoder (RoutedExperts::lend_pictures), until
    /// end_pictures() gives them back and the chunk's buffers are where they were.
    uint8_t* lend_pictures(uint64_t bytes, std::string& err);
    bool end_pictures(std::string& err);
    /// Token `id`'s embedding as the pack stores it, in FP32.
    bool token_row(int32_t id, float* out, std::string& err) const;
    bool take_streams(const float* host, int rows, std::string& err);
    bool give_streams(float* host, int rows, std::string& err);
    /// Waits for the queued work.
    bool drain(std::string& err);
    static constexpr int kPiece = Dense::kPiece;   ///< rows a mixer or an MLP takes at once; a longer chunk's rows lie in memory the experts lend
    static constexpr int kFewRows = 64;        ///< a prompt of at most this many has the bits of single rows
    /// The blocks over `rows` rows from position pos0, moving the state past them. `cores`: by the prompt's products, whose
    /// sums round otherwise than a single row's; a longer prompt has them for all its rows, so its chunks leave no trace.
    /// `stops`: a stopped read may end it between two blocks.
    /// `chats`: the rows are written tokens of several conversations, one after the other, each at its own position: the
    /// mixers run each conversation's rows on its state and its caches, all else once for all rows, and the stage works
    /// on the last of them afterwards.
    struct ChatRows {
        int chat = 0;
        int64_t pos = 0;
        int rows = 0;
    };
    /// `tap`: given each mixer's normed input rows by its layer, and with the last block's card the rows the output head reads by the
    /// number of layers. The rows are the stream's work and stay until the call returns.
    using Tap = std::function<bool(int layer, const float* x, int rows, std::string& err)>;
    bool forward(int rows, int64_t pos0, bool prompt, bool cores, std::string& err, bool stops = true, std::span<const ChatRows> chats = {}, const Tap& tap = {});
    /// Room for a chunk's rows between take_streams() or embed() and its forward.
    float* spare_rows() const { return xr_; }
    /// The recurrent state after the first `kept` rows of the last forward, a decoded one. The cells past them are written
    /// again by the rows that come.
    bool keep(int kept, std::string& err);
    /// The logits of row `row` of the last forward (the last stage); `rest` computes those past head_rows, if there are any.
    bool logits(int row, HeadPart* rest, float* host, std::string& err);
    /// Rows the output head computes at most in one read of its matrix: a window's, or one of each conversation.
    static int logit_rows(const Setup& s) { return std::max(s.window, s.chats); }
    /// Its `n` highest ones or a few more, with a `temperature` above 0 the sums too; an empty list where that takes the whole row.
    bool shortlist(int row, HeadPart* rest, int n, float temperature, model::ShortList& out, std::string& err);

    void running_state(std::vector<core::DeviceRegion>& r) const;
    core::LeavingState* leaving() const { return &leaving_; }
    /// A copy of the recurrent state as the work queued so far leaves it: a checkpoint inside a prompt is taken from it
    /// while the next chunk runs. Copy 0 lies in the room a decoded window's has (a window of more than one row), and the
    /// next decoded window writes over it; copy 1 has room of its own where the stage shares the model with another card
    /// and the card had it to give.
    int aside_copies() const { return before_ == nullptr ? 0 : aside_ == nullptr ? 1 : 2; }
    bool set_aside(int copy, std::string& err);
    void aside_state(int copy, std::vector<core::DeviceRegion>& r) const;
    cudaStream_t stream() const { return stream_; }
    int device() const { return s_.device; }
    int blocks() const { return s_.last - s_.first; }
    int first_layer() const { return g_.blocks[static_cast<size_t>(s_.first)].layer; }
    /// The last stage's part of the output matrix, its first rows.
    const Matrix& head_matrix() const { return head_; }
    /// What the K/V has on the card now, and at the full context.
    uint64_t kv_bytes() const;
    uint64_t most_kv_bytes() const { return kv_.backing() + kv_.growth(kv_positions()); }
    /// Room in the K/V of the conversation the stage works on for its first `positions` positions (RoutedExperts::hold_kv),
    /// with nothing of the stage under way; moves_kv(): whether anything has to move for it. `left`: the conversation left
    /// the card, and what it has past them is another one's at once.
    bool moves_kv(int64_t positions, bool give_back, bool left = false) const { return experts_.moves_kv(positions, give_back, &kv_now(), left); }
    bool hold_kv(int64_t positions, bool give_back, bool& refused, std::string& err, bool left = false);
    /// The stage works on conversation `chat` from here on: its recurrent state and its caches. Nothing is copied.
    void select(int chat);
    bool fp8_kv() const { return s_.fp8_kv; }
    /// A sparse-attention layer's cache, 0 to n_caches() - 1.
    Cache cache(int layer) const { return caches_[static_cast<size_t>(layer)]; }
    int n_caches() const { return n_sdsa_; }
    const RoutedExperts& experts() const { return experts_; }

private:
    static constexpr int kAttendRows = 64;     ///< rows the attention takes at once

    struct Port {
        const float *read = nullptr, *write = nullptr, *retain = nullptr;
    };
    /// Matrices of any types whose outputs lie side by side.
    struct Joined {
        std::vector<Matrix> parts;
        int n_out = 0;
    };
    struct Block {
        Kind kind = Kind::Gdp;
        int state = -1;                        ///< its index among this stage's blocks of its kind
        int moe = -1;                          ///< its index among this stage's MoE layers
        int layer = 0;                         ///< the model's
        const float *attn_norm = nullptr, *ffn_norm = nullptr;
        Port attn, ffn;
        Matrix up, down;           ///< the dense MLP, or the shared expert
        // DeltaProduct
        Joined gdp_in;
        Matrix gdp_out;
        Matrix gdp_ab;
        const float *gdp_conv = nullptr, *gdp_a_log = nullptr, *gdp_dt_bias = nullptr, *gdp_norm = nullptr;
        // sparse attention
        Joined qkv;
        Matrix attn_out, idx_q;
        Matrix idx_kw;                          ///< the keys, then the weights
        Matrix idx_k, idx_w;                   ///< or the two apart
        const float *q_norm = nullptr, *q_norm_b = nullptr, *k_norm = nullptr, *k_norm_b = nullptr;
        // router
        const float *moe_read = nullptr, *moe_norm = nullptr, *router_bias = nullptr, *lat_norm = nullptr;
        Matrix router, lat_down, lat_up;
    };

    struct Piece {                             ///< a DeltaProduct piece's rows between its kernels
        float *proj = nullptr, *conv = nullptr, *ab = nullptr, *mix = nullptr;
        void* codes = nullptr;
        cudaEvent_t ready = nullptr, scanned = nullptr;
    };

    template <class T>
    bool take(T*& p, size_t count, const char* what, std::string& err);
    template <class T>
    bool take_host(T*& p, size_t count, std::string& err);
    /// The first `load` of the tensor's `bytes`, and `tail` zeros behind them.
    const uint8_t* tensor(const std::string& name, int type, uint64_t bytes, uint64_t load, uint64_t tail, std::string& err);
    bool f32(const std::string& name, int64_t n, const float*& out, std::string& err);
    bool head(int row, HeadPart* rest, std::string& err);
    /// `rows`: only the first ones of n_out.
    bool matrix(const std::string& name, int64_t n_out, int64_t n_in, Matrix& out, std::string& err, int64_t rows = 0);
    /// The matrix `name`, or its parts `name.0`, `name.1`, ... from the first row on.
    bool joined(const std::string& name, int64_t n_out, int64_t n_in, Joined& out, std::string& err);
    bool port(const std::string& b, const char* what, Port& p, std::string& err);
    /// The stage's setup in the experts' terms, once its blocks are known.
    RoutedExperts::Setup experts_setup();
    bool has_last() const { return s_.last == static_cast<int>(g_.blocks.size()); }
    /// The drafter's on the stage's card, or on the helper.
    uint64_t drafter_bytes(bool on_helper) const { return has_last() && on_helper == (s_.helper >= 0) ? s_.drafter : 0; }
    bool load(std::string& err);
    bool buffers(std::string& err);
    struct ChunkRows {
        float *streams = nullptr, *upd = nullptr, *routed = nullptr, *xr = nullptr, *xa = nullptr;
        float *lat = nullptr, *weights = nullptr, *pairs = nullptr, *rlog = nullptr;
        int32_t *pos = nullptr, *ids = nullptr;
        float* second = nullptr;           ///< the second piece's, where the buffers above are too short to hold it
        int rows = 0;
        uint64_t bytes = 0;
    };
    ChunkRows chunk_rows(uint8_t* at, int rows, bool second = false) const;
    /// What a chunk of `held` rows borrows, with a second piece where the longest chunk has one.
    ChunkRows lent_rows(uint8_t* at, int held) const;
    /// The rows that the buffers of a chunk of `rows` rows hold: its own, in whole pieces, so that a turn of a chat takes few
    /// experts off the card.
    int held_rows(int rows) const;
    /// Floats of the second piece in the one of its two buffers, and in the other.
    std::pair<size_t, size_t> second_piece() const;
    void use_rows(const ChunkRows& c);
    /// A chunk of `rows` rows comes: its buffers are the stage's own, or lent ones.
    bool ready(int rows, std::string& err);

    /// The MLPs' second matrices by rows for the tensor cores, by columns for all other products.
    bool lay_downs(bool cores, std::string& err);
    /// `cores`: see Dense::run.
    bool product(const Joined& m, const float* x, float* out, int rows, bool cores, std::string& err);
    bool mlp(const Block& b, const float* x, float* out, int rows, bool cores, std::string& err);
    bool gdp(const Block& b, const float* x, float* out, int rows, bool cores, std::string& err);
    /// A long chunk's: each piece's recurrence runs beside the next piece's products.
    bool gdp_pieces(const Block& b, const float* x, float* out, int rows, std::string& err);
    /// What comes before the recurrence, and after it. `in_copy`: null, or where the convolution's inputs stay.
    bool gdp_in(const Block& b, const Piece& p, float* in_copy, const float* x, int rows, bool cores, std::string& err);
    bool gdp_out(const Block& b, const Piece& p, float* out, int rows, bool cores, std::string& err);
    /// Copies the recurrent state to `before_`, or back.
    bool copy_state(bool back, std::string& err);
    int64_t kv_positions() const { return s_.context + basalt::oldgpu::kKvPast; }
    /// A conversation's caches in `kv`, with room for the first positions; a count takes that of the whole context for the
    /// first conversation, which all of them share on the card, and the first positions for a further one.
    bool caches(core::PooledKv& kv, std::vector<Cache>& list, bool first, std::string& err);
    /// `row0`: the first of the rows among the forward's.
    bool attention(const Block& b, const float* x, float* out, int rows, int64_t pos0, int row0, bool cores, std::string& err);
    bool route_rows(const Block& b, int rows, bool cores, std::string& err);
    bool experts_done(const Block& b, int rows, bool prompt, bool cores, std::string& err);

    Setup s_;
    Geometry g_;
    bool counting_ = false;              ///< take() counts and gives nothing (need)
    backend::WeightMemory::Count counted_;
    basalt::oldgpu::ReadStop stop_;
    std::span<const model::PrefillImageSpan> spans_;   ///< of the read under way
    cudaStream_t stream_ = nullptr;
    cudaStream_t beside_ = nullptr;      ///< a long chunk's recurrence and its routes on the way to the host
    cudaStream_t expert_stream_ = nullptr;   ///< the routed experts' products on this card
    cudaEvent_t routed_ev_ = nullptr, computed_ev_ = nullptr, normed_ev_ = nullptr;
    std::vector<void*> owned_, owned_host_;
    core::LoadPlan plan_;                ///< load()'s tensors on their way to the card, until open() runs it
    std::vector<Block> blocks_;
    int n_gdp_ = 0, n_sdsa_ = 0, first_moe_ = -1, n_moe_ = 0;
    int idx_kw_cols_ = 0;                ///< floats a row of idx_kw, or of idx_k and idx_w, has
    Matrix head_;
    Dense dense_;
    Dense::Room dense_room_;
    uint8_t* spare_[2] = {};              ///< room for an MLP's second matrix and a shared expert's (lay_downs)
    const float *readout_ = nullptr, *output_norm_ = nullptr;
    std::unique_ptr<basalt::oldgpu::RowExperts> expert_model_;
    core::SharedKvPool kv_pool_;
    core::PooledKv kv_;                  ///< the attention layers' caches, which take the experts' last places as they grow
    std::vector<Cache> caches_;          ///< by layer
    RoutedExperts experts_;

    // the conversation the stage works on, and the others where it holds several
    struct Chat {
        core::PooledKv kv;
        float* state = nullptr;
        std::vector<Cache> caches;
    };
    std::vector<std::unique_ptr<Chat>> chats_;   ///< by conversation; the first one's caches stay kv_
    int chat_ = 0;
    core::PooledKv& kv_now() { return chat_ == 0 ? kv_ : chats_[static_cast<size_t>(chat_)]->kv; }
    const core::PooledKv& kv_now() const { return chat_ == 0 ? kv_ : chats_[static_cast<size_t>(chat_)]->kv; }
    float* gdp_state_ = nullptr;
    StateLayout state_at_;
    // a decoded window: the state before it and, by mixer, the window's rows of what its recurrence read (keep), in conv_, proj_ and ab_
    uint8_t* before_ = nullptr;
    uint8_t* aside_ = nullptr;           ///< set_aside()'s second copy
    float *rec_in_ = nullptr, *rec_conv_ = nullptr, *rec_ab_ = nullptr;
    int decoded_ = 0;                    ///< rows of the last forward, if it decoded them

    // a chunk's rows (use_rows)
    uint8_t* own_rows_ = nullptr;        ///< the stage's own: a chunk's, or kPiece where the longer ones are lent
    int rows_ = 0;                       ///< as many have room in the buffers below
    float *streams_ = nullptr, *upd_ = nullptr, *routed_ = nullptr, *xr_ = nullptr, *xa_ = nullptr;
    float *lat_ = nullptr, *weights_ = nullptr, *pairs_ = nullptr, *rlog_ = nullptr;
    int32_t *pos_ = nullptr, *ids_ = nullptr;
    // a piece's rows
    float *proj_ = nullptr, *conv_ = nullptr, *ab_ = nullptr, *mix_ = nullptr, *kw_ = nullptr, *xln_ = nullptr, *iq_ = nullptr;
    Piece piece_[2];                     ///< the first in the buffers above; no second for a small chunk
    float *qf_ = nullptr, *qw_ = nullptr, *scores_ = nullptr;
    int64_t score_cap_ = 0;
    int32_t* sel_ = nullptr;
    void *codes_ = nullptr, *top_scratch_ = nullptr, *attend_scratch_ = nullptr;
    float* logits_ = nullptr;
    int written_ = 0;                        // rows of the last forward if they were no prompt's, less those keep() dropped
    int logit_first_ = 0, logit_rows_ = 0;   // the rows of the last forward whose logits logits_ holds, and the other card's part
    basalt::oldgpu::RowList list_;
    // host memory the card reads or writes
    uint8_t* emb_h_ = nullptr;           ///< as the pack stores them
    int32_t *pos_h_ = nullptr, *ids_h_ = nullptr;
    float *lat_h_ = nullptr, *pairs_h_ = nullptr, *logits_h_ = nullptr, *normed_h_ = nullptr;
    uint8_t* off_h_ = nullptr;
    mutable core::LeavingState leaving_;   ///< running_state()'s way to the host
};

}  // namespace basalt::models::mistral5::oldgpu
