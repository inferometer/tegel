// src/models/inkling2/oldgpu/stage.hpp - the model's layers on one card, all of them or those before or from a cut: their
// weights, a conversation's state, and the forward over a prompt chunk's rows or a few decoded ones. The core layers run
// several times a token, each time with a cache and convolution state of their own, and from the second on they read the
// pass before through their controllers. With a cut inside the core a token's rows go from card to card once a pass: a
// stage runs its layers of one pass at a time (runs), and hands on the residual streams the other card has not got yet.
#pragma once

#include "models/inkling2/oldgpu/kernels.hpp"
#include "models/inkling2/pack.hpp"
#include "oldgpu/dense.hpp"
#include "oldgpu/experts.hpp"
#include "oldgpu/read_stop.hpp"
#include "oldgpu/row_experts.hpp"
#include "oldgpu/zha.hpp"

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/leaving_state.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/model/adapter.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::inkling2::oldgpu {
namespace zha = basalt::oldgpu::zha;
using basalt::oldgpu::Dense, basalt::oldgpu::Matrix, basalt::oldgpu::RoutedExperts, basalt::oldgpu::RowExperts;

class Stage {
public:
    static constexpr int kFewRows = 64;    ///< a prompt read of at most this many has the bits of single rows
    static constexpr int kPiece = Dense::kPiece;   ///< rows the attention takes at once
    static constexpr int kRows = 6;        ///< chunk buffers: the mixed blocks, the running row, the last pass

    struct Setup {
        const Pack* pack = nullptr;
        const uint8_t* file = nullptr;     ///< the pack in host memory
        int device = 0;
        int helper = -1;                   ///< a card that computes routed experts for this one
        int first = 0, last = 0;           ///< the stage's layers [first, last)
        int part = 0;                      ///< 0, or 1 for the stage behind a cut
        int other = -1;                    ///< the card of the other stage
        int64_t context = 0;
        Kv kv = Kv::Fp16;                  ///< every cache's, the windows' rings included
        bool zha = false;                  ///< the full layers read their keys through an index (oldgpu/zha.hpp) and have no cache; on one stage only
        int chunk = 0;                     ///< rows a prompt chunk has at most
        uint64_t keep_free = 0;
        int chats = 1;                     ///< conversations the stage holds side by side (select)
        uint64_t picture_bytes = 0;        ///< RoutedExperts::Setup's: what a picture encoder may borrow of this card
        double cpu_share = -1.0;           ///< RoutedExperts::Setup's
        double link[2] = {0.0, 0.0};       ///< bytes a second from the host to the card and to the helper, where the model timed them (RoutedExperts::Setup::link)
        std::vector<std::pair<int32_t, int32_t>> ranked;   ///< (layer, expert), most used first
    };
    ~Stage();
    /// See Conversation::stop_when.
    void stop_when(const std::function<bool()>& stop) { stop_.when(stop); }
    bool open(const Setup& s, std::string& err);
    bool reset(std::string& err);
    /// The rows a prompt chunk has at most: fewer than the setup's where the K/V of the whole context leaves no room for more.
    int chunk() const { return s_.chunk; }

    /// Room in the full layers' caches for the first `positions` positions (RoutedExperts::hold_kv); moves_kv(): whether
    /// anything has to move for it, which nothing of the stage may run beside.
    /// `left`: RoutedExperts::hold_kv()'s, for a conversation that left the card.
    bool moves_kv(int64_t positions, bool give_back, bool left = false) const { return experts_.moves_kv(positions, give_back, &kv_now(), left); }
    bool hold_kv(int64_t positions, bool give_back, bool& refused, std::string& err, bool left = false);
    /// Conversation `chat` of Setup::chats becomes the one the stage works on: its state and its caches. Launches queued
    /// before it keep the conversation they were made for.
    void select(int chat);

    /// Conversation::pictures(), for the stage with the model's first layer: a picture's rows stand in for the embeddings of
    /// its cells as they are, without the embedding norm.
    void pictures(std::span<const model::PrefillImageSpan> spans) { spans_ = spans; }
    /// With no feed under way: the experts' last places for a picture encoder (RoutedExperts::lend_pictures), until
    /// end_pictures() gives them back and the chunk's buffers are where they were.
    uint8_t* lend_pictures(uint64_t bytes, std::string& err);
    bool end_pictures(std::string& err);
    /// The most lend_pictures() gives (RoutedExperts::picture_room).
    uint64_t picture_room() const { return experts_.picture_room(); }

    /// A feed's residual streams by the numbers of the buffers they lie in, which the stages of a split count alike.
    struct Streams {
        int cur = 0, n_blocks = 0, n_bank = 0, before_core = 0;
        int blocks[kRows] = {}, bank[kRows] = {};   ///< the streams a visit mixes; the last pass's, its output at the end
        bool used[kRows] = {};
        uint8_t held[kRows] = {};                   ///< bit p: the stage of part p has what was written there last
        int fresh();
        void wrote(int i, int part) { held[i] = static_cast<uint8_t>(1 << part); }
        /// Before a visit: a pass after the first starts from the prelude again and reads what the last one left, and the
        /// layer after the core lets that go.
        void enter(const Geometry& g, const Visit& v);
        /// After its attention, which wrote a stream of its own in a block's first layer: the stream the experts write next.
        void attended(bool boundary, int to);
        /// The streams the stage of `part` has not got, in the buffers' order.
        int lacking(int part, int out[kRows]) const;
    };
    /// What a stage runs of a feed.
    /// A conversation's rows in a feed that holds several: `rows` written tokens from its position `pos` on.
    struct Piece {
        int chat = 0;
        int64_t pos = 0;
        int rows = 0;
    };
    struct Rows {
        Streams* streams = nullptr;
        const int32_t* tokens = nullptr;   ///< for the run that begins with the model's first layer
        int at = 0;                        ///< the first row's place in the chunk's buffers: two parts of a feed lie side by side
        int feed = 0;                      ///< the rows of all its parts: they share the buffers, whose size follows from it
        int run = 0;                       ///< which of the stage's runs()
        bool prompt = false;
        bool cores = false;                ///< with a long prompt read's products, whose sums round otherwise than a row's; every chunk of such a read takes them
        float* across = nullptr;           ///< the stage gives the streams the other one lacks here afterwards; null: give_rows() does, or nobody reads them
        /// The feed's rows are those of several conversations, piece after piece, each at its own position: the attention and
        /// the convolutions run a piece at a time on its conversation, the experts once for all rows. The stage works on the
        /// last piece's conversation afterwards. None: all rows go on with the conversation the stage works on.
        std::span<const Piece> pieces;
    };
    /// Its layers' visits in a row: one, or one a pass with the cut inside the core.
    int runs() const { return static_cast<int>(runs_.size()); }
    /// The most streams a stage hands the other when layer `cut` begins the second one.
    static int most_across(const Geometry& g, int cut);
    /// The bytes of the buffers a chunk of `rows` rows has: what a long chunk borrows from the experts' places.
    static uint64_t chunk_bytes(const Geometry& g, int rows);
    /// What a full layer's keys, or its values, take on the card for one pass and a context of `context` positions.
    static uint64_t kv_array_bytes(const Geometry& g, Kv kv, int64_t context);
    /// The other stage's streams for the next forward lie in `across`.
    bool take_rows(const float* across, int rows, std::string& err);
    /// The rows at positions pos0 .. through run `how.run`, moving its state past them.
    bool forward(int rows, int64_t pos0, const Rows& how, std::string& err);
    /// After a forward: the streams the other stage lacks, in `across` when it returns.
    bool give_rows(float* across, const Rows& how, int rows, std::string& err);
    bool drain(std::string& err);
    /// The logits of the row at place `row` of the buffers, after the feed's last run.
    bool logits(const Streams& t, int row, float* host, std::string& err);

    /// The convolutions' inputs and the windows' rings, layer by layer and pass by pass: a saved chat's bytes do not depend on
    /// where the cards divide the layers.
    void running_state(std::vector<core::DeviceRegion>& r) const;
    core::LeavingState* leaving() const { return &leaving_; }
    /// The caches outside it, a cell a position, and the bytes of a cell: the full layers' keys and values.
    struct Cells {
        int slot = 0;                      ///< the visit's
        uint8_t *k = nullptr, *v = nullptr;
    };
    std::vector<Cells> full_cells() const;
    /// The full layers' index with --kv zha, whose layers are the visits `index_slots()` names; else it is not on().
    zha::Index& index() { return index_; }
    const zha::Index& index() const { return index_; }
    const std::vector<int>& index_slots() const { return index_slots_; }
    size_t cell_bytes() const { return kv_cell_bytes(s_.kv, g_.n_head_kv); }
    cudaStream_t stream() const { return stream_; }
    int device() const { return s_.device; }
    int layers() const { return s_.last - s_.first; }
    /// The caches' bytes on the card now, and at the full context.
    /// Of all its conversations; most_kv_bytes(): when they hold one whole context between them, past which none grows.
    uint64_t kv_bytes() const;
    uint64_t most_kv_bytes() const { return kv_bytes() + kv_.growth(kv_positions_); }
    const RoutedExperts& experts() const { return experts_; }

private:
    static constexpr int kAttendRows = 8;          ///< decoded rows an attention launch takes
    enum Stream { kQ, kK, kV, kFfn, kStreams };

    struct Layer {
        bool full = false, boundary = false;
        const float *norm[3] = {}, *mix = nullptr;             ///< of Q, K and V; the attention's queries over depth
        Matrix q, k, v, gate, rel, sink, out, k_taps, v_taps;
        Matrix of_q, of_k, of_v, all;                          ///< neighbours as one: q, gate, rel, sink; k and v with their taps; every one
        const float *q_clip = nullptr, *rel_clip = nullptr, *rel_table = nullptr;
        const float *k_conv = nullptr, *v_conv = nullptr, *out_conv = nullptr, *ffn_conv = nullptr;
        const float *ffn_mix = nullptr, *ffn_norm = nullptr, *router = nullptr, *router_bias = nullptr;
        const float *messages = nullptr, *down[kStreams] = {}, *gain[kStreams] = {}, *forget[kStreams] = {};
    };
    struct Slot {                                              ///< one application's state
        uint8_t *k = nullptr, *v = nullptr;
        int ring = 0;
        int index = -1;                                        ///< the visit's layer in the index, k and v then are a piece's rows on their way there
        float *k_conv = nullptr, *v_conv = nullptr, *out_conv = nullptr, *ffn_conv = nullptr;
        core::DeviceRegion state;                              ///< all that a forward writes of it in the running state
    };

    template <class T>
    bool take(T*& p, size_t count, const char* what, std::string& err);
    template <class T>
    bool take_host(T*& p, size_t count, std::string& err);
    /// `columns`: of a table the pack stores by columns; the card gets rows.
    bool f32(const std::string& name, int64_t n, const float*& out, std::string& err, int64_t columns = 1);
    bool matrix(const std::string& name, int64_t n_out, int64_t n_in, Matrix& out, std::string& err);
    /// A layer's projections of its normed rows, one after the other on the card.
    bool projections(const std::string& layer, Layer& w, std::string& err);
    bool project(const Layer& w, const Visit& v, int rows, bool cores, std::string& err);
    bool experts_setup(RoutedExperts::Setup& e, std::string& err);
    bool load(std::string& err);
    bool buffers(std::string& err);
    zha::Shape index_shape(int64_t context) const;
    bool open_index(std::string& err);

    bool embed(const int32_t* tokens, int rows, int64_t pos0, std::string& err);
    /// The row that stands at `cell` in place of its token's embedding, null for a text cell.
    const float* picture_row(int64_t cell) const;
    /// The blocks and the running row at float `at` of the buffers, weighed by `n_query` queries.
    Mix states(const Streams& t, const float* query, int n_query, size_t at) const;
    /// The last pass's messages for streams [first, first + n), into msg_ of the same numbers.
    Mix messages(const Layer& w, int first, int n, size_t at) const;
    /// Puts messages through the controllers of streams [first, first + n): cur into ctl_, normed by `norm` into `out`.
    void control(const Layer& w, int first, int n, const float* const* cur, const float* const* norm, float* const* out, int rows, float* copy = nullptr);
    /// The rows of the piece at position `pos`, of `left`: a long read's pieces end where the index's tiles do.
    int piece_rows(int64_t pos, int left, int rows) const;
    /// One piece's rows, its last convolution too. With `pieces` the rows are those of several conversations: projected together,
    /// each attending over its own caches, and `tail` gets a convolution for each of them, for moe() to do.
    bool attention(const Layer& w, const Visit& v, float* to, int rows, int64_t pos0, size_t at, bool cores, Conv* tail, std::span<const Piece> pieces, std::string& err);
    /// `tails`: the attention's convolution left to the mix, one for all rows or one a piece of `pieces`.
    bool moe(const Layer& w, const Visit& v, int rows, bool prompt, bool cores, std::span<const Conv> tails, std::span<const Piece> pieces, std::string& err);
    /// A chunk's rows, for `rows` of them, from `at` on; from null it only counts.
    struct ChunkRows {
        float* rows[kRows] = {};
        float *ffn_in = nullptr, *ffn_out = nullptr, *logit = nullptr, *weights = nullptr, *pairs = nullptr;
        uint8_t* off = nullptr;   ///< off_h_ on the card
        int n = 0;
        uint64_t bytes = 0;
    };
    ChunkRows chunk_rows(uint8_t* at, int rows) const;
    static ChunkRows rows_at(const Geometry& g, uint8_t* at, int rows);
    void use_rows(const ChunkRows& c);
    /// Before a feed of `rows` rows, with no work on the stream: one over kFewRows rows has its rows in places the experts lend,
    /// a shorter one in the stage's own.
    bool ready(int rows, std::string& err);
    uint64_t lent_bytes(int held) const;   ///< what a chunk whose buffers hold `held` rows borrows of the experts' places
    float* stream_at(int i) const { return rows_[i] + base_; }   ///< of the forward's rows
    float* cur() const { return stream_at(t_->cur); }
    /// Queues the copies of the other stage's streams from the memory take_rows() named.
    bool land(int rows, std::string& err);

    Setup s_;
    Geometry g_;
    Way chunk_way_ = Way::Chunk;         ///< a long chunk's attention
    basalt::oldgpu::ReadStop stop_;
    std::span<const model::PrefillImageSpan> spans_;   ///< of the read under way
    cudaStream_t stream_ = nullptr;
    cudaEvent_t routed_ev_ = nullptr;
    std::vector<void*> owned_, owned_host_;
    std::vector<Layer> layers_;                    ///< by layer; the stage's own are loaded
    std::vector<Slot> slots_;                      ///< by visit, likewise
    std::vector<std::pair<int, int>> runs_;        ///< visits [first, second)
    Matrix head_;
    const float *embed_norm_ = nullptr, *output_norm_ = nullptr, *output_mix_ = nullptr;
    Dense::Room dense_room_;
    Dense dense_;
    core::SharedKvPool kv_pool_;
    core::PooledKv kv_;                  ///< the full layers' caches, which take the experts' last places as they grow; the first conversation's
    std::unique_ptr<RowExperts> expert_model_;
    RoutedExperts experts_;

    zha::Index index_;
    std::vector<int> index_slots_;

    // the conversation the stage works on
    uint8_t* state_ = nullptr;           ///< the convolutions' inputs and the windows' rings
    /// A conversation that waits: its state and where its visits' caches lie. `kv`: the caches of every one but the first.
    struct Chat {
        core::PooledKv kv;
        uint8_t* state = nullptr;
        std::vector<Slot> slots;
    };
    std::vector<std::unique_ptr<Chat>> chats_;     ///< by conversation, where the stage holds several
    int chat_ = 0;
    core::PooledKv& kv_now() { return chat_ == 0 ? kv_ : chats_[static_cast<size_t>(chat_)]->kv; }
    const core::PooledKv& kv_now() const { return chat_ == 0 ? kv_ : chats_[static_cast<size_t>(chat_)]->kv; }
    size_t state_bytes_ = 0;
    mutable core::LeavingState leaving_;   ///< its way to the host
    uint64_t rings_bytes_ = 0;
    int64_t kv_positions_ = 0;           ///< that the full layers' caches back at the full context

    // a chunk's rows (use_rows)
    uint8_t* own_rows_ = nullptr;        ///< the stage's own: a chunk's, or kFewRows where the longer ones are lent
    bool lends_ = false;
    int chunk_rows_ = 0;                 ///< rows the buffers in use hold
    float* rows_[kRows] = {};
    Streams* t_ = nullptr;               ///< the forward's
    size_t base_ = 0;                    ///< its first row's float in the buffers
    const float* across_ = nullptr;
    float *ffn_in_ = nullptr, *logit_ = nullptr, *weights_ = nullptr, *pairs_ = nullptr, *ffn_out_ = nullptr;
    uint8_t* off_ = nullptr;
    // a piece's rows
    float *in_[4] = {}, *msg_[4] = {}, *ctl_[4] = {}, *control_work_ = nullptr;
    struct Projected {
        float *q = nullptr, *gate = nullptr, *rel = nullptr, *sink = nullptr, *k = nullptr, *k_taps = nullptr, *v = nullptr, *v_taps = nullptr;
    };
    /// Rows [row0, row0 + rows) of the projections `p`, at positions from `pos0`, into the caches of the conversation the
    /// stage works on and attended over them.
    void attend_rows(const Layer& w, const Visit& v, const Projected& p, int row0, int rows, int64_t pos0, bool cores, bool goes_on);
    Projected of_rows_, of_row_;         ///< of a piece; of a single row, one after the other as the matrices lie
    float *heads_ = nullptr, *mixed_ = nullptr, *attend_work_ = nullptr;
    size_t msg_at_ = 0;         ///< the float at which the piece under way has its messages: a layer's mix reads what its attention left
    std::vector<Conv> tails_;   ///< of the layer under way: several conversations' attention convolutions, which its mix runs
    float* logits_ = nullptr;
    // host memory the card reads or writes
    float *emb_h_ = nullptr, *x_h_ = nullptr, *pairs_h_ = nullptr, *logits_h_ = nullptr;
    int32_t* ids_h_ = nullptr;
    uint8_t* off_h_ = nullptr;
};

}  // namespace basalt::models::inkling2::oldgpu
