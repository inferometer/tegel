// src/oldgpu/dflash2.hpp - a DFlash 2 block drafter on a card without FP8 tensor cores, for any model that has one.
//
// Its context is the target: the rows of a few of the target's layers (the taps), projected (a feature projection a tap,
// summed), normed and, per drafter layer, keyed and valued into that layer's ring of the last `window` positions. A draft is
// one block of rows at the positions after the context: the target's embedding of the anchor, then of the mask token. Each
// layer wraps its attention and its SwiGLU MLP in a two-tap grouped convolution along the block's rows. The rows after the
// anchor, normed, are scored by the target's head; the selector's bilinear walk over each row's best candidates picks one
// path, on the host with the selector's codebooks there. Drafts are proposals that the model checks: they change no output.
#pragma once

#include "oldgpu/codebook.hpp"
#include "oldgpu/memory.hpp"

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/leaving_state.hpp"

#include <cuda_runtime.h>

#include <functional>
#include <string>
#include <vector>

namespace basalt::oldgpu {

struct Dflash2Shape {
    int layers = 0, block = 0, mask_id = 0, n_head = 0, n_kv = 0, hd = 0, n_ff = 0, window = 0;
    int conv_group = 0, rank = 0, top_k = 0, taps = 0;
    float eps = 1e-5f, rope_base = 0.0f;
    bool causal = false;                  ///< a block's row sees the block's rows up to its own; else all of them
    int width = 0, vocab = 0;             ///< the target's
};

class Dflash2 {
public:
    /// The tokens' rows of the target's embedding, to host memory.
    using Embed = std::function<bool(const int32_t* tokens, int rows, float* out, std::string& err)>;
    /// The target's head over x [rows][width] on the card: logits [rows][n], n at most `head_rows`; `ids` the tokens of its
    /// columns in host memory (null: the column is the token; below 0: a column of no token).
    using Score = std::function<bool(const float* x, int rows, float* logits, int64_t& n, const int32_t*& ids, std::string& err)>;

    struct Setup {
        Dflash2Shape shape;
        Tensors pack;                     ///< the drafter's tensors by the names of its GGUF: fc.weight, blk.0.attn_q.weight, ..
        int64_t context = 0;
        int chats = 1;                    ///< the conversations with a context of their own (select())
        int chunk = 0;                    ///< rows a forward gives the context at most
        int piece = 0;                    ///< rows projected at once (0: chunk); tap() takes any number up to chunk
        int hold = 0;                     ///< rows of forwards no longer than a block that wait for the next draft (0: none waits)
        bool half_cores = false;          ///< every card of the run has FP16 tensor cores
        uint64_t few_types = 0;           ///< the types whose rows without int8 products (a checked window's taps, the head) meet 8-bit activations
                                          ///< (Dense::Room::few_types); 0: FP32 rows. The drafts may differ by it, the text cannot
        int device = 0;
        cudaStream_t stream = nullptr;    ///< of the card's work on the model
        core::LeavingState* leaving = nullptr;   ///< of the state that the context is a part of; null: a save snapshots it
        int crossing = 0;                 ///< the first taps come from another card
        const Matrix* head = nullptr;     ///< the target's head on this card, or
        Score score;
        int64_t head_rows = 0;            ///< the most columns `score` gives (0: the vocabulary)
        Embed embed;
    };
    /// The card's bytes for open(); `context`: the context's, which are a part of a saved state.
    static bool need(const Setup& s, uint64_t& bytes, std::string& err, uint64_t* context = nullptr);
    bool open(const Setup& s, std::string& err);

    /// Rows [row0, row0 + rows) of a forward's rows for tap j, on this card and its stream; from another card, on that card's
    /// stream `from`: they wait in host memory, in `slot` (0 or 1: two forwards may be on their way), for begin(). Every forward
    /// calls it for its taps in order. `cores`: in the prompt arithmetic.
    bool tap(int j, const float* x, int row0, int rows, bool cores, cudaStream_t from, int slot, std::string& err);
    /// Before the first tap on this card, once the cards before it have given theirs (`after`; null: nothing to wait for).
    /// `spare`: room for the forward's rows on this card; null, with Setup::hold: they go through the drafter's own in pieces.
    bool begin(int rows, bool cores, cudaEvent_t after, float* spare, int slot, std::string& err);
    /// After the last tap: the rows, at positions pos0 on, join the context. With Setup::hold the rows of a forward no
    /// longer than a block wait on the card: one pass takes them all before the next draft, or when no more fit. While no
    /// draft is asked for, a written token then costs a copy of its taps.
    bool commit(int rows, int64_t pos0, bool cores, std::string& err);
    /// commit() of a forward that holds a row of each of several conversations, `rows[r]` its row r's.
    struct Place { int chat; int64_t pos; };
    bool commit(const std::vector<Place>& rows, bool cores, std::string& err);
    /// The waiting rows join their contexts.
    bool settle(std::string& err);
    /// The waiting rows of this conversation at `pos` and after it are another text's.
    void drop(int64_t pos);
    /// The conversation the calls are about from here on, below Setup::chats; its context is as it was left.
    void select(int chat) { chat_ = chat; }
    /// Up to n tokens after `anchor`, the token at `pos`, where the context ends, each with its chance.
    bool draft(int32_t anchor, int64_t pos, int n, int32_t* ids, float* chance, int& made, std::string& err);
    /// The context holds nothing of this conversation before `pos`: rows that were skipped, or another conversation's.
    void forget(int64_t pos) { from_[static_cast<size_t>(chat_)] = pos; }
    /// The context's cells.
    void rings(std::vector<core::DeviceRegion>& r) const { rings(chat_, r); }
    uint64_t bytes() const { return bytes_; }
    int drafts() const { return d_.block - 1; }
    /// The positions a ring holds: a later one takes the place of the one that many before it.
    int64_t cells() const { return layers_.front().kv.front().cap; }

private:
    friend struct Dflash2Test;            // tests/oldgpu/dflash2_test.cpp
    struct Layer {
        std::vector<Matrix> qkv, gate_up;     ///< products over the same rows, their outputs side by side
        std::vector<int64_t> qkv_at, gate_up_at;
        Dense::Sum down;                      ///< by blocks of its columns, which the tensor cores take side by side
        Matrix o, conv_a, conv_f;
        const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *base_a = nullptr, *base_f = nullptr;
        std::vector<gqa::Cells> kv;           ///< a conversation's each
    };
    bool load(std::string& err);
    bool buffers(std::string& err);
    bool project(int j, const float* x, int row0, int rows, bool cores, std::string& err);
    /// x's rows through matrices whose outputs lie side by side in out's rows of `width` values.
    bool side_by_side(const std::vector<Matrix>& m, const std::vector<int64_t>& at, int64_t width, const float* x, float* out, int rows, bool of_block, bool cores, std::string& err);
    bool from_host(float* to, const float* host, int rows, std::string& err);
    /// Whether a block's product with m takes the prompt arithmetic: the drafts change no output, and a block's rows cost a
    /// third of what they do in FP32. Not without tensor cores, and not for BF16, whose rows are faster in FP32.
    bool cores(const Matrix& m) const;
    void rings(int chat, std::vector<core::DeviceRegion>& r) const;
    /// The cells of this conversation's context are about to be written.
    void before_write(int chat);
    /// The block's first `rows` rows, at positions pos on, through one layer.
    bool layer(const Layer& l, int64_t pos, int rows, std::string& err);

    Setup s_;
    Dflash2Shape d_;
    gqa::Shape sh_;
    int width_ = 0, vocab_ = 0;
    Memory mem_;
    cudaStream_t stream_ = nullptr;
    uint64_t bytes_ = 0;
    std::vector<Layer> layers_;
    Dense::Sum fc_;                       ///< a matrix a tap
    std::vector<Matrix> kv_;              ///< every layer's K and V projection once more, for the context's rows
    std::vector<int64_t> kv_at_;
    Matrix select_;
    Dense dense_;
    const float *hidden_norm_ = nullptr, *norm_ = nullptr;
    Codebook pred_, succ_;
    gqa::Rope rope_;
    int chat_ = 0;                        ///< the current conversation
    std::vector<int64_t> from_;           ///< the first position whose row each conversation's context holds
    // a chunk's rows
    float *sum_ = nullptr, *tmp_ = nullptr, *kvs_ = nullptr;
    std::vector<float*> taps_h_[2];       ///< two forwards' taps on their way between cards
    unsigned crossed_[2] = {};            ///< bit j: tap j lies there
    int first_ = -1;                      ///< the forward's first tap, whose rows start the sum
    // short forwards' rows that wait
    struct Held { int at, rows, chat; int64_t pos0; bool cores; };
    float* held_ = nullptr;               ///< [taps][hold][width]
    std::vector<Held> waiting_;
    int held_n_ = 0;                      ///< rows of held_ in use
    bool holding_ = false;                ///< the forward under way waits
    /// The first rows of sum_, each piece's at its positions, join the pieces' contexts.
    bool join(const std::vector<Held>& pieces, int rows, bool cores, std::string& err);
    float* held(int j) const { return held_ + (static_cast<size_t>(j) * static_cast<size_t>(s_.hold) + static_cast<size_t>(held_n_)) * static_cast<size_t>(width_); }
    // a block's rows
    float *x_ = nullptr, *xn_ = nullptr, *y_ = nullptr, *b_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *qkv_ = nullptr, *up_ = nullptr;
    float* each_ = nullptr;               ///< a sum's parts
    float *gate_ = nullptr, *logits_ = nullptr, *sel_ = nullptr;
    void* scratch_ = nullptr;
    gqa::TopPart *top_ = nullptr, *top_h_ = nullptr;
    float *emb_h_ = nullptr, *sel_h_ = nullptr;
    bool told_invalid_ = false;   ///< an invalid number in its logits has been logged
    float* masks_ = nullptr;              ///< the rows after the anchor's, the same in every block
};

}  // namespace basalt::oldgpu
