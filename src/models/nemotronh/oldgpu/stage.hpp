// src/models/nemotronh/oldgpu/stage.hpp - a range of the model's layers on one card: its weights, its part of a
// conversation's state, and the forward over a prompt chunk's rows or one decoded row. Stages hand each other the
// residual rows.
#pragma once

#include "backend/common/weight_memory.hpp"
#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/leaving_state.hpp"
#include "models/nemotronh/oldgpu/kernels.hpp"
#include "models/nemotronh/pack.hpp"
#include "oldgpu/dense.hpp"
#include "oldgpu/experts.hpp"
#include "oldgpu/head_part.hpp"
#include "oldgpu/read_stop.hpp"
#include "oldgpu/row_experts.hpp"
#include "oldgpu/top_logits.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::nemotronh::oldgpu {
using basalt::oldgpu::Dense, basalt::oldgpu::HeadPart, basalt::oldgpu::Matrix, basalt::oldgpu::RoutedExperts;

class Stage {
public:
    static constexpr int kPiece = Dense::kPiece;   ///< rows a mixer or the shared expert takes at once; a longer chunk's rows lie in memory the experts lend
    static constexpr int kLongPiece = 4 * kPiece;  ///< in such a chunk, but for attention: the products' last round of tiles leaves less of a card idle
    static constexpr int kFewRows = 64;    ///< a prompt of at most this many has the bits of single rows
    /// Decoded rows, or those of a prompt of up to kFewRows tokens or of more, whichever part of it they are.
    enum class Rows { decoded, prompt, long_prompt };
    struct Setup {
        const Pack* pack = nullptr;
        const uint8_t* file = nullptr;     ///< the pack in host memory
        int device = 0;
        int first = 0, last = 0;           ///< layers [first, last)
        int64_t context = 0;
        int chunk = 0;                     ///< rows a prompt chunk has at most
        int window = 1;                    ///< rows a decoded forward has at most; keep() drops all but the first
        int64_t head_rows = 0;             ///< of the output matrix, the first ones; 0: all
        uint64_t keep_free = 0;
        int ring = 0;                      ///< parts of the experts' upload ring at most, as RoutedExperts::Setup::ring
        int lent_piece = 0;                ///< above 0: chunks over kPiece rows borrow places of experts, on a card with room for both (Model::lay), and a mixer takes so many of their rows at once
        bool lends() const { return lent_piece > 0; }
        double cpu_share = -1.0;           ///< RoutedExperts::Setup's
        bool half_cores = false;           ///< every card of the run has FP16 tensor cores, for a long prompt's attention and MXFP8 experts
        int least_cc = 0;                  ///< the lowest compute capability of the run's cards, which decides a long prompt's products
        std::vector<std::pair<int32_t, int32_t>> ranked;   ///< (MoE layer of the model, expert), most used first
    };
    ~Stage();
    /// What the runtime lacks for this model; empty when it runs.
    static std::string refusal(const Geometry& g);
    /// See Conversation::stop_when.
    void stop_when(const std::function<bool()>& stop) { stop_.when(stop); }
    bool open(const Setup& s, std::string& err);
    /// Device bytes that open() takes, without the resident experts, with Setup::lends() what long chunks borrow as well: load() and buffers() with a count in the place of the memory.
    struct Need {
        uint64_t weights = 0, kv = 0, buffers = 0;
        int64_t experts = 0;               ///< of the stage's layers
        uint64_t expert_bytes = 0;         ///< theirs in the pack
        uint64_t all() const { return weights + kv + buffers; }
    };
    static bool need(const Setup& s, Need& n, std::string& err);
    /// The experts that fill() finds room for in `left` bytes beside a Need and keep_free, and their bytes there.
    static bool residents(const Setup& s, uint64_t left, int64_t& n, uint64_t& bytes, std::string& err);
    bool reset(std::string& err);

    /// The rows from their tokens, or as the stage before left them (host memory). They begin a chunk.
    bool embed(const int32_t* tokens, int rows, std::string& err);
    bool take_rows(const float* host, int rows, std::string& err);
    bool give_rows(float* host, int rows, std::string& err);
    /// Waits for the queued work.
    bool drain(std::string& err);
    /// The layers over `rows` rows from position pos0, moving the state past them.
    bool forward(int rows, int64_t pos0, Rows how, std::string& err);
    /// The recurrent state after the first `kept` rows of the last forward, a decoded one. The cells past them are written
    /// again by the rows that come.
    bool keep(int kept, std::string& err);
    /// The logits of row `row` of the last forward (the last stage); a decoded window's rows share one read of the matrix.
    /// `rest` computes those past head_rows, if there are any.
    bool logits(int row, HeadPart* rest, float* host, std::string& err);
    /// Its `n` highest logits, or more of them, in `out`, with a `temperature` above 0 the sum too; an empty list when `n`
    /// is more than the card finds.
    bool shortlist(int row, HeadPart* rest, int n, float temperature, model::ShortList& out, std::string& err);
    /// The pack's output matrix, for the card that takes its last rows of up to `window` rows of a forward.
    static HeadPart::Head output_matrix(const Pack& p, const uint8_t* file, int window);

    void running_state(std::vector<core::DeviceRegion>& r) const { state_regions(scan_, history_, n_mamba_, shape_, r); }
    core::LeavingState* leaving() const { return &leaving_; }
    /// The states of `n` Mamba layers in a row, layer by layer: a saved chat's bytes do not depend on where the cards divide the layers.
    static void state_regions(float* scan, float* history, int n, const MambaShape& shape, std::vector<core::DeviceRegion>& r);
    cudaStream_t stream() const { return stream_; }
    int device() const { return s_.device; }
    int layers() const { return s_.last - s_.first; }
    uint64_t kv_bytes() const { return kv_bytes_; }
    int attention_layers() const { return n_attn_; }
    /// The first cell of the stage's `i`-th attention layer; a position takes kv_row_values() FP16 values.
    uint16_t* cells(int i) const { return kv_ + static_cast<size_t>(i) * static_cast<size_t>(s_.context) * kv_row_values(g_.n_head_kv); }
    const RoutedExperts& experts() const { return experts_; }

private:
    struct Layer {
        char kind = 0;                             ///< M, * or E
        int state = -1;                            ///< its index among this stage's layers of its kind
        const float* norm = nullptr;
        Matrix in, out;                            ///< the mixer's projections, or the shared expert's up and down
        Matrix q, k, v;
        MambaWeights mamba;
        const float *router = nullptr, *router_bias = nullptr;
    };

    template <class T>
    bool take(T*& p, size_t count, const char* what, std::string& err);
    template <class T>
    bool take_host(T*& p, size_t count, std::string& err);
    /// A tensor's bytes on the card, `tail` zeros behind them.
    const uint8_t* tensor(const std::string& name, int type, uint64_t bytes, uint64_t tail, std::string& err, uint64_t first = 0);
    bool f32(const std::string& name, int64_t n, const float*& out, std::string& err);
    /// `rows`: of the n_out the pack has, the first ones only; 0: all.
    bool matrix(const std::string& name, int64_t n_out, int64_t n_in, Matrix& out, std::string& err, int64_t rows = 0);
    bool load(std::string& err);
    bool buffers(std::string& err);
    Dense::Room dense_room() const;
    /// A stage that counts: what load() and buffers() would take.
    bool count(const Setup& s, std::string& err);
    struct ChunkRows {
        float *x = nullptr, *h = nullptr, *upd = nullptr, *routed = nullptr, *weights = nullptr, *pairs = nullptr, *rlog = nullptr;
        int32_t* ids = nullptr;
        float *proj = nullptr, *in = nullptr, *steps = nullptr, *mix = nullptr;   ///< a piece's
        int rows = 0, piece = 0;
        uint64_t bytes = 0;
    };
    /// The buffers of `rows` rows of a chunk from `at` on.
    ChunkRows chunk_rows(uint8_t* at, int rows) const;
    void use_rows(const ChunkRows& c);
    /// A chunk of `rows` rows comes: its buffers are the stage's own, or lent ones.
    bool ready(int rows, std::string& err);
    RoutedExperts::Setup experts_setup();
    /// Gives the chunk's rows their memory, too: the last of the stage's own.
    bool open_experts(std::string& err);

    /// `cores`: the products of a long prompt, whose sums round otherwise than a row's; see Dense::run.
    bool mamba(const Layer& l, const float* x, float* out, int rows, bool cores, std::string& err);
    bool attention(const Layer& l, const float* x, float* out, int rows, int64_t pos0, bool cores, std::string& err);
    bool shared_expert(const Layer& l, const float* x, float* out, int rows, bool cores, std::string& err);
    /// The shared experts' second matrices by columns, or by rows for a long prompt's int8 products.
    bool lay_downs(bool cores, std::string& err);
    /// Copies the recurrent state to `before_`, or back.
    bool copy_state(bool back, std::string& err);
    bool head(int row, HeadPart* rest, std::string& err);
    /// The routed experts of the rows in h_, summed into routed_; the shared expert's rows go into upd_ while the host works.
    bool moe(const Layer& l, int rows, Rows how, std::string& err);

    bool counting_ = false;                        ///< take() adds up in counted_ and gives nothing
    backend::WeightMemory::Count counted_;
    Setup s_;
    Geometry g_;
    MambaShape shape_;
    basalt::oldgpu::ReadStop stop_;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t routed_ev_ = nullptr, normed_ev_ = nullptr;
    std::vector<void*> owned_, owned_host_;
    std::vector<Layer> layers_;
    int n_mamba_ = 0, n_attn_ = 0, first_moe_ = 0, n_moe_ = 0;
    const uint8_t* table_ = nullptr;               ///< the token table's Q8_0 rows, in host memory
    Matrix head_;
    const float* output_norm_ = nullptr;
    Dense dense_;
    std::unique_ptr<basalt::oldgpu::RowExperts> model_;   ///< this stage's experts
    RoutedExperts experts_;

    // the conversation
    float *scan_ = nullptr, *history_ = nullptr;
    uint16_t* kv_ = nullptr;
    uint64_t kv_bytes_ = 0;
    // a decoded window: the state before it and, by mixer, the window's rows of the projection its recurrence read (keep), in proj_
    uint8_t* before_ = nullptr;
    float* window_proj_ = nullptr;
    int decoded_ = 0;                              ///< rows of the last forward, if it decoded them
    int logit_first_ = 0, logit_rows_ = 0;         ///< the rows of the last forward whose logits logits_ holds, and the other card's part

    uint8_t* spare_ = nullptr;                     ///< room for a shared expert's second matrix in its other form (lay_downs)

    // a chunk's rows (use_rows)
    uint8_t* own_rows_ = nullptr;                  ///< the stage's own: a chunk's, or kPiece where the longer ones are lent
    bool lends_ = false;
    int rows_ = 0;                                 ///< as many have room in the buffers below
    float *x_ = nullptr, *h_ = nullptr, *upd_ = nullptr, *routed_ = nullptr;
    float *weights_ = nullptr, *pairs_ = nullptr, *rlog_ = nullptr;
    int32_t* ids_ = nullptr;
    // a piece's rows: the stage's own, or lent beside a chunk's
    int piece_ = kPiece;
    float *proj_ = nullptr, *in_ = nullptr, *steps_ = nullptr, *mix_ = nullptr;
    float *own_proj_ = nullptr, *own_in_ = nullptr, *own_steps_ = nullptr, *own_mix_ = nullptr;
    struct PieceWidth {
        size_t proj, in, steps, mix;
    };
    /// The floats of a row in them.
    PieceWidth piece_width() const;
    void* parts_ = nullptr;
    int attend_piece_ = kPiece;                    ///< rows of a long prompt an attention layer takes at once
    int attend_rows_ = 1;                          ///< rows whose parts the scratch holds over the whole context
    float* logits_ = nullptr;
    basalt::oldgpu::RowList list_;
    // host memory the card reads or writes
    float *emb_h_ = nullptr, *h_h_ = nullptr, *pairs_h_ = nullptr, *logits_h_ = nullptr, *normed_h_ = nullptr;
    int32_t* ids_h_ = nullptr;
    uint8_t* off_h_ = nullptr;
    mutable core::LeavingState leaving_;   ///< running_state()'s way to the host
};

}  // namespace basalt::models::nemotronh::oldgpu
