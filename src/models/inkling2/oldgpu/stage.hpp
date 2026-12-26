// src/models/inkling2/oldgpu/stage.hpp - the model on one card: its weights, a conversation's state, and the forward over a
// prompt chunk's rows or a few decoded ones. The core layers run several times a token, each time with a cache and
// convolution state of their own, and from the second on they read the pass before through their controllers.
#pragma once

#include "models/inkling2/oldgpu/kernels.hpp"
#include "models/inkling2/pack.hpp"
#include "oldgpu/dense.hpp"
#include "oldgpu/experts.hpp"
#include "oldgpu/row_experts.hpp"

#include "basalt/core/checkpoint_regions.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::inkling2::oldgpu {
using basalt::oldgpu::Dense, basalt::oldgpu::Matrix, basalt::oldgpu::RoutedExperts, basalt::oldgpu::RowExperts;

class Stage {
public:
    static constexpr int kFewRows = 64;    ///< a prompt read of at most this many has the bits of single rows

    struct Setup {
        const Pack* pack = nullptr;
        const uint8_t* file = nullptr;     ///< the pack in host memory
        int device = 0;
        int helper = -1;                   ///< a card that computes routed experts for this one
        int64_t context = 0;
        int chunk = 0;                     ///< rows a prompt chunk has at most
        uint64_t keep_free = 0;
        std::vector<std::pair<int32_t, int32_t>> ranked;   ///< (layer, expert), most used first
    };
    ~Stage();
    bool open(const Setup& s, std::string& err);
    bool reset(std::string& err);

    /// The tokens' rows at positions pos0 .., moving the state past them. `cores`: with a long prompt read's products, whose
    /// sums round otherwise than a row's; every chunk of such a read takes them.
    bool forward(const int32_t* tokens, int rows, int64_t pos0, bool prompt, bool cores, std::string& err);
    /// The logits of row `row` of the last forward.
    bool logits(int row, float* host, std::string& err);

    void running_state(std::vector<core::DeviceRegion>& r) const;
    /// The caches outside it, one row of FP16 values a position, and the bytes of a row: the full layers' keys and values.
    struct Cells {
        uint16_t *k = nullptr, *v = nullptr;
    };
    std::vector<Cells> full_cells() const;
    size_t cell_bytes() const { return static_cast<size_t>(g_.n_head_kv) * static_cast<size_t>(g_.head_dim) * sizeof(uint16_t); }
    cudaStream_t stream() const { return stream_; }
    int device() const { return s_.device; }
    uint64_t kv_bytes() const { return kv_bytes_; }
    const RoutedExperts& experts() const { return experts_; }

private:
    static constexpr int kPiece = Dense::kPiece;   ///< rows the attention takes at once
    static constexpr int kAttendRows = 8;          ///< decoded rows an attention launch takes
    static constexpr int kRows = 6;                ///< chunk buffers: the mixed blocks, the running row, the last pass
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
        uint16_t *k = nullptr, *v = nullptr;
        int ring = 0;
        float *k_conv = nullptr, *v_conv = nullptr, *out_conv = nullptr, *ffn_conv = nullptr;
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

    bool embed(const int32_t* tokens, int rows, std::string& err);
    /// The blocks and `cur` at chunk row `at`, weighed by `n_query` queries.
    Mix states(const float* query, int n_query, size_t at) const;
    /// The last pass's messages for streams [first, first + n), into msg_ of the same numbers.
    Mix messages(const Layer& w, int first, int n, size_t at) const;
    /// Puts messages through the controllers of streams [first, first + n): cur into ctl_, normed by `norm` into `out`.
    void control(const Layer& w, int first, int n, const float* const* cur, const float* const* norm, float* const* out, int rows, float* copy = nullptr);
    /// One piece's rows; `tail`: leaves its last convolution there, for moe() to do.
    bool attention(const Layer& w, const Visit& v, float* to, int rows, int64_t pos0, size_t at, bool cores, Conv* tail, std::string& err);
    bool moe(const Layer& w, const Visit& v, int rows, bool prompt, bool cores, const Conv& tail, std::string& err);
    float* fresh();
    void release(const float* p);
    /// A chunk's rows, for `rows` of them, from `at` on; from null it only counts.
    struct ChunkRows {
        float* rows[kRows] = {};
        float *ffn_in = nullptr, *ffn_out = nullptr, *logit = nullptr, *weights = nullptr, *pairs = nullptr;
        int n = 0;
        uint64_t bytes = 0;
    };
    ChunkRows chunk_rows(uint8_t* at, int rows) const;
    void use_rows(const ChunkRows& c);
    /// Before a forward of `rows` rows, with no work on the stream: a chunk over kPiece rows has its rows in places the
    /// experts lend, a shorter one in the stage's own.
    bool ready(int rows, std::string& err);

    Setup s_;
    Geometry g_;
    Way chunk_way_ = Way::Chunk;         ///< a long chunk's attention
    cudaStream_t stream_ = nullptr;
    cudaEvent_t routed_ev_ = nullptr;
    std::vector<void*> owned_, owned_host_;
    std::vector<Layer> layers_;
    std::vector<Slot> slots_;
    Matrix head_;
    const float *embed_norm_ = nullptr, *output_norm_ = nullptr, *output_mix_ = nullptr;
    Dense::Room dense_room_;
    Dense dense_;
    std::unique_ptr<RowExperts> expert_model_;
    RoutedExperts experts_;

    // the conversation
    uint8_t* state_ = nullptr;           ///< the convolutions' inputs and the windows' rings
    size_t state_bytes_ = 0;
    uint64_t kv_bytes_ = 0;

    // a chunk's rows (use_rows)
    uint8_t* own_rows_ = nullptr;        ///< the stage's own: a chunk's, or kPiece where the longer ones are lent
    bool lends_ = false;
    int chunk_rows_ = 0;                 ///< rows the buffers in use hold
    float* rows_[kRows] = {};
    bool used_[kRows] = {};
    std::vector<const float*> blocks_, bank_;   ///< the residual streams a visit mixes; the last pass's, its output at the end
    float* cur_ = nullptr;
    float *ffn_in_ = nullptr, *logit_ = nullptr, *weights_ = nullptr, *pairs_ = nullptr, *ffn_out_ = nullptr;
    // a piece's rows
    float *in_[4] = {}, *msg_[4] = {}, *ctl_[4] = {}, *control_work_ = nullptr;
    struct Projected {
        float *q = nullptr, *gate = nullptr, *rel = nullptr, *sink = nullptr, *k = nullptr, *k_taps = nullptr, *v = nullptr, *v_taps = nullptr;
    };
    Projected of_rows_, of_row_;         ///< of a piece; of a single row, one after the other as the matrices lie
    float *heads_ = nullptr, *mixed_ = nullptr, *attend_work_ = nullptr;
    float* logits_ = nullptr;
    // host memory the card reads or writes
    float *emb_h_ = nullptr, *x_h_ = nullptr, *pairs_h_ = nullptr, *logits_h_ = nullptr;
    int32_t* ids_h_ = nullptr;
    uint8_t* off_h_ = nullptr;
};

}  // namespace basalt::models::inkling2::oldgpu
