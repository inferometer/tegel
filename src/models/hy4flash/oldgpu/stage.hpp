// src/models/hy4flash/oldgpu/stage.hpp - layers [first, last) of Hy4-flash or Hy4.1-flash on one card without FP8 tensor
// cores (sm_61, sm_75, sm_86): their weights as the pack stores them, their part of a conversation's state, and the
// forward over a prompt chunk's rows or a decoded window. An oldgpu::StageOfLayers (oldgpu/staged.hpp).
//
// The layer loop follows Basalt's (src/models/hy4flash/session_run.cpp: Engram, the attention sublayer between its
// hyper-connection read and write, then the FFN or the routed experts between theirs), with the shared old-card parts in
// place of Basalt's kernels. State: every cache cell belongs to a position and is read only by rows at or after it, so a
// window kept to its first rows needs nothing put back.
//   sparse layers  a latent row a position (FP16, or FP8 with --kv fp8) and a pooled index key per 4 positions: they grow
//                  into the experts' last places (RoutedExperts::hold_kv) and are what a parked chat keeps
//   window layers  a ring of the last window + kAttend positions: running state
//   indexer        the open group's value and gate rows in a small ring: running state
#pragma once

#include "models/hy4flash/pack.hpp"
#include "oldgpu/dense.hpp"
#include "oldgpu/experts.hpp"
#include "oldgpu/growing_kv.hpp"
#include "oldgpu/head_part.hpp"
#include "oldgpu/heads_product.hpp"
#include "oldgpu/hyper.hpp"
#include "oldgpu/laned_product.hpp"
#include "oldgpu/memory.hpp"
#include "oldgpu/mla.hpp"
#include "oldgpu/pooled_index.hpp"
#include "oldgpu/read_stop.hpp"
#include "oldgpu/row_experts.hpp"
#include "oldgpu/staged.hpp"
#include "oldgpu/token_rows.hpp"
#include "oldgpu/top_logits.hpp"

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/leaving_state.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace basalt::models::hy4flash::oldgpu {

using basalt::oldgpu::Dense, basalt::oldgpu::HeadPart, basalt::oldgpu::HeadsMatrix, basalt::oldgpu::LanedMatrix, basalt::oldgpu::Matrix, basalt::oldgpu::RoutedExperts;

/// The routed experts of the pack's layers [first, first + n) in the tier's terms. False with a sentence for types the
/// tier has no products for, or experts whose bytes are not those of their three matrices.
bool expert_shape(const Pack& p, int first, int n, basalt::oldgpu::ExpertShape& out, std::string& err);

class Stage {
public:
    using Rows = basalt::oldgpu::Feed;
    static constexpr int kFewRows = 64;                 ///< a prompt of at most this many has the bits of single rows
    static constexpr int kPiece = Dense::kPiece;        ///< rows a dense product takes at once
    static constexpr int kAttend = 128;                 ///< rows the attention takes at once
    static constexpr int kEngramValues = 96;

    /// The Engram rows of a feed, from the model: for each of the pack's Engram layers e, in order, the rows' normed table
    /// values out[e * (rows_cap * (cols + 1)) + r * cols ..] and after a layer's values its rows' validity (1 or 0), see
    /// engram_floats(). False with `err`.
    using EngramRows = std::function<bool(const int32_t* tokens, int rows, int64_t pos0, float* out, std::string& err)>;

    struct Setup {
        const Pack* pack = nullptr;
        const uint8_t* file = nullptr;     ///< the pack in host memory
        int device = 0;
        int helper = -1;                   ///< a card that computes routed experts for this one
        int first = 0, last = 0;           ///< layers [first, last)
        int64_t context = 0;
        bool fp8_kv = false;               ///< --kv fp8: the sparse layers' rows in vLLM's FP8 form; the default is FP16
        int chunk = 0;                     ///< rows a prompt chunk has at most
        int window = 1;                    ///< rows a decoded forward has at most
        uint64_t keep_free = 0;
        double cpu_share = -1.0;
        bool lends = false;                ///< chunks over kPiece rows borrow places of experts; open() decides it
        int long_ring = 0;                 ///< RoutedExperts::Setup::long_ring at most: open() takes what the card has the room for
        double link = 0.0;                 ///< RoutedExperts::Setup::link of the card; 0: not timed yet
        bool half_cores = true;
        std::vector<std::pair<int32_t, int32_t>> ranked;   ///< (MoE layer of the model, expert), most used first
        std::set<std::string> exact_bf16;                  ///< the pack's FP32 matrices that hold BF16 values only (oldgpu::exact_bf16): read as BF16, same bits
        EngramRows engram;                 ///< the first stage's
    };
    struct Need {
        uint64_t main = 0, helper = 0, later = 0;
        uint64_t lent = 0;                 ///< of `main`: what a long chunk borrows of the experts' places (Setup::lends)
    };

    Stage() = default;
    ~Stage();
    Stage(const Stage&) = delete;
    Stage& operator=(const Stage&) = delete;

    /// Floats a chunk's Engram rows take in host memory, and those a chunk's rows take between two stages (the four streams,
    /// then the Engram rows).
    static size_t engram_floats(const Pack& p, int chunk);
    static size_t across_floats(const Pack& p, int chunk);
    static bool need(const Setup& s, Need& n, std::string& err);
    /// The most cells a row of a sparse layer attends, and the K/V bytes such a layer has at the full context.
    static int sparse_cells(const Geometry& g);
    static uint64_t sparse_kv_bytes(const Geometry& g, bool fp8, int64_t context);

    bool open(const Setup& s, std::string& err);
    bool reset(std::string& err);
    void stop_when(const std::function<bool()>& stop) { stop_.when(stop); }
    bool embed(const int32_t* tokens, int rows, int64_t pos0, std::string& err);
    bool take_rows(const float* host, int rows, std::string& err);
    bool give_rows(float* host, int rows, std::string& err);
    bool forward(int rows, int64_t pos0, Rows how, std::string& err);
    bool drain(std::string& err);
    bool keep(int kept, std::string& err);
    bool logits(int row, HeadPart* rest, float* host, std::string& err);
    bool shortlist(int row, HeadPart* rest, int n, float temperature, model::ShortList& out, std::string& err);
    void running_state(std::vector<core::DeviceRegion>& r) const;
    core::LeavingState* leaving() const { return &leaving_; }
    cudaStream_t stream() const { return stream_; }
    int device() const { return s_.device; }
    uint64_t kv_bytes() const { return kv_.backing(); }
    uint64_t most_kv_bytes() const { return kv_.backing() + kv_.growth(kv_positions()); }
    basalt::oldgpu::ExpertTally tally() const;
    bool moves_kv(int64_t positions, bool give_back) const { return experts_.moves_kv(positions, give_back); }
    bool hold_kv(int64_t positions, bool give_back, bool& refused, std::string& err);
    bool copy_cells(void* to, const void* from, size_t bytes, bool to_host) const;

    int layers() const { return s_.last - s_.first; }
    bool fp8_kv() const { return s_.fp8_kv; }
    const RoutedExperts& experts() const { return experts_; }
    /// A sparse layer's caches, 0 to n_caches() - 1: the latent rows and the pooled keys (64 bytes a position).
    struct Cache {
        uint8_t *kv = nullptr, *pooled = nullptr;
    };
    int n_caches() const { return static_cast<int>(caches_.size()); }
    Cache cache(int i) const { return caches_[static_cast<size_t>(i)]; }
    size_t kv_row_bytes() const;
    static constexpr size_t kPooledBytes = 64;   ///< of a position: a key of 128 FP16 values per 4

private:
    struct HeadWeights {                   ///< a matrix a head: BF16 in lanes, else the pack's rows
        LanedMatrix lanes;
        HeadsMatrix rows;
    };
    struct Layer {
        int index = 0;
        bool sparse = false;
        int heads = 0;
        int state = -1;                    ///< its cache among the sparse layers here, or its ring among the window layers
        int moe = -1;                      ///< its index among this stage's layers with routed experts
        int engram = -1;                   ///< its index among the pack's Engram layers
        const float *hc_attn_fn = nullptr, *hc_attn_scale = nullptr, *hc_attn_base = nullptr;
        const float *hc_ffn_fn = nullptr, *hc_ffn_scale = nullptr, *hc_ffn_base = nullptr;
        const float *attn_norm = nullptr, *post_attn_norm = nullptr, *ffn_norm = nullptr, *post_ffn_norm = nullptr;
        const float *q_a_norm = nullptr, *kv_a_norm = nullptr, *sinks = nullptr;
        Matrix q_a, q_b, kv_a, gate, out;
        HeadWeights k_b, v_b;
        Matrix idx_k, idx_q;
        LanedMatrix idx_proj, router;
        const float *idx_k_norm = nullptr, *cmp_value = nullptr, *cmp_gate = nullptr, *cmp_ape = nullptr, *cmp_norm = nullptr;
        Matrix ff_gate, ff_up, ff_down;    ///< block 0's FFN, or the shared expert
        const float* router_bias = nullptr;
        Matrix lat_down, lat_up;
        Matrix eng_kv;
        const float *eng_kv_b = nullptr, *eng_gate = nullptr, *eng_pre_gamma = nullptr, *eng_hc_scale = nullptr;
    };
    struct ChunkRows {
        float *x = nullptr, *xn = nullptr, *y = nullptr, *f = nullptr, *sh = nullptr, *coef = nullptr, *rlog = nullptr, *lat = nullptr, *weights = nullptr, *pairs = nullptr;
        int32_t *ids = nullptr, *pos = nullptr, *win_first = nullptr, *win_count = nullptr, *sp_first = nullptr, *sp_count = nullptr, *meta = nullptr;
        int rows = 0;
        uint64_t bytes = 0;
    };

    bool load(std::string& err);
    /// An F32 or BF16 tensor [heads][n_out][n_in] in lanes.
    bool laned(const std::string& name, int heads, int n_out, int n_in, LanedMatrix& out, std::string& err);
    bool head_weights(const std::string& name, int heads, int n_out, int n_in, HeadWeights& out, std::string& err);
    bool buffers(std::string& err);
    bool caches(std::string& err);
    ChunkRows chunk_rows(uint8_t* at, int rows) const;
    void use_rows(const ChunkRows& c);
    bool ready(int rows, std::string& err);
    RoutedExperts::Setup experts_setup();
    int64_t kv_positions() const { return s_.context + basalt::oldgpu::kKvPast; }
    int ring_cells() const { return g_.window + kAttend; }
    basalt::oldgpu::mla::Shape mla_shape(const Layer& l) const;
    basalt::oldgpu::index::Shape index_shape() const;
    /// Groups a sparse row keeps beside its own: where the model counts the row's own group among top_k, one less.
    static int keep_groups(const Geometry& g) { return g.idx_top_k / g.idx_pool - (g.idx_select_tail ? 1 : 0); }
    int keep_groups() const { return keep_groups(g_); }

    void copy_engram(float* to, const float* from, int rows) const;
    bool engram(const Layer& l, int rows, bool cores, std::string& err);
    /// A layer's part of the running state: a window layer's ring, or the open group's values and gates.
    std::array<core::DeviceRegion, 2> state_of(const Layer& l) const;
    /// A piece of at most kAttend rows from row `r0` of the chunk: x the normed input, out the sublayer's output.
    bool attention(const Layer& l, int r0, int rows, int64_t pos0, bool cores, std::string& err);
    bool select(const Layer& l, int r0, int rows, int64_t pos0, std::string& err);
    bool ffn(const Layer& l, int rows, bool cores, std::string& err);
    bool route(const Layer& l, int rows, bool cores, std::string& err);
    bool experts_done(const Layer& l, int rows, bool prompt, bool cores, std::string& err);
    bool head(int row, std::string& err);

    Setup s_;
    Geometry g_;
    basalt::oldgpu::Memory mem_;
    uint64_t extra_ = 0;                 ///< counted beside mem_: the caches at the full context
    basalt::oldgpu::ReadStop stop_;
    cudaStream_t stream_ = nullptr, expert_stream_ = nullptr;
    cudaEvent_t routed_ev_ = nullptr, computed_ev_ = nullptr;
    std::vector<Layer> layers_;
    int n_sparse_ = 0, n_window_ = 0, first_moe_ = -1, n_moe_ = 0, most_heads_ = 0, most_ff_ = 0;
    bool has_engram_ = false;
    Dense dense_;
    Matrix head_;
    basalt::oldgpu::TokenRows table_;   ///< the first stage's: the token embedding, in the mapped file
    const float *out_hc_fn_ = nullptr, *out_hc_scale_ = nullptr, *out_hc_base_ = nullptr, *output_norm_ = nullptr;
    std::unique_ptr<basalt::oldgpu::RowExperts> expert_model_;
    core::SharedKvPool kv_pool_;
    core::PooledKv kv_;
    std::vector<Cache> caches_;
    RoutedExperts experts_;

    // the conversation
    float* few_mixes_ = nullptr;         ///< scratch of hyper::mixes for a few rows
    mutable core::LeavingState leaving_; ///< running_state()'s way to the host
    uint8_t* rings_ = nullptr;           ///< [n_window_][ring_cells()] latent rows
    float *raw_values_ = nullptr, *raw_gates_ = nullptr;   ///< [n_sparse_][kRawRing][idx_dim]
    int decoded_ = 0;
    int last_rows_ = 0;
    int64_t chunk_pos_ = 0;

    // a chunk's rows (use_rows)
    uint8_t* own_rows_ = nullptr;
    ChunkRows c_;
    // a piece's rows
    float *qa_ = nullptr, *qan_ = nullptr, *qb_ = nullptr, *gate_ = nullptr, *kva_ = nullptr, *qcur_ = nullptr, *osum_ = nullptr;
    float *ik_ = nullptr, *iq_ = nullptr, *iw_ = nullptr, *scores_ = nullptr, *big1_ = nullptr, *big2_ = nullptr, *eng_ = nullptr, *valid_ = nullptr;
    int32_t* cells_ = nullptr;
    void* attend_work_ = nullptr;
    int64_t score_cap_ = 0;
    int cells_stride_ = 0;
    // the head
    float *hcoef_ = nullptr, *hy_ = nullptr, *hn_ = nullptr, *logits_ = nullptr;
    int logits_row_ = -1;
    basalt::oldgpu::RowList list_;
    // host memory the card reads or writes
    float *emb_h_ = nullptr, *eng_h_ = nullptr, *lat_h_ = nullptr, *pairs_h_ = nullptr, *logits_h_ = nullptr;
    int32_t *ints_h_ = nullptr, *ids_h_ = nullptr;
    uint8_t* off_h_ = nullptr;
};

}  // namespace basalt::models::hy4flash::oldgpu
