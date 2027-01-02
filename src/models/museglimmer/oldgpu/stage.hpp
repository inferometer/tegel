// src/models/museglimmer/oldgpu/stage.hpp - a range of the model's layers on one card: its weights, its caches of the
// conversation, and the forward over a prompt chunk's rows or a decode window's. Stages hand each other the residual.
#pragma once

#include "models/museglimmer/model.hpp"
#include "models/museglimmer/oldgpu/kernels.hpp"
#include "models/museglimmer/pack.hpp"
#include "oldgpu/dense.hpp"
#include "oldgpu/invalid_flag.hpp"
#include "oldgpu/memory.hpp"
#include "oldgpu/host_mlp.hpp"
#include "oldgpu/read_stop.hpp"

#include "basalt/core/checkpoint_regions.hpp"

#include <cuda_runtime.h>

#include <algorithm>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::models::museglimmer::oldgpu {

using Matrix = basalt::oldgpu::Matrix;
using Dense = basalt::oldgpu::Dense;

using Memory = basalt::oldgpu::Memory;
using basalt::oldgpu::good;
/// The pack's tensors, in host memory at `file`.
basalt::oldgpu::Tensors tensors(const Pack& pack, const uint8_t* file);
/// Whether embedding_rows() reads the pack's embedding; else `err` says why.
bool embedding_known(const Pack& pack, const uint8_t* file, std::string& err);
/// The tokens' rows of the pack's embedding.
bool embedding_rows(const Pack& pack, const uint8_t* file, const int32_t* tokens, int rows, float* out, std::string& err);

class Stage {
public:
    /// Rows of a chunk that go through a layer's products at once.
    static constexpr int kPiece = Dense::kPiece;
    /// Called when layer l has ended: its residual rows on the stage's card and stream.
    using Tap = std::function<bool(int l, const float* x, int rows, std::string& err)>;

    struct Setup {
        const Pack* pack = nullptr;
        const uint8_t* file = nullptr;     ///< the pack in host memory
        int device = 0;
        int first = 0, last = 0;           ///< layers [first, last)
        int64_t context = 0;
        int chunk = 0;                     ///< rows a forward has at most
        int window = 1;                    ///< rows whose logits stay: a decode window's
        int hosted = 0;                    ///< of its layers, spread over them, keep their MLP in host memory
        int threads = 0;                   ///< for those (0: as many as the CPU has cores)
        bool half_cores = false;           ///< every card of the model has FP16 tensor cores: the prompt arithmetic uses them
        bool few_cores = false;            ///< --written-attention cores: the other rows' attention is on them too (gqa_cores.hpp)
        bool few_codes = false;            ///< the other rows meet weights of the types IQ1 to IQ3 in 8 bits (Dense::Room::few), on every card
        bool few_fine = false;             ///< with few_codes: every type q16_rows.hpp has, in 16 bits instead (Dense::Room::few_fine)
    };
    ~Stage();
    /// Device bytes open() takes, and the server for its copy of the rings.
    static bool need(const Setup& s, uint64_t& bytes, std::string& err);
    /// See Conversation::stop_when.
    void stop_when(const std::function<bool()>& stop) { stop_.when(stop); }
    bool open(const Setup& s, std::string& err);

    /// The rows' residual and their first layer's input: the tokens' embeddings, normed, or as the stage before left both
    /// (`from` in host memory, once `after` has happened, the first of `given` rows): one kernel makes a layer's input
    /// wherever the cards' cut is.
    /// `picture`: a row's values where a picture's cell stands (they are the tower's, normed already), null for a token's.
    using PictureRow = std::function<const float*(int row)>;
    bool embed(const int32_t* tokens, int rows, std::string& err, const PictureRow& picture = {});
    bool take(const float* from, int rows, int given, cudaEvent_t after, std::string& err);
    /// The residual and the next layer's input to host memory, 2 * rows * n_embd values; `done` marks their end.
    bool give(float* to, int rows, cudaEvent_t done, std::string& err);
    /// The layers over `rows` rows from position pos0; `cores`: in the prompt arithmetic. `unread`: neither head() nor `tap`
    /// reads the rows after the model's last layer, which then leaves its keys and values alone.
    bool forward(int rows, int64_t pos0, bool cores, const Tap& tap, bool unread, std::string& err);
    /// The logits of rows [row, row + n) of the last forward, at most `window`, and their best tokens (the last stage).
    bool head(int row, int n, std::string& err);
    /// The likeliest token of row i of the last head(), the lowest among equals; the row's logits.
    bool likeliest(int i, int32_t& token, std::string& err);
    bool logits(int i, float* host, std::string& err);
    bool drain(std::string& err);
    /// The most rows of a hosted MLP that the CPU and the link divide: a decode window's, or a short turn's.
    static constexpr int kDivided = basalt::oldgpu::HostMlps::kFew;

    /// The cells of the sliding-window layers, which later rows overwrite.
    void rings(std::vector<core::DeviceRegion>& r) const;
    /// The caches of the others, which keep every position.
    std::vector<SegKv> full_cells() const;
    cudaStream_t stream() const { return stream_; }
    int device() const { return s_.device; }
    int first() const { return s_.first; }
    /// Room for a chunk's rows that nothing uses between two forwards.
    float* spare_rows() const { return y_; }
    int layers() const { return s_.last - s_.first; }
    uint64_t kv_bytes() const { return kv_bytes_; }
    /// Of the MLPs in host memory.
    uint64_t hosted_bytes() const { return host_.held(); }
    const Matrix& head_matrix() const { return head_; }
    const basalt::oldgpu::Dense::Room& dense_room() const { return mem_.room; }

private:
    struct Layer {
        LayerShape sh;
        SegKv kv;
        Matrix q, gate, k, v, o;
        basalt::oldgpu::Mlp mlp;
        int hosted = -1;                   ///< the MLP's place in host_
        const float *attn_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr, *post_ffw = nullptr;
    };
    bool load(std::string& err);
    bool buffers(std::string& err);
    /// `out` null: the layer's keys and values alone.
    bool attention(const Layer& l, const float* x, float* out, int rows, int64_t pos0, bool cores, std::string& err);
    bool mlp(const Layer& l, const float* x, float* out, int rows, bool cores, std::string& err);

    Setup s_;
    Geometry g_;
    basalt::oldgpu::Tensors pack_;
    Memory mem_;
    basalt::oldgpu::ReadStop stop_;
    basalt::oldgpu::InvalidFlag invalid_;   ///< raised by a row of the residual
    cudaStream_t stream_ = nullptr;
    std::vector<Layer> layers_;
    basalt::oldgpu::HostMlps host_;
    size_t host_place_ = 0;
    float* host_rows_ = nullptr;           ///< a window's rows on their way to the CPU and back
    Matrix head_;
    const float* next_norm_ = nullptr;     ///< of what follows the stage's layers: the next stage's first, or the head
    Dense dense_;
    RopeTab rope_;
    uint64_t kv_bytes_ = 0;
    // a chunk's rows
    float *x_ = nullptr, *xn_ = nullptr, *y_ = nullptr;
    // a piece's rows
    float *q_ = nullptr, *gate_ = nullptr, *k_ = nullptr, *v_ = nullptr, *up_ = nullptr;
    void* scratch_ = nullptr;
    size_t scratch_bytes_ = 0;
    // a window's logits
    float* logits_ = nullptr;
    TopPart *top_ = nullptr, *top_h_ = nullptr;
    float* logits_h_ = nullptr;
    // two chunks' embeddings on their way to the card
    float* emb_h_[2] = {};
    cudaEvent_t emb_ev_[2] = {};
    int embeds_ = 0;
};

}  // namespace basalt::models::museglimmer::oldgpu
