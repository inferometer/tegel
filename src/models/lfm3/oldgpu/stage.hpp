// src/models/lfm3/oldgpu/stage.hpp - the model's layers on one card: the weights in the types the pack holds them in, the
// conversation's caches, and the forward over a prompt chunk's rows or a decoded window's.
#pragma once

#include "models/lfm3/oldgpu/kernels.hpp"
#include "models/lfm3/pack.hpp"
#include "oldgpu/dense.hpp"
#include "oldgpu/gqa.hpp"
#include "oldgpu/memory.hpp"
#include "oldgpu/read_stop.hpp"
#include "oldgpu/top_logits.hpp"

#include "basalt/core/checkpoint_regions.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::models::lfm3::oldgpu {

namespace gqa = basalt::oldgpu::gqa;
using basalt::oldgpu::Dense, basalt::oldgpu::Matrix, basalt::oldgpu::good;

/// The pack's tensors by name; `file` is the pack in host memory.
basalt::oldgpu::Tensors tensors(const Pack& pack, const uint8_t* file);

class Stage {
public:
    static constexpr int kPiece = Dense::kPiece;   ///< rows that go through a layer's products at once

    struct Setup {
        const Pack* pack = nullptr;
        const uint8_t* file = nullptr;     ///< the pack in host memory
        int device = 0;
        int64_t context = 0;
        int chunk = 0;                     ///< rows a forward has at most
        int window = 1;                    ///< rows whose logits stay: a decoded window's
        bool half_cores = false;           ///< the card has FP16 tensor cores
    };
    ~Stage();
    /// Device bytes open() takes, and the server for its copy of the running state.
    static bool need(const Setup& s, uint64_t& bytes, std::string& err);
    bool open(const Setup& s, std::string& err);
    void stop_when(const std::function<bool()>& stop) { stop_.when(stop); }

    /// Layer l's output rows, on the card and its stream.
    using Tap = std::function<bool(int l, const float* x, int rows, std::string& err)>;
    /// The tokens' rows from position pos0 on. `cores`: in the arithmetic of a long prompt.
    bool forward(const int32_t* tokens, int rows, int64_t pos0, bool cores, const Tap& tap, std::string& err);
    /// The tokens' rows of the embedding, to host memory.
    static bool embedding(const Pack& pack, const uint8_t* file, const int32_t* tokens, int rows, float* out, std::string& err);
    const Matrix& head_matrix() const { return head_; }
    /// Queues the logits of rows [row, row + n) of the last forward, at most `window`. `cores`: as forward's.
    bool head(int row, int n, std::string& err, bool cores = false);
    /// Of row i of the last head(): the logits; its `n` highest, or more of them.
    bool logits(int i, float* host, std::string& err);
    bool shortlist(int i, int n, float temperature, model::ShortList& out, std::string& err);
    bool drain(std::string& err) { return good(cudaStreamSynchronize(stream_), "the card's work", err); }

    /// What later rows overwrite: the convolutions' last inputs and the sliding layers' cells.
    void rings(std::vector<core::DeviceRegion>& r) const;
    /// The cells of the layers that keep every position.
    std::vector<gqa::Cells> full_cells() const;
    cudaStream_t stream() const { return stream_; }
    int device() const { return s_.device; }
    uint64_t kv_bytes() const { return kv_bytes_; }

private:
    /// Matrices that read the same rows, their outputs side by side in rows of `width` values.
    struct Beside {
        std::vector<Matrix> parts;
        std::vector<int64_t> at;
        int64_t width = 0;
    };
    struct Layer {
        Mixer mixer = Mixer::conv;
        Beside in;                         ///< b | c | x of a convolution, or q | k | v | gate
        Matrix out;
        Beside gate_up;
        Matrix down;
        const float *norm = nullptr, *post = nullptr, *ffn_norm = nullptr, *ffn_post = nullptr;
        const float* taps = nullptr;       ///< [width][kTaps]
        float* kept = nullptr;             ///< [kKept][width]
        const float *q_norm = nullptr, *k_norm = nullptr;
        gqa::Shape sh;
        gqa::Cells kv;
    };
    bool load(std::string& err);
    bool buffers(std::string& err);
    bool embed(const int32_t* tokens, int rows, std::string& err);
    bool run(const Beside& m, const float* x, float* out, int rows, bool cores, std::string& err);
    bool mix(const Layer& l, const float* x, float* out, int rows, int64_t pos0, bool cores, std::string& err);
    bool mlp(const Layer& l, const float* x, float* out, int rows, bool cores, std::string& err);

    Setup s_;
    Geometry g_;
    basalt::oldgpu::Tensors pack_;
    basalt::oldgpu::Memory mem_;
    basalt::oldgpu::ReadStop stop_;
    cudaStream_t stream_ = nullptr;
    std::vector<Layer> layers_;
    Matrix head_;
    const float* out_norm_ = nullptr;
    Dense dense_;
    gqa::Rope full_rope_, sliding_rope_;
    bool attend_chunk_ = false;        ///< the card runs attend_chunk
    uint64_t kv_bytes_ = 0;
    // a chunk's rows
    float *x_ = nullptr, *xn_ = nullptr, *y_ = nullptr;
    // a piece's rows
    float *wide_ = nullptr, *q_ = nullptr, *mid_ = nullptr;
    uint8_t* scratch_ = nullptr;
    size_t scratch_bytes_ = 0;
    // a window's logits
    float *logits_ = nullptr, *logits_h_ = nullptr;
    basalt::oldgpu::RowList list_;
    // two chunks' embeddings on their way to the card
    float* emb_h_[2] = {};
    cudaEvent_t emb_ev_[2] = {};
    int embeds_ = 0;
};

}  // namespace basalt::models::lfm3::oldgpu
