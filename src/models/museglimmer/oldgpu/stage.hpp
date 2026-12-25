// src/models/museglimmer/oldgpu/stage.hpp - a range of the model's layers on one card: its weights, its caches of the
// conversation, and the forward over a prompt chunk's rows or a decode window's. Stages hand each other the residual.
#pragma once

#include "models/museglimmer/model.hpp"
#include "models/museglimmer/oldgpu/kernels.hpp"
#include "models/museglimmer/pack.hpp"
#include "oldgpu/dense.hpp"

#include "basalt/core/checkpoint_regions.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::models::museglimmer::oldgpu {

using Matrix = basalt::oldgpu::Matrix;
using Dense = basalt::oldgpu::Dense;

/// Device memory of one card's stage or drafter. While `counting`, take() adds up and gives nothing.
class Memory {
public:
    Memory() = default;
    ~Memory();
    Memory(const Memory&) = delete;
    Memory& operator=(const Memory&) = delete;
    template <class T>
    bool take(T*& p, size_t count, const std::string& what, std::string& err) {
        void* v = nullptr;
        if (!bytes(v, count * sizeof(T), what, err)) return false;
        p = static_cast<T*>(v);
        return true;
    }
    /// Page-locked, for every card.
    template <class T>
    bool take_host(T*& p, size_t count, std::string& err) {
        void* v = nullptr;
        if (!host_bytes(v, count * sizeof(T), err)) return false;
        p = static_cast<T*>(v);
        return true;
    }
    /// A tensor of `pack` as stored: `n` values of F32; a matrix, or the `part`-th of `parts` blocks of n_in columns of one.
    /// find() leaves the matrix in `file`.
    bool f32(const Pack& pack, const uint8_t* file, const std::string& name, int64_t n, const float*& out, std::string& err);
    bool matrix(const Pack& pack, const uint8_t* file, const std::string& name, int64_t n_out, int64_t n_in, Matrix& out, std::string& err,
                int part = 0, int parts = 1);
    bool find(const Pack& pack, const uint8_t* file, const std::string& name, int64_t n_out, int64_t n_in, Matrix& out, std::string& err, int parts = 1);
    uint64_t counted() const { return counted_; }
    bool counting = false;
    int device = 0;
    Dense::Room room;              ///< what the matrices taken ask of the products

private:
    bool bytes(void*& p, size_t n, const std::string& what, std::string& err);
    bool host_bytes(void*& p, size_t n, std::string& err);
    uint64_t counted_ = 0;
    std::vector<void*> owned_, owned_host_;
};
bool good(cudaError_t e, const char* what, std::string& err);
/// The tokens' rows of the pack's embedding, as stored.
bool embedding_rows(const Pack& pack, const uint8_t* file, const int32_t* tokens, int rows, float* out, std::string& err);
/// The rotary tables of `positions` positions on the current card.
bool take_rope(Memory& m, int head_dim, float base, int64_t positions, RopeTab& out, std::string& err);

class Stage {
public:
    /// Rows of a chunk that go through a layer's products at once.
    static constexpr int kPiece = Dense::kPiece;
    /// Up to this many rows a row has the bits it has alone.
    static constexpr int kFewRows = 64;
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
        int streamed = 0;                  ///< layers whose matrices stay in host memory and cross the bus for every forward
    };
    ~Stage();
    /// Device bytes open() takes.
    static bool need(const Setup& s, uint64_t& bytes, std::string& err);
    bool open(const Setup& s, std::string& err);

    /// The rows' residual: the tokens' embeddings, normed, or as the stage before left it (`from` in host memory, once
    /// `after` has happened).
    bool embed(const int32_t* tokens, int rows, std::string& err);
    bool take(const float* from, int rows, cudaEvent_t after, std::string& err);
    /// The residual to host memory; `done` marks its end.
    bool give(float* to, int rows, cudaEvent_t done, std::string& err);
    /// The layers over `rows` rows from position pos0.
    bool forward(int rows, int64_t pos0, bool prompt, const Tap& tap, std::string& err);
    /// The logits of rows [row, row + n) of the last forward, at most `window`, and their best tokens (the last stage).
    bool head(int row, int n, std::string& err);
    /// The likeliest token of row i of the last head(), the lowest among equals; the row's logits.
    bool likeliest(int i, int32_t& token, std::string& err);
    bool logits(int i, float* host, std::string& err);
    bool drain(std::string& err);

    /// The cells of the sliding-window layers, which later rows overwrite.
    void rings(std::vector<core::DeviceRegion>& r) const;
    cudaStream_t stream() const { return stream_; }
    int device() const { return s_.device; }
    int first() const { return s_.first; }
    /// Room for a chunk's rows that nothing uses between two forwards.
    float* spare_rows() const { return y_; }
    int layers() const { return s_.last - s_.first; }
    uint64_t kv_bytes() const { return kv_bytes_; }
    const Matrix& head_matrix() const { return head_; }

private:
    struct Layer {
        LayerShape sh;
        SegKv kv;
        Matrix q, gate, k, v, o, ffn_gate, up, down;
        std::array<Matrix*, 8> matrices() { return {&q, &gate, &k, &v, &o, &ffn_gate, &up, &down}; }
        uint8_t* host = nullptr;           ///< a streamed layer's matrices, page-locked, `bytes` in all
        size_t bytes = 0;
        const float *attn_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr, *post_ffw = nullptr;
    };
    bool load(std::string& err);
    /// Moves a layer's matrices from the file to page-locked memory.
    bool lock(Layer& l, std::string& err);
    bool buffers(std::string& err);
    /// Queues the matrices of the `use`-th streamed layer to run, counted from open() on, behind the last use of its slot.
    bool fetch(int64_t use, std::string& err);
    bool attention(const Layer& l, const float* x, float* out, int rows, int64_t pos0, bool cores, std::string& err);
    bool mlp(const Layer& l, const float* x, float* out, int rows, bool cores, std::string& err);

    Setup s_;
    Geometry g_;
    Memory mem_;
    cudaStream_t stream_ = nullptr;
    std::vector<Layer> layers_;
    // the streamed layers, in turn through two slots on the card: one runs while the next arrives
    static constexpr int kSlots = 2;
    std::vector<int> streamed_;
    cudaStream_t copy_ = nullptr;
    uint8_t* slot_[kSlots] = {};
    cudaEvent_t arrived_[kSlots] = {}, left_[kSlots] = {};
    int64_t uses_ = 0;
    Matrix head_;
    const float* output_norm_ = nullptr;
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
