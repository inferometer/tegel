// src/models/qwen35/oldgpu/stage.hpp - a range of the model's layers on one card: their weights, their part of the
// conversation's state, and the forward over a prompt chunk's rows or a decoded window's. The last stage has the head and
// the pack's one-layer drafter. Stages hand each other the residual rows, and a block drafter those of its layers.
//
// A window keeps the recurrent state before it, so that keep() can drop its last rows.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/dense/model.hpp"
#include "oldgpu/attend.hpp"
#include "oldgpu/dense.hpp"
#include "oldgpu/gdn.hpp"
#include "oldgpu/gdn_chunk.hpp"
#include "oldgpu/host_mlp.hpp"
#include "oldgpu/read_stop.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::models::qwen35::oldgpu {
using basalt::oldgpu::Dense, basalt::oldgpu::Matrix, basalt::oldgpu::Mlp;

/// The mapped pack and what it says of the model.
struct Pack {
    std::unique_ptr<GgufFile> file;
    std::unordered_map<std::string, const TensorInfo*> tensors;
    dense::Geometry geo;
    const TensorInfo* find(const std::string& name) const {
        const auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : it->second;
    }
};

class Stage {
public:
    static constexpr int kWindow = 8;        ///< rows of a decoded window at most
    static constexpr int kLayerWindow = 4;   ///< with the one-layer drafter
    /// Called when a layer of Setup::taps has ended: its residual rows on the stage's card and stream.
    using Tap = std::function<bool(int layer, const float* x, int rows, std::string& err)>;
    struct Setup {
        const Pack* pack = nullptr;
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
        bool few_codes = false;              ///< the other rows meet weights of the types IQ1 to IQ3 in 8 bits (Dense::Room::few), on every card
    };
    Stage() = default;
    ~Stage();
    Stage(const Stage&) = delete;
    Stage& operator=(const Stage&) = delete;
    /// See Conversation::stop_when.
    void stop_when(const std::function<bool()>& stop) { stop_.when(stop); }
    bool open(const Setup& s, std::string& err);
    /// Device bytes open() takes; 0 with `err`.
    static uint64_t need(const Setup& s, std::string& err);
    bool reset(std::string& err);

    /// The rows' residuals from host memory, and to it (which waits for the work queued).
    bool take(const float* host, int rows, std::string& err);
    bool give(float* host, int rows, std::string& err);
    bool drain(std::string& err);
    /// How a prompt's rows are computed: as a window's, or, in a long prompt, rounded to 8 and 16 bits for the integer and tensor cores.
    enum class Rows { window, prompt, long_prompt };
    /// The layers over `rows` rows from position pos0, moving the state past them. `tap` (may be empty): see Tap.
    bool forward(int rows, int64_t pos0, Rows how, const Tap& tap, std::string& err);
    /// Leaves the state as after the first `rows` rows of the last window.
    bool keep(int rows, std::string& err);
    /// The state was written over with that of another position.
    void restored(int64_t position) { forward_rows_ = 0, followed_ = position > 0 ? position - 1 : 0; }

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

    /// Layer after layer, so that a saved state has the same bytes wherever the cards divide the layers.
    void running_state(std::vector<core::DeviceRegion>& r) const;
    /// The keys and values of each head of each attention layer, the one-layer drafter's last: a position after the other from 0 on.
    std::vector<basalt::oldgpu::attention::Cache> caches() const;
    cudaStream_t stream() const { return stream_; }
    int device() const { return s_.device; }
    int first() const { return s_.first; }
    /// Room for a chunk's rows that nothing uses between take() and the forward.
    float* spare_rows() const { return update_; }
    int layers() const { return s_.last - s_.first; }
    const Matrix& head_matrix() const { return head_; }
    uint64_t kv_bytes() const { return kv_bytes_; }
    /// The matrices on the card whose written rows meet activations of 8 bits, and the others (FP32 rows).
    int in_8_bits() const { return in_8_bits_; }
    int in_fp32() const { return in_fp32_; }
    /// Of the MLPs in host memory.
    uint64_t hosted_bytes() const { return host_.held(); }

private:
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
    bool load(std::string& err);
    bool buffers(std::string& err);
    size_t arena_need() const;

    // a piece's rows from normed_ to `out`; `cores`: see Dense::run
    bool recurrent(const Layer& l, float* out, int rows, bool window, bool cores, std::string& err);
    /// Without `out` the rows only leave their cells.
    bool attention(const Layer& l, float* out, int rows, int64_t pos0, bool cores, std::string& err);
    bool mlp(const Layer& l, float* out, int rows, bool cores, std::string& err);
    /// The drafter over a piece's rows; without `answer` they only leave their cells.
    bool draft_rows(float* hidden, const float* next, int64_t cell0, int rows, bool answer, bool cores, std::string& err);
    float* state(const Layer& l, int which) const { return gdn_state_[which] + static_cast<size_t>(l.state) * gdn_.state_floats(); }
    float* history(const Layer& l, int which) const { return gdn_history_[which] + static_cast<size_t>(l.state) * gdn_.history_floats(); }
    bool windows() const { return s_.window > 1; }
    bool last() const { return s_.last == s_.pack->geo.n_layers; }

    Setup s_;
    bool counting_ = false;                  ///< room() counts and gives nothing
    uint8_t* arena_ = nullptr;               ///< every weight and buffer room() gives
    size_t arena_bytes_ = 0, used_ = 0;
    uint64_t beside_ = 0;                    ///< device bytes the parts below take themselves
    basalt::oldgpu::ReadStop stop_;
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
    uint16_t *kv_k_ = nullptr, *kv_v_ = nullptr;
    uint64_t kv_bytes_ = 0;
    int in_8_bits_ = 0, in_fp32_ = 0;
    int few_rows() const { return s_.few_codes ? model::Conversation::kExactRows : 0; }   ///< Dense::Room::few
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

}  // namespace basalt::models::qwen35::oldgpu
