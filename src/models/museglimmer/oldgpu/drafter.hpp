// src/models/museglimmer/oldgpu/drafter.hpp - the model's DFlash 2 drafter (../drafter.hpp says what it computes) on the card
// of the last stage, whose head it scores with. The candidates' walk runs on the host, with the selector's codebooks there.
#pragma once

#include "models/museglimmer/oldgpu/codebook.hpp"
#include "models/museglimmer/oldgpu/stage.hpp"

namespace basalt::models::museglimmer::oldgpu {

class Drafter {
public:
    struct Setup {
        const Pack* pack = nullptr;
        const uint8_t* file = nullptr;
        int64_t context = 0;
        int chunk = 0;                    ///< rows a forward of the model has at most
        bool half_cores = false;          ///< as in Stage::Setup
        Stage* last = nullptr;            ///< the stage with the head, on the same card
    };
    static bool need(const Setup& s, uint64_t& bytes, std::string& err);
    bool open(const Setup& s, std::string& err);

    /// The residual after layer l of a forward's rows, on the card and stream of a stage. Every forward calls it for its
    /// layers in order; what comes from another card waits in host memory for begin(). `cores` as in Stage::forward.
    bool tap(const Stage& from, int l, const float* x, int rows, bool cores, std::string& err);
    /// Before the last stage's forward, once the stages before it have given their rows (`after`; null: there are none).
    bool begin(int rows, bool cores, cudaEvent_t after, std::string& err);
    /// After it: the rows, at positions pos0 on, join the drafter's context.
    bool commit(int rows, int64_t pos0, bool cores, std::string& err);
    /// Up to n tokens after `anchor`, the token at `pos`, where the context ends, each with its chance.
    bool draft(int32_t anchor, int64_t pos, int n, int32_t* ids, float* chance, int& made, std::string& err);
    /// The context's cells.
    void rings(std::vector<core::DeviceRegion>& r) const;
    uint64_t bytes() const { return bytes_; }

private:
    struct Layer {
        Matrix q, k, v, o, gate, up, down, conv_a, conv_f;
        const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *base_a = nullptr, *base_f = nullptr;
        SegKv kv;
    };
    bool load(std::string& err);
    bool buffers(std::string& err);
    bool project(int j, const float* x, int rows, bool cores, std::string& err);
    /// The block's rows, at positions pos on, through one layer.
    /// Whether a block's product with m takes the prompt arithmetic: the drafts are proposals that the model checks, so they change
    /// no output, and 16 rows cost a third of what they do in FP32. Not without tensor cores (a GTX 1080 lost 3 % after 2,000
    /// tokens), and not for BF16, whose 16 rows are faster in FP32.
    bool cores(const Matrix& m) const;
    bool layer(const Layer& l, int64_t pos, std::string& err);

    Setup s_;
    DraftGeometry d_;
    LayerShape sh_;
    int width_ = 0, vocab_ = 0;
    Memory mem_;
    cudaStream_t stream_ = nullptr;       ///< the last stage's
    uint64_t bytes_ = 0;
    std::vector<Layer> layers_;
    Matrix fc_[kTaps], select_;
    Dense dense_;
    const float *hidden_norm_ = nullptr, *norm_ = nullptr;
    Codebook pred_, succ_;
    RopeTab rope_;
    // a chunk's rows
    float *sum_ = nullptr, *tmp_ = nullptr, *k_ = nullptr, *v_ = nullptr;
    float* taps_h_[2][kTaps] = {};        ///< two forwards' taps on their way between cards
    int crossing_ = 0;                    ///< which of the two the next forward's go to
    unsigned crossed_ = 0;                ///< bit j: tap j lies there
    bool fresh_ = true;                   ///< sum_ holds nothing of this forward yet
    // a block's rows
    float *x_ = nullptr, *xn_ = nullptr, *y_ = nullptr, *b_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *up_ = nullptr;
    float *gate_ = nullptr, *logits_ = nullptr, *sel_ = nullptr;
    void* scratch_ = nullptr;
    TopPart *top_ = nullptr, *top_h_ = nullptr;
    float *emb_h_ = nullptr, *sel_h_ = nullptr;
};

}  // namespace basalt::models::museglimmer::oldgpu
