// src/models/museglimmer/oldgpu/tower.hpp - Muse Glimmer's vision tower on cards without FP8 tensor cores, from the
// projector GGUF (llama.cpp's mmproj, projector type muse-glimmer-1.5) that a pack carries as `vision/mmproj`.
//
// The tower is the release's (50 layers of 1,536, windows of 32 x 32 patches with full attention in some layers, 2D rotary
// positions, a three-product adapter); what it computes is what Basalt's encoder for the model computes
// (models/museglimmer/vision/encoder.cpp), which this follows step by step. Here every matrix stays in the type the GGUF
// holds it in (Q8_0, Q4_1, BF16 ...) and the products are oldgpu/dense.hpp's, with FP32 rows between them.
//
// Memory. The weights (2 GB in Q8_0) wait in RAM, page-locked where the driver allows. A picture is encoded in one region
// of the card the model lends: a layer's matrices at a time go through it (40 MB in Q8_0), beside the picture's rows,
// so a picture of 1,024 cells takes about 0.25 GB and the tower holds nothing of the card between requests. Without a
// region the CPU computes the same steps in FP32: slow, never out of memory, and the reference the card is tested against.
#pragma once

#include "models/museglimmer/vision/vision.hpp"
#include "oldgpu/dense.hpp"
#include "oldgpu/memory.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::museglimmer::oldgpu {

class Tower {
public:
    using Geometry = vision::Geometry;
    using Rgb = vision::Rgb;
    /// At least so many bytes of the current card until done(), or null. beside_bytes() more must stay free for the products.
    using Room = std::function<uint8_t*(uint64_t bytes)>;

    Tower();
    ~Tower();
    Tower(const Tower&) = delete;
    Tower& operator=(const Tower&) = delete;

    /// What the projector's tensors and the release say of the tower; `count` the layers' full-attention pattern is for.
    /// The GGUF names widths and counts; the pattern of full layers, the rotary base and the processors' limits are the
    /// release's (meta-models/Muse-Glimmer-1.5-30B, config.json and processor_config.json), which no key of the file holds.
    static bool geometry(const basalt::oldgpu::Tensors& file, const std::function<double(const std::string&)>& number, int text_width, float text_eps, Geometry& g,
                         std::string& err);
    /// Stages the weights: `file` gives the projector's tensors in host memory, which must stay. `on_card`: the current
    /// card may encode; `pinned`: page-locked staging. `threads`: the CPU's.
    bool open(const Geometry& g, const basalt::oldgpu::Tensors& file, bool on_card, bool pinned, bool half_cores, int threads, std::string& err);
    bool opened() const { return !layers_.empty(); }
    const Geometry& shape() const { return g_; }
    /// RAM the staged weights hold.
    uint64_t host_bytes() const { return image_bytes_; }
    /// The card's bytes for a frame of `patches` patches: the region, and what the products take beside it.
    uint64_t region_bytes(int patches) const;
    uint64_t beside_bytes() const;

    /// One frame pair (a video group, `b` its second frame) or a picture (`b` null) of whole cells of 28 x pool pixels to its
    /// rows [cells][text width], the cells in raster order. On the card when `room` gives a region, else on the CPU.
    bool encode(const Rgb& a, const Rgb* b, int pool, const Room& room, std::vector<float>& rows, std::string& err);
    /// The same on the CPU, in FP32 throughout.
    bool on_host(const Rgb& a, const Rgb* b, int pool, std::vector<float>& rows, std::string& err) const;
    /// The same on the card in the region `at` of region_bytes() of the frame's patches. `cores`: the products round their
    /// rows as a long prompt's do (dense.hpp) and, on a card with FP16 tensor cores, the attention rounds q, k, v and its
    /// weights to FP16; false: FP32 products and attention, for tests.
    bool on_card(const Rgb& a, const Rgb* b, int pool, uint8_t* at, bool cores, std::vector<float>& rows, std::string& err);
    /// The region is the model's again; the card holds nothing of the tower.
    void done();
    /// Whether the last encode() ran on the card.
    bool was_on_card() const { return last_on_card_; }

private:
    using Matrix = basalt::oldgpu::Matrix;
    /// A matrix as staged: its bytes in the image and what the products need of it.
    struct Staged {
        Matrix m;               ///< w null until it lies in the region
        int stored = -1;        ///< the file's type
        const uint8_t* file = nullptr;
        uint64_t bytes = 0;     ///< as stored
        uint64_t at = 0;        ///< in its layer's slice, or the adapter's
    };
    struct Layer {
        Staged q, k, v, o, up, down;
        uint64_t vectors = 0;   ///< ln1 w, b, ln2 w, b, the biases of q, k, v, o, up, down: FP32, one after the other
    };
    bool stage(const basalt::oldgpu::Tensors& file, const std::string& name, int n_out, int n_in, uint64_t& used, Staged& out, std::string& err);
    bool vector(const basalt::oldgpu::Tensors& file, const std::string& name, int n, std::vector<float>& out, std::string& err) const;
    /// A staged matrix's rows as FP32 [n_out][n_in].
    void widen(const Staged& s, std::vector<float>& out) const;
    struct Plan;
    bool plan(const Rgb& a, const Rgb* b, int pool, Plan& p, std::string& err) const;

    Geometry g_;
    int threads_ = 1;
    bool card_ = false, half_cores_ = false, last_on_card_ = false;
    bool half_attention_ = false;   ///< the card has FP16 tensor cores: a picture's attention runs on them
    std::vector<Layer> layers_;
    Staged fc1_, fc2_, proj_;
    uint64_t slice_ = 0;                 ///< bytes of a layer's slice (the largest; an adapter matrix fits too)
    std::vector<float> patch_w_;         ///< [W][1176]
    std::vector<float> table_;           ///< [grid * grid][W]
    std::vector<float> pre_w_, pre_b_, post_w_, post_b_;
    std::vector<std::vector<float>> vectors_;   ///< each layer's ten
    float inv_freq_[24] = {};
    // the staged image: every layer's slice, then the three adapter matrices, a slice each
    uint8_t* image_ = nullptr;
    uint64_t image_bytes_ = 0;
    bool image_pinned_ = false;
    basalt::oldgpu::Dense::Room dense_room_;
    std::unique_ptr<basalt::oldgpu::Dense> dense_;   ///< while a region is in use
    cudaStream_t stream_ = nullptr;
    /// A layer's weights go to the card while the layer before runs: a stream of their own into the other of two places,
    /// `ready_` when a place holds its slice, `free_` when the layer that read a place is through (as Qwen's tower streams,
    /// src/vision/encoder_cuda.cu).
    cudaStream_t copies_ = nullptr;
    cudaEvent_t ready_[2] = {nullptr, nullptr}, free_[2] = {nullptr, nullptr};
    uint8_t* region_ = nullptr;          ///< lent
    int region_patches_ = 0;
};

}  // namespace basalt::models::museglimmer::oldgpu
