// src/models/mistral5/oldgpu/pictures.hpp - the model's image encoder on cards without FP8 tensor cores: a 2D-rotary
// transformer over 14-pixel patches, a 2x2 patch merger and a two-layer adapter to the text model's width, read from
// llama.cpp's projector file (clip.projector_type "pixtral"). The weights wait in RAM and hold nothing of a card. A
// picture is encoded on the card in memory the model lends for it, the weights streamed through a layer at a time, or on
// the CPU when the model has none to lend.
//
// Arithmetic, the same on the card and the CPU up to the order of sums: the weights BF16 as the release has them, every
// row between two products FP32, the attention FP32. On a card with FP16 tensor cores a product's input rows round to
// FP16 (mx::bf16_batch), the patch product excepted (FP32, as the pixels are); a card without them and the CPU keep
// them FP32. No cuBLAS.
#pragma once

#include "basalt/core/model_file.hpp"
#include "models/mistral5/vision.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::mistral5::oldgpu {

class Pictures {
public:
    /// At least so many bytes of the current card for the encoder until done(), or null: the model has none to lend.
    using Room = std::function<uint8_t*(uint64_t bytes)>;

    Pictures();
    ~Pictures();
    Pictures(const Pictures&) = delete;
    Pictures& operator=(const Pictures&) = delete;

    /// Opens the projector GGUF in a pack's `section` (or a file of its own) and stages its weights in page-locked RAM,
    /// pageable when the driver refuses. `width`: the text model's. `threads`: the CPU encoder's.
    bool open(const core::FileRange& section, int width, int threads, std::string& err);
    bool opened() const { return impl_ != nullptr; }
    /// RAM the staged weights hold.
    uint64_t host_bytes() const;
    /// The longer side a picture is read at, in pixels (clip.vision.image_size): plan_image()'s.
    int image_size() const;
    /// The projector's own row for [IMG_BREAK] (v.token_embd.img_break), empty when the file has none.
    const std::vector<float>& img_break() const;

    /// The rows [p.rows * p.cols][width] of a planar picture at a plan's size (plan_image, preprocess), the cells in
    /// raster order: on the card in room()'s memory, else on the CPU.
    bool encode(const std::vector<float>& planar, const ImagePlan& p, const Room& room, std::vector<float>& rows, std::string& err);
    /// The bytes of the card an encode of this plan asks room() for.
    uint64_t region_bytes(const ImagePlan& p) const;
    /// The region is the model's again. With no work of the encoder on the card.
    void done();
    /// The bytes the last picture borrowed of the card, 0: it was encoded on the CPU.
    uint64_t borrowed() const { return borrowed_; }

    /// The CPU's encoder alone; `plain`: with plain loops and sums in double, the reference of the parity test.
    bool encode_host(const std::vector<float>& planar, const ImagePlan& p, bool plain, std::vector<float>& rows, std::string& err) const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
    uint8_t* at_ = nullptr;      ///< the region in use
    uint64_t have_ = 0;          ///< its bytes
    uint64_t borrowed_ = 0;
};

}  // namespace basalt::models::mistral5::oldgpu
