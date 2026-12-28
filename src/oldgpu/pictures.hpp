// src/oldgpu/pictures.hpp - the picture encoder of a model whose tower reads the shared preprocessor's patches
// (basalt/vision/preprocess.hpp): the tower's weights wait in RAM and hold nothing of the card. A picture is encoded on the
// card in memory the model lends for it, with the products of picture_products.hpp (no cuBLAS), or on the CPU when the
// model has none to lend.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/vision/encoder_cpu.hpp"
#include "basalt/vision/encoder_cuda.hpp"
#include "basalt/vision/mmproj.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::oldgpu {

class PatchPictures {
public:
    /// At least so many bytes of the current card for the encoder until done(), or null: the model has none to lend.
    using Room = std::function<uint8_t*(uint64_t bytes)>;

    /// Opens the projector in the pack's `section` and stages its weights. `width`: the model's (0: any). `on_card`: false keeps
    /// every picture on the CPU. `threads`: the CPU encoder's.
    bool open(const core::FileRange& section, const char* projector, int width, bool on_card, int threads, std::string& err);
    bool opened() const { return opened_; }
    /// RAM the staged weights hold.
    uint64_t host_bytes() const;
    /// A picture's or a video group's patch rows of a `canvas` to its rows of the model's width, a row for each 2 x 2 patches.
    bool encode(const std::vector<float>& patches, vision::Size canvas, const Room& room, std::vector<float>& rows, std::string& err);
    /// The region is the model's again. With no work of the encoder on the card.
    void done();
    /// The bytes the last pictures borrowed of the card, 0: they were encoded on the CPU.
    uint64_t borrowed() const { return borrowed_; }

private:
    vision::Mmproj mmproj_;
    std::unique_ptr<vision::CudaEncoder> card_;
    std::unique_ptr<vision::CpuEncoder> cpu_;
    bool opened_ = false;
    int threads_ = 1;
    int tokens_ = 0;          ///< the merged tokens the region in use is laid out for, 0: none
    uint64_t borrowed_ = 0;
};

}  // namespace basalt::oldgpu
