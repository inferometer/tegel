// src/oldgpu/block_pack.hpp - a pack's DFlash 2 block drafter (its `dflash2` section and meta.dflash2,
// tools/convert/dflash2_attach.py) as the drafter reads it (dflash2.hpp), for any model.
#pragma once

#include "basalt/core/model_file.hpp"
#include "oldgpu/dflash2.hpp"

#include <map>
#include <string>
#include <vector>

namespace basalt::oldgpu {

class BlockPack {
public:
    /// `section`: the pack's `dflash2` section in memory. `readouts`: the model gives normed inputs (tap_mode `readout`), not a
    /// layer's output. False with `err` for a drafter that does not fit the model.
    bool open(const core::Json& meta, const uint8_t* section, uint64_t bytes, int64_t n_layers, int64_t n_embd, int64_t n_vocab, std::string& err, bool readouts = false);
    const Dflash2Shape& shape() const { return shape_; }
    /// Tap j is the input of layer layers()[j]; of `readouts` its normed input, and the number of layers names what the head reads.
    const std::vector<int>& layers() const { return layers_; }
    /// The bytes of the pack at `path` that stay in host memory, the selector's codebooks; 0 for a pack without a block drafter.
    static uint64_t host_bytes(const std::string& path);
    /// The tensors by the drafter's names. It reads this object, which must outlive it.
    Tensors tensors() const;

private:
    struct Record {
        int type = 0;
        const uint8_t* at = nullptr;
        uint64_t bytes = 0;
        float scale = 0.0f;
        bool scaled = false;
    };
    Dflash2Shape shape_;
    std::vector<int> layers_;
    std::map<std::string, Record> records_;
};

}  // namespace basalt::oldgpu
