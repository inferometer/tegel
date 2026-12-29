// src/models/lfm3/pack.hpp - an LFM3 .basalt pack as the loader sees it: the geometry from the meta's gguf_kv and the tensor
// table (tools/convert/arch/lfm3.py).
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::lfm3 {

/// A layer mixes its rows by a short convolution, or by attention over all of the text or over its last `window` tokens.
enum class Mixer : uint8_t { conv, full, sliding };

/// The DFlash 2 drafter's shape (meta.gguf_kv lfm3.dflash.*); layers 0: the pack holds none.
struct DraftGeometry {
    int layers = 0, block = 0, mask_id = 0, n_head = 0, n_kv = 0, hd = 0, n_ff = 0, conv_group = 0, rank = 0, top_k = 0;
    float eps = 1e-5f, rope_base = 0.0f;
    std::vector<int> targets;              ///< the layers whose output it reads, in order
};

struct Geometry {
    int n_layers = 0, n_embd = 0, n_vocab = 0, n_ff = 0;
    int n_head = 0, n_kv = 0, hd = 0, window = 0, taps = 0;
    int full_pairs = 0;                    ///< a full layer turns the first pairs of a head only, a sliding one all
    float eps = 1e-5f, full_base = 0.0f, sliding_base = 0.0f;
    int64_t context_length = 0;
    std::vector<Mixer> mixers;
    DraftGeometry draft;
};

struct TensorRef {
    int type = 0;
    uint64_t offset = 0, bytes = 0;        ///< in the file
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    const TensorRef* find(const std::string& n) const {
        const auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

/// False with `err` when the file is no LFM3 pack or has a layout this engine does not run.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::lfm3
