// src/models/nemotronh/pack.hpp - the nemotronh .basalt pack as the loader sees it: geometry from meta.geometry (checked
// against the derived Mamba/attention/router/experts sections), the non-expert tensor table and the routed experts'
// `[up | down]` blobs from experts.layout v5.
#pragma once

#include "basalt/core/model_file.hpp"
#include "models/nemotronh/meta.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::nemotronh {

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;     ///< GGUF order, innermost first
    std::string section;             ///< "gguf" (or another named section)
    uint64_t offset = 0;             ///< absolute file offset
    uint64_t bytes = 0;
};

/// One MoE layer's routed expert blob: [up | down], gateless. `offset` is inside the pack's `experts` section, and
/// `blob_bytes` is ONE expert's blob (the layer region is n_expert blobs back to back).
struct ExpertLayer {
    int up_type = 0, down_type = 0;
    uint64_t offset = 0, blob_bytes = 0;
    uint64_t up_bytes = 0, down_bytes = 0;
    bool listed = false;
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;     ///< by layer id; empty entries for non-E layers
    core::FileRange experts_range;

    const TensorRef* find(const std::string& name) const {
        const auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const TensorRef* find(int layer, const char* suffix) const {
        return find("blk." + std::to_string(layer) + "." + suffix);
    }
};

/// Opens the pack, validates its geometry, complete per-layer tensor table and expert layout. False with `err` when it
/// is not a whole nemotronh pack or something it names disagrees with the converter's layout.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::nemotronh
