// src/oldgpu/experts_layout.hpp - a pack's `experts.layout` section read into the tier's ExpertShape, once for every model
// whose routed experts lie as tools/convert/model_sections.py writes them: per layer, n_expert blobs of [gate | up | down]
// rows (v5; v7 adds the up rows' type as a sixth column). Nemotron, Inkling and NemoChonk each parse it in their pack.cpp;
// a new model calls this.
#pragma once

#include "oldgpu/expert_product.hpp"

#include <cstdint>
#include <string>

namespace basalt::oldgpu {

struct LayoutAsk {
    int layers = 0;                ///< the tier's: the model's MoE layers, then a drafter's if its experts are in the section
    int n_in = 0, n_ff = 0;
    int n_expert = 0, n_used = 0;
    bool gated = false;
    uint64_t section_bytes = 0;    ///< of the `experts` section
};

/// Fills `out` (widths, counts, and for each layer its types, its place in the section, an expert's bytes, where its up and
/// down rows begin and the zeros a card keeps behind it). False with a sentence in `err`: a layer missing or listed twice,
/// types the tier has no product for (experts_refused), a blob whose bytes are not those of its matrices, a layer that
/// reaches past the section, gate and up rows of two types.
bool read_experts_layout(const std::string& text, const LayoutAsk& ask, ExpertShape& out, std::string& err);

}  // namespace basalt::oldgpu
