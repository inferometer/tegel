// src/oldgpu/experts_layout.hpp - a pack's `experts.layout` section read into the tier's ExpertShape, once for every model
// whose routed experts lie as tools/convert/model_sections.py writes them: per layer, n_expert blobs of [gate | up | down]
// rows (v5; v7 adds the up rows' type as a sixth column). Nemotron, Inkling, NemoChonk and Gemma 4 each parse it in their
// pack.cpp; a new model calls read_experts_layout(), and a model with a parsed layout add_expert_layer() a layer.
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

/// One layer more for `shape`, whose widths and `gated` are set: for a model whose own pack reader has parsed the section
/// (Inkling, Gemma 4), and what read_experts_layout() does a line. The layer's experts are `blob_bytes` each from
/// `file_at` of the section on, [gate | up | down] rows of `gate_type` (-1: as the up rows), `up_type` and `down_type`. False
/// with a sentence in `err`, which names the layer by `number` (the model's): types the tier has no product for, rows that
/// are not whole blocks of their types, an expert whose bytes are not those of its matrices and its tail of scales.
bool add_expert_layer(ExpertShape& shape, int number, int up_type, int down_type, uint64_t file_at, uint64_t blob_bytes, std::string& err, int gate_type = -1);

}  // namespace basalt::oldgpu
