// src/models/museglimmer/oldgpu/kernels.hpp - the model's attention for cards without FP8 tensor cores: the shared kernels of
// oldgpu/gqa.hpp under this model's names, and a prompt's attention on FP16 tensor cores. Pointers are device memory.
#pragma once

#include "basalt/models/museglimmer/kernels.hpp"
#include "oldgpu/gqa.hpp"

namespace basalt::models::museglimmer::oldgpu {

using LayerShape = basalt::oldgpu::gqa::Shape;
using RopeTab = basalt::oldgpu::gqa::Rope;
using SegKv = basalt::oldgpu::gqa::Cells;
using basalt::oldgpu::gqa::Attend, basalt::oldgpu::gqa::Prepare, basalt::oldgpu::gqa::TopPart;
using basalt::oldgpu::gqa::attend_prompt, basalt::oldgpu::gqa::attend_rows, basalt::oldgpu::gqa::attend_scratch_bytes, basalt::oldgpu::gqa::block_conv, basalt::oldgpu::gqa::prepare;
using basalt::oldgpu::gqa::top_parts, basalt::oldgpu::gqa::top_rows;
using basalt::oldgpu::gqa::kKeys, basalt::oldgpu::gqa::kTopRow;

inline LayerShape shape(const museglimmer::LayerShape& s) { return {s.n_head, s.n_kv, s.hd, s.rot, s.window}; }

/// On FP16 tensor cores (attend_cores): queries and softmax weights rounded to FP16, sums in FP32; 16 query heads per key head.
bool attend_cores();
void attend_chunk(const Attend& a, int rows, void* stream);

}  // namespace basalt::models::museglimmer::oldgpu
