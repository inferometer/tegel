// src/oldgpu/attend_cores.hpp - the attention of a prompt's chunk on tensor cores, which attend.cu launches.
#pragma once

#include "oldgpu/attend.hpp"

namespace basalt::oldgpu::attention {

constexpr int kCoreQueries = 64;   ///< of a block

/// attend() for a chunk; no scratch.
void attend_cores(const Shape& s, const Cache& c, const float* q, const float* qg, int64_t pos0, int rows, float* out, cudaStream_t st);

}  // namespace basalt::oldgpu::attention
