// src/oldgpu/mla_cells.cuh - which cell a row's j-th attended cell is, for the kernels of mla.hpp (mla.cu, mla_cores.cu).
#pragma once

#include "oldgpu/mla.hpp"

#include <cuda_runtime.h>

namespace basalt::oldgpu::mla {

__device__ __forceinline__ int cell_of(const Cells& c, int ring, int r, int j) {
    const int first = c.first[r];
    if (first < 0) return c.list[static_cast<size_t>(r) * c.stride + j];
    return ring > 0 ? (first + j) % ring : first + j;
}

}  // namespace basalt::oldgpu::mla
