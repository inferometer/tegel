// src/oldgpu/gqa_cores_teams.hpp - gqa_cores.hpp's attention in two FP16 terms for heads of 512 values on cards that copy to
// shared memory without a register (RTX 30): several warps share a tile of queries. Another plan of a block with the same
// bits, for gqa_cores.cu alone.
#pragma once

#include "oldgpu/gqa_cores.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::oldgpu::gqa {

/// The parts a few rows' keys are walked in: `keys` each on the grid of positions, `count` from part `first` on.
struct Parts {
    int64_t keys = 0, first = 0;
    int count = 0;
};

inline constexpr size_t kTeamRoom = 101376;   ///< bytes of shared memory a block may ask of an RTX 30 card

/// The rows of a prompt (`scratch` null), or a single row by its parts, which join_kernel then joins; where the card and the
/// layer (heads of 512, keys from values, no window, no gate) have this plan. Else false, with nothing launched. The caller
/// looks for a failed launch.
bool attend_in_teams(const Cores& a, int rows, const Parts& parts, float* scratch, cudaStream_t s);

}  // namespace basalt::oldgpu::gqa
