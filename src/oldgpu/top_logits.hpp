// src/oldgpu/top_logits.hpp - the highest values of a few rows of logits, for a draw on the host that needs no others.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::oldgpu {

struct TopLogit {
    float value = 0.0f;
    int32_t index = 0;
};

inline constexpr int kMostTop = 512;            ///< the highest `n`
inline constexpr int kTopCols = 64 * 4096;      ///< the longest row
inline constexpr int kTopScratch = 4096;        ///< floats of scratch a row takes
/// Entries of a row's list: its head, then room for the values.
inline constexpr int top_room(int n) { return 1 + 2 * n + 64; }

/// The `n` highest values of each row of x [rows][cols] and any equal to the lowest of them, with a few more, in no order:
/// list[r * top_room(n)].index of them follow that entry.  A number past the room for them says that the list is cut short.
/// x, `list` and `scratch` are on the card.
cudaError_t top_logits(const float* x, int rows, int cols, int n, TopLogit* list, float* scratch, cudaStream_t stream);

}  // namespace basalt::oldgpu
