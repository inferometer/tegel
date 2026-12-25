// src/oldgpu/rows.hpp - moves FP32 rows between a card and host memory.
#pragma once

#include <cstdint>

namespace basalt::oldgpu {

/// Row i of `from` into row dst[i] of `to` (null: row i), either of them and dst on the card or in mapped host memory.
void move_rows(const float* from, float* to, const int32_t* dst, int rows, int width, void* stream);

/// Row i of `host` (mapped) into row dst[i] of `to`, beside other kernels: a few blocks, as many as the link needs, read
/// one row after the other and leave the card's other places free. A copy would queue behind the uploads.
void land_rows(const float* host, float* to, const int32_t* dst, int rows, int width, void* stream);

}  // namespace basalt::oldgpu
