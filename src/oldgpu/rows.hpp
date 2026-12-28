// src/oldgpu/rows.hpp - moves FP32 rows and small tables between a card and host memory.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::oldgpu {

/// Row i of `from` into row dst[i] of `to` (null: row i), either of them and dst on the card or in mapped host memory.
void move_rows(const float* from, float* to, const int32_t* dst, int rows, int width, void* stream);

/// Row i of `host` (mapped) into row dst[i] of `to`, beside other kernels: a few blocks, as many as the link needs, read
/// one row after the other and leave the card's other places free. A copy would queue behind the uploads.
void land_rows(const float* host, float* to, const int32_t* dst, int rows, int width, void* stream);

/// `bytes` (whole words of four) of mapped host memory onto the card, read by a kernel a block's worth at a time. For tables
/// that kernels then read in every block: read where they are, each of those reads waits for the link, and a copy would
/// queue behind the uploads. As Qwen4's fetch_table.
void fetch(const void* host, void* card, size_t bytes, void* stream);

}  // namespace basalt::oldgpu
