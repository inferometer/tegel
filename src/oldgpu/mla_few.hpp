// src/oldgpu/mla_few.hpp - mla::attend() of a few rows (written tokens, windows of drafts) in three launches that spread a
// row over the card (mla_few.cu); mla.cu chooses between it and its own kernel, which takes a row and 16 heads a block and
// suits the many rows of a prompt. The same sums in the same order: the bits are equal.
#pragma once

#include "oldgpu/mla.hpp"

namespace basalt::oldgpu::mla {

inline constexpr int kFewRows = 16;

/// The scores, weights and cell numbers of a row take whole batches of cells.
inline constexpr int kCellBatch = 16;
constexpr int cell_stride(int cells) { return (cells + kCellBatch - 1) / kCellBatch * kCellBatch; }

/// Whether these rows go this way: at most kFewRows, the widest shape (512 latent and 64 rotated values), and cell numbers
/// that fit a block's shared memory.
bool few_ok(const Shape& s, int rows, int most_cells);
void attend_few(const Shape& s, const Cache& c, const float* q, const Cells& cells, const float* sinks, int rows, int most_cells, void* work, float* out, void* stream);

}  // namespace basalt::oldgpu::mla
