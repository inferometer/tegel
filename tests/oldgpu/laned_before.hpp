// tests/oldgpu/laned_before.hpp - the products that laned_product.hpp took the place of, for its parity test: the same
// sums over the pack's rows. y[r][h][o] = scale * sum over c, in order, of w[h][o][c] x[r][h][c].
#pragma once

#include <cstdint>

namespace before {

/// FP32 [n_out][n_in], one head: Hy4's router and its indexer's head weights.
void f32_rows(const float* w, int n_out, int n_in, float scale, const float* x, int64_t x_row, int rows, float* y, int64_t y_row, void* stream);
/// BF16 [heads][n_out][n_in], n_in up to 512: its products per head.
void bf16_heads(const uint8_t* w, int heads, int n_out, int n_in, const float* x, int64_t x_head, int64_t x_row, float* y, int64_t y_head, int64_t y_row, int rows,
                void* stream);

}  // namespace before
