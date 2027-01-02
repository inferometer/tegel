// src/oldgpu/laned_product.hpp - products with small unquantized matrices (a router, a weight a head, the matrices per head
// of the latent attention) laid for the card's reads: a warp computes 32 outputs, and one 8-byte read a lane brings each
// output's next four BF16 weights, 256 bytes in a row for the warp. Stored row by row the same weights lie n_in values
// apart for neighbouring lanes, and a warp reads 32 cache lines for 32 of them. Plain FP32 sums for sm_60 to sm_86.
//
// y[r][h][o] = scale * sum over c, in order from 0, with one FMA each, of w[h][o][c] x[r][h][c]. The order is stated and the
// arithmetic IEEE's, so a row has the same bits in any call and beside any rows, and laned_product_host() gives the card's.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::oldgpu {

/// [heads][groups of 32 outputs][n_in / 4][32 lanes][4 weights]: outputs past n_out are zeros and never written.
struct LanedMatrix {
    int type = -1;                ///< backend::QuantFormat: F32 (0) or BF16 (30)
    const uint8_t* w = nullptr;   ///< on the card, 16-byte aligned
    int heads = 0, n_out = 0, n_in = 0;   ///< n_in a multiple of 64
};

/// The matrix's bytes in lanes; 0 for a type or a shape these products do not take.
uint64_t laned_bytes(int type, int heads, int n_out, int n_in);
/// Whether every value is exactly a BF16 value (its low 16 bits are zero): such an FP32 matrix is laid as BF16 with the same bits.
bool exact_bf16(const float* v, size_t n);
/// A pack's [heads][n_out][n_in] of type `from` into `m`'s lanes at `to`, both in host memory. From F32 to BF16 the low 16
/// bits are dropped (exact_bf16() says when they are zero).
void lay_lanes(int from, const uint8_t* w, const LanedMatrix& m, uint8_t* to);

/// x of row r and head h at x + r * x_row + h * x_head (n_in values), y likewise (n_out values). x is 16-byte aligned and its
/// strides are multiples of 4; y's are any. A pure enqueue; a failed launch throws std::runtime_error.
void laned_product(const LanedMatrix& m, float scale, const float* x, int64_t x_head, int64_t x_row, float* y, int64_t y_head, int64_t y_row, int rows, void* stream);
/// The same on the host with the same bits, `m.w` in host memory.
void laned_product_host(const LanedMatrix& m, float scale, const float* x, int64_t x_head, int64_t x_row, float* y, int64_t y_head, int64_t y_row, int rows);

}  // namespace basalt::oldgpu
