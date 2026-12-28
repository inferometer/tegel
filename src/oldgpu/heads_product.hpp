// src/oldgpu/heads_product.hpp - a product per attention head over a 3-D tensor [heads][n_out][n_in], as the latent
// attention's k_b (a head's plain query values into the latent) and v_b (a head's latent sum into its values) are stored:
// Hy4-flash; ERNIE 5.5 and GLM 5.3 Flash have such tensors too. Basalt runs them as a grouped expert-like product
// (q8_0_heads_gemv, include/basalt/models/hy4flash/kernels.hpp); this is plain FP32 for sm_60 to sm_86 over the rows as the
// pack stores them: F32, BF16 or Q8_0 (blocks of an FP16 step and 32 bytes).
//
// y[r][h][o] = sum over c, in order, with one FMA each, of w[h][o][c] x[r][h][c]: a row's bits do not depend on the rows
// beside it. Against Basalt's Q8_0 kernel the values differ: that one rounds x to 8 bits a block, this one does not.
// No tensor-core or dp4a form yet: a long prompt takes these sums too.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::oldgpu {

struct HeadsMatrix {
    int type = -1;                ///< backend::QuantFormat: F32 (0), Q8_0 (8) or BF16 (30)
    const uint8_t* w = nullptr;   ///< on the card, 16-byte aligned
    int heads = 0, n_out = 0, n_in = 0;   ///< n_in a multiple of 32, at most 512
};

/// The tensor's bytes; 0 for a type or a width these products do not take.
uint64_t heads_matrix_bytes(int type, int heads, int n_out, int n_in);

/// x of row r and head h at x + r * x_row + h * x_head (n_in values), y likewise (n_out values). A pure enqueue; a failed
/// launch throws std::runtime_error.
void heads_product(const HeadsMatrix& m, const float* x, int64_t x_head, int64_t x_row, float* y, int64_t y_head, int64_t y_row, int rows, void* stream);

/// The same on the host in double precision, `m.w` in host memory: the parity test's reference.
void heads_product_reference(const HeadsMatrix& m, const float* x, int64_t x_head, int64_t x_row, double* y, int64_t y_head, int64_t y_row, int rows);

}  // namespace basalt::oldgpu
