// src/models/museglimmer/oldgpu/tower_kernels.hpp - the vision tower's FP32 kernels for cards without FP8 tensor cores
// (launchers on a stream). The arithmetic is that of Basalt's kernels for the tower (models/museglimmer/vision/kernels.cu),
// with FP32 rows where those round to MXFP8, BF16 and FP16; the matrix products are oldgpu/dense.hpp's.
//
// The residual stream x is [n][W] in window order (the 32 x 32-patch windows one after another, raster order inside each);
// order[i] is the raster patch of row i and at[r] the row of raster patch r. q, k, v are [n][W], a head's 96 values together.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::museglimmer::oldgpu::tower {

inline constexpr int kHead = 96;                   ///< values of a head
inline constexpr int kPatchRow = 2 * 3 * 14 * 14;  ///< of a patch: frame, channel, row, column

/// rows[r] [n][1176] of the patches r of a gw-wide grid in raster order, from the frames a and b (interleaved u8, gw * 14
/// pixels wide; a picture gives its frame twice): (v - 127.5) / 127.5.
void patch_rows(const uint8_t* a, const uint8_t* b, int gw, int n, float* rows, cudaStream_t s);
/// y [rows][n_out] = x [rows][n_in] w [n_out][n_in]^T, all FP32: the patch embedding, once a picture.
void product(const float* x, const float* w, float* y, int rows, int n_out, int n_in, cudaStream_t s);
/// x[i] = LayerNorm(e[order[i]] + the position table at patch order[i]): the table (grid x grid rows of W) read bilinearly
/// (align_corners false, taps outside weigh 0) at the patch's own row of gh and column of gw. That is the 1.5 release's
/// rule (its config's use_ij_pos_encoding; vLLM's port _get_pos_emb_layout and llama.cpp's graph for muse-glimmer-1.5 read
/// it so). Release 1.0 read (r / gh, r % gh) of a gw x gh grid, which Basalt's encoder still does: the two differ for every
/// picture that is not square.
void embed(const float* e, const int32_t* order, const float* table, int grid, const float* w, const float* b, float* x, int n, int W, int gh, int gw, float eps,
           cudaStream_t s);
/// y[r] = LayerNorm(x[r]) for `rows` rows of W; ld: from one row of y to the next.
void layer_norm(const float* x, const float* w, const float* b, float* y, int rows, int W, int ld, float eps, cudaStream_t s);
/// g [rows][3W] (the products q, k, v of rows r0 .. r0 + rows) plus their biases, q and k turned by the 2D rotary positions
/// of their patches. A head's 48 pairs are the values 2 p and 2 p + 1: p < 24 turns by (column + 1) inv[p], else by
/// (row + 1) inv[p - 24]. That is the projector GGUF's layout: llama.cpp's converter moves the release's pair (p, p + 48),
/// which Basalt's encoder turns in its own pack, to (2 p, 2 p + 1) in the rows of q and k and in their biases
/// (conversion/muse_glimmer.py, _unpermute_for_rope), and its graph turns them so (clip.cpp, build_rope_2d).
void turn(const float* g, const float* bq, const float* bk, const float* bv, const int32_t* order, const float* inv, int gw, int r0, int rows, int heads, float* q,
          float* k, float* v, cudaStream_t s);
/// out[i] = the heads' softmax(q[i] k[j] / sqrt(96)) v[j] over the rows j of [range[2 i], range[2 i + 1]).
void attend(const float* q, const float* k, const float* v, const int32_t* range, int n, int heads, float* out, cudaStream_t s);
/// The same on FP16 tensor cores (RTX 20 and later; never launched elsewhere): q, k, v round to FP16 on their way in, a
/// tile's weights round to FP16 before they meet the values, sums and the softmax's state are FP32. `blocks` [count][4]:
/// query rows [q0, q1), at most kQueryRows of them, over the key rows [k0, k1). The kernel is Basalt's attention_k for this
/// tower (src/models/museglimmer/vision/kernels.cu), reading FP32 rows of all heads instead of FP16 rows by head.
constexpr int kQueryRows = 64;
void attend_cores(const float* q, const float* k, const float* v, const int32_t* blocks, int count, int heads, float* out, cudaStream_t s);
/// x[r][c] += g[r][c] + bias[c]; ld: from one row of g to the next.
void add_bias(float* x, const float* g, const float* bias, int rows, int cols, int ld, cudaStream_t s);
/// x = gelu(x + bias) with the erf GELU, `rows` rows of `cols`; bias null: none.
void gelu(float* x, const float* bias, int rows, int cols, cudaStream_t s);
/// The rows of x through LayerNorm, each pool x pool square of the gh x gw patch grid averaged (pool 1: none), and the pooled
/// grid shuffled 2 x 2: y[bi * gw / (2 pool) + bj][c * 4 + dy * 2 + dx] = pooled patch (2 bi + dy, 2 bj + dx)[c].
void pool_shuffle(const float* x, const int32_t* at, const float* w, const float* b, int gh, int gw, int pool, int W, float eps, float* y, cudaStream_t s);
/// Each of `rows` rows of `cols` times rsqrt(mean(x^2) + eps), in place.
void rms(float* x, int rows, int cols, float eps, cudaStream_t s);

}  // namespace basalt::models::museglimmer::oldgpu::tower
