// src/models/mistral5/oldgpu/pictures_kernels.hpp - the image encoder's work between its products on cards without FP8
// tensor cores: FP32 rows throughout, and its attention in FP32 on every card. Rows are patches in raster order of the
// patch grid. Every call is a pure enqueue on `stream` and throws std::runtime_error on a refused launch. A row's result
// does not depend on the rows beside it.
#pragma once

#include <cstdint>

namespace basalt::models::mistral5::oldgpu {

/// The most values of a head the attention takes.
inline constexpr int kPictureHeadDim = 512;

/// The planar picture [3][gy * patch][gx * patch] as patch rows [gy * gx][ld] (channel, row, column), the values past
/// 3 * patch * patch of a row zero.
void p_patches(const float* planar, int gx, int gy, int patch, int ld, float* out, void* stream);
/// out[r] = x[r] * rsqrt(mean(x[r]^2) + eps) * w: [rows][n]; out may be x.
void p_rms(const float* x, const float* w, int rows, int n, float eps, float* out, void* stream);
/// The 2D rotary table on q and k [rows][heads * hd] in place: a row at grid (y, x) of a grid `gx` wide turns pair i
/// (values 2i, 2i + 1) of a head by y * f(2i) when i < hd / 4, else by x * f(2(i - hd / 4) + 1), f(m) = theta^(-2m / hd).
void p_rope(float* q, float* k, int rows, int gx, int heads, int hd, float theta, void* stream);
/// out[q0 + i] = softmax(scale * q[q0 + i] . k^T) v for i < qb, head by head: q, k, v, out [n][heads * hd], no mask.
/// `scores`: scratch of heads * qb * n floats.
void p_attend(const float* q, const float* k, const float* v, int n, int q0, int qb, int heads, int hd, float scale,
              float* scores, float* out, void* stream);
/// x += y, `count` values.
void p_add(float* x, const float* y, int64_t count, void* stream);
/// out = silu(gate) * up, `count` values; out may be gate.
void p_swiglu(const float* gate, const float* up, int64_t count, float* out, void* stream);
/// The 2x2 merge's input: rows [gy * gx][w] to [(gy / 2) * (gx / 2)][w * 4], a merged row holding each channel's four
/// patches (dy, dx) in order, as F.unfold lays them.
void p_unfold2(const float* x, int gx, int gy, int w, float* out, void* stream);
/// gelu (tanh form) in place.
void p_gelu(float* x, int64_t count, void* stream);

}  // namespace basalt::models::mistral5::oldgpu
