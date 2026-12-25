// src/oldgpu/gdn.hpp - the gated delta net between its products, in FP32. Rows run in order and a row has the same bits
// however the rows divide into calls. Everything is device memory and a pure enqueue; a failed launch throws std::runtime_error.
//
// For a row with raw = W_qkv x, z = W_z x, a = W_alpha x and b = W_beta x:
//   h = silu(convolution of a channel's last four raw values); q, k, v = h split into k_heads, k_heads and v_heads heads of 128
//   q, k = head / sqrt(|head|^2 + eps);  decay = exp(softplus(a + dt) * ssm_a)
//   S = decay S + k (v - decay S k) sigmoid(b);  o = S q / sqrt(128)   (value head h with q and k of h % k_heads)
//   y = rms_norm(o) * norm * silu(z)
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace basalt::oldgpu::gdn {

constexpr int kDim = 128;    ///< of a head, and of a head's state each way
constexpr int kTaps = 4;     ///< the convolution's length

struct Shape {
    int k_heads = 0, v_heads = 0;
    float eps = 0.0f;
    int channels() const { return (2 * k_heads + v_heads) * kDim; }
    int width() const { return v_heads * kDim; }
    size_t state_floats() const { return static_cast<size_t>(v_heads) * kDim * kDim; }
    size_t history_floats() const { return static_cast<size_t>(kTaps - 1) * static_cast<size_t>(channels()); }
};
/// A layer's vectors.
struct Weights {
    const float* taps = nullptr;      ///< [channels][4], oldest first
    const float *dt = nullptr, *ssm_a = nullptr;   ///< [v_heads]
    const float* norm = nullptr;      ///< [128]
};

/// h [rows][channels] from raw (not in place) and the rows before, history [3][channels], oldest first; q and k normed.
void inputs(const Shape& s, const Weights& w, const float* raw, const float* history, int rows, float* h, cudaStream_t st);
/// history_out: the last three of the rows in `history` and then in raw. In place too.
void history(const Shape& s, const float* raw, const float* before, int rows, float* after, cudaStream_t st);
/// o [rows][v_heads][128]; the state [128][v_heads][128] after the rows goes to `after` (`before`: in place). ab [rows][2][v_heads]:
/// a, then b. Without `o` only the state moves.
void scan(const Shape& s, const Weights& w, const float* h, const float* ab, const float* before, float* after, int rows, float* o, cudaStream_t st);
/// y = rms_norm(o) * norm * silu(z), in place.
void close(const Shape& s, const Weights& w, const float* z, int rows, float* y, cudaStream_t st);

}  // namespace basalt::oldgpu::gdn
