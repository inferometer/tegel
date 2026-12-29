// src/models/lfm3/oldgpu/kernels.hpp - what LFM3's layers need beside the shared kernels of src/oldgpu: the short
// convolution, a prompt's attention on tensor cores, the gate of each attention head, and the end of a sublayer.
//
// Activations are FP32 rows and every pointer device memory. A row has the same bits in any call, whatever rows share it.
// `stream` may be null. A failed launch throws.
#pragma once

#include "oldgpu/gqa.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::lfm3::oldgpu {

constexpr int kTaps = 7;      ///< of the causal convolution: a row and the six before it
constexpr int kKept = 64;     ///< the last positions whose inputs a layer keeps, position p in row p % kKept
constexpr int kWindow = 32;   ///< rows a decoded window has at most: what stays of one finds its six rows before it
static_assert(kWindow + kTaps - 1 <= kKept);

/// The convolution of rows at positions pos0 + r. A row of `bcx` is b | c | x, `width` values each:
///   u = b x,  y[r] = c[r] * sum over k of w[k] u[pos0 + r - (kTaps - 1) + k],  nothing before position 0.
/// The rows before pos0 come from `kept`, and these rows' u join them.
struct ShortConv {
    const float* bcx = nullptr;    ///< [rows][3 width]
    const float* w = nullptr;      ///< [width][kTaps], the oldest row's tap first
    float* kept = nullptr;         ///< [kKept][width]
    int64_t pos0 = 0;
    float* out = nullptr;          ///< [rows][width]
};
void short_conv(const ShortConv& c, int rows, int width, void* stream);

using basalt::oldgpu::gqa::Attend;
/// The current card has FP16 tensor cores, and attend_chunk has a kernel for heads of this shape (four query heads a key head).
bool attend_cores();
bool attend_chunk_takes(const basalt::oldgpu::gqa::Shape& sh);
/// gqa::attend_rows for a prompt's rows, with FP16 factors on tensor cores and without scratch: other bits than attend_rows',
/// a row's again its own in any call.
void attend_chunk(const Attend& a, int rows, void* stream);

/// x [rows][heads][dim] *= sigmoid(gate[r][head]), the gate's rows `ld` values apart.
void gate_heads(float* x, const float* gate, int64_t ld, int rows, int heads, int dim, void* stream);

/// x += rms(y) * post, then xn = rms(x) * next, over rows of `width` values: a multiple of 256, at most 8192.
void end_sublayer(float* x, const float* y, const float* post, const float* next, int rows, int width, float eps, float* xn, void* stream);

}  // namespace basalt::models::lfm3::oldgpu
