// tests/oldgpu/laned_before.cu - see laned_before.hpp.
#include "laned_before.hpp"

#include <cuda_runtime.h>

namespace before {
namespace {

constexpr int kThreads = 256, kF32Rows = 4, kRows = 8, kMostIn = 512;

__global__ void __launch_bounds__(kThreads) f32_kernel(const float* __restrict__ w, int n_out, int n_in, float scale, const float* __restrict__ x, int64_t x_row, int rows,
                                                       float* __restrict__ y, int64_t ld_y) {
    const int r0 = blockIdx.x * kF32Rows, n = min(kF32Rows, rows - r0);
    const float* xr[kF32Rows];
#pragma unroll
    for (int r = 0; r < kF32Rows; ++r) xr[r] = x + static_cast<size_t>(r0 + min(r, n - 1)) * x_row;
    for (int o = threadIdx.x; o < n_out; o += kThreads) {
        const float* wr = w + static_cast<size_t>(o) * n_in;
        float acc[kF32Rows];
#pragma unroll
        for (int r = 0; r < kF32Rows; ++r) acc[r] = 0.0f;
        for (int c = 0; c < n_in; ++c) {
            const float wv = wr[c];
#pragma unroll
            for (int r = 0; r < kF32Rows; ++r) acc[r] = fmaf(wv, xr[r][c], acc[r]);
        }
        for (int r = 0; r < n; ++r) y[static_cast<size_t>(r0 + r) * ld_y + o] = acc[r] * scale;
    }
}

__global__ void __launch_bounds__(kThreads) heads_kernel(const uint16_t* __restrict__ w, int n_out, int n_in, const float* __restrict__ x, int64_t x_head,
                                                         int64_t x_row, float* __restrict__ y, int64_t y_head, int64_t y_row, int rows) {
    __shared__ float xs[kRows][kMostIn];
    const int h = blockIdx.x, r0 = blockIdx.y * kRows, t = threadIdx.x, n = min(kRows, rows - r0);
    for (int i = t; i < n * n_in; i += kThreads) {
        const int r = i / n_in, c = i - r * n_in;
        xs[r][c] = x[static_cast<size_t>(r0 + r) * x_row + static_cast<size_t>(h) * x_head + c];
    }
    __syncthreads();
    for (int o = t; o < n_out; o += kThreads) {
        const uint16_t* p = w + (static_cast<size_t>(h) * n_out + o) * n_in;
        float acc[kRows];
#pragma unroll
        for (int r = 0; r < kRows; ++r) acc[r] = 0.0f;
        for (int b = 0; b < n_in / 32; ++b) {
            float v[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) v[i] = __uint_as_float(static_cast<uint32_t>(p[b * 32 + i]) << 16);
#pragma unroll
            for (int i = 0; i < 32; ++i)
#pragma unroll
                for (int r = 0; r < kRows; ++r) acc[r] = fmaf(xs[r][b * 32 + i], v[i], acc[r]);
        }
        for (int r = 0; r < n; ++r) y[static_cast<size_t>(r0 + r) * y_row + static_cast<size_t>(h) * y_head + o] = acc[r];
    }
}

}  // namespace

void f32_rows(const float* w, int n_out, int n_in, float scale, const float* x, int64_t x_row, int rows, float* y, int64_t y_row, void* stream) {
    f32_kernel<<<(rows + kF32Rows - 1) / kF32Rows, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(w, n_out, n_in, scale, x, x_row, rows, y, y_row);
}

void bf16_heads(const uint8_t* w, int heads, int n_out, int n_in, const float* x, int64_t x_head, int64_t x_row, float* y, int64_t y_head, int64_t y_row, int rows,
                void* stream) {
    heads_kernel<<<dim3(heads, (rows + kRows - 1) / kRows), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(reinterpret_cast<const uint16_t*>(w), n_out, n_in, x, x_head,
                                                                                                             x_row, y, y_head, y_row, rows);
}

}  // namespace before
