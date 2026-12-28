// src/oldgpu/heads_product.cu - see heads_product.hpp.
#include "oldgpu/heads_product.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::oldgpu {
namespace {

constexpr int kThreads = 256, kRows = 8, kMostIn = 512;
constexpr int kF32 = 0, kQ8 = 8, kBf16 = 30;

struct F32Row {
    static constexpr int kBytes32 = 128;   ///< of 32 values
    static __device__ __forceinline__ void block(const uint8_t* p, float (&v)[32]) {
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = reinterpret_cast<const float*>(p)[i];
    }
};
struct Bf16Row {
    static constexpr int kBytes32 = 64;
    static __device__ __forceinline__ void block(const uint8_t* p, float (&v)[32]) {
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(p)[i]) << 16);
    }
};
struct Q8Row {
    static constexpr int kBytes32 = 34;
    static __device__ __forceinline__ void block(const uint8_t* p, float (&v)[32]) {
        const float d = __half2float(*reinterpret_cast<const __half*>(p));
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = d * static_cast<float>(static_cast<int8_t>(p[2 + i]));
    }
};

// A block per head (x) and kRows rows (y); a thread an output, and those 256 further.
template <class W>
__global__ void __launch_bounds__(kThreads) heads_kernel(const uint8_t* __restrict__ w, int n_out, int n_in, const float* __restrict__ x, int64_t x_head,
                                                         int64_t x_row, float* __restrict__ y, int64_t y_head, int64_t y_row, int rows) {
    __shared__ float xs[kRows][kMostIn];
    const int h = blockIdx.x, r0 = blockIdx.y * kRows, t = threadIdx.x, n = min(kRows, rows - r0);
    for (int i = t; i < n * n_in; i += kThreads) {
        const int r = i / n_in, c = i - r * n_in;
        xs[r][c] = x[static_cast<size_t>(r0 + r) * x_row + static_cast<size_t>(h) * x_head + c];
    }
    __syncthreads();
    const size_t row_bytes = static_cast<size_t>(n_in / 32) * W::kBytes32;
    for (int o = t; o < n_out; o += kThreads) {
        const uint8_t* p = w + (static_cast<size_t>(h) * n_out + o) * row_bytes;
        float acc[kRows];
#pragma unroll
        for (int r = 0; r < kRows; ++r) acc[r] = 0.0f;
        for (int b = 0; b < n_in / 32; ++b) {
            float v[32];
            W::block(p + static_cast<size_t>(b) * W::kBytes32, v);
#pragma unroll
            for (int i = 0; i < 32; ++i)
#pragma unroll
                for (int r = 0; r < kRows; ++r) acc[r] = fmaf(xs[r][b * 32 + i], v[i], acc[r]);
        }
        for (int r = 0; r < n; ++r) y[static_cast<size_t>(r0 + r) * y_row + static_cast<size_t>(h) * y_head + o] = acc[r];
    }
}

}  // namespace

uint64_t heads_matrix_bytes(int type, int heads, int n_out, int n_in) {
    if (heads < 1 || n_out < 1 || n_in < 32 || n_in % 32 != 0 || n_in > kMostIn) return 0;
    const uint64_t per32 = type == kF32 ? 128 : type == kBf16 ? 64 : type == kQ8 ? 34 : 0;
    return static_cast<uint64_t>(heads) * static_cast<uint64_t>(n_out) * static_cast<uint64_t>(n_in / 32) * per32;
}

void heads_product(const HeadsMatrix& m, const float* x, int64_t x_head, int64_t x_row, float* y, int64_t y_head, int64_t y_row, int rows, void* stream) {
    if (rows <= 0) return;
    if (heads_matrix_bytes(m.type, m.heads, m.n_out, m.n_in) == 0) throw std::invalid_argument("heads_product: F32, BF16 or Q8_0 rows of up to 512 values in whole 32s");
    const auto st = static_cast<cudaStream_t>(stream);
    const dim3 grid(m.heads, (rows + kRows - 1) / kRows);
    if (m.type == kF32) heads_kernel<F32Row><<<grid, kThreads, 0, st>>>(m.w, m.n_out, m.n_in, x, x_head, x_row, y, y_head, y_row, rows);
    else if (m.type == kBf16) heads_kernel<Bf16Row><<<grid, kThreads, 0, st>>>(m.w, m.n_out, m.n_in, x, x_head, x_row, y, y_head, y_row, rows);
    else heads_kernel<Q8Row><<<grid, kThreads, 0, st>>>(m.w, m.n_out, m.n_in, x, x_head, x_row, y, y_head, y_row, rows);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("heads_product: ") + cudaGetErrorString(e));
}

}  // namespace basalt::oldgpu
