// src/oldgpu/laned_product.cu - see laned_product.hpp.
#include "oldgpu/laned_product.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::oldgpu {
namespace {

constexpr int kLanes = 32, kMostWarps = 8, kRows = 8;
constexpr int kSpread = 64;   ///< a block takes more than one warp only where the launch keeps this many blocks: one or two a multiprocessor

struct F32Lanes {
    using Read = float4;
    static __device__ __forceinline__ void values(const Read& w, float (&v)[4]) { v[0] = w.x, v[1] = w.y, v[2] = w.z, v[3] = w.w; }
};
struct Bf16Lanes {
    using Read = uint2;
    static __device__ __forceinline__ void values(const Read& w, float (&v)[4]) {
        v[0] = __uint_as_float(w.x << 16), v[1] = __uint_as_float(w.x & 0xffff0000u);
        v[2] = __uint_as_float(w.y << 16), v[3] = __uint_as_float(w.y & 0xffff0000u);
    }
};

/// B steps of a warp in registers: a lane's four weights of each, and the four inputs of each of R rows, the same for all lanes.
template <class W, int R, int B>
struct Steps {
    typename W::Read w[B];
    float4 x[B][R];
    /// From step `at` behind the pointers on.
    __device__ __forceinline__ void read(const typename W::Read* wl, const float4* const (&xr)[R], int at) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            w[b] = wl[(at + b) * kLanes];
#pragma unroll
            for (int r = 0; r < R; ++r) x[b][r] = xr[r][at + b];
        }
    }
    __device__ __forceinline__ void add(float (&acc)[R]) const {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            float v[4];
            W::values(w[b], v);
#pragma unroll
            for (int r = 0; r < R; ++r)
                acc[r] = fmaf(v[3], x[b][r].w, fmaf(v[2], x[b][r].z, fmaf(v[1], x[b][r].y, fmaf(v[0], x[b][r].x, acc[r]))));
        }
    }
};

// A block per R rows (x), `warps` groups of 32 outputs (y) and head (z): the rows vary fastest, so blocks that run together
// share their weights in the L2. A lane an output. With AHEAD the next B steps are on their way while B are added: a few
// rows have few warps, and those must not wait for one read after the other. A prompt's blocks fill the card instead.
template <class W, int R, bool AHEAD>
__global__ void __launch_bounds__(kMostWarps * 32) laned_kernel(const uint8_t* __restrict__ w, int groups, int n_out, int n_in, float scale, const float* __restrict__ x,
                                                               int64_t x_head, int64_t x_row, float* __restrict__ y, int64_t y_head, int64_t y_row, int rows) {
    constexpr int B = R < kRows ? kRows / R : 2;
    const int warps = blockDim.x / 32, lane = threadIdx.x & 31, h = blockIdx.z, g = blockIdx.y * warps + (threadIdx.x >> 5);
    const int r0 = blockIdx.x * R, n = min(R, rows - r0), steps = n_in / 4;
    const typename W::Read* wl = reinterpret_cast<const typename W::Read*>(w) + (static_cast<size_t>(h) * groups + g) * steps * kLanes + lane;
    const float4* xr[R];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {   // a row past the last reads the last again
        xr[r] = reinterpret_cast<const float4*>(x + static_cast<size_t>(r0 + min(r, n - 1)) * x_row + static_cast<size_t>(h) * x_head);
        acc[r] = 0.0f;
    }
    Steps<W, R, B> a, b;
    if (AHEAD) a.read(wl, xr, 0);
    for (int left = steps; left > 0; left -= 2 * B) {   // steps is a multiple of 2 B
        if (AHEAD) {
            b.read(wl, xr, B);
            a.add(acc);
            if (left > 2 * B) a.read(wl, xr, 2 * B);
            b.add(acc);
        } else {
            a.read(wl, xr, 0);
            a.add(acc);
            a.read(wl, xr, B);
            a.add(acc);
        }
        wl += 2 * B * kLanes;
#pragma unroll
        for (int r = 0; r < R; ++r) xr[r] += 2 * B;
    }
    const int o = g * kLanes + lane;
    if (o >= n_out) return;
#pragma unroll
    for (int r = 0; r < R; ++r)
        if (r < n) y[static_cast<size_t>(r0 + r) * y_row + static_cast<size_t>(h) * y_head + o] = acc[r] * scale;
}

template <class W, int R, bool AHEAD = true>
void launch(const LanedMatrix& m, float scale, const float* x, int64_t x_head, int64_t x_row, float* y, int64_t y_head, int64_t y_row, int rows, cudaStream_t st) {
    const int groups = (m.n_out + kLanes - 1) / kLanes, row_blocks = (rows + R - 1) / R;
    const int64_t all = static_cast<int64_t>(groups) * row_blocks * m.heads;
    int warps = 1;
    while (warps < kMostWarps && groups % (2 * warps) == 0 && all / (2 * warps) >= kSpread) warps *= 2;
    laned_kernel<W, R, AHEAD><<<dim3(row_blocks, groups / warps, m.heads), warps * 32, 0, st>>>(m.w, groups, m.n_out, m.n_in, scale, x, x_head, x_row, y, y_head, y_row, rows);
}

}  // namespace

void laned_product(const LanedMatrix& m, float scale, const float* x, int64_t x_head, int64_t x_row, float* y, int64_t y_head, int64_t y_row, int rows, void* stream) {
    if (rows <= 0) return;
    if (laned_bytes(m.type, m.heads, m.n_out, m.n_in) == 0) throw std::invalid_argument("laned_product: F32 or BF16 rows in whole 64s");
    if (reinterpret_cast<uintptr_t>(x) % 16 != 0 || x_head % 4 != 0 || x_row % 4 != 0) throw std::invalid_argument("laned_product: inputs in whole fours of values");
    const auto st = static_cast<cudaStream_t>(stream);
    const auto by_rows = [&](auto type) {
        using W = decltype(type);
        if (rows == 1) launch<W, 1>(m, scale, x, x_head, x_row, y, y_head, y_row, rows, st);
        else if (rows == 2) launch<W, 2>(m, scale, x, x_head, x_row, y, y_head, y_row, rows, st);
        else if (rows <= 4) launch<W, 4>(m, scale, x, x_head, x_row, y, y_head, y_row, rows, st);
        else if (rows <= kRows) launch<W, kRows>(m, scale, x, x_head, x_row, y, y_head, y_row, rows, st);
        else launch<W, kRows, false>(m, scale, x, x_head, x_row, y, y_head, y_row, rows, st);
    };
    if (m.type == 0) by_rows(F32Lanes{});
    else by_rows(Bf16Lanes{});
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("laned_product: ") + cudaGetErrorString(e));
}

}  // namespace basalt::oldgpu
