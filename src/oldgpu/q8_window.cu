// src/oldgpu/q8_window.cu - see q8_window.hpp.
#include "oldgpu/q8_window.hpp"

#include <cuda_fp16.h>

namespace basalt::oldgpu {
namespace {

// mx::q8_rows' shape: a warp sums two matrix rows, lane l the values 4 l .. 4 l + 3 of every 128, kAhead blocks read while the
// ones before are summed, and the lanes added 16 apart, then 8, 4, 2 and 1.
// A row that ends with 32, 64 or 96 values gives them to its first lanes.
constexpr int kThreads = 128, kWarpRows = 2, kAhead = 4;
constexpr int kBlockBytes = 4 * 34;   ///< of the 128 values a step takes
constexpr int kBlockRows = kThreads / 32 * kWarpRows;

struct Four {
    uint16_t lo, hi, s;
    __device__ __forceinline__ void read(const uint8_t* p, int lane) {
        const uint16_t* block = reinterpret_cast<const uint16_t*>(p + (lane >> 3) * 34);
        s = block[0], lo = block[1 + 2 * (lane & 7)], hi = block[2 + 2 * (lane & 7)];
    }
    __device__ __forceinline__ float4 values() const {
        return make_float4(static_cast<int8_t>(lo & 255), static_cast<int8_t>(lo >> 8), static_cast<int8_t>(hi & 255), static_cast<int8_t>(hi >> 8));
    }
    __device__ __forceinline__ float scale() const { return __half2float(__ushort_as_half(s)); }
};

/// V activation rows a thread, from row blockIdx.y * V; rows past the last one repeat it and write nothing.
template <int V>
__global__ void window_kernel(const uint8_t* __restrict__ w, int n_out, int n_in, const float* __restrict__ x, float* __restrict__ out, int ld_out, int rows) {
    constexpr int M = kWarpRows;
    const int o = (blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5)) * M, lane = threadIdx.x & 31, blocks = n_in / 128;
    if (o >= n_out) return;
    const int tail = n_in - blocks * 128;
    const size_t rb = static_cast<size_t>(n_in / 32) * 34;
    const int first = blockIdx.y * V;
    const uint8_t* row[M];
    const float4* xr[V];
    float acc[M][V];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        row[m] = w + min(o + m, n_out - 1) * rb;
#pragma unroll
        for (int k = 0; k < V; ++k) acc[m][k] = 0.0f;
    }
#pragma unroll
    for (int k = 0; k < V; ++k) xr[k] = reinterpret_cast<const float4*>(x + static_cast<size_t>(min(first + k, rows - 1)) * n_in) + lane;
    struct Read {
        Four w[M];
    };
    const auto read = [&](Read& r, int b) {
#pragma unroll
        for (int m = 0; m < M; ++m) r.w[m].read(row[m] + b * kBlockBytes, lane);
    };
    const auto sum = [&](const Read& r, int b) {
        float4 v[M];
        float scale[M];
#pragma unroll
        for (int m = 0; m < M; ++m) v[m] = r.w[m].values(), scale[m] = r.w[m].scale();
#pragma unroll
        for (int k = 0; k < V; ++k) {
            const float4 a = xr[k][32 * b];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float dot = fmaf(v[m].w, a.w, fmaf(v[m].z, a.z, fmaf(v[m].y, a.y, v[m].x * a.x)));
                acc[m][k] = fmaf(dot, scale[m], acc[m][k]);
            }
        }
    };
    int b = 0;
    if (blocks >= kAhead) {
        Read cur[kAhead], next[kAhead];
#pragma unroll
        for (int i = 0; i < kAhead; ++i) read(cur[i], i);
        for (b = kAhead; b + kAhead <= blocks; b += kAhead) {
#pragma unroll
            for (int i = 0; i < kAhead; ++i) read(next[i], b + i);
#pragma unroll
            for (int i = 0; i < kAhead; ++i) sum(cur[i], b - kAhead + i);
#pragma unroll
            for (int i = 0; i < kAhead; ++i) cur[i] = next[i];
        }
#pragma unroll
        for (int i = 0; i < kAhead; ++i) sum(cur[i], b - kAhead + i);
    }
    for (; b < blocks; ++b) {
        Read r;
        read(r, b);
        sum(r, b);
    }
    if (4 * lane < tail) {
        Read r;
        read(r, blocks);
        sum(r, blocks);
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int k = 0; k < V; ++k) {
            float a = acc[m][k];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
            if (lane == 0 && o + m < n_out && first + k < rows) out[static_cast<size_t>(first + k) * ld_out + o + m] = a;
        }
}

template <int V>
void launch(cudaStream_t s, const uint8_t* w, int n_out, int n_in, const float* x, float* out, int ld_out, int rows) {
    window_kernel<V><<<dim3((n_out + kBlockRows - 1) / kBlockRows, (rows + V - 1) / V), kThreads, 0, s>>>(w, n_out, n_in, x, out, ld_out, rows);
}

}  // namespace

cudaError_t q8_window(cudaStream_t s, const uint8_t* w, int n_out, int n_in, const float* x, float* out, int ld_out, int rows) {
    // groups of 8, then the rest in the smallest group that holds it
    const int whole = rows / 8 * 8, rest = rows - whole;
    if (whole > 0) launch<8>(s, w, n_out, n_in, x, out, ld_out, whole);
    x += static_cast<size_t>(whole) * n_in, out += static_cast<size_t>(whole) * ld_out;
    if (rest > 6) launch<8>(s, w, n_out, n_in, x, out, ld_out, rest);
    else if (rest > 4) launch<6>(s, w, n_out, n_in, x, out, ld_out, rest);
    else if (rest > 3) launch<4>(s, w, n_out, n_in, x, out, ld_out, rest);
    else if (rest > 2) launch<3>(s, w, n_out, n_in, x, out, ld_out, rest);
    else if (rest > 0) launch<2>(s, w, n_out, n_in, x, out, ld_out, rest);
    return cudaGetLastError();
}

}  // namespace basalt::oldgpu
