// src/oldgpu/mxfp4_by_column.cu - see mxfp4_by_column.hpp.
#include "oldgpu/mxfp4_by_column.hpp"

#include "oldgpu/by_column.cuh"

#include <algorithm>

namespace basalt::oldgpu {
namespace {

using backend::mx::Item;
using by_column::kLanes;

constexpr int kRows = 256;       ///< of a block, eight to a thread
constexpr int kAhead = 6;        ///< columns read while the ones before are added
constexpr int kItems = 32;       ///< a launch takes at most
constexpr int kMostBlocks = kMostByColumn / 32;

/// Four E2M1 codes, the low half of each byte, times their scales and x, added to acc. Exact for scales up to 2^125. A
/// quarter of a magnitude is 0 or has one of the exponents -3 to 0, so bits 22 to 29 of its FP32 form are all of it: a byte
/// of the table, and one permute looks up four.
__device__ __forceinline__ void add_four(float4& acc, uint32_t codes, uint32_t scales, float x) {
    const uint32_t at = codes & 0x07070707u;
    const uint32_t m = __byte_perm(0xfbfaf800u, 0xfffefdfcu, (at & 0xfu) | ((at >> 4) & 0xf0u) | ((at >> 8) & 0xf00u) | ((at >> 12) & 0xf000u));
    const auto weight = [&](int j) {
        const float v = __uint_as_float((((m >> (8 * j)) & 255u) << 22) | (((codes >> (8 * j)) & 8u) << 28));
        return v * __uint_as_float((((scales >> (8 * j)) & 255u) + 2) << 23);
    };
    acc.x = fmaf(weight(0), x, acc.x), acc.y = fmaf(weight(1), x, acc.y), acc.z = fmaf(weight(2), x, acc.z), acc.w = fmaf(weight(3), x, acc.w);
}

/// Item blockIdx.z, 8 lanes, 256 rows. mxfp4_experts' lane l of 32 adds up column l of every block.
__global__ void columns_kernel(const Item* __restrict__ items, size_t at, int n_out, int blocks, const float* __restrict__ h, float* __restrict__ sums) {
    __shared__ by_column::Found<float, kMostBlocks> found[kLanes];
    const int t = threadIdx.x & 31, warp = threadIdx.x >> 5, lane = blockIdx.y * kLanes + warp;
    const int row = blockIdx.x * kRows + 32 * (t >> 2) + 4 * (t & 3);   // to row + 3, and 16 further
    const int n = by_column::find(h + static_cast<size_t>(blockIdx.z) * blocks * 32 + lane, blocks, found[warp]);
    if (row >= n_out) return;
    const uint8_t* w = items[blockIdx.z].blob + at;
    const uint32_t* scales = reinterpret_cast<const uint32_t*>(w + row);
    const uint32_t* codes = reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(blocks) * n_out + static_cast<size_t>(lane) * blocks * (n_out / 2) + row / 32 * 16) + (t & 3);
    float4 lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f), hi = lo;
    for (int i = 0; i < n; i += kAhead) {
        float x[kAhead];
        uint32_t c[kAhead], e[kAhead][2];
#pragma unroll
        for (int k = 0; k < kAhead; ++k) {
            if (i + k >= n) break;
            const size_t b = static_cast<size_t>(found[warp].at[i + k]);
            x[k] = found[warp].x[i + k], c[k] = codes[b * (n_out / 8)], e[k][0] = scales[b * (n_out / 4)], e[k][1] = scales[b * (n_out / 4) + 4];
        }
#pragma unroll
        for (int k = 0; k < kAhead; ++k) {
            if (i + k >= n) break;
            add_four(lo, c[k], e[k][0], x[k]), add_four(hi, c[k] >> 4, e[k][1], x[k]);
        }
    }
    float4* out = reinterpret_cast<float4*>(sums + (static_cast<size_t>(blockIdx.z) * 32 + lane) * n_out + row);
    out[0] = lo, out[4] = hi;
}

/// A block an item.
__global__ void lanes_kernel(const Item* __restrict__ items, const float* __restrict__ sums, int n_out, float* __restrict__ out) {
    const float4* in = reinterpret_cast<const float4*>(sums + static_cast<size_t>(blockIdx.x) * 32 * n_out);
    float4* to = reinterpret_cast<float4*>(out + static_cast<size_t>(items[blockIdx.x].dst) * n_out);
    for (int i = threadIdx.x; i < n_out / 4; i += blockDim.x) to[i] = by_column::add_lanes(in + i, n_out);
}

}  // namespace

size_t by_column_sums(int n_out) { return static_cast<size_t>(kItems) * 32 * static_cast<size_t>(n_out); }

bool mxfp4_by_column(cudaStream_t s, const Mxfp4Shape& m, const Item* items, int n, size_t at, const float* h, float* sums, float* out,
                     std::string& err) {
    for (int i = 0; i < n; i += kItems) {
        const unsigned count = static_cast<unsigned>(std::min(kItems, n - i));
        columns_kernel<<<dim3(static_cast<unsigned>((m.n_out + kRows - 1) / kRows), 32 / kLanes, count), kLanes * 32, 0, s>>>(
            items + i, at, m.n_out, m.n_in / 32, h + static_cast<size_t>(i) * static_cast<size_t>(m.n_in), sums);
        lanes_kernel<<<count, 192, 0, s>>>(items + i, sums, m.n_out, out);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) err = std::string("mxfp4_by_column: ") + cudaGetErrorString(e);
    return e == cudaSuccess;
}

}  // namespace basalt::oldgpu
