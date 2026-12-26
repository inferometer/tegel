// src/oldgpu/q4_by_column.cu - see q4_by_column.hpp.
#include "oldgpu/q4_by_column.hpp"

#include "oldgpu/by_column.cuh"
#include "oldgpu/row_experts.hpp"

#include <cuda_fp16.h>

#include <algorithm>

namespace basalt::oldgpu {
namespace {

using backend::mx::Item;
using by_column::kLanes;

constexpr int kRows = 256;       ///< of a block, eight to a thread
constexpr int kAhead = 4;        ///< columns read while the ones before are added
constexpr int kItems = kByColumnItems;
constexpr int kMostBlocks = kMostByColumn / 32;

/// Four codes, the low half of each byte, less 8, times their FP16 scales and x, added to acc. A weight is exact: 4 bits
/// times 11.
__device__ __forceinline__ void add_four(float4& acc, uint32_t codes, uint2 scales, float x) {
    const auto weight = [&](int j) {
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>((j < 2 ? scales.x : scales.y) >> (16 * (j & 1)))));
        return static_cast<float>(static_cast<int>((codes >> (8 * j)) & 15u) - 8) * d;
    };
    acc.x = fmaf(weight(0), x, acc.x), acc.y = fmaf(weight(1), x, acc.y), acc.z = fmaf(weight(2), x, acc.z), acc.w = fmaf(weight(3), x, acc.w);
}

/// Item blockIdx.z, 8 lanes, 256 rows. The rows' product has lane l of 32 add up column l of every block.
__global__ void columns_kernel(const Item* __restrict__ items, size_t at, int n_out, int blocks, const float* __restrict__ h, float* __restrict__ sums) {
    __shared__ by_column::Found<float, kMostBlocks> found[kLanes];
    const int t = threadIdx.x & 31, warp = threadIdx.x >> 5, lane = blockIdx.y * kLanes + warp;
    const int row = blockIdx.x * kRows + 32 * (t >> 2) + 4 * (t & 3);   // to row + 3, and 16 further
    const int n = by_column::find(h + static_cast<size_t>(blockIdx.z) * blocks * 32 + lane, blocks, found[warp]);
    if (row >= n_out) return;
    const uint8_t* w = items[blockIdx.z].blob + at;
    const uint2* scales = reinterpret_cast<const uint2*>(w + static_cast<size_t>(row) * 2);   // four FP16, and four 32 bytes on
    const uint32_t* codes = reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(blocks) * n_out * 2 + static_cast<size_t>(lane) * blocks * (n_out / 2) + row / 32 * 16) + (t & 3);
    float4 lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f), hi = lo;
    for (int i = 0; i < n; i += kAhead) {
        float x[kAhead];
        uint32_t c[kAhead];
        uint2 e[kAhead][2];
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

constexpr int kMostBlocksShared = 62;   ///< whose scales and non-zero inputs fit a block's 48 KiB of shared memory
constexpr int kScaleWords = (kMostBlocksShared * (kRows / 2) + 32 * 32 - 1) / (32 * 32);   ///< of the scales, a thread reads at most
constexpr int kCodesAhead = 8;          ///< columns whose codes are read while the ones before are added
/// Bytes of block_kernel's shared memory: the lanes' inputs, the scales, and afterwards the lanes' sums.
constexpr size_t shared_bytes(int blocks) {
    const size_t found = static_cast<size_t>(32) * blocks * 8, scales = static_cast<size_t>(blocks) * kRows * 2, sums = static_cast<size_t>(32) * kRows * 4;
    return found + scales > sums ? found + scales : sums;
}

/// A launch's items: few travel in its arguments, as the rows' products have them, and a copy to the card between two
/// launches is saved. An item is returned by value: a reference into the arguments makes every thread of an sm_61 kernel
/// copy all of them to its stack first (GTX 1080: 339 us for a token's six experts of a layer in place of 58).
struct Items {
    const Item* many;
    Item few[kItemsInLaunch];
    __device__ __forceinline__ Item operator[](unsigned i) const { return many != nullptr ? many[i] : few[i]; }
};

/// Item blockIdx.y, 256 rows, all 32 lanes, a warp each. The rows' scales, which every lane needs for its columns, are read
/// once into shared memory, and the lanes' sums are added there: of the matrix only the scales and the codes of the columns
/// that count are read, and nothing is written but the result.
__global__ void __launch_bounds__(32 * 32) block_kernel(Items items, size_t at, int n_out, int blocks, const float* __restrict__ h, float* __restrict__ out) {
    extern __shared__ __align__(16) uint32_t room[];
    float* const x_of = reinterpret_cast<float*>(room);   // [32 lanes][blocks], and where each was
    int* const at_of = reinterpret_cast<int*>(room) + 32 * blocks;
    uint32_t* const scales = room + 64 * blocks;          // [blocks][256 rows] of FP16
    const int t = threadIdx.x & 31, lane = threadIdx.x >> 5;
    const int row0 = blockIdx.x * kRows, row = 32 * (t >> 2) + 4 * (t & 3);   // to row + 3, and 16 further
    const bool has_rows = row0 + row < n_out;
    const uint8_t* w = items[blockIdx.y].blob + at;
    float* x = x_of + lane * blocks;
    int* where = at_of + lane * blocks;
    int n = 0;
    {
        const float* in = h + static_cast<size_t>(blockIdx.y) * blocks * 32 + lane;
        for (int b = t; b - t < blocks; b += 32) {
            float v = 0.0f;
            if (b < blocks) v = in[32 * b];
            const bool is = v != 0.0f;
            const uint32_t all = __ballot_sync(0xffffffffu, is);
            if (is) {
                const int to = n + __popc(all & ((1u << t) - 1u));
                x[to] = v, where[to] = b;
            }
            n += __popc(all);
        }
    }
    // the last rows' block reads on into the next block's scales, or the codes: memory of the matrix, and nobody uses them
    {
        uint32_t v[kScaleWords];   // all of a thread's are on their way before the first is stored
#pragma unroll
        for (int k = 0; k < kScaleWords; ++k) {
            const int i = static_cast<int>(threadIdx.x) + k * 32 * 32, b = i / (kRows / 2), word = i % (kRows / 2);
            if (i < blocks * (kRows / 2)) v[k] = reinterpret_cast<const uint32_t*>(w + (static_cast<size_t>(b) * n_out + row0) * 2)[word];
        }
#pragma unroll
        for (int k = 0; k < kScaleWords; ++k)
            if (const int i = static_cast<int>(threadIdx.x) + k * 32 * 32; i < blocks * (kRows / 2)) scales[i] = v[k];
    }
    __syncthreads();
    float4 lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f), hi = lo;
    if (has_rows) {
        const uint32_t* codes = reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(blocks) * n_out * 2 + static_cast<size_t>(lane) * blocks * (n_out / 2) + (row0 + row) / 32 * 16) + (t & 3);
        const uint2* mine = reinterpret_cast<const uint2*>(scales) + row / 4;   // four FP16, and four 32 bytes on
        for (int i = 0; i < n; i += kCodesAhead) {
            uint32_t c[kCodesAhead];
#pragma unroll
            for (int k = 0; k < kCodesAhead; ++k)
                if (i + k < n) c[k] = codes[static_cast<size_t>(where[i + k]) * (n_out / 8)];
#pragma unroll
            for (int k = 0; k < kCodesAhead; ++k) {
                if (i + k >= n) break;
                const uint2* e = mine + where[i + k] * (kRows / 4);
                add_four(lo, c[k], e[0], x[i + k]), add_four(hi, c[k] >> 4, e[4], x[i + k]);
            }
        }
    }
    __syncthreads();   // the inputs and scales are read: their memory takes the sums, [32 lanes][256 rows]
    float4* sums = reinterpret_cast<float4*>(room);
    sums[lane * (kRows / 4) + row / 4] = lo, sums[lane * (kRows / 4) + row / 4 + 4] = hi;
    __syncthreads();
    if (threadIdx.x < kRows / 4 && row0 + 4 * static_cast<int>(threadIdx.x) < n_out)
        reinterpret_cast<float4*>(out + static_cast<size_t>(items[blockIdx.y].dst) * n_out + row0)[threadIdx.x] = by_column::add_lanes(sums + threadIdx.x, kRows);
}

}  // namespace

bool q4_0_by_column(cudaStream_t s, const Q4Shape& m, const Item* items, Item* on_card, int n, size_t at, const float* h, float* sums, float* out,
                    std::string& err) {
    const int blocks = m.n_in / 32;
    const unsigned tall = static_cast<unsigned>((m.n_out + kRows - 1) / kRows);
    const bool shared = blocks <= kMostBlocksShared, few = shared && n <= kItemsInLaunch;
    if (!few) {
        if (on_card == nullptr) return err = "q4_0_by_column: no room on the card for " + std::to_string(n) + " items", false;
        const cudaError_t e = cudaMemcpyAsync(on_card, items, static_cast<size_t>(n) * sizeof(Item), cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return err = std::string("q4_0_by_column: ") + cudaGetErrorString(e), false;
    }
    for (int i = 0; i < n && shared; i += 65535) {
        const unsigned count = static_cast<unsigned>(std::min(65535, n - i));
        Items in{};
        if (few) std::copy_n(items, n, in.few);
        else in.many = on_card + i;
        block_kernel<<<dim3(tall, count), 32 * 32, shared_bytes(blocks), s>>>(in, at, m.n_out, blocks, h + static_cast<size_t>(i) * static_cast<size_t>(m.n_in), out);
    }
    for (int i = 0; i < n && !shared; i += kItems) {
        const unsigned count = static_cast<unsigned>(std::min(kItems, n - i));
        columns_kernel<<<dim3(static_cast<unsigned>((m.n_out + kRows - 1) / kRows), 32 / kLanes, count), kLanes * 32, 0, s>>>(
            on_card + i, at, m.n_out, blocks, h + static_cast<size_t>(i) * static_cast<size_t>(m.n_in), sums);
        by_column_lanes(s, on_card + i, count, sums, m.n_out, out);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) err = std::string("q4_0_by_column: ") + cudaGetErrorString(e);
    return e == cudaSuccess;
}

}  // namespace basalt::oldgpu
