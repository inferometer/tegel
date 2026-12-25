// src/oldgpu/top_logits.cu - see top_logits.hpp.
//
// The n-th highest of the maxima of small groups is no higher than the row's n-th highest value, and little lower while
// n is small against the number of groups.  So three launches: the groups' maxima, the n-th highest of them, and
// every value from there on.
#include "oldgpu/top_logits.hpp"

#include <cmath>

namespace basalt::oldgpu {
namespace {

constexpr int kThreads = 256, kShare = 16;        // values of a row a thread reads
constexpr int kStretch = kThreads * kShare;       // and a block
constexpr int kGroupThreads = 4, kGroups = kThreads / kGroupThreads;   // groups of a block
static_assert(kTopCols / kStretch * kGroups == kTopScratch && kTopScratch <= kStretch);

__host__ __device__ constexpr int blocks_of(int cols) { return (cols + kStretch - 1) / kStretch; }

__global__ void group_max_kernel(const float* x, int cols, float* most) {
    const int per_row = blocks_of(cols), row = blockIdx.x / per_row, at = blockIdx.x % per_row;
    const float* from = x + static_cast<int64_t>(row) * cols;
    float m = -INFINITY;
    for (int k = 0; k < kShare; ++k) {
        const int i = at * kStretch + k * kThreads + static_cast<int>(threadIdx.x);
        if (i < cols) m = fmaxf(m, from[i]);
    }
    for (int off = kGroupThreads / 2; off > 0; off /= 2) m = fmaxf(m, __shfl_down_sync(0xFFFFFFFFu, m, off));
    if (threadIdx.x % kGroupThreads == 0) most[row * kTopScratch + at * kGroups + threadIdx.x / kGroupThreads] = m;
}

/// One block a row: the n-th highest maximum, found bit by bit in the floats' order as unsigned numbers.
__global__ void threshold_kernel(const float* most, int groups, int n, int room, TopLogit* list) {
    __shared__ int part[kThreads / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned order[kShare];
    for (int k = 0; k < kShare; ++k) {
        const int i = k * kThreads + static_cast<int>(threadIdx.x);
        const unsigned bits = __float_as_uint(i < groups ? most[blockIdx.x * kTopScratch + i] + 0.0f : -INFINITY);
        order[k] = (bits >> 31) != 0 ? ~bits : bits | 0x80000000u;
    }
    unsigned least = 0;
    for (int bit = 31; bit >= 0; --bit) {
        const unsigned tried = least | 1u << bit;
        int count = 0;
#pragma unroll
        for (int k = 0; k < kShare; ++k) count += order[k] >= tried ? 1 : 0;
        for (int off = 16; off > 0; off /= 2) count += __shfl_down_sync(0xFFFFFFFFu, count, off);
        if (lane == 0) part[warp] = count;
        __syncthreads();
        int all = 0;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) all += part[w];
        __syncthreads();
        if (all >= n) least = tried;
    }
    if (threadIdx.x == 0) list[blockIdx.x * room] = {__uint_as_float((least >> 31) != 0 ? least & 0x7fffffffu : ~least), 0};
}

__global__ void collect_kernel(const float* x, int cols, int room, TopLogit* list) {
    const int per_row = blocks_of(cols), row = blockIdx.x / per_row, at = blockIdx.x % per_row;
    const float* from = x + static_cast<int64_t>(row) * cols;
    TopLogit* head = list + row * room;
    const float least = head->value;
    for (int k = 0; k < kShare; ++k) {
        const int i = at * kStretch + k * kThreads + static_cast<int>(threadIdx.x);
        if (i >= cols) break;
        const float v = from[i];
        if (!(v >= least)) continue;
        const int to = 1 + atomicAdd(&head->index, 1);
        if (to < room) head[to] = {v, i};
    }
}

}  // namespace

cudaError_t top_logits(const float* x, int rows, int cols, int n, TopLogit* list, float* scratch, cudaStream_t stream) {
    if (rows < 1 || cols < 1 || cols > kTopCols || n < 1 || n > kMostTop) return cudaErrorInvalidValue;
    const int blocks = blocks_of(cols), room = top_room(n);
    group_max_kernel<<<rows * blocks, kThreads, 0, stream>>>(x, cols, scratch);
    threshold_kernel<<<rows, kThreads, 0, stream>>>(scratch, blocks * kGroups, n, room, list);
    collect_kernel<<<rows * blocks, kThreads, 0, stream>>>(x, cols, room, list);
    return cudaGetLastError();
}

}  // namespace basalt::oldgpu
