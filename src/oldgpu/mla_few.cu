// src/oldgpu/mla_few.cu - see mla_few.hpp. Plain FP32 for every family. One block a row and 16 heads kept two to four of a
// card's multiprocessors busy with a written token; here its scores, weights and sums are blocks of their own.
#include "oldgpu/mla_few.hpp"
#include "oldgpu/mla_cells.cuh"
#include "oldgpu/mla_rows.cuh"
#include "oldgpu/mla_weights.cuh"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::oldgpu::mla {
namespace {

constexpr int kRank = kMostRank, kWidth = kMostRank + kMostRot;
constexpr int kLaneValues = kWidth / 32;    ///< of a cached row a lane reads for the scores
constexpr int kWarpHeads = 4;               ///< heads whose queries, or sums, a warp keeps in registers
constexpr int kBlockHeads = 16;
constexpr int kLatents = 64;                ///< latent values a warp of the sums takes, two a lane
constexpr int kMostShared = 32 << 10;       ///< bytes of cell numbers in a block of the sums

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// A block per 16 heads (x), kCellBatch cells (y) and row (z), a warp for 4 of the heads: the warps read the same cells. A
// lane keeps its queries, reads its values of a cell, then adds: element i of a row to lane i % 32, the lanes by warp_tree.
// The cells' numbers go to `ids` for the sums.
template <class R>
__global__ void __launch_bounds__(kBlockHeads / kWarpHeads * 32) few_scores_kernel(const float* __restrict__ q, const uint8_t* __restrict__ cache, Cells cells, int ring,
                                                                                  int heads, float scale, int stride, float* __restrict__ scores, int32_t* __restrict__ ids) {
    __shared__ int cid[kCellBatch];
    const int r = blockIdx.z, j0 = blockIdx.y * kCellBatch, n = min(kCellBatch, cells.count[r] - j0), t = threadIdx.x, lane = t & 31;
    const int h0 = blockIdx.x * kBlockHeads + (t >> 5) * kWarpHeads;
    if (n <= 0) return;
    if (t < n) {
        const int cell = cell_of(cells, ring, r, j0 + t);
        cid[t] = cell;
        if (blockIdx.x == 0) ids[static_cast<size_t>(r) * stride + j0 + t] = cell;
    }
    __syncthreads();
    if (h0 >= heads) return;   // eight heads: the block's last two warps
    const size_t head = static_cast<size_t>(r) * heads + h0;
    const float* qr = q + head * kWidth + lane;
    float qs[kWarpHeads][kLaneValues];
#pragma unroll
    for (int h = 0; h < kWarpHeads; ++h)
#pragma unroll
        for (int i = 0; i < kLaneValues; ++i) qs[h][i] = qr[h * kWidth + i * 32];
    float* to = scores + head * stride + j0;
    const size_t rb = R::bytes(kRank, kMostRot);
    for (int j = 0; j < n; ++j) {
        const uint8_t* row = cache + static_cast<size_t>(cid[j]) * rb;
        float v[kLaneValues], acc[kWarpHeads];
#pragma unroll
        for (int i = 0; i < kLaneValues; ++i) v[i] = R::one(row, lane + i * 32, kRank);
#pragma unroll
        for (int h = 0; h < kWarpHeads; ++h) acc[h] = 0.0f;
#pragma unroll
        for (int i = 0; i < kLaneValues; ++i)
#pragma unroll
            for (int h = 0; h < kWarpHeads; ++h) acc[h] = fmaf(qs[h][i], v[i], acc[h]);
#pragma unroll
        for (int h = 0; h < kWarpHeads; ++h) {
            const float sum = latent::warp_tree(acc[h]);
            if (lane == 0) to[static_cast<size_t>(h) * stride + j] = sum * scale;
        }
    }
}

// A block per head (x) and row (y): the scores become weights, inv [row][head] the inverse of their sum and the sink's.
constexpr int kWeightThreads = 256;
__global__ void __launch_bounds__(kWeightThreads) few_weights_kernel(const int32_t* __restrict__ count, const float* __restrict__ sinks, int heads, int stride,
                                                                     float* __restrict__ scores, float* __restrict__ inv) {
    __shared__ float red[kWeightThreads / 32];
    const int h = blockIdx.x, r = blockIdx.y;
    const size_t at = static_cast<size_t>(r) * heads + h;
    const float share = weigh(scores + at * stride, count[r], sinks[h], red, kWeightThreads);
    if (threadIdx.x == 0) inv[at] = share;
}

/// A batch of cells in a lane's registers: its two latent values of each, and each cell's weight for the warp's heads.
template <class R>
struct Batch {
    typename R::Pair v[kCellBatch];
    float4 p[kCellBatch / 4][kWarpHeads];
    /// Cells j0 on; past the last cell the last again, which add() leaves out.
    __device__ __forceinline__ void read(const uint8_t* cache, size_t rb, const int* cid, const float* weights, int stride, int j0, int n, int c0) {
#pragma unroll
        for (int i = 0; i < kCellBatch; ++i) v[i] = R::pair(cache + static_cast<size_t>(cid[min(j0 + i, n - 1)]) * rb, c0, kRank);
#pragma unroll
        for (int h = 0; h < kWarpHeads; ++h)
#pragma unroll
            for (int i = 0; i < kCellBatch / 4; ++i) p[i][h] = reinterpret_cast<const float4*>(weights + static_cast<size_t>(h) * stride + j0)[i];
    }
    __device__ __forceinline__ void add(float2 (&acc)[kWarpHeads], int j0, int n) const {
#pragma unroll
        for (int i = 0; i < kCellBatch; ++i) {
            if (j0 + i >= n) break;
            const float2 x = R::values(v[i]);
#pragma unroll
            for (int h = 0; h < kWarpHeads; ++h) {
                const float4& four = p[i / 4][h];
                const float w = i % 4 == 0 ? four.x : i % 4 == 1 ? four.y : i % 4 == 2 ? four.z : four.w;
                acc[h].x = fmaf(w, x.x, acc[h].x), acc[h].y = fmaf(w, x.y, acc[h].y);
            }
        }
    }
};

// A block of one warp per 64 latent values (x), 4 heads (y) and row (z): out [row][head][rank] = inv * the sum over the
// cells, one after the other, of weight * value. The order leaves a warp one long chain of sums, so while a batch of cells
// is added the next one is on its way. Shared memory: the row's cell numbers.
template <class R>
__global__ void __launch_bounds__(32) few_sums_kernel(const uint8_t* __restrict__ cache, const int32_t* __restrict__ count, int heads, int stride,
                                                      const float* __restrict__ weights, const int32_t* __restrict__ ids, const float* __restrict__ inv, float* __restrict__ out) {
    extern __shared__ int4 fours[];
    const int r = blockIdx.z, h0 = blockIdx.y * kWarpHeads, lane = threadIdx.x, c0 = blockIdx.x * kLatents + 2 * lane, n = count[r];
    const int4* from = reinterpret_cast<const int4*>(ids + static_cast<size_t>(r) * stride);
    for (int i = lane; i < (n + 3) / 4; i += 4 * 32) {
        int4 v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
            if (i + k * 32 < (n + 3) / 4) v[k] = from[i + k * 32];
#pragma unroll
        for (int k = 0; k < 4; ++k)
            if (i + k * 32 < (n + 3) / 4) fours[i + k * 32] = v[k];
    }
    __syncthreads();
    const int* cid = reinterpret_cast<const int*>(fours);
    const size_t head = static_cast<size_t>(r) * heads + h0, rb = R::bytes(kRank, kMostRot);
    const float* w = weights + head * stride;
    float2 acc[kWarpHeads];
#pragma unroll
    for (int h = 0; h < kWarpHeads; ++h) acc[h] = make_float2(0.0f, 0.0f);
    Batch<R> a, b;
    if (n > 0) a.read(cache, rb, cid, w, stride, 0, n, c0);
    for (int j = 0; j < n; j += 2 * kCellBatch) {
        const bool second = j + kCellBatch < n;
        if (second) b.read(cache, rb, cid, w, stride, j + kCellBatch, n, c0);
        a.add(acc, j, n);
        if (j + 2 * kCellBatch < n) a.read(cache, rb, cid, w, stride, j + 2 * kCellBatch, n, c0);
        if (second) b.add(acc, j + kCellBatch, n);
    }
#pragma unroll
    for (int h = 0; h < kWarpHeads; ++h) {
        float* o = out + (head + h) * kRank + c0;
        const float share = inv[head + h];
        o[0] = acc[h].x * share, o[1] = acc[h].y * share;
    }
}

template <class R>
void launch(const Shape& s, const Cache& c, const float* q, const Cells& cells, const float* sinks, int rows, int most, float* scores, float* out, cudaStream_t st) {
    const int stride = cell_stride(most), H = s.heads;
    int32_t* ids = reinterpret_cast<int32_t*>(scores + static_cast<size_t>(rows) * H * stride);
    float* inv = reinterpret_cast<float*>(ids + static_cast<size_t>(rows) * stride);
    few_scores_kernel<R><<<dim3((H + kBlockHeads - 1) / kBlockHeads, stride / kCellBatch, rows), kBlockHeads / kWarpHeads * 32, 0, st>>>(q, c.rows, cells, c.ring, H, s.scale,
                                                                                                                                       stride, scores, ids);
    check("mla::attend (scores)");
    few_weights_kernel<<<dim3(H, rows), kWeightThreads, 0, st>>>(cells.count, sinks, H, stride, scores, inv);
    check("mla::attend (weights)");
    few_sums_kernel<R><<<dim3(kRank / kLatents, H / kWarpHeads, rows), 32, stride * sizeof(int32_t), st>>>(c.rows, cells.count, H, stride, scores, ids, inv, out);
    check("mla::attend (sums)");
}

}  // namespace

bool few_ok(const Shape& s, int rows, int most_cells) {
    return rows <= kFewRows && s.rank == kMostRank && s.rot == kMostRot && s.heads % kWarpHeads == 0 &&
           static_cast<size_t>(cell_stride(most_cells)) * sizeof(int32_t) <= kMostShared;
}

void attend_few(const Shape& s, const Cache& c, const float* q, const Cells& cells, const float* sinks, int rows, int most_cells, void* work, float* out, void* stream) {
    const auto st = static_cast<cudaStream_t>(stream);
    if (c.row == Row::fp8) launch<Fp8Row>(s, c, q, cells, sinks, rows, most_cells, static_cast<float*>(work), out, st);
    else launch<Fp16Row>(s, c, q, cells, sinks, rows, most_cells, static_cast<float*>(work), out, st);
}

}  // namespace basalt::oldgpu::mla
