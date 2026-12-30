// src/oldgpu/mla_cores.cu - mla::attend_cores (mla.hpp): the latent attention of a long prompt's rows on FP16 tensor
// cores, sm_75 and later. Three launches over each row's own cells, so a row's bits do not depend on the rows beside it:
//
//   scores   a warp takes 32 heads of a row against 32 of its cells, 8 values a step. A query value goes in as two FP16
//            halves (the rounded value, then what the rounding left), both products into the same FP32 sums; the cells'
//            rows are FP16 as they are cached. One rounding of the query failed for Qwen4's prompt attention at 60,000
//            tokens (oldgpu/main e3696ee09, which is newer than this file's base), so this form starts with two.
//   weights  FP32, as attend(): exp(score - largest), their sum with the sink.
//   sums     a warp takes 32 heads against 64 latent values over all the row's cells, 8 a step; a weight is rounded to
//            FP16 once (it is at most 1, and the rows it weighs are FP16 themselves).
//
// The products are m16n8k8 (FP16 in, FP32 sums), the form sm_75 has, so sm_75 and sm_86 run the same steps. What a block's
// warps share lies in shared memory, 32 values or 64 cells at a time, and every read of the card's memory takes whole
// lines: the products wait for the memory, not the other way round. A step's products and their order are those of the
// first form of this file, which read 16 bytes of a line at a time (tests/oldgpu/mla_cores_before.cu): the bits are equal.
// The idea of tensor-core attention with a running FP32 softmax is attend_cores.cu's (NemoChonk); the two halves are
// Basalt's way for this model's indexer scores (docs/precision/hy4-flash.md, "Indexer pooled keys") and Tegel's for Qwen4's
// prompt attention.
#include "oldgpu/mla.hpp"
#include "oldgpu/mla_cells.cuh"
#include "oldgpu/mla_weights.cuh"

#include "basalt/core/device.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::oldgpu::mla {
namespace {

constexpr int kTile = 16, kHeadTiles = 2, kHeads = kTile * kHeadTiles;   ///< heads of a product (m), and of a block
constexpr int kThreads = 128, kWarps = kThreads / 32;                       ///< of the scores and the sums
constexpr int kWeighThreads = 256;
constexpr int kCellTiles = 4, kCells = 8 * kCellTiles * kWarps;             ///< products of 8 cells a warp of the scores takes, cells of its block
constexpr int kValues = 32;                                                 ///< values of a row that lie in shared memory at once
constexpr int kValueTiles = 8, kSumValues = 8 * kValueTiles * kWarps;       ///< products of 8 latent values a warp of the sums takes, values of its block
constexpr int kBatch = 64, kAhead = 4;                                      ///< cells whose weights lie in shared memory, steps read at once
static_assert(kCells == kThreads);

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
/// What rounding (lo, hi) to FP16 left, as FP16 again.
__device__ __forceinline__ uint32_t pack_rest(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    const float2 back = __half22float2(h);
    return pack(lo - back.x, hi - back.y);
}
/// c [16][8] += a [16][8] b [8][8]: lane (g, t) = (lane / 4, lane % 4) holds a[g][2t..], a[g + 8][2t..], b[2t..][g] and
/// c[g][2t..], c[g + 8][2t..]. Below sm_75 it is empty, and the kernels over it are never launched.
__device__ __forceinline__ void product(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
#if __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
#endif
}

// A block per 128 cells (x), row (y) and 32 heads (z). work [row][head][most]: the scores. A row of the shared arrays has 16
// bytes behind its values, so that the eight rows of a product lie in different banks.
__global__ void __launch_bounds__(kThreads) scores_kernel(const float* __restrict__ q, const uint8_t* __restrict__ cache, Cells cells, int ring, int heads, int width,
                                                          float scale, int most, float* __restrict__ work) {
    constexpr int kPitch = kValues / 8 + 1;   // in 16 bytes
    __shared__ uint4 ks[kCells][kPitch], qs[2][kHeads][kPitch];
    __shared__ int cid[kCells];
    const int r = blockIdx.y, n = cells.count[r], t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, p = lane & 3;
    const int j0 = static_cast<int>(blockIdx.x) * kCells, h0 = static_cast<int>(blockIdx.z) * kHeads;
    if (j0 >= n) return;
    cid[t] = cell_of(cells, ring, r, min(j0 + t, n - 1));   // past the end the last cell again: its scores are not stored
    __syncthreads();
    // a thread brings 16 bytes of four cells and four values of two heads for every 32 values of the rows
    const size_t rb = row_bytes(Row::fp16, width, 0);
    const uint4* kr[4];
    const float4* qr[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) kr[i] = reinterpret_cast<const uint4*>(cache + static_cast<size_t>(cid[i * 32 + (t >> 2)]) * rb) + (t & 3);
#pragma unroll
    for (int i = 0; i < 2; ++i) qr[i] = reinterpret_cast<const float4*>(q + (static_cast<size_t>(r) * heads + min(h0 + i * 16 + (t >> 3), heads - 1)) * width) + (t & 7);
    uint4 kv[4];
    float4 qv[2];
    const auto read = [&](int e) {
#pragma unroll
        for (int i = 0; i < 4; ++i) kv[i] = kr[i][e / 8];
#pragma unroll
        for (int i = 0; i < 2; ++i) qv[i] = qr[i][e / 4];
    };
    const uint32_t* kw = reinterpret_cast<const uint32_t*>(ks[warp * 8 * kCellTiles + g]) + p;   // this lane's cell row and values of the first product
    const uint32_t* qw = reinterpret_cast<const uint32_t*>(qs[0][g]) + p;
    constexpr int kRow = kPitch * 4, kHalf = kHeads * kRow;   // in words
    float c[kHeadTiles][kCellTiles][4];
#pragma unroll
    for (int i = 0; i < kHeadTiles * kCellTiles * 4; ++i) c[i / (kCellTiles * 4)][i / 4 % kCellTiles][i % 4] = 0.0f;
    read(0);
    for (int e = 0; e < width; e += kValues) {
#pragma unroll
        for (int i = 0; i < 4; ++i) ks[i * 32 + (t >> 2)][t & 3] = kv[i];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int h = i * 16 + (t >> 3), at = t & 7;
            reinterpret_cast<uint2*>(qs[0][h])[at] = make_uint2(pack(qv[i].x, qv[i].y), pack(qv[i].z, qv[i].w));
            reinterpret_cast<uint2*>(qs[1][h])[at] = make_uint2(pack_rest(qv[i].x, qv[i].y), pack_rest(qv[i].z, qv[i].w));
        }
        __syncthreads();
        if (e + kValues < width) read(e + kValues);   // on their way while these are multiplied
#pragma unroll
        for (int s = 0; s < kValues / 2; s += 4) {
            uint32_t a[kHeadTiles][4], b[kCellTiles];
#pragma unroll
            for (int m = 0; m < kHeadTiles; ++m)
#pragma unroll
                for (int i = 0; i < 4; ++i) a[m][i] = qw[(i >> 1) * kHalf + (m * 16 + (i & 1) * 8) * kRow + s];
#pragma unroll
            for (int k = 0; k < kCellTiles; ++k) b[k] = kw[k * 8 * kRow + s];
#pragma unroll
            for (int m = 0; m < kHeadTiles; ++m)
#pragma unroll
                for (int k = 0; k < kCellTiles; ++k) {
                    product(c[m][k], a[m][0], a[m][1], b[k]);
                    product(c[m][k], a[m][2], a[m][3], b[k]);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < kHeadTiles; ++m)
#pragma unroll
        for (int k = 0; k < kCellTiles; ++k)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int h = h0 + m * 16 + g + (i >> 1) * 8, j = j0 + (warp * kCellTiles + k) * 8 + 2 * p + (i & 1);
                if (h < heads && j < n) work[(static_cast<size_t>(r) * heads + h) * most + j] = c[m][k][i] * scale;
            }
}

// A block per head (x) and row (y): the scores become weights, exp(score - largest); inv [row][head] = 1 / (their sum
// and the sink's).
__global__ void __launch_bounds__(kWeighThreads) weights_kernel(Cells cells, const float* __restrict__ sinks, int heads, int most, float* __restrict__ work,
                                                           float* __restrict__ inv) {
    __shared__ float red[kWeighThreads / 32];
    const int h = blockIdx.x, r = blockIdx.y;
    const size_t at = static_cast<size_t>(r) * heads + h;
    const float share = weigh(work + at * most, cells.count[r], sinks[h], red, kWeighThreads);
    if (threadIdx.x == 0) inv[at] = share;
}

// A block per 256 latent values (x), row (y) and 32 heads (z): out [row][head][rank] = inv * sum over the cells of weight *
// value. A lane reads 8 neighbouring values of its two cells of a step and gives each of the warp's products one of them.
__global__ void __launch_bounds__(kThreads) sums_kernel(const uint8_t* __restrict__ cache, Cells cells, int ring, int heads, int rank, int width, int most,
                                                        const float* __restrict__ work, const float* __restrict__ inv, float* __restrict__ out) {
    constexpr int kPitch = kBatch / 2 + 4;   // in words: 16 bytes behind the weights, as in the scores
    __shared__ uint32_t ps[kHeads][kPitch];
    __shared__ int cid[kBatch];
    const int r = blockIdx.y, n = cells.count[r], t = threadIdx.x, lane = t & 31, g = lane >> 2, p = lane & 3;
    const int e0 = static_cast<int>(blockIdx.x) * kSumValues + (t >> 5) * 8 * kValueTiles + 8 * g, h0 = static_cast<int>(blockIdx.z) * kHeads;
    const size_t rb = row_bytes(Row::fp16, width, 0);
    const uint8_t* values = cache + static_cast<size_t>(e0) * 2;
    const float* wr = work + (static_cast<size_t>(r) * heads) * most;
    float c[kHeadTiles][kValueTiles][4];
#pragma unroll
    for (int i = 0; i < kHeadTiles * kValueTiles * 4; ++i) c[i / (kValueTiles * 4)][i / 4 % kValueTiles][i % 4] = 0.0f;
    for (int j0 = 0; j0 < n; j0 += kBatch) {
        __syncthreads();
        if (t < kBatch) cid[t] = cell_of(cells, ring, r, min(j0 + t, n - 1));
        // past the row's cells: weight 0 on the last cell again
        for (int i = t; i < kHeads * kBatch / 2; i += kThreads) {
            const int h = i / (kBatch / 2), at = i % (kBatch / 2), j = j0 + 2 * at;
            const float* w = wr + static_cast<size_t>(min(h0 + h, heads - 1)) * most;
            ps[h][at] = pack(j < n ? w[j] : 0.0f, j + 1 < n ? w[j + 1] : 0.0f);
        }
        __syncthreads();
        for (int b = 0; b < kBatch && j0 + b < n; b += 8 * kAhead) {
            uint4 va[kAhead], vb[kAhead];
#pragma unroll
            for (int i = 0; i < kAhead; ++i) {
                const int j = b + 8 * i + 2 * p;
                va[i] = *reinterpret_cast<const uint4*>(values + static_cast<size_t>(cid[j]) * rb);
                vb[i] = *reinterpret_cast<const uint4*>(values + static_cast<size_t>(cid[j + 1]) * rb);
            }
#pragma unroll
            for (int i = 0; i < kAhead; ++i) {
                if (j0 + b + 8 * i >= n) break;
                const int at = (b + 8 * i) / 2 + p;
                const uint32_t x[4] = {va[i].x, va[i].y, va[i].z, va[i].w}, y[4] = {vb[i].x, vb[i].y, vb[i].z, vb[i].w};
                uint32_t a[kHeadTiles][2];
#pragma unroll
                for (int m = 0; m < kHeadTiles; ++m) a[m][0] = ps[m * 16 + g][at], a[m][1] = ps[m * 16 + g + 8][at];
#pragma unroll
                for (int k = 0; k < kValueTiles; ++k) {
                    const uint32_t v = k & 1 ? (x[k >> 1] >> 16) | (y[k >> 1] & 0xffff0000u) : (x[k >> 1] & 0xffffu) | (y[k >> 1] << 16);
#pragma unroll
                    for (int m = 0; m < kHeadTiles; ++m) product(c[m][k], a[m][0], a[m][1], v);
                }
            }
        }
    }
    // value k of the eight that lane group `col` reads is column `col` of product k
    const int first = e0 - 8 * g + 16 * p;
#pragma unroll
    for (int m = 0; m < kHeadTiles; ++m)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int h = h0 + m * 16 + g + (i >> 1) * 8;
            if (h >= heads) continue;
            const float share = inv[static_cast<size_t>(r) * heads + h];
            float* o = out + (static_cast<size_t>(r) * heads + h) * rank + first + (i & 1) * 8;
#pragma unroll
            for (int k = 0; k < kValueTiles; ++k) o[k] = c[m][k][i] * share;
        }
}

}  // namespace

bool attend_cores_ok(const Cache& c) { return c.row == Row::fp16 && core::device_tensor_cores(); }

void attend_cores(const Shape& s, const Cache& c, const float* q, const Cells& cells, const float* sinks, int rows, int most_cells, void* work, float* out, void* stream) {
    if (rows <= 0) return;
    if (s.rank < kSumValues || s.rank > kMostRank || s.rank % kSumValues != 0 || (s.rank + s.rot) % kValues != 0 || s.rot < 0 || s.rot > kMostRot || s.heads < 1)
        throw std::invalid_argument("mla: tensor cores take a latent in whole 256s and rows in whole 32s");
    if (!attend_cores_ok(c)) throw std::invalid_argument("mla: attend_cores needs FP16 rows and a card with FP16 tensor cores");
    const auto st = static_cast<cudaStream_t>(stream);
    const int W = s.rank + s.rot;
    const unsigned head_tiles = static_cast<unsigned>((s.heads + kHeads - 1) / kHeads), R = static_cast<unsigned>(rows);
    float* w = static_cast<float*>(work);
    float* inv = w + static_cast<size_t>(rows) * s.heads * most_cells;
    scores_kernel<<<dim3(static_cast<unsigned>((most_cells + kCells - 1) / kCells), R, head_tiles), kThreads, 0, st>>>(q, c.rows, cells, c.ring, s.heads, W, s.scale,
                                                                                                                         most_cells, w);
    check("mla::attend_cores (scores)");
    weights_kernel<<<dim3(static_cast<unsigned>(s.heads), R), kWeighThreads, 0, st>>>(cells, sinks, s.heads, most_cells, w, inv);
    check("mla::attend_cores (weights)");
    sums_kernel<<<dim3(static_cast<unsigned>(s.rank / kSumValues), R, head_tiles), kThreads, 0, st>>>(c.rows, cells, c.ring, s.heads, s.rank, W, most_cells, w, inv, out);
    check("mla::attend_cores (sums)");
}

}  // namespace basalt::oldgpu::mla
