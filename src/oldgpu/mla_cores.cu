// src/oldgpu/mla_cores.cu - mla::attend_cores (mla.hpp): the latent attention of a long prompt's rows on FP16 tensor
// cores, sm_75 and later. Three launches over each row's own cells, so a row's bits do not depend on the rows beside it:
//
//   scores   a warp takes 16 heads of a row against 8 of its cells: 72 steps of 8 values. A query value goes in as two
//            FP16 halves (the rounded value, then what the rounding left), both products into the same FP32 sums; the
//            cells' rows are FP16 as they are cached. One rounding of the query failed for Qwen4's prompt attention at
//            60,000 tokens (oldgpu/main e3696ee09, which is newer than this file's base), so this form starts with two.
//   weights  FP32, as attend(): exp(score - largest), their sum with the sink.
//   sums     a warp takes 16 heads against 8 latent values over all the row's cells, 8 a step; a weight is rounded to
//            FP16 once (it is at most 1, and the rows it weighs are FP16 themselves).
//
// The products are m16n8k8 (FP16 in, FP32 sums), the form sm_75 has, so sm_75 and sm_86 run the same steps; the fragments
// are read from global memory directly. Nothing here is tuned: no staging in shared memory, no ldmatrix. The idea of
// tensor-core attention with a running FP32 softmax is attend_cores.cu's (NemoChonk); the two halves are Basalt's way for
// this model's indexer scores (docs/precision/hy4-flash.md, "Indexer pooled keys") and Tegel's for Qwen4's prompt attention.
#include "oldgpu/latent.cuh"
#include "oldgpu/mla.hpp"
#include "oldgpu/mla_cells.cuh"

#include "basalt/core/device.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::oldgpu::mla {
namespace {

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kTileHeads = 16;              ///< heads of a product (m)
constexpr int kTileCells = 8 * kWarps;      ///< cells a block of the scores takes, 8 a warp (n)
constexpr int kTileValues = 8 * kWarps;     ///< latent values a block of the sums takes, 8 a warp (n)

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

// A block per 64 cells (x), row (y) and 16 heads (z). work [row][head][most]: the scores.
__global__ void __launch_bounds__(kThreads) scores_kernel(const float* __restrict__ q, const uint8_t* __restrict__ cache, Cells cells, int ring, int heads, int width,
                                                          float scale, int most, float* __restrict__ work) {
    const int r = blockIdx.y, n = cells.count[r], lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int j0 = static_cast<int>(blockIdx.x) * kTileCells + static_cast<int>(threadIdx.x >> 5) * 8, h0 = static_cast<int>(blockIdx.z) * kTileHeads;
    if (j0 >= n) return;   // the whole warp
    // this lane's cell row (it holds values 2t, 2t + 1 of every step) and its two heads' queries; past the end the last
    // one again, whose sums are not stored
    const size_t rb = row_bytes(Row::fp16, width, 0);
    const uint16_t* key = reinterpret_cast<const uint16_t*>(cache + static_cast<size_t>(cell_of(cells, ring, r, min(j0 + g, n - 1))) * rb) + 2 * t;
    const int ha = h0 + g, hb = h0 + g + 8;
    const float* qa = q + (static_cast<size_t>(r) * heads + min(ha, heads - 1)) * width + 2 * t;
    const float* qb = q + (static_cast<size_t>(r) * heads + min(hb, heads - 1)) * width + 2 * t;
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int e = 0; e < width; e += 8) {
        const float a0 = qa[e], a1 = qa[e + 1], b0 = qb[e], b1 = qb[e + 1];
        const uint32_t k = *reinterpret_cast<const uint32_t*>(key + e);
        product(c, pack(a0, a1), pack(b0, b1), k);
        product(c, pack_rest(a0, a1), pack_rest(b0, b1), k);
    }
    const int ja = j0 + 2 * t;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int h = i < 2 ? ha : hb, j = ja + (i & 1);
        if (h < heads && j < n) work[(static_cast<size_t>(r) * heads + h) * most + j] = c[i] * scale;
    }
}

// A block per head (x) and row (y): the scores become weights, exp(score - largest); inv [row][head] = 1 / (their sum
// and the sink's).
__global__ void __launch_bounds__(kThreads) weights_kernel(Cells cells, const float* __restrict__ sinks, int heads, int most, float* __restrict__ work,
                                                           float* __restrict__ inv) {
    __shared__ float red[kWarps];
    const int h = blockIdx.x, r = blockIdx.y, t = threadIdx.x, n = cells.count[r];
    float* s = work + (static_cast<size_t>(r) * heads + h) * most;
    float top = -INFINITY;
    for (int j = t; j < n; j += kThreads) top = fmaxf(top, s[j]);
    top = fmaxf(latent::block_max(top, red, kWarps), sinks[h]);
    float sum = 0.0f;
    for (int j = t; j < n; j += kThreads) {
        const float p = expf(s[j] - top);
        s[j] = p;
        sum += p;
    }
    sum = latent::block_sum(sum, red, kWarps) + expf(sinks[h] - top);
    if (t == 0) inv[static_cast<size_t>(r) * heads + h] = 1.0f / sum;
}

// A block per 64 latent values (x), row (y) and 16 heads (z): out [row][head][rank] = inv * sum over the cells of weight * value.
__global__ void __launch_bounds__(kThreads) sums_kernel(const uint8_t* __restrict__ cache, Cells cells, int ring, int heads, int rank, int width, int most,
                                                        const float* __restrict__ work, const float* __restrict__ inv, float* __restrict__ out) {
    const int r = blockIdx.y, n = cells.count[r], lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int e0 = static_cast<int>(blockIdx.x) * kTileValues + static_cast<int>(threadIdx.x >> 5) * 8, h0 = static_cast<int>(blockIdx.z) * kTileHeads;
    const size_t rb = row_bytes(Row::fp16, width, 0);
    const int ha = h0 + g, hb = h0 + g + 8;
    const float* pa = work + (static_cast<size_t>(r) * heads + min(ha, heads - 1)) * most;
    const float* pb = work + (static_cast<size_t>(r) * heads + min(hb, heads - 1)) * most;
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int j0 = 0; j0 < n; j0 += 8) {
        // this lane's two cells of the step: their weights for its two heads, and latent value e0 + g of each. Past the
        // row's cells: weight 0 on the last cell again
        const int ja = j0 + 2 * t, jb = ja + 1;
        const bool in_a = ja < n, in_b = jb < n;
        const uint16_t* va = reinterpret_cast<const uint16_t*>(cache + static_cast<size_t>(cell_of(cells, ring, r, min(ja, n - 1))) * rb);
        const uint16_t* vb = reinterpret_cast<const uint16_t*>(cache + static_cast<size_t>(cell_of(cells, ring, r, min(jb, n - 1))) * rb);
        const uint32_t v = static_cast<uint32_t>(va[e0 + g]) | (static_cast<uint32_t>(vb[e0 + g]) << 16);
        product(c, pack(in_a ? pa[ja] : 0.0f, in_b ? pa[jb] : 0.0f), pack(in_a ? pb[ja] : 0.0f, in_b ? pb[jb] : 0.0f), v);
    }
    const int ea = e0 + 2 * t;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int h = i < 2 ? ha : hb;
        if (h < heads) out[(static_cast<size_t>(r) * heads + h) * rank + ea + (i & 1)] = c[i] * inv[static_cast<size_t>(r) * heads + h];
    }
}

}  // namespace

bool attend_cores_ok(const Cache& c) { return c.row == Row::fp16 && core::device_tensor_cores(); }

size_t attend_cores_work_bytes(int heads, int cells, int rows) { return attend_work_bytes(heads, cells, rows) + static_cast<size_t>(rows) * heads * sizeof(float); }

void attend_cores(const Shape& s, const Cache& c, const float* q, const Cells& cells, const float* sinks, int rows, int most_cells, void* work, float* out, void* stream) {
    if (rows <= 0) return;
    if (s.rank < 64 || s.rank > kMostRank || s.rank % kTileValues != 0 || (s.rank + s.rot) % 8 != 0 || s.rot < 0 || s.rot > kMostRot || s.heads < 1)
        throw std::invalid_argument("mla: tensor cores take a latent in whole 64s and rows in whole 8s");
    if (!attend_cores_ok(c)) throw std::invalid_argument("mla: attend_cores needs FP16 rows and a card with FP16 tensor cores");
    const auto st = static_cast<cudaStream_t>(stream);
    const int W = s.rank + s.rot;
    const unsigned head_tiles = static_cast<unsigned>((s.heads + kTileHeads - 1) / kTileHeads), R = static_cast<unsigned>(rows);
    float* w = static_cast<float*>(work);
    float* inv = w + static_cast<size_t>(rows) * s.heads * most_cells;
    scores_kernel<<<dim3(static_cast<unsigned>((most_cells + kTileCells - 1) / kTileCells), R, head_tiles), kThreads, 0, st>>>(q, c.rows, cells, c.ring, s.heads, W, s.scale,
                                                                                                                         most_cells, w);
    check("mla::attend_cores (scores)");
    weights_kernel<<<dim3(static_cast<unsigned>(s.heads), R), kThreads, 0, st>>>(cells, sinks, s.heads, most_cells, w, inv);
    check("mla::attend_cores (weights)");
    sums_kernel<<<dim3(static_cast<unsigned>(s.rank / kTileValues), R, head_tiles), kThreads, 0, st>>>(c.rows, cells, c.ring, s.heads, s.rank, W, most_cells, w, inv, out);
    check("mla::attend_cores (sums)");
}

}  // namespace basalt::oldgpu::mla
