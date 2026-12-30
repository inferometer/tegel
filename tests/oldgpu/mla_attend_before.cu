// tests/oldgpu/mla_attend_before.cu - see mla_attend_before.hpp.
#include "mla_attend_before.hpp"
#include "oldgpu/latent.cuh"
#include "oldgpu/mla_cells.cuh"
#include "oldgpu/mla_rows.cuh"

#include <cuda_runtime.h>

#include <cmath>

namespace before {
namespace {

namespace latent = basalt::oldgpu::latent;
using namespace basalt::oldgpu::mla;
using latent::warp_tree;

constexpr int kThreads = 256, kWarps = kThreads / 32, kBatch = 64;

// A block per row (y) and HB heads (x). `work` holds a score, then a weight, for each (row, head, cell).
template <class R, int HB>
__global__ void __launch_bounds__(kThreads) attend_kernel(const float* __restrict__ q, const uint8_t* __restrict__ cache, Cells cells, int ring,
                                                          const float* __restrict__ sinks, int heads, int rank, int rot, float scale, int most,
                                                          float* __restrict__ work, float* __restrict__ out) {
    __shared__ float qs[HB * (kMostRank + kMostRot)];
    __shared__ float ps[HB][kBatch];
    __shared__ int cid[kBatch];
    __shared__ float red[kWarps], inv[HB];
    const int g = blockIdx.x, r = blockIdx.y, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int W = rank + rot, n = cells.count[r], h0 = g * HB;
    const float* qr = q + (static_cast<size_t>(r) * heads + h0) * W;
    for (int i = t; i < HB * W; i += kThreads) qs[i] = qr[i];
    __syncthreads();
    float* wr = work + (static_cast<size_t>(r) * heads + h0) * most;   // [HB][most]
    const size_t rb = R::bytes(rank, rot);
    // the scores: a warp a cell
    for (int j = warp; j < n; j += kWarps) {
        const uint8_t* row = cache + static_cast<size_t>(cell_of(cells, ring, r, j)) * rb;
        float acc[HB];
#pragma unroll
        for (int h = 0; h < HB; ++h) acc[h] = 0.0f;
        for (int e = lane; e < W; e += 32) {
            const float v = R::one(row, e, rank);
#pragma unroll
            for (int h = 0; h < HB; ++h) acc[h] = fmaf(qs[h * W + e], v, acc[h]);
        }
#pragma unroll
        for (int h = 0; h < HB; ++h) {
            const float sum = warp_tree(acc[h]);
            if (lane == 0) wr[static_cast<size_t>(h) * most + j] = sum * scale;
        }
    }
    __syncthreads();
    // each head's weights and their sum
    for (int h = 0; h < HB; ++h) {
        float* s = wr + static_cast<size_t>(h) * most;
        float top = -INFINITY;
        for (int j = t; j < n; j += kThreads) top = fmaxf(top, s[j]);
        top = fmaxf(latent::block_max(top, red, kWarps), sinks[h0 + h]);
        float sum = 0.0f;
        for (int j = t; j < n; j += kThreads) {
            const float p = expf(s[j] - top);
            s[j] = p;
            sum += p;
        }
        sum = latent::block_sum(sum, red, kWarps) + expf(sinks[h0 + h] - top);
        if (t == 0) inv[h] = 1.0f / sum;
    }
    __syncthreads();
    // the weighted sums: thread t owns latent values 2t and 2t + 1, cell after cell
    const int c0 = 2 * t;
    const bool mine = c0 < rank;
    float2 acc[HB];
#pragma unroll
    for (int h = 0; h < HB; ++h) acc[h] = make_float2(0.0f, 0.0f);
    for (int j0 = 0; j0 < n; j0 += kBatch) {
        const int m = min(kBatch, n - j0);
        __syncthreads();
        if (t < m) cid[t] = cell_of(cells, ring, r, j0 + t);
        for (int i = t; i < HB * kBatch; i += kThreads) {
            const int h = i / kBatch, j = i - h * kBatch;
            if (j < m) ps[h][j] = wr[static_cast<size_t>(h) * most + j0 + j];
        }
        __syncthreads();
        if (!mine) continue;
        for (int j = 0; j < m; ++j) {
            const float2 v = R::values(R::pair(cache + static_cast<size_t>(cid[j]) * rb, c0, rank));
#pragma unroll
            for (int h = 0; h < HB; ++h) {
                const float p = ps[h][j];
                acc[h].x = fmaf(p, v.x, acc[h].x), acc[h].y = fmaf(p, v.y, acc[h].y);
            }
        }
    }
    if (!mine) return;
#pragma unroll
    for (int h = 0; h < HB; ++h) {
        float* o = out + (static_cast<size_t>(r) * heads + h0 + h) * rank + c0;
        o[0] = acc[h].x * inv[h], o[1] = acc[h].y * inv[h];
    }
}

template <class R, int HB>
void launch(const Shape& s, const Cache& c, const float* q, const Cells& cells, const float* sinks, int rows, int most, void* work, float* out, void* stream) {
    attend_kernel<R, HB><<<dim3(s.heads / HB, rows), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(q, c.rows, cells, c.ring, sinks, s.heads, s.rank, s.rot, s.scale,
                                                                                                      most, static_cast<float*>(work), out);
}

}  // namespace

void attend(const Shape& s, const Cache& c, const float* q, const Cells& cells, const float* sinks, int rows, int most_cells, void* work, float* out, void* stream) {
    if (c.row == Row::fp8 && s.heads % 16 == 0) launch<Fp8Row, 16>(s, c, q, cells, sinks, rows, most_cells, work, out, stream);
    else if (c.row == Row::fp8) launch<Fp8Row, 8>(s, c, q, cells, sinks, rows, most_cells, work, out, stream);
    else if (s.heads % 16 == 0) launch<Fp16Row, 16>(s, c, q, cells, sinks, rows, most_cells, work, out, stream);
    else launch<Fp16Row, 8>(s, c, q, cells, sinks, rows, most_cells, work, out, stream);
}

}  // namespace before
