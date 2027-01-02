// tests/oldgpu/pooled_index_before.cu - index::scores as it was before a thread took several groups and read their keys 32
// bytes at a time, for pooled_index_parity.cpp: its bits and its time.
#include "oldgpu/pooled_index.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace before {
namespace {

using namespace basalt::oldgpu::index;
constexpr int kScoreRows = 4;

// A block per kScoreRows rows (y) and 256 groups (x); a thread a group: its key once, for each of the rows that score it.
__global__ void __launch_bounds__(256) former_scores_kernel(const float* __restrict__ q, const float* __restrict__ w, float w_scale, const __half* __restrict__ pooled,
                                                     const int32_t* __restrict__ meta, int rows, int keep, int heads, int dim, float* __restrict__ out, int64_t stride) {
    __shared__ float qs[kScoreRows][kMostHeads * 128 + kMostHeads];
    const int r0 = blockIdx.y * kScoreRows, n = min(kScoreRows, rows - r0), t = threadIdx.x, hd = heads * dim;
    int most = 0;
    for (int r = 0; r < n; ++r) most = max(most, meta[(r0 + r) * 3] > keep ? meta[(r0 + r) * 3] : 0);
    if (static_cast<int>(blockIdx.x) * 256 >= most) return;
    for (int i = t; i < n * (hd + heads); i += 256) {
        const int r = i / (hd + heads), c = i - r * (hd + heads);
        qs[r][c] = c < hd ? q[static_cast<size_t>(r0 + r) * hd + c] : w[static_cast<size_t>(r0 + r) * heads + (c - hd)] * w_scale;
    }
    __syncthreads();
    const int g = blockIdx.x * 256 + t;
    if (g >= most) return;
    const __half2* key = reinterpret_cast<const __half2*>(pooled + static_cast<size_t>(g) * dim);
    float total[kScoreRows];
#pragma unroll
    for (int r = 0; r < kScoreRows; ++r) total[r] = 0.0f;
    for (int h = 0; h < heads; ++h) {
        float dot[kScoreRows];
#pragma unroll
        for (int r = 0; r < kScoreRows; ++r) dot[r] = 0.0f;
        for (int i = 0; i < dim / 2; ++i) {
            const float2 kv = __half22float2(key[i]);
#pragma unroll
            for (int r = 0; r < kScoreRows; ++r) {
                dot[r] = fmaf(qs[r][h * dim + 2 * i], kv.x, dot[r]);
                dot[r] = fmaf(qs[r][h * dim + 2 * i + 1], kv.y, dot[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < kScoreRows; ++r) total[r] = fmaf(qs[r][hd + h], fmaxf(dot[r], 0.0f), total[r]);
    }
    for (int r = 0; r < n; ++r) {
        const int groups = meta[(r0 + r) * 3];
        if (groups > keep && g < groups) out[static_cast<size_t>(r0 + r) * stride + g] = total[r];
    }
}

}  // namespace

void scores(const Shape& s, const float* q, const float* w, float w_scale, const uint16_t* pooled, const int32_t* meta, int rows, int keep, float* out, int64_t stride) {
    const dim3 grid(static_cast<unsigned>((stride + 255) / 256), (rows + kScoreRows - 1) / kScoreRows);
    former_scores_kernel<<<grid, 256>>>(q, w, w_scale, reinterpret_cast<const __half*>(pooled), meta, rows, keep, s.heads, s.dim, out, stride);
}

}  // namespace before
