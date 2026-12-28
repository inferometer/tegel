// src/oldgpu/pooled_index.cu - see pooled_index.hpp.
#include "oldgpu/pooled_index.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::oldgpu::index {
namespace {

constexpr int kSelThreads = 1024;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_tree(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
/// A block of `dim` threads (whole warps): the sum of every thread's v, warps in order.
__device__ __forceinline__ float block_sum(float v, float* red, int warps) {
    v = warp_tree(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.0f;
    for (int i = 0; i < warps; ++i) r += red[i];
    __syncthreads();
    return r;
}

// A block of dim threads a row: thread o computes output o of both products, element after element.
__global__ void __launch_bounds__(kMostDim) raw_kernel(const float* __restrict__ k, const float* __restrict__ k_norm, const float* __restrict__ wv,
                                                       const float* __restrict__ wg, const int32_t* __restrict__ pos, int dim, float eps, int ring,
                                                       float* __restrict__ values, float* __restrict__ gates) {
    __shared__ float red[kMostDim / 32], xn[kMostDim];
    const int r = blockIdx.x, o = threadIdx.x;
    const float x = k[static_cast<size_t>(r) * dim + o];
    const float ss = block_sum(x * x, red, dim / 32);
    xn[o] = (x * (1.0f / sqrtf(ss / static_cast<float>(dim) + eps))) * k_norm[o];
    __syncthreads();
    float v = 0.0f, g = 0.0f;
    const float *rv = wv + static_cast<size_t>(o) * dim, *rg = wg + static_cast<size_t>(o) * dim;
    for (int c = 0; c < dim; ++c) v = fmaf(rv[c], xn[c], v), g = fmaf(rg[c], xn[c], g);
    const size_t cell = static_cast<size_t>(pos[r] % ring);
    values[cell * dim + o] = v, gates[cell * dim + o] = g;
}

struct Turn {
    float inv[32];
    const int32_t* cell_pos;
    int sec_h, sec_w;
};
__device__ __forceinline__ int axis_pos(const Turn& t, int pos, int i) {
    if (t.cell_pos == nullptr) return pos;
    const int32_t* p = t.cell_pos + static_cast<size_t>(pos) * 3;
    if (i % 3 == 1 && i < 3 * t.sec_h) return p[1];
    if (i % 3 == 2 && i < 3 * t.sec_w) return p[2];
    return p[0];
}

// A block of dim threads a group.
__global__ void __launch_bounds__(kMostDim) pool_kernel(const float* __restrict__ values, const float* __restrict__ gates, const float* __restrict__ ape,
                                                        const float* __restrict__ norm_w, int dim, int rot, int n_pool, float eps, Turn turn, int ring,
                                                        int first_pos, __half* __restrict__ pooled) {
    __shared__ float red[kMostDim / 32], row[kMostDim];
    const int d = threadIdx.x, group_pos = first_pos + blockIdx.x * n_pool;
    const size_t cell0 = static_cast<size_t>(group_pos % ring);
    float lg[kMostPool], top = -INFINITY;
    for (int j = 0; j < n_pool; ++j) {
        lg[j] = gates[(cell0 + j) * dim + d] + ape[static_cast<size_t>(j) * dim + d];
        top = fmaxf(top, lg[j]);
    }
    float sum = 0.0f, acc = 0.0f;
    for (int j = 0; j < n_pool; ++j) {
        lg[j] = expf(lg[j] - top);
        sum += lg[j];
    }
    for (int j = 0; j < n_pool; ++j) acc = fmaf(lg[j] / sum, values[(cell0 + j) * dim + d], acc);
    const float ss = block_sum(acc * acc, red, dim / 32);
    row[d] = (acc * (1.0f / sqrtf(ss / static_cast<float>(dim) + eps))) * norm_w[d];
    __syncthreads();
    if (d < rot / 2) {
        float* p = row + dim - rot;
        const float theta = static_cast<float>(axis_pos(turn, group_pos, d)) * turn.inv[d];
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const float x0 = p[2 * d], x1 = p[2 * d + 1];
        p[2 * d] = fmaf(x0, cs, -(x1 * sn));
        p[2 * d + 1] = fmaf(x0, sn, x1 * cs);
    }
    __syncthreads();
    pooled[static_cast<size_t>(group_pos / n_pool) * dim + d] = __float2half_rn(row[d]);
}

// A block per kScoreRows rows (y) and 256 groups (x); a thread a group: its key once, for each of the rows that score it.
__global__ void __launch_bounds__(256) scores_kernel(const float* __restrict__ q, const float* __restrict__ w, float w_scale, const __half* __restrict__ pooled,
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

/// Larger floats give larger keys; -0 sorts below +0, as the comparison of the bits does after this.
__device__ __forceinline__ uint32_t order_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
}

// A block a row. The keep-th largest key by four passes of 256 bins; then the groups above it and the first equals in
// group order, each thread a run of consecutive groups.
__global__ void __launch_bounds__(kSelThreads) select_kernel(const float* __restrict__ scores, int64_t stride, const int32_t* __restrict__ meta, int keep, int pool,
                                                             int32_t* __restrict__ cells, int cells_stride) {
    __shared__ int hist[256];
    __shared__ int above[kSelThreads], same[kSelThreads];
    __shared__ uint32_t prefix_s, mask_s;
    __shared__ int need_s;
    const int row = blockIdx.x, t = threadIdx.x;
    const int n = meta[row * 3];
    if (n <= keep) return;
    const float* s = scores + static_cast<size_t>(row) * stride;
    int32_t* out = cells + static_cast<size_t>(row) * cells_stride;
    if (t == 0) prefix_s = 0, mask_s = 0, need_s = keep;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (t < 256) hist[t] = 0;
        __syncthreads();
        const uint32_t prefix = prefix_s, mask = mask_s;
        for (int i = t; i < n; i += kSelThreads) {
            const uint32_t k = order_key(s[i]);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (t == 0) {   // the bin that holds the need-th largest of those that match the prefix
            int need = need_s, b = 255;
            for (; b > 0 && hist[b] < need; --b) need -= hist[b];
            need_s = need;
            prefix_s = prefix | (static_cast<uint32_t>(b) << shift);
            mask_s = mask | (0xffu << shift);
        }
        __syncthreads();
    }
    const uint32_t kth = prefix_s;   // the keep-th largest key; need_s of the groups equal to it are taken, the lowest first
    const int need = need_s;
    const int run = (n + kSelThreads - 1) / kSelThreads, i0 = t * run, i1 = min(n, i0 + run);
    int a = 0, e = 0;
    for (int i = i0; i < i1; ++i) {
        const uint32_t k = order_key(s[i]);
        a += k > kth, e += k == kth;
    }
    above[t] = a, same[t] = e;
    __syncthreads();
    if (t == 0) {   // the counts before each thread's run
        int sa = 0, se = 0;
        for (int i = 0; i < kSelThreads; ++i) {
            const int ca = above[i], ce = same[i];
            above[i] = sa, same[i] = se;
            sa += ca, se += ce;
        }
    }
    __syncthreads();
    int taken = above[t] + min(same[t], need), seen = same[t];
    for (int i = i0; i < i1; ++i) {
        const uint32_t k = order_key(s[i]);
        const bool take = k > kth || (k == kth && seen < need);
        seen += k == kth;
        if (!take) continue;
        for (int j = 0; j < pool; ++j) out[taken * pool + j] = i * pool + j;
        ++taken;
    }
    const int tail0 = meta[row * 3 + 1], tail_n = meta[row * 3 + 2];
    for (int j = t; j < tail_n; j += kSelThreads) out[keep * pool + j] = tail0 + j;
}

void check_shape(const Shape& s) {
    if (s.dim < 32 || s.dim > kMostDim || s.dim % 32 != 0 || s.heads < 1 || s.heads > kMostHeads || s.heads * s.dim > kMostHeads * 128 || s.pool < 1 || s.pool > kMostPool ||
        s.rot < 0 || s.rot > 64 || s.rot % 2 != 0 || s.rot > s.dim)
        throw std::invalid_argument("pooled_index: keys of 32 to 256 values in whole 32s, up to 16 heads of 128, groups of up to 8");
}
Turn turn_of(const Shape& s) {
    Turn t{};
    for (int i = 0; i < s.rot / 2; ++i) t.inv[i] = std::pow(s.base, -static_cast<float>(2 * i) / static_cast<float>(s.rot));
    t.cell_pos = s.cell_pos, t.sec_h = s.sec_h, t.sec_w = s.sec_w;
    return t;
}

}  // namespace

void raw_rows(const Shape& s, const float* k, const float* k_norm, const float* w_value, const float* w_gate, const int32_t* pos, int rows, int ring, float* values,
              float* gates, void* stream) {
    if (rows <= 0) return;
    check_shape(s);
    raw_kernel<<<rows, s.dim, 0, static_cast<cudaStream_t>(stream)>>>(k, k_norm, w_value, w_gate, pos, s.dim, s.eps, ring, values, gates);
    check("index::raw_rows");
}

void pool(const Shape& s, const float* values, const float* gates, const float* ape, const float* norm_w, int ring, int first_pos, int n_groups, uint16_t* pooled,
          void* stream) {
    if (n_groups <= 0) return;
    check_shape(s);
    if (ring % s.pool != 0 || first_pos % s.pool != 0) throw std::invalid_argument("pooled_index: a ring and a first position in whole groups");
    pool_kernel<<<n_groups, s.dim, 0, static_cast<cudaStream_t>(stream)>>>(values, gates, ape, norm_w, s.dim, s.rot, s.pool, s.eps, turn_of(s), ring, first_pos,
                                                                         reinterpret_cast<__half*>(pooled));
    check("index::pool");
}

void scores(const Shape& s, const float* q, const float* w, float w_scale, const uint16_t* pooled, const int32_t* meta, int rows, int keep, float* out, int64_t stride,
            void* stream) {
    if (rows <= 0 || stride <= 0) return;
    check_shape(s);
    const dim3 grid(static_cast<unsigned>((stride + 255) / 256), (rows + kScoreRows - 1) / kScoreRows);
    scores_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(q, w, w_scale, reinterpret_cast<const __half*>(pooled), meta, rows, keep, s.heads, s.dim, out, stride);
    check("index::scores");
}

void select(const float* scores, int64_t stride, const int32_t* meta, int rows, int keep, int pool, int32_t* cells, int cells_stride, void* stream) {
    if (rows <= 0) return;
    select_kernel<<<rows, kSelThreads, 0, static_cast<cudaStream_t>(stream)>>>(scores, stride, meta, keep, pool, cells, cells_stride);
    check("index::select");
}

}  // namespace basalt::oldgpu::index
