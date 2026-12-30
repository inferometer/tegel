// src/oldgpu/pooled_index.cu - see pooled_index.hpp.
#include "oldgpu/pooled_index.hpp"
#include "oldgpu/latent.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::oldgpu::index {
namespace {

using latent::axis_pos, latent::block_sum, latent::Turn, latent::turn_of, latent::warp_tree;

constexpr int kSelThreads = 1024;
constexpr int kMostScoreThreads = 128;
constexpr int kAloneRows = 8;   ///< up to this many rows a block has one row and 64 groups, so that a written token's blocks fill the card

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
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

// A block per R rows (y) and G groups a thread (x). A thread reads 32 bytes of each of its keys at a time, the next ones
// while it adds these; a query value it reads serves all its groups, and every head's sum runs beside the others.
template <int R, int G>
__global__ void __launch_bounds__(kMostScoreThreads) scores_kernel(const float* __restrict__ q, const float* __restrict__ w, float w_scale, const uint4* __restrict__ pooled,
                                                                   const int32_t* __restrict__ meta, int rows, int keep, int heads, int dim, float* __restrict__ out,
                                                                   int64_t stride) {
    __shared__ float4 qs[R][kMostHeads * 128 / 4];
    __shared__ float ws[R][kMostHeads];
    const int r0 = blockIdx.y * R, n = min(R, rows - r0), t = threadIdx.x, threads = blockDim.x, hd = heads * dim;
    int most = 0;
    for (int r = 0; r < n; ++r) most = max(most, meta[(r0 + r) * 3] > keep ? meta[(r0 + r) * 3] : 0);
    const int g0 = static_cast<int>(blockIdx.x) * threads * G;
    if (g0 >= most) return;
    for (int i = t; i < n * hd / 4; i += threads) qs[i / (hd / 4)][i % (hd / 4)] = reinterpret_cast<const float4*>(q + static_cast<size_t>(r0) * hd)[i];
    if (t < n * heads) ws[t / heads][t % heads] = w[static_cast<size_t>(r0) * heads + t] * w_scale;
    __syncthreads();
    const int g = g0 + t * G;
    if (g >= most) return;
    const uint4* key[G];
#pragma unroll
    for (int i = 0; i < G; ++i) key[i] = pooled + static_cast<size_t>(min(g + i, most - 1)) * (dim / 8);
    uint4 now[G][2], next[G][2];
    const auto read = [&](int d) {
#pragma unroll
        for (int i = 0; i < G; ++i) next[i][0] = key[i][d / 8], next[i][1] = key[i][d / 8 + 1];
    };
    float dot[kMostHeads][R][G];
#pragma unroll
    for (int i = 0; i < kMostHeads * R * G; ++i) dot[i / (R * G)][i / G % R][i % G] = 0.0f;
    read(0);
    for (int d = 0; d < dim; d += 16) {
#pragma unroll
        for (int i = 0; i < G; ++i) now[i][0] = next[i][0], now[i][1] = next[i][1];
        if (d + 16 < dim) read(d + 16);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 lo[G], hi[G];
#pragma unroll
            for (int i = 0; i < G; ++i) {
                const uint4& v = now[i][k >> 1];
                const uint32_t a = k & 1 ? v.z : v.x, b = k & 1 ? v.w : v.y;
                lo[i] = __half22float2(*reinterpret_cast<const __half2*>(&a)), hi[i] = __half22float2(*reinterpret_cast<const __half2*>(&b));
            }
#pragma unroll
            for (int h = 0; h < kMostHeads; ++h) {
                if (h >= heads) break;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float4 x = qs[r][(h * dim + d) / 4 + k];
#pragma unroll
                    for (int i = 0; i < G; ++i) dot[h][r][i] = fmaf(x.w, hi[i].y, fmaf(x.z, hi[i].x, fmaf(x.y, lo[i].y, fmaf(x.x, lo[i].x, dot[h][r][i]))));
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= n) return;
        const int groups = meta[(r0 + r) * 3];
        if (groups <= keep) continue;
#pragma unroll
        for (int i = 0; i < G; ++i) {
            float total = 0.0f;
#pragma unroll
            for (int h = 0; h < kMostHeads; ++h) {
                if (h >= heads) break;
                total = fmaf(ws[r][h], fmaxf(dot[h][r][i], 0.0f), total);
            }
            if (g + i < groups) out[static_cast<size_t>(r0 + r) * stride + g + i] = total;
        }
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
    if (reinterpret_cast<uintptr_t>(q) % 16 != 0 || reinterpret_cast<uintptr_t>(pooled) % 16 != 0) throw std::invalid_argument("pooled_index: queries and keys on 16 bytes");
    const auto launch = [&](auto kernel, int per_block, int groups, int threads) {
        const dim3 grid(static_cast<unsigned>((stride + groups - 1) / groups), static_cast<unsigned>((rows + per_block - 1) / per_block));
        kernel<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(q, w, w_scale, reinterpret_cast<const uint4*>(pooled), meta, rows, keep, s.heads, s.dim, out, stride);
    };
    if (rows <= kAloneRows) launch(scores_kernel<1, 1>, 1, 64, 64);
    else launch(scores_kernel<2, 4>, 2, 4 * kMostScoreThreads, kMostScoreThreads);
    check("index::scores");
}

void select(const float* scores, int64_t stride, const int32_t* meta, int rows, int keep, int pool, int32_t* cells, int cells_stride, void* stream) {
    if (rows <= 0) return;
    select_kernel<<<rows, kSelThreads, 0, static_cast<cudaStream_t>(stream)>>>(scores, stride, meta, keep, pool, cells, cells_stride);
    check("index::select");
}

}  // namespace basalt::oldgpu::index
