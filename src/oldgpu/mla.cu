// src/oldgpu/mla.cu - see mla.hpp. Plain FP32 for every family.
#include "oldgpu/mla.hpp"
#include "oldgpu/mla_math.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::oldgpu::mla {
namespace {

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kBatch = 64;   // cells whose weights a block holds at once

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_tree(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;   // lane 0 has the sum
}
/// The block's sum of every thread's `v`: the lanes of a warp pairwise, the warps in order. Every thread gets it.
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_tree(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.0f;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) r += red[i];
    __syncthreads();
    return r;
}
__device__ __forceinline__ float block_max(float v, float* red) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = red[0];
#pragma unroll
    for (int i = 1; i < kWarps; ++i) r = fmaxf(r, red[i]);
    __syncthreads();
    return r;
}

struct Turn {
    float inv[kMostRot / 2];   ///< base^(-2i / rot)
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
/// Pair i of a row at `pos`.
__device__ __forceinline__ void turn_pair(const Turn& t, int pos, int i, float x0, float x1, float& o0, float& o1) {
    const float theta = static_cast<float>(axis_pos(t, pos, i)) * t.inv[i];
    float sn, cs;
    sincosf(theta, &sn, &cs);
    o0 = fmaf(x0, cs, -(x1 * sn));
    o1 = fmaf(x0, sn, x1 * cs);
}

// ---- how a kernel reads a cached row ------------------------------------------------------------------------------------
struct Fp16Row {
    static __device__ __forceinline__ size_t bytes(int rank, int rot) { return row_bytes(Row::fp16, rank, rot); }
    static __device__ __forceinline__ float one(const uint8_t* row, int e, int) { return __half2float(reinterpret_cast<const __half*>(row)[e]); }
    /// Latent values e and e + 1, e even.
    static __device__ __forceinline__ float2 two(const uint8_t* row, int e, int) { return __half22float2(reinterpret_cast<const __half2*>(row)[e >> 1]); }
};
struct Fp8Row {
    static __device__ __forceinline__ size_t bytes(int rank, int rot) { return row_bytes(Row::fp8, rank, rot); }
    static __device__ __forceinline__ float scale(const uint8_t* row, int e, int rank) { return reinterpret_cast<const float*>(row + rank)[e >> 7]; }
    static __device__ __forceinline__ float one(const uint8_t* row, int e, int rank) {
        if (e >= rank) return bf16_value(reinterpret_cast<const uint16_t*>(row + rank + (rank >> 7) * 4)[e - rank]);
        return e4m3_value(row[e]) * scale(row, e, rank);   // exact: a code times a power of two
    }
    static __device__ __forceinline__ float2 two(const uint8_t* row, int e, int rank) {
        const uint32_t c = reinterpret_cast<const uint16_t*>(row)[e >> 1];
        const float sc = scale(row, e, rank);
        return make_float2(e4m3_value(c & 0xffu) * sc, e4m3_value(c >> 8) * sc);
    }
};

// ---- store --------------------------------------------------------------------------------------------------------------
// A block a row. Element c of the latent adds its square to lane c % 256.
__global__ void __launch_bounds__(kThreads) store_kernel(const float* __restrict__ kv, int64_t ld, const float* __restrict__ norm_w, const int32_t* __restrict__ pos,
                                                         int rank, int rot, float eps, Turn turn, uint8_t* __restrict__ cache, int ring, bool fp8) {
    __shared__ float red[kWarps], lat[kMostRank], rp[kMostRot], top[kMostRank / 128];
    const int r = blockIdx.x, t = threadIdx.x, p = pos[r];
    const float* x = kv + static_cast<size_t>(r) * ld;
    float ss = 0.0f;
    for (int c = t; c < rank; c += kThreads) ss = fmaf(x[c], x[c], ss);
    ss = block_sum(ss, red);
    const float rs = 1.0f / sqrtf(ss / static_cast<float>(rank) + eps);
    for (int c = t; c < rank; c += kThreads) lat[c] = (x[c] * rs) * norm_w[c];
    if (t < rot / 2) turn_pair(turn, p, t, x[rank + 2 * t], x[rank + 2 * t + 1], rp[2 * t], rp[2 * t + 1]);
    __syncthreads();
    const size_t cell = ring > 0 ? static_cast<size_t>(p % ring) : static_cast<size_t>(p);
    if (!fp8) {
        __half* row = reinterpret_cast<__half*>(cache + cell * row_bytes(Row::fp16, rank, rot));
        for (int c = t; c < rank; c += kThreads) row[c] = __float2half_rn(lat[c]);
        if (t < rot) row[rank + t] = __float2half_rn(rp[t]);
        return;
    }
    uint8_t* row = cache + cell * row_bytes(Row::fp8, rank, rot);
    for (int c = t; c < rank; c += kThreads) lat[c] = bf16_value(bf16_of(lat[c]));
    __syncthreads();
    if (t < rank / 128) {   // a thread a scale: the largest magnitude of its 128 values
        float m = 0.0f;
        for (int c = 0; c < 128; ++c) m = fmaxf(m, fabsf(lat[t * 128 + c]));
        top[t] = fp8_scale(m);
    }
    __syncthreads();
    for (int c = t; c < rank; c += kThreads) row[c] = e4m3_code(lat[c] / top[c >> 7]);
    if (t < rank / 128) reinterpret_cast<float*>(row + rank)[t] = top[t];
    if (t < rot) reinterpret_cast<uint16_t*>(row + rank + (rank >> 7) * 4)[t] = bf16_of(rp[t]);
}

// A thread a pair; a block per head (x) and row (y).
__global__ void rotate_kernel(const float* __restrict__ in, int64_t in_head, int64_t in_row, const int32_t* __restrict__ pos, int rot, Turn turn,
                              float* __restrict__ out, int64_t out_head, int64_t out_row) {
    const int h = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
    if (i >= rot / 2) return;
    const float* x = in + static_cast<size_t>(r) * in_row + static_cast<size_t>(h) * in_head;
    float* y = out + static_cast<size_t>(r) * out_row + static_cast<size_t>(h) * out_head;
    float o0, o1;
    turn_pair(turn, pos[r], i, x[2 * i], x[2 * i + 1], o0, o1);
    y[2 * i] = o0, y[2 * i + 1] = o1;
}

// ---- attend -------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ int cell_of(const Cells& c, int ring, int r, int j) {
    const int first = c.first[r];
    if (first < 0) return c.list[static_cast<size_t>(r) * c.stride + j];
    return ring > 0 ? (first + j) % ring : first + j;
}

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
        top = fmaxf(block_max(top, red), sinks[h0 + h]);
        float sum = 0.0f;
        for (int j = t; j < n; j += kThreads) {
            const float p = expf(s[j] - top);
            s[j] = p;
            sum += p;
        }
        sum = block_sum(sum, red) + expf(sinks[h0 + h] - top);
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
            const float2 v = R::two(cache + static_cast<size_t>(cid[j]) * rb, c0, rank);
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

Turn turn_of(const Shape& s) {
    if (s.rot < 0 || s.rot > kMostRot || s.rot % 2 != 0) throw std::invalid_argument("mla: up to 64 rotated values, in pairs");
    Turn t{};
    for (int i = 0; i < s.rot / 2; ++i) t.inv[i] = std::pow(s.base, -static_cast<float>(2 * i) / static_cast<float>(s.rot));
    t.cell_pos = s.cell_pos, t.sec_h = s.sec_h, t.sec_w = s.sec_w;
    return t;
}
void check_shape(const Shape& s) {
    if (s.rank < 256 || s.rank > kMostRank || s.rank % 256 != 0 || s.heads < 8 || s.heads % 8 != 0)
        throw std::invalid_argument("mla: a latent of 256 or 512 values and heads in eights");
}

template <class R>
void launch_attend(const Shape& s, const Cache& c, const float* q, const Cells& cells, const float* sinks, int rows, int most, float* work, float* out, cudaStream_t st) {
    if (s.heads % 16 == 0)
        attend_kernel<R, 16><<<dim3(s.heads / 16, rows), kThreads, 0, st>>>(q, c.rows, cells, c.ring, sinks, s.heads, s.rank, s.rot, s.scale, most, work, out);
    else
        attend_kernel<R, 8><<<dim3(s.heads / 8, rows), kThreads, 0, st>>>(q, c.rows, cells, c.ring, sinks, s.heads, s.rank, s.rot, s.scale, most, work, out);
}

}  // namespace

void store(const Shape& s, const float* kv, int64_t ld, const float* norm_w, const int32_t* pos, int rows, const Cache& c, void* stream) {
    if (rows <= 0) return;
    check_shape(s);
    store_kernel<<<rows, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(kv, ld, norm_w, pos, s.rank, s.rot, s.eps, turn_of(s), c.rows, c.ring, c.row == Row::fp8);
    check("mla::store");
}

void rotate(const Shape& s, const float* in, int64_t in_head, int64_t in_row, const int32_t* pos, int rows, float* out, int64_t out_head, int64_t out_row, void* stream) {
    if (rows <= 0 || s.rot == 0) return;
    rotate_kernel<<<dim3(s.heads, rows), 32, 0, static_cast<cudaStream_t>(stream)>>>(in, in_head, in_row, pos, s.rot, turn_of(s), out, out_head, out_row);
    check("mla::rotate");
}

size_t attend_work_bytes(int heads, int cells, int rows) { return static_cast<size_t>(rows) * heads * cells * sizeof(float); }

void attend(const Shape& s, const Cache& c, const float* q, const Cells& cells, const float* sinks, int rows, int most_cells, void* work, float* out, void* stream) {
    if (rows <= 0) return;
    check_shape(s);
    const auto st = static_cast<cudaStream_t>(stream);
    if (c.row == Row::fp8) launch_attend<Fp8Row>(s, c, q, cells, sinks, rows, most_cells, static_cast<float*>(work), out, st);
    else launch_attend<Fp16Row>(s, c, q, cells, sinks, rows, most_cells, static_cast<float*>(work), out, st);
    check("mla::attend");
}

}  // namespace basalt::oldgpu::mla
