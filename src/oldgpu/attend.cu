// src/oldgpu/attend.cu - see attend.hpp: the cache, the queries, and the attention in FP32.
#include "oldgpu/attend_cores.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::oldgpu::attention {
namespace {

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kPartKeys = 256;   ///< cells of a part
constexpr int kAtOnce = 8;       ///< rows whose parts the scratch holds

/// A head's softmax over a part's cells: the largest score, the sum of exp(score - largest) and the values' sum.
struct Part {
    float top, sum;
    float o[kDim];
};

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("attention ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float part[kWarps];
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    v = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) v += part[w];
    __syncthreads();
    return v;
}

/// Value t of a head [256], normed and turned.
__device__ __forceinline__ float norm_turn(const float* x, const float* norm, float eps, const float2* turn, int half) {
    __shared__ float first[kThreads / 2];
    const int t = threadIdx.x;
    const float inv = 1.0f / sqrtf(block_sum(x[t] * x[t]) / static_cast<float>(kDim) + eps), v = x[t] * inv * norm[t];
    if (t < 2 * half) first[t] = v;
    __syncthreads();
    if (t >= 2 * half) return v;
    const float2 a = turn[t < half ? t : t - half];
    return t < half ? fmaf(first[t], a.x, -(first[t + half] * a.y)) : fmaf(first[t - half], a.y, first[t] * a.x);
}

/// A block a head of a row.
__global__ void store_kernel(Shape s, Cache c, const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ k_norm, int64_t pos0) {
    const int t = threadIdx.x, g = blockIdx.x;
    const size_t r = blockIdx.y, from = (r * s.kv_heads + g) * kDim, to = (g * c.cells + pos0 + r) * kDim + t;
    const float x = norm_turn(k + from, k_norm, s.eps, reinterpret_cast<const float2*>(s.turn) + (pos0 + r) * (s.rot / 2), s.rot / 2);
    c.k[to] = __half_as_ushort(__float2half_rn(x));
    c.v[to] = __half_as_ushort(__float2half_rn(v[from + t]));
}
__global__ void queries_kernel(Shape s, const float* __restrict__ qg, const float* __restrict__ q_norm, int64_t pos0, float* __restrict__ q) {
    const size_t r = blockIdx.y, i = r * s.heads + blockIdx.x;
    q[i * kDim + threadIdx.x] = norm_turn(qg + i * 2 * kDim, q_norm, s.eps, reinterpret_cast<const float2*>(s.turn) + (pos0 + r) * (s.rot / 2), s.rot / 2);
}

/// Sums N values (a power of two, at most 32) over the warp, each into its own lanes: lane l ends with the sum of value
/// l * N / 32 in v[0]. The lanes pair up alike for every N.
template <int N, int O = 16>
__device__ __forceinline__ void warp_scatter_sum(float* v, int lane) {
    if constexpr (N > 1) {
        constexpr int H = N / 2;
        const bool up = lane & O;
#pragma unroll
        for (int i = 0; i < H; ++i) {
            const float mine = up ? v[i + H] : v[i], theirs = up ? v[i] : v[i + H];
            v[i] = mine + __shfl_xor_sync(0xffffffffu, theirs, O);
        }
        warp_scatter_sum<H, O / 2>(v, lane);
    } else if constexpr (O > 0) {
        v[0] += __shfl_xor_sync(0xffffffffu, v[0], O);
        warp_scatter_sum<1, O / 2>(v, lane);
    }
}

/// A block kPartKeys cells of a key/value head against the heads it serves in J rows, which share the reads. Nothing in a
/// row's arithmetic depends on J or on the rows beside it: cells past a row's own weigh exactly zero.
template <int J>
__global__ void attend_kernel(Shape s, Cache c, const float* __restrict__ q, int64_t pos0, int rows, int parts, Part* __restrict__ out) {
    constexpr int Q = J * kMaxPer;
    __shared__ float4 sq[Q][kDim / 4];
    __shared__ __align__(16) float p[kPartKeys][Q];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, g = blockIdx.y, r0 = blockIdx.z * J, per = s.heads / s.kv_heads;
    const int64_t k0 = static_cast<int64_t>(blockIdx.x) * kPartKeys;
    const int live = min(J, rows - r0), n = static_cast<int>(min(pos0 + r0 + live - k0, static_cast<int64_t>(kPartKeys)));
    if (n <= 0) return;
    for (int i = t; i < Q * kDim / 4; i += kThreads) {
        const int slot = i / (kDim / 4), r = slot / kMaxPer, h = slot % kMaxPer;
        sq[slot][i % (kDim / 4)] = r < live && h < per ? reinterpret_cast<const float4*>(q + (static_cast<size_t>(r0 + r) * s.heads + g * per + h) * kDim)[i % (kDim / 4)]
                                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();
    const uint16_t *ck = c.k + (g * c.cells + k0) * kDim, *cv = c.v + (g * c.cells + k0) * kDim;
    // scores: a warp a cell, lane l its values 8l .. 8l + 7
    for (int i = warp; i < n; i += kWarps) {
        const uint4 raw = reinterpret_cast<const uint4*>(ck + static_cast<size_t>(i) * kDim)[lane];
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
        const float2 a = __half22float2(h2[0]), b = __half22float2(h2[1]), d = __half22float2(h2[2]), e = __half22float2(h2[3]);
        float v[Q];
#pragma unroll
        for (int h = 0; h < Q; ++h) {
            const float4 x = sq[h][2 * lane], y = sq[h][2 * lane + 1];
            v[h] = fmaf(x.w, b.y, fmaf(x.z, b.x, fmaf(x.y, a.y, x.x * a.x)));
            v[h] = fmaf(y.w, e.y, fmaf(y.z, e.x, fmaf(y.y, d.y, fmaf(y.x, d.x, v[h]))));
        }
        warp_scatter_sum<Q>(v, lane);
        if (lane % (32 / Q) == 0) p[i][lane / (32 / Q)] = v[0] * (1.0f / 16.0f);
    }
    __syncthreads();
    // softmax: a warp a slot, a lane eight cells
    const auto part = [&](int r, int h) -> Part& { return out[(static_cast<size_t>(r0 + r) * s.heads + g * per + h) * parts + blockIdx.x]; };
#pragma unroll
    for (int slot = warp; slot < Q; slot += kWarps) {
        const int r = slot / kMaxPer, h = slot % kMaxPer, own = static_cast<int>(min(pos0 + r0 + r + 1 - k0, static_cast<int64_t>(n)));
        float top = -INFINITY, sum = 0.0f;
#pragma unroll
        for (int i = lane; i < kPartKeys; i += 32)
            if (i < own) top = fmaxf(top, p[i][slot]);
        top = warp_max(top);
#pragma unroll
        for (int i = lane; i < kPartKeys; i += 32) {
            const float e = i < own ? __expf(p[i][slot] - top) : 0.0f;
            if (i < n) p[i][slot] = e;
            sum += e;
        }
        sum = warp_sum(sum);
        if (lane == 0 && r < live && h < per) part(r, h).top = top, part(r, h).sum = sum;
    }
    __syncthreads();
    // values: thread t value t of every slot
    float o[Q];
#pragma unroll
    for (int h = 0; h < Q; ++h) o[h] = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float v = __half2float(__ushort_as_half(cv[static_cast<size_t>(i) * kDim + t]));
#pragma unroll
        for (int h = 0; h < Q; h += 4) {
            const float4 w = *reinterpret_cast<const float4*>(&p[i][h]);
            o[h] = fmaf(w.x, v, o[h]), o[h + 1] = fmaf(w.y, v, o[h + 1]), o[h + 2] = fmaf(w.z, v, o[h + 2]), o[h + 3] = fmaf(w.w, v, o[h + 3]);
        }
    }
#pragma unroll
    for (int h = 0; h < Q; ++h)
        if (h / kMaxPer < live && h % kMaxPer < per) part(h / kMaxPer, h % kMaxPer).o[t] = o[h];
}

/// A block a head of a row: its parts in order, then the gate.
__global__ void merge_kernel(const Part* __restrict__ in, const float* __restrict__ qg, int heads, int parts, int64_t pos0, float* __restrict__ out) {
    const int t = threadIdx.x;
    const size_t i = static_cast<size_t>(blockIdx.y) * heads + blockIdx.x;
    const Part* p = in + i * parts;
    const int used = static_cast<int>((pos0 + blockIdx.y) / kPartKeys) + 1;
    float top = -INFINITY, sum = 0.0f, o = 0.0f;
    for (int c = 0; c < used; ++c) top = fmaxf(top, p[c].top);
    for (int c = 0; c < used; ++c) {
        const float f = __expf(p[c].top - top);
        sum = fmaf(f, p[c].sum, sum);
        o = fmaf(f, p[c].o[t], o);
    }
    out[i * kDim + t] = o / sum * (1.0f / (1.0f + expf(-qg[(2 * i + 1) * kDim + t])));
}

int parts_of(int64_t end) { return static_cast<int>((end + kPartKeys - 1) / kPartKeys); }

}  // namespace

void store(const Shape& s, const Cache& c, const float* k, const float* v, const float* k_norm, int64_t pos0, int rows, cudaStream_t st) {
    if (rows <= 0) return;
    store_kernel<<<dim3(static_cast<unsigned>(s.kv_heads), static_cast<unsigned>(rows)), kThreads, 0, st>>>(s, c, k, v, k_norm, pos0);
    check("store");
}

void queries(const Shape& s, const float* qg, const float* q_norm, int64_t pos0, int rows, float* q, cudaStream_t st) {
    if (rows <= 0) return;
    queries_kernel<<<dim3(static_cast<unsigned>(s.heads), static_cast<unsigned>(rows)), kThreads, 0, st>>>(s, qg, q_norm, pos0, q);
    check("queries");
}

size_t scratch_bytes(const Shape& s, int64_t cells) { return static_cast<size_t>(kAtOnce) * static_cast<size_t>(s.heads) * static_cast<size_t>(parts_of(cells)) * sizeof(Part); }

void attend(const Shape& s, const Cache& c, const float* q, const float* qg, int64_t pos0, int rows, bool cores, void* scratch, float* out, cudaStream_t st) {
    if (s.heads % s.kv_heads != 0 || s.heads / s.kv_heads > kMaxPer) throw std::runtime_error("attention: too many query heads a key/value head");
    if (cores && rows > kFewRows && has_cores()) {
        attend_cores(s, c, q, qg, pos0, rows, out, st);
        return check("attend");
    }
    Part* parts = static_cast<Part*>(scratch);
    const size_t width = static_cast<size_t>(s.heads) * kDim;
    for (int r = 0; r < rows; r += kAtOnce, pos0 += kAtOnce, q += kAtOnce * width, qg += 2 * kAtOnce * width, out += kAtOnce * width) {
        const int now = std::min(kAtOnce, rows - r), n = parts_of(pos0 + now);
        const auto run = [&](auto kernel, int j) {
            kernel<<<dim3(static_cast<unsigned>(n), static_cast<unsigned>(s.kv_heads), static_cast<unsigned>((now + j - 1) / j)), kThreads, 0, st>>>(s, c, q, pos0, now, n, parts);
        };
        if (now == 1) run(attend_kernel<1>, 1);
        else run(attend_kernel<2>, 2);
        merge_kernel<<<dim3(static_cast<unsigned>(s.heads), static_cast<unsigned>(now)), kThreads, 0, st>>>(parts, qg, s.heads, n, pos0, out);
    }
    check("attend");
}

}  // namespace basalt::oldgpu::attention
