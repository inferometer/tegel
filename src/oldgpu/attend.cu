// src/oldgpu/attend.cu - see attend.hpp: the cache in its two forms, the queries, and the attention in FP32.
#include "oldgpu/attend_cores.hpp"

#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cfloat>
#include <stdexcept>
#include <string>

namespace basalt::oldgpu::attention {
namespace {

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kPartKeys = 256;   ///< cells of a part
constexpr int kStep = 128;       ///< of them, scored before their values are read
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

/// Value t of an int8 cell: a warp is a group, its scale the smallest FP16 value that keeps the largest code within 127.
__device__ __forceinline__ void put_code(uint16_t* cell, float x) {
    static_assert(kGroup == 32, "a group is a warp");
    const int t = threadIdx.x;
    uint32_t most = basalt::kernels::magnitude_bits(x);   // infinity and NaN are the largest: such a group's scale is no number
#pragma unroll
    for (int o = 16; o; o >>= 1) most = max(most, __shfl_xor_sync(0xffffffffu, most, o));
    const __half scale = __float2half_ru(basalt::kernels::half_held(__uint_as_float(most) / 127.0f));
    const float by = __half2float(scale);
    reinterpret_cast<int8_t*>(cell)[t] = static_cast<int8_t>(by > 0.0f ? fminf(fmaxf(rintf(x / by), -127.0f), 127.0f) : 0.0f);
    if ((t & 31) == 0) cell[kDim / 2 + (t >> 5)] = __half_as_ushort(scale);
}

/// A block a head of a row.
template <bool I8>
__global__ void store_kernel(Shape s, Cache c, const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ k_norm, int64_t pos0) {
    const int t = threadIdx.x, g = blockIdx.x;
    const size_t r = blockIdx.y, from = (r * s.kv_heads + g) * kDim;
    const int64_t cell = (pos0 + static_cast<int64_t>(r)) * cell_words(I8 ? Cells::int8 : Cells::fp16);
    const float x = norm_turn(k + from, k_norm, s.eps, reinterpret_cast<const float2*>(s.turn) + (pos0 + r) * (s.rot / 2), s.rot / 2);
    if constexpr (I8) {
        put_code(head_keys(c, g) + cell, x);
        put_code(head_values(c, g) + cell, v[from + t]);
    } else {
        head_keys(c, g)[cell + t] = __half_as_ushort(__float2half_rn(x));
        head_values(c, g)[cell + t] = __half_as_ushort(__float2half_rn(v[from + t]));
    }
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

/// S slots' scores of the cells `at` to at + 3, whose keys' values 8 lane to 8 lane + 7 are k: slots From on, a few at a time.
template <int S, int From = 0>
__device__ __forceinline__ void scores(const float4 (&q)[S][2][32], const float (&k)[4][8], int at, int lane, float (&p)[S][kStep]) {
    if constexpr (From < S) {
        constexpr int kFew = S - From > 4 ? 8 : 4, kSlots = S - From < kFew ? S - From : kFew, kValues = 4 * kFew;
        float v[kValues] = {};
#pragma unroll
        for (int h = 0; h < kSlots; ++h) {
            const float4 x = q[From + h][0][lane], y = q[From + h][1][lane];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float sum = fmaf(x.w, k[c][3], fmaf(x.z, k[c][2], fmaf(x.y, k[c][1], x.x * k[c][0])));
                v[4 * h + c] = fmaf(y.w, k[c][7], fmaf(y.z, k[c][6], fmaf(y.y, k[c][5], fmaf(y.x, k[c][4], sum))));
            }
        }
        warp_scatter_sum<kValues>(v, lane);
        const int i = lane * kValues / 32;
        if (lane % (32 / kValues) == 0 && i / 4 < kSlots) p[From + i / 4][at + i % 4] = v[0] * (1.0f / 16.0f);
        scores<S, From + kFew>(q, k, at, lane, p);
    }
}

/// A lane's eight values of four cells, fetched and then widened: the next cells' reads are under way while these are used.
/// `from`: the first of the cells counted from.
template <bool I8>
struct Fetched {
    uint4 raw[4];
    __device__ __forceinline__ void fetch(const uint16_t* from, int lane, int first, int end) {
#pragma unroll
        for (int i = 0; i < 4; ++i) raw[i] = reinterpret_cast<const uint4*>(from)[static_cast<size_t>(min(first + i, end - 1)) * (kDim / 8) + lane];
    }
    __device__ __forceinline__ void widen(float (&v)[4][8]) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w[4] = {raw[i].x, raw[i].y, raw[i].z, raw[i].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&w[j]));
                v[i][2 * j] = x.x, v[i][2 * j + 1] = x.y;
            }
        }
    }
};
/// The same of int8 cells: a lane's eight codes and the scale of their group.
template <>
struct Fetched<true> {
    uint2 raw[4];
    float by[4];
    __device__ __forceinline__ void fetch(const uint16_t* from, int lane, int first, int end) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t* cell = from + static_cast<size_t>(min(first + i, end - 1)) * cell_words(Cells::int8);
            raw[i] = reinterpret_cast<const uint2*>(cell)[lane];
            by[i] = __half2float(__ushort_as_half(cell[kDim / 2 + lane * 8 / kGroup]));
        }
    }
    __device__ __forceinline__ void widen(float (&v)[4][8]) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w[2] = {raw[i].x, raw[i].y};
#pragma unroll
            for (int j = 0; j < 8; ++j) v[i][j] = static_cast<float>(static_cast<int8_t>(w[j / 4] >> (8 * (j % 4)))) * by[i];
        }
    }
};


/// A block kPartKeys cells of a key/value head against J rows of the at most K heads it serves, which share the reads. A row has
/// two warps of its own, whatever J is, and cells past its own weigh exactly zero, so its bits do not depend on the others.
template <int J, int K, bool I8>
__global__ void attend_kernel(Shape s, Cache c, const float* __restrict__ q, int64_t pos0, int rows, int parts, Part* __restrict__ out) {
    constexpr int S = J * K, kWarps = 2 * J;
    __shared__ float4 sq[S][2][32];   // the queries, and at the end the second warps' sums
    __shared__ __align__(16) float p[S][kStep];
    __shared__ float fade[S];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, row = warp >> 1, half = warp & 1;
    const int g = blockIdx.y, r0 = blockIdx.z * J, per = s.heads / s.kv_heads, live = min(J, rows - r0);
    const int64_t k0 = static_cast<int64_t>(blockIdx.x) * kPartKeys;
    const int n = static_cast<int>(min(pos0 + r0 + live - k0, static_cast<int64_t>(kPartKeys)));
    if (n <= 0) return;
#pragma unroll
    for (int i = 0; i < K; ++i) {
        const int j = i * 32 * kWarps + t, slot = j / (kDim / 4), at = j % (kDim / 4), r = slot / K, h = slot % K;
        sq[slot][at & 1][at >> 1] = r < live && h < per ? reinterpret_cast<const float4*>(q + (static_cast<size_t>(r0 + r) * s.heads + g * per + h) * kDim)[at]
                                                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();
    const uint16_t* keys = head_keys(c, g) + k0 * cell_words(I8 ? Cells::int8 : Cells::fp16);
    const uint16_t* values = head_values(c, g) + k0 * cell_words(I8 ? Cells::int8 : Cells::fp16);
    float o[K][8] = {}, top[K / 2], sum[K / 2] = {};
#pragma unroll
    for (int i = 0; i < K / 2; ++i) top[i] = -FLT_MAX;
    Fetched<I8> next;
    for (int from = 0; from < n; from += kStep) {
        const int now = min(n - from, kStep), end = from + now;
        next.fetch(keys, lane, from + 4 * warp, end);
        for (int i = 4 * warp; i < now; i += 4 * kWarps) {
            float k[4][8];
            next.widen(k);
            if (i + 4 * kWarps < now) next.fetch(keys, lane, from + i + 4 * kWarps, end);
            scores<S>(sq, k, i, lane, p);
        }
        __syncthreads();
        next.fetch(values, lane, from + 4 * half, end);
        // softmax: half of the row's heads a warp, four cells a lane
        const int own = static_cast<int>(max(min(pos0 + r0 + row + 1 - k0 - from, static_cast<int64_t>(now)), static_cast<int64_t>(0)));
#pragma unroll
        for (int i = 0; i < K / 2; ++i) {
            float (&at)[kStep] = p[row * K + 2 * i + half];
            float high = top[i], more = 0.0f;
#pragma unroll
            for (int j = lane; j < kStep; j += 32)
                if (j < own) high = fmaxf(high, at[j]);
            high = warp_max(high);
#pragma unroll
            for (int j = lane; j < kStep; j += 32) {
                const float e = j < own ? __expf(at[j] - high) : 0.0f;
                at[j] = e, more += e;
            }
            const float f = __expf(top[i] - high);
            sum[i] = fmaf(sum[i], f, warp_sum(more)), top[i] = high;
            if (lane == 0) fade[row * K + 2 * i + half] = f;
        }
        __syncthreads();
        // values: every other four cells a warp, eight values a lane
#pragma unroll
        for (int h = 0; h < K; ++h) {
            const float f = fade[row * K + h];
#pragma unroll
            for (int j = 0; j < 8; ++j) o[h][j] *= f;
        }
        for (int i = 4 * half; i < now; i += 8) {
            float v[4][8];
            next.widen(v);
            if (i + 8 < now) next.fetch(values, lane, from + i + 8, end);
#pragma unroll
            for (int h = 0; h < K; ++h) {
                const float4 w = *reinterpret_cast<const float4*>(&p[row * K + h][i]);
#pragma unroll
                for (int j = 0; j < 8; ++j) o[h][j] = fmaf(w.w, v[3][j], fmaf(w.z, v[2][j], fmaf(w.y, v[1][j], fmaf(w.x, v[0][j], o[h][j]))));
            }
        }
        __syncthreads();
    }
    if (half == 1) {
#pragma unroll
        for (int h = 0; h < K; ++h) {
            sq[row * K + h][0][lane] = make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
            sq[row * K + h][1][lane] = make_float4(o[h][4], o[h][5], o[h][6], o[h][7]);
        }
    }
    __syncthreads();
    if (row >= live) return;
    const auto part = [&](int h) -> Part& { return out[(static_cast<size_t>(r0 + row) * s.heads + g * per + h) * parts + blockIdx.x]; };
#pragma unroll
    for (int i = 0; i < K / 2; ++i)
        if (lane == 0 && 2 * i + half < per) part(2 * i + half).top = top[i], part(2 * i + half).sum = sum[i];
    if (half == 1) return;
#pragma unroll
    for (int h = 0; h < K; ++h) {
        if (h >= per) break;
        const float4 x = sq[row * K + h][0][lane], y = sq[row * K + h][1][lane];
        float* to = part(h).o + 8 * lane;
        to[0] = o[h][0] + x.x, to[1] = o[h][1] + x.y, to[2] = o[h][2] + x.z, to[3] = o[h][3] + x.w;
        to[4] = o[h][4] + y.x, to[5] = o[h][5] + y.y, to[6] = o[h][6] + y.z, to[7] = o[h][7] + y.w;
    }
}

/// A block a head of a row: its parts in order, then the gate.
__global__ void merge_kernel(const Part* __restrict__ in, const float* __restrict__ qg, int heads, int parts, int64_t pos0, float* __restrict__ out) {
    const int t = threadIdx.x;
    const size_t i = static_cast<size_t>(blockIdx.y) * heads + blockIdx.x;
    const Part* p = in + i * parts;
    const int used = static_cast<int>((pos0 + blockIdx.y) / kPartKeys) + 1;
    float top = -FLT_MAX, sum = 0.0f, o = 0.0f;
    for (int c = 0; c < used; ++c) top = fmaxf(top, p[c].top);
    for (int c = 0; c < used; ++c) {
        const float f = __expf(p[c].top - top);
        sum = fmaf(f, p[c].sum, sum);
        o = fmaf(f, p[c].o[t], o);
    }
    out[i * kDim + t] = o / sum * (1.0f / (1.0f + expf(-qg[(2 * i + 1) * kDim + t])));
}

int parts_of(int64_t end) { return static_cast<int>((end + kPartKeys - 1) / kPartKeys); }

/// attend_kernel for J rows a block, by the cache's form.
struct Launch {
    const Shape& s;
    const Cache& c;
    const float* q;
    int64_t pos0;
    int now, n;
    Part* parts;
    cudaStream_t st;
    template <int J, int K>
    void run() const {
        const dim3 grid(static_cast<unsigned>(n), static_cast<unsigned>(s.kv_heads), static_cast<unsigned>((now + J - 1) / J));
        if (c.form == Cells::int8) attend_kernel<J, K, true><<<grid, static_cast<unsigned>(64 * J), 0, st>>>(s, c, q, pos0, now, n, parts);
        else attend_kernel<J, K, false><<<grid, static_cast<unsigned>(64 * J), 0, st>>>(s, c, q, pos0, now, n, parts);
    }
};

}  // namespace

void store(const Shape& s, const Cache& c, const float* k, const float* v, const float* k_norm, int64_t pos0, int rows, cudaStream_t st) {
    if (rows <= 0) return;
    const dim3 grid(static_cast<unsigned>(s.kv_heads), static_cast<unsigned>(rows));
    if (c.form == Cells::int8) store_kernel<true><<<grid, kThreads, 0, st>>>(s, c, k, v, k_norm, pos0);
    else store_kernel<false><<<grid, kThreads, 0, st>>>(s, c, k, v, k_norm, pos0);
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
    if (cores) {
        attend_cores(s, c, q, qg, pos0, rows, out, st);
        return check("attend");
    }
    Part* parts = static_cast<Part*>(scratch);
    const size_t width = static_cast<size_t>(s.heads) * kDim;
    for (int r = 0; r < rows; r += kAtOnce, pos0 += kAtOnce, q += kAtOnce * width, qg += 2 * kAtOnce * width, out += kAtOnce * width) {
        const int now = std::min(kAtOnce, rows - r), n = parts_of(pos0 + now);
        const Launch to{s, c, q, pos0, now, n, parts, st};
        const int per = s.heads / s.kv_heads;
        if (per <= 4) now == 1 ? to.run<1, 4>() : now == 2 ? to.run<2, 4>() : to.run<4, 4>();
        else if (per <= 6) now == 1 ? to.run<1, 6>() : now == 2 ? to.run<2, 6>() : to.run<4, 6>();
        else now == 1 ? to.run<1, 8>() : to.run<2, 8>();
        merge_kernel<<<dim3(static_cast<unsigned>(s.heads), static_cast<unsigned>(now)), kThreads, 0, st>>>(parts, qg, s.heads, n, pos0, out);
    }
    check("attend");
}

}  // namespace basalt::oldgpu::attention
