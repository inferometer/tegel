// src/models/nemotronh/oldgpu/attend.cu - the attention without positions: a decoded row's keys divided over blocks, and a
// long prompt's rows in FP32 or on the FP16 tensor cores; see kernels.hpp.
#include "models/nemotronh/oldgpu/kernels.hpp"

#include "backend/common/expert_math.hpp"
#include "models/nemotronh/oldgpu/launch.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>

namespace basalt::models::nemotronh::oldgpu {
namespace {

namespace em = backend::expert_math;

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kHeads = kGroupHeads, kDim = kAttnDim;
constexpr float kScale = 0.08838834764831845f;   ///< 1 / sqrt(kDim)
static_assert(kDim == 128 && kHeads == 16 && kKeysPart == kThreads);

/// exp of a value at most 0, from FMAs only.
__device__ __forceinline__ float exp_below(float y) {
    y = fmaxf(y, em::kExpLo);
    const float n = rintf(y * em::kLog2e);
    return em::exp_poly(fmaf(n, -em::kLn2Lo, fmaf(n, -em::kLn2Hi, y))) * em::pow2(static_cast<int32_t>(n));
}
__device__ __forceinline__ float half_at(uint16_t h) { return __half2float(__ushort_as_half(h)); }

/// Sums N values (a power of two, at most 32) over the warp, each into its own lanes: lane l ends with the sum of value
/// l * N / 32 in v[0].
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

__global__ void kv_store_kernel(const float* __restrict__ k, const float* __restrict__ v, uint16_t* __restrict__ kv) {
    const size_t i = static_cast<size_t>(blockIdx.x);   // a KV head of a row
    const int t = threadIdx.x;
    const float x = t < kDim ? k[i * kDim + t] : v[i * kDim + t - kDim];
    const __half h = __float2half_rn(x);
    kv[i * 2 * kDim + t] = __half_as_ushort(h);
}

// ---- a few rows, FP32 -------------------------------------------------------------------------------------------------

/// A row's softmax over one part's keys: per head the largest score, the sum of exp(score - largest) and the values' sum.
struct Part {
    float top[kHeads], sum[kHeads];
    float out[kHeads][kDim];
};

/// A block a part of the keys, for the heads of one KV head of one row.
__global__ void attend_kernel(const float* __restrict__ q, int kv_heads, int64_t pos0, const uint16_t* __restrict__ kv, int parts, Part* __restrict__ to) {
    __shared__ float4 sq[kHeads][kDim / 4];
    __shared__ __align__(16) float p[kKeysPart][kHeads];
    __shared__ float over[kWarps][kHeads], top[kHeads], sum[kHeads];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int g = blockIdx.y % kv_heads, r = blockIdx.y / kv_heads;
    const int64_t k0 = static_cast<int64_t>(blockIdx.x) * kKeysPart;
    const int n = static_cast<int>(min(pos0 + r + 1 - k0, static_cast<int64_t>(kKeysPart)));
    if (n <= 0) return;
    const size_t cell = static_cast<size_t>(kv_heads) * 2 * kDim;
    const uint16_t* base = kv + static_cast<size_t>(k0) * cell + static_cast<size_t>(g) * 2 * kDim;
#pragma unroll
    for (int i = 0; i < kHeads * kDim / 4 / kThreads; ++i) {
        const int j = i * kThreads + t;
        sq[j / (kDim / 4)][j % (kDim / 4)] = reinterpret_cast<const float4*>(q + (static_cast<size_t>(r) * kv_heads + g) * kHeads * kDim)[j];
    }
    __syncthreads();
    // scores: a warp a key, lane l its values 4l..4l + 3
    for (int i = warp; i < n; i += kWarps) {
        const uint2 raw = reinterpret_cast<const uint2*>(base + i * cell)[lane];
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        float s[kHeads];
#pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            const float4 x = sq[h][lane];
            s[h] = fmaf(x.w, b.y, fmaf(x.z, b.x, fmaf(x.y, a.y, x.x * a.x)));
        }
        warp_scatter_sum<kHeads>(s, lane);
        if ((lane & 1) == 0) p[i][lane >> 1] = s[0] * kScale;
    }
    __syncthreads();
    // softmax: head h on threads 16 i + h, two lanes of each warp
    {
        const int h = t % kHeads;
        float m = -INFINITY, l = 0.0f;
        for (int i = t / kHeads; i < n; i += kThreads / kHeads) m = fmaxf(m, p[i][h]);
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
        if (lane < kHeads) over[warp][lane] = m;
        __syncthreads();
        m = over[0][h];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) m = fmaxf(m, over[w][h]);
        for (int i = t / kHeads; i < n; i += kThreads / kHeads) {
            const float e = exp_below(p[i][h] - m);
            p[i][h] = e;
            l += e;
        }
        l += __shfl_xor_sync(0xffffffffu, l, 16);
        __syncthreads();
        if (lane < kHeads) over[warp][lane] = l;
        __syncthreads();
        if (t < kHeads) {
            l = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) l += over[w][t];
            top[t] = m, sum[t] = l;
        }
    }
    __syncthreads();
    // values: thread t has value t % kDim of half the heads
    const int d = t % kDim, half = t / kDim * (kHeads / 2);
    float o[kHeads / 2];
#pragma unroll
    for (int h = 0; h < kHeads / 2; ++h) o[h] = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float v = half_at(base[i * cell + kDim + d]);
#pragma unroll
        for (int f = 0; f < kHeads / 8; ++f) {
            const float4 w = *reinterpret_cast<const float4*>(p[i] + half + 4 * f);
            o[4 * f] = fmaf(w.x, v, o[4 * f]);
            o[4 * f + 1] = fmaf(w.y, v, o[4 * f + 1]);
            o[4 * f + 2] = fmaf(w.z, v, o[4 * f + 2]);
            o[4 * f + 3] = fmaf(w.w, v, o[4 * f + 3]);
        }
    }
    Part& res = to[static_cast<size_t>(blockIdx.y) * parts + blockIdx.x];
    if (t < kHeads) res.top[t] = top[t], res.sum[t] = sum[t];
#pragma unroll
    for (int h = 0; h < kHeads / 2; ++h) res.out[half + h][d] = o[h];
}

/// A block a head of a row: its parts in order.
__global__ void merge_kernel(int64_t pos0, int kv_heads, int parts, const Part* __restrict__ from, float* __restrict__ out) {
    const int h = blockIdx.x % kHeads, g = blockIdx.x / kHeads, d = threadIdx.x;
    const size_t r = blockIdx.y, i = r * kv_heads + g;
    const int used = static_cast<int>((pos0 + static_cast<int64_t>(r) + kKeysPart) / kKeysPart);
    const Part* p = from + i * parts;
    float m = -INFINITY, l = 0.0f, o = 0.0f;
    for (int c = 0; c < used; ++c) m = fmaxf(m, p[c].top[h]);
    for (int c = 0; c < used; ++c) {
        const float f = exp_below(p[c].top[h] - m);
        l = fmaf(f, p[c].sum[h], l);
        o = fmaf(f, p[c].out[h][d], o);
    }
    out[(i * kHeads + h) * kDim + d] = o / l;
}

int parts_of(int64_t keys) { return static_cast<int>((keys + kKeysPart - 1) / kKeysPart); }

// ---- a long prompt's rows, FP32 ----------------------------------------------------------------------------------------

constexpr int kStepRows = 4;   ///< rows a block takes, which share the reads of the cells
constexpr int kStepKeys = 32;  ///< keys a step takes
constexpr int kStepBlocks = 2; ///< blocks a processor holds: its registers' worth

struct Sum {
    __device__ __forceinline__ float operator()(float a, float b) const { return a + b; }
};
struct Most {
    __device__ __forceinline__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

/// The eight halves at `from`.
__device__ __forceinline__ void eight(const uint16_t* from, float (&x)[8]) {
    const uint4 raw = *reinterpret_cast<const uint4*>(from);
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&w[i]));
        x[2 * i] = y.x, x[2 * i + 1] = y.y;
    }
}
__device__ __forceinline__ void eight(const float* from, float (&x)[8]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float4 y = reinterpret_cast<const float4*>(from)[i];
        x[4 * i] = y.x, x[4 * i + 1] = y.y, x[4 * i + 2] = y.z, x[4 * i + 3] = y.w;
    }
}

/// Folds N values over 2 O neighbouring lanes, each into its own 2 O / N of them: lane l ends with value l N / (2 O) in v[0].
/// A lane's v[i] is value i ^ (l N / (2 O)) from the start, so that none has to choose what it sends.
template <int N, int O, class F>
__device__ __forceinline__ void fold_turned(float* v, F f) {
    if constexpr (N > 1) {
#pragma unroll
        for (int i = 0; i < N / 2; ++i) v[i] = f(v[i], __shfl_xor_sync(0xffffffffu, v[i + N / 2], O));
        fold_turned<N / 2, O / 2>(v, f);
    } else if constexpr (O > 0) {
        v[0] = f(v[0], __shfl_xor_sync(0xffffffffu, v[0], O));
        fold_turned<1, O / 2>(v, f);
    }
}

/// A block walks the keys for kStepRows rows of one KV head, two warps a row, and what a product needs over and over stays
/// in registers: the first warp's queries, eight heads by eight values a lane, and the second's sums of the values. While
/// the first multiplies a step's keys, the second makes the softmax weights of the step before and adds its values: about as
/// much work. A key a row does not see weighs exactly zero, so a row's bits do not depend on the rows beside it; the
/// exponential is of FMAs, so every card has them.
__global__ void __launch_bounds__(64 * kStepRows, kStepBlocks) walk_kernel(const float* __restrict__ q, int kv_heads, int pos0, int rows, const uint16_t* __restrict__ kv, float* __restrict__ out) {
    constexpr int N = kStepKeys, kMine = N * kDim / (64 * kStepRows * 4);   // reads of four halves a thread stages
    static_assert(N == 32 && kHeads == 16 && kStepRows == 4, "in the softmax a lane is a key");
    __shared__ __align__(16) uint16_t keys[N][kDim], values[N][kDim];
    __shared__ __align__(16) float p[2][kStepRows][N][kHeads];   // the scores of a step, the weights of the one before
    __shared__ __align__(16) float by_head[kStepRows][kHeads];   // what a step's larger maximum leaves of the sums before it; at the end the sum of the weights
    // the four first warps before the four second ones: every scheduler of a processor has one of each
    const int t = threadIdx.x, lane = t & 31, row = t >> 5 & 3, half = lane >> 4 << 3, dims = (lane & 15) * 8;
    const bool adds = t >> 7;
    const int g = blockIdx.x, r0 = blockIdx.y * kStepRows, r = min(r0 + row, rows - 1), own = pos0 + r;
    const int last = pos0 + min(r0 + kStepRows, rows) - 1, steps = last / N + 1;
    const size_t head = (static_cast<size_t>(r) * kv_heads + g) * kHeads + half;
    float m[8][8];   // [head][value]: a first warp's queries, head h ^ (lane & 7) for the fold; a second's sums
    if (adds) {
#pragma unroll
        for (int h = 0; h < 8; ++h)
#pragma unroll
            for (int i = 0; i < 8; ++i) m[h][i] = 0.0f;
    } else {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            eight(q + (head + (h ^ (lane & 7))) * kDim + dims, m[h]);
#pragma unroll
            for (int i = 0; i < 8; ++i) m[h][i] *= kScale;
        }
    }
    const size_t cell = static_cast<size_t>(kv_heads) * 2 * kDim;
    const int key = t * kMine * 4 / kDim, at = t * kMine * 4 % kDim;
    uint2 next_keys[kMine], next_values[kMine];   // read from the cache a step ahead
    const auto read = [&](uint2 (&x)[kMine], int s, int from) {
        const uint2* c = reinterpret_cast<const uint2*>(kv + static_cast<size_t>(min(s * N + key, last)) * cell + static_cast<size_t>(g) * 2 * kDim + from + at);
#pragma unroll
        for (int i = 0; i < kMine; ++i) x[i] = c[i];
    };
    float top = -FLT_MAX, all = 0.0f;   // a second warp's, of head lane / 2: the largest score and the sum of the weights
    read(next_keys, 0, 0);
    for (int s = 0; s <= steps; ++s) {
        if (s < steps)
#pragma unroll
            for (int i = 0; i < kMine; ++i) reinterpret_cast<uint2*>(keys[key] + at)[i] = next_keys[i];
        if (s > 0)
#pragma unroll
            for (int i = 0; i < kMine; ++i) reinterpret_cast<uint2*>(values[key] + at)[i] = next_values[i];
        __syncthreads();
        if (s + 1 < steps) read(next_keys, s + 1, 0);
        if (s < steps) read(next_values, s, kDim);
        if (!adds && s < steps) {
            const int odd = lane >> 3 & 1;
#pragma unroll 1   // unrolled it is 5 % slower
            for (int k = 0; k < N; k += 2) {
                float v[16];   // [key][head]
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float x[8];
                    eight(keys[k + (c ^ odd)] + dims, x);
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        float y = m[h][0] * x[0];
#pragma unroll
                        for (int i = 1; i < 8; ++i) y = fmaf(m[h][i], x[i], y);
                        v[8 * c + h] = y;
                    }
                }
                fold_turned<16, 8>(v, Sum());
                p[s & 1][row][k + odd][(half + (lane & 7)) ^ (k + odd) >> 1] = v[0];   // turned for the softmax's folds
            }
        } else if (adds && s > 0) {
            float (&w)[N][kHeads] = p[~s & 1][row];
            {   // the softmax: a lane a key, in x[i] and y[i] of head i ^ turn; two lanes end with a head
                const int turn = lane >> 1;
                const bool sees = (s - 1) * N + lane <= own;
                float x[kHeads], y[kHeads];
#pragma unroll
                for (int h = 0; h < kHeads; h += 8) eight(w[lane] + h, *reinterpret_cast<float (*)[8]>(x + h));
#pragma unroll
                for (int h = 0; h < kHeads; ++h) y[h] = x[h] = sees ? x[h] : -FLT_MAX;
                fold_turned<kHeads, 16>(y, Most());
                const float high = fmaxf(top, y[0]), fade = exp_below(top - high);
                top = high;
                if ((lane & 1) == 0) by_head[row][turn] = fade;
#pragma unroll
                for (int h = 0; h < kHeads; ++h) {
                    const float its = h ? __shfl_xor_sync(0xffffffffu, high, 2 * h) : high;
                    w[lane][h ^ turn] = y[h] = sees ? exp_below(x[h] - its) : 0.0f;
                }
                fold_turned<kHeads, 16>(y, Sum());
                all = fmaf(all, fade, y[0]);
            }
            __syncwarp();
            float by[8];
            eight(by_head[row] + half, by);
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int i = 0; i < 8; ++i) m[h][i] *= by[h];
#pragma unroll 2
            for (int k = 0; k < N; ++k) {
                float x[8], y[8];
                eight(w[k] + half, y), eight(values[k] + dims, x);
#pragma unroll
                for (int h = 0; h < 8; ++h)
#pragma unroll
                    for (int i = 0; i < 8; ++i) m[h][i] = fmaf(y[h], x[i], m[h][i]);
            }
        }
        __syncthreads();
    }
    if (!adds || r0 + row >= rows) return;
    if ((lane & 1) == 0) by_head[row][lane >> 1] = all;
    __syncwarp();
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const float sum = by_head[row][half + h];
#pragma unroll
        for (int i = 0; i < 8; ++i) out[(head + h) * kDim + dims + i] = m[h][i] / sum;
    }
}

// ---- a long chunk's rows, FP16 tensor cores ---------------------------------------------------------------------------

constexpr int kTileKeys = 64;     ///< keys a step takes

/// Where value `col` of a row of halves lies: eight neighbouring rows reach different banks.
__device__ __forceinline__ int spread(int row, int col) { return col ^ ((row & 7) << 3); }

// Without tensor cores these are empty, and the kernel over them is never launched.
__device__ __forceinline__ void load4(uint32_t (&r)[4], const void* p) {
#if __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))));
#endif
}
__device__ __forceinline__ void load4_turned(uint32_t (&r)[4], const void* p) {
#if __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))));
#endif
}
/// c [16][8] += a [16][16] b [16][8], as two products of eight: every card rounds alike.
__device__ __forceinline__ void product(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

/// A warp has one row's heads of one KV head and walks its keys kTileKeys at a time: scores, the running softmax's largest
/// and sum, and the values' sum, rescaled where the largest grows.
__global__ void __launch_bounds__(kThreads) prompt_kernel(const float* __restrict__ q, int kv_heads, int64_t pos0, int rows,
                                                          const uint16_t* __restrict__ kv, float* __restrict__ out) {
    __shared__ union {
        alignas(16) uint16_t q[kWarps * kHeads * kDim];
        struct {
            alignas(16) uint16_t k[kTileKeys * kDim], v[kTileKeys * kDim];
        };
    } s;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, gid = lane >> 2, lid = lane & 3;
    const int g = blockIdx.x, r0 = blockIdx.y * kWarps, r = r0 + warp;
    const size_t cell = static_cast<size_t>(kv_heads) * 2 * kDim;
    // the warp's queries, held in registers
    uint32_t a[kDim / 16][4];
    {
        const float* from = q + (static_cast<size_t>(min(r, rows - 1)) * kv_heads + g) * kHeads * kDim;
        uint16_t* mine = s.q + warp * kHeads * kDim;
#pragma unroll
        for (int i = 0; i < kHeads * kDim / 4 / 32; ++i) {
            const int j = (i * 32 + lane) * 4, h = j / kDim, c = j % kDim;
            const float4 x = *reinterpret_cast<const float4*>(from + j);
            const __half2 lo = __floats2half2_rn(x.x, x.y), hi = __floats2half2_rn(x.z, x.w);
            *reinterpret_cast<uint2*>(mine + h * kDim + spread(h, c)) = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kDim / 16; ++k) {
            const int h = lane & 15;
            load4(a[k], mine + h * kDim + spread(h, k * 16 + (lane >> 4) * 8));
        }
        __syncthreads();
    }
    const int64_t last = pos0 + min(r0 + kWarps, rows) - 1, own = pos0 + r;   // the block's, and the warp's, last key
    float top[2] = {-INFINITY, -INFINITY}, sum[2] = {0.0f, 0.0f};             // of heads gid and gid + 8
    float o[kDim / 8][4] = {};                                                // [16 heads][8 values]
    // a key of the tile is four threads', a quarter of its values each
    const int row = t >> 2, col = (t & 3) * (kDim / 4);
    uint4 kn[kDim / 32], vn[kDim / 32];
    const auto read = [&](int64_t k0) {
        const uint16_t* c = kv + static_cast<size_t>(min(k0 + row, last)) * cell + static_cast<size_t>(g) * 2 * kDim + col;
#pragma unroll
        for (int i = 0; i < kDim / 32; ++i) kn[i] = reinterpret_cast<const uint4*>(c)[i], vn[i] = reinterpret_cast<const uint4*>(c + kDim)[i];
    };
    read(0);
    for (int64_t k0 = 0; k0 <= last; k0 += kTileKeys) {
#pragma unroll
        for (int i = 0; i < kDim / 32; ++i) {
            *reinterpret_cast<uint4*>(s.k + row * kDim + spread(row, col + i * 8)) = kn[i];
            *reinterpret_cast<uint4*>(s.v + row * kDim + spread(row, col + i * 8)) = vn[i];
        }
        if (k0 + kTileKeys <= last) read(k0 + kTileKeys);
        __syncthreads();
        if (k0 <= own) {
            float x[kTileKeys / 8][4];   // scores [16 heads][8 keys]
#pragma unroll
            for (int j = 0; j < kTileKeys / 8; ++j)
#pragma unroll
                for (int i = 0; i < 4; ++i) x[j][i] = 0.0f;
#pragma unroll
            for (int j = 0; j < kTileKeys / 16; ++j)
#pragma unroll
                for (int k = 0; k < kDim / 16; ++k) {
                    // lanes 0-7 and 16-23 the keys 16 j.., lanes 8-15 and 24-31 the eight behind them
                    const int key = j * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                    uint32_t b[4];
                    load4(b, s.k + key * kDim + spread(key, k * 16 + ((lane >> 3) & 1) * 8));
                    product(x[2 * j], a[k], b[0], b[1]);
                    product(x[2 * j + 1], a[k], b[2], b[3]);
                }
            float m[2] = {top[0], top[1]};
#pragma unroll
            for (int j = 0; j < kTileKeys / 8; ++j)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    x[j][i] = k0 + j * 8 + lid * 2 + (i & 1) <= own ? x[j][i] * kScale : -INFINITY;
                    m[i >> 1] = fmaxf(m[i >> 1], x[j][i]);
                }
            float grown[2], add[2] = {0.0f, 0.0f};
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                m[i] = fmaxf(m[i], __shfl_xor_sync(0xffffffffu, m[i], 1));
                m[i] = fmaxf(m[i], __shfl_xor_sync(0xffffffffu, m[i], 2));
                grown[i] = __expf(top[i] - m[i]);
                top[i] = m[i];
            }
            uint32_t p[kTileKeys / 16][4];
#pragma unroll
            for (int j = 0; j < kTileKeys / 8; ++j)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float e0 = __expf(x[j][2 * i] - top[i]), e1 = __expf(x[j][2 * i + 1] - top[i]);
                    add[i] += e0 + e1;
                    const __half2 h = __floats2half2_rn(e0, e1);
                    p[j >> 1][2 * (j & 1) + i] = *reinterpret_cast<const uint32_t*>(&h);
                }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                add[i] += __shfl_xor_sync(0xffffffffu, add[i], 1);
                add[i] += __shfl_xor_sync(0xffffffffu, add[i], 2);
                sum[i] = sum[i] * grown[i] + add[i];
            }
#pragma unroll
            for (int j = 0; j < kDim / 8; ++j)
#pragma unroll
                for (int i = 0; i < 4; ++i) o[j][i] *= grown[i >> 1];
#pragma unroll
            for (int j = 0; j < kDim / 16; ++j)
#pragma unroll
                for (int k = 0; k < kTileKeys / 16; ++k) {
                    const int key = k * 16 + (lane & 15);
                    uint32_t b[4];
                    load4_turned(b, s.v + key * kDim + spread(key, j * 16 + (lane >> 4) * 8));
                    product(o[2 * j], p[k], b[0], b[1]);
                    product(o[2 * j + 1], p[k], b[2], b[3]);
                }
        }
        __syncthreads();
    }
    if (r >= rows) return;
    float* to = out + (static_cast<size_t>(r) * kv_heads + g) * kHeads * kDim;
#pragma unroll
    for (int j = 0; j < kDim / 8; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) to[(gid + (i >> 1) * 8) * kDim + j * 8 + lid * 2 + (i & 1)] = o[j][i] / sum[i >> 1];
}

}  // namespace

void kv_store(const float* k, const float* v, int kv_heads, int64_t pos0, int rows, uint16_t* kv, void* stream) {
    if (rows <= 0) return;
    kv_store_kernel<<<rows * kv_heads, 2 * kDim, 0, static_cast<cudaStream_t>(stream)>>>(k, v, kv + static_cast<size_t>(pos0) * kv_row_values(kv_heads));
    launched("kv_store");
}

size_t attend_scratch_bytes(int rows, int64_t keys, int kv_heads) { return static_cast<size_t>(rows) * kv_heads * parts_of(keys) * sizeof(Part); }

void attend(const float* q, int kv_heads, int64_t pos0, int rows, const uint16_t* kv, void* scratch, float* out, void* stream) {
    if (rows <= 0) return;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int parts = parts_of(pos0 + rows);
    Part* p = static_cast<Part*>(scratch);
    attend_kernel<<<dim3(static_cast<unsigned>(parts), static_cast<unsigned>(rows * kv_heads)), kThreads, 0, s>>>(q, kv_heads, pos0, kv, parts, p);
    merge_kernel<<<dim3(static_cast<unsigned>(kHeads * kv_heads), static_cast<unsigned>(rows)), kDim, 0, s>>>(pos0, kv_heads, parts, p, out);
    launched("attend");
}

void attend_prompt(const float* q, int kv_heads, int64_t pos0, int rows, const uint16_t* kv, float* out, void* stream) {
    if (rows <= 0) return;
    const dim3 grid(static_cast<unsigned>(kv_heads), static_cast<unsigned>((rows + kWarps - 1) / kWarps));
    prompt_kernel<<<grid, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(q, kv_heads, pos0, rows, kv, out);
    launched("attend_prompt");
}

void attend_prompt_fp32(const float* q, int kv_heads, int64_t pos0, int rows, const uint16_t* kv, float* out, void* stream) {
    if (rows <= 0) return;
    const dim3 grid(static_cast<unsigned>(kv_heads), static_cast<unsigned>((rows + kStepRows - 1) / kStepRows));
    walk_kernel<<<grid, 64 * kStepRows, 0, static_cast<cudaStream_t>(stream)>>>(q, kv_heads, static_cast<int>(pos0), rows, kv, out);
    launched("attend_prompt_fp32");
}

int attend_prompt_fp32_rows(int most, int kv_heads, int device) {
    int processors = 1;
    cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device);
    const int blocks = most / kStepRows * kv_heads, round = processors * kStepBlocks;
    return blocks < round ? most : blocks / round * round / kv_heads * kStepRows;
}

int compute_capability(int device) {
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    return 10 * major + minor;
}

}  // namespace basalt::models::nemotronh::oldgpu
