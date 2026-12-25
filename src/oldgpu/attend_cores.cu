// src/oldgpu/attend_cores.cu - a prompt's attention on FP16 tensor cores: a block takes 32 queries of a key/value head
// over all their cells, 128 at a time, and keeps the softmax running. Queries and weights are rounded to FP16.
#include "oldgpu/attend_cores.hpp"

#include <cuda_fp16.h>

#include <cfloat>

namespace basalt::oldgpu::attention {
namespace {

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kKeys = 128;              ///< cells of a step
constexpr int kSlice = 32;              ///< of the keys' values, then of the cells, staged at a time
constexpr int kSliceLd = kSlice + 8;    ///< eight neighbouring rows reach different banks
constexpr int kKeySlices = kDim / kSlice, kValueSlices = kKeys / kSlice;
constexpr int kAhead = 3;               ///< slices whose reads are under way

/// Where value `col` of a row of whole banks lies: eight neighbouring rows reach different ones.
__device__ __forceinline__ int spread(int row, int col) { return col ^ ((row & 7) << 3); }
__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Below sm_75 these are empty, and the kernel over them is never launched.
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

struct Smem {
    alignas(16) uint16_t q[kCoreQueries * kDim];
    union {
        alignas(16) float p[kKeys][kCoreQueries];             ///< the scores
        alignas(16) uint16_t v[kSlice * kDim];                ///< a slice of the cells, all their values
    };
    union {
        alignas(16) uint16_t k[kKeys][kSliceLd];              ///< every cell's key, a slice of its values
        alignas(16) uint16_t w[kCoreQueries * kKeys];         ///< the weights, a query a row
    };
    float part[kWarps][kCoreQueries];
    float fade[kCoreQueries], sum[kCoreQueries];
};

__global__ void __launch_bounds__(kThreads) cores_kernel(Shape s, Cache c, const float* __restrict__ q, const float* __restrict__ qg, int64_t pos0, int rows,
                                                         float* __restrict__ out) {
    __shared__ Smem m;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, gid = lane >> 2, lid = lane & 3;
    const int g = blockIdx.x, per = s.heads / s.kv_heads, all = rows * per, first = blockIdx.y * kCoreQueries;
    /// Query i's place among [rows][heads].
    const auto place = [&](int i) { return static_cast<size_t>(i / per) * s.heads + g * per + i % per; };
#pragma unroll
    for (int i = 0; i < kCoreQueries * kDim / 4 / kThreads; ++i) {
        const int j = i * kThreads + t, h = j / (kDim / 4), col = j % (kDim / 4) * 4;
        const float4 x = first + h < all ? reinterpret_cast<const float4*>(q + place(first + h) * kDim)[col / 4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<uint2*>(m.q + h * kDim + spread(h, col)) = make_uint2(pack(x.x, x.y), pack(x.z, x.w));
    }
    // while the softmax runs a lane has a query, which reads the cells up to its own row's
    const int64_t own = pos0 + min(first + lane, all - 1) / per + 1, end = pos0 + (min(first + kCoreQueries, all) - 1) / per + 1;
    const uint16_t *ck = c.k + g * c.cells * kDim, *cv = c.v + g * c.cells * kDim;
    float top = -FLT_MAX, sum = 0.0f;
    float o[2][4][4] = {};     // [16 queries][8 values]
    // a slice is read kAhead slices before its turn: a thread half a cell's of the keys, or 32 of a cell's values
    uint4 keys[kAhead][kSlice / 16], values[kAhead][kSlice / 8];
    const int cell = t >> 1, half = t & 1, row = t >> 3, col = (t & 7) * kSlice;
    const auto read_keys = [&](int64_t from, int step) {
        const uint4* at = reinterpret_cast<const uint4*>(ck + min(from + cell, end - 1) * kDim + step * kSlice) + half * (kSlice / 16);
#pragma unroll
        for (int i = 0; i < kSlice / 16; ++i) keys[step % kAhead][i] = at[i];
    };
    const auto read_values = [&](int64_t from, int step) {
        const uint4* at = reinterpret_cast<const uint4*>(cv + min(from + step * kSlice + row, end - 1) * kDim + col);
#pragma unroll
        for (int i = 0; i < kSlice / 8; ++i) values[step % kAhead][i] = at[i];
    };
#pragma unroll
    for (int i = 0; i < kAhead; ++i) read_keys(0, i);
    for (int64_t k0 = 0; k0 < end; k0 += kKeys) {
        const int n = static_cast<int>(min(end - k0, static_cast<int64_t>(kKeys)));
        // scores: a warp 16 cells against every query, a slice of the values at a time
        float acc[4][4] = {};  // [16 cells][8 queries]
#pragma unroll
        for (int step = 0; step < kKeySlices; ++step) {
#pragma unroll
            for (int i = 0; i < kSlice / 16; ++i) reinterpret_cast<uint4*>(m.k[cell])[half * (kSlice / 16) + i] = keys[step % kAhead][i];
            if (step + kAhead < kKeySlices) read_keys(k0, step + kAhead);
            else read_values(k0, step + kAhead - kKeySlices);
            __syncthreads();
#pragma unroll
            for (int k = 0; k < kSlice / 16; ++k) {
                uint32_t a[4];
                load4(a, m.k[warp * 16 + (lane & 15)] + k * 16 + (lane >> 4) * 8);
#pragma unroll
                for (int b16 = 0; b16 < 2; ++b16) {
                    const int h = b16 * 16 + (lane & 7) + (lane >> 4) * 8;
                    uint32_t b[4];
                    load4(b, m.q + h * kDim + spread(h, step * kSlice + k * 16 + ((lane >> 3) & 1) * 8));
                    product(acc[2 * b16], a, b[0], b[1]);
                    product(acc[2 * b16 + 1], a, b[2], b[3]);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) m.p[warp * 16 + gid + (i / 2) * 8][j * 8 + lid * 2 + i % 2] = acc[j][i] * (1.0f / 16.0f);
        __syncthreads();
        // softmax: a query a lane, its cells over the warps
        const auto over_block = [&](float x, auto join) {
            m.part[warp][lane] = x;
            __syncthreads();
            x = m.part[0][lane];
#pragma unroll
            for (int w = 1; w < kWarps; ++w) x = join(x, m.part[w][lane]);
            __syncthreads();
            return x;
        };
        const int live = static_cast<int>(min(max(own - k0, static_cast<int64_t>(0)), static_cast<int64_t>(n)));
        float high = top, more = 0.0f, e[kKeys / kWarps];
#pragma unroll
        for (int i = 0; i < kKeys / kWarps; ++i) {
            const int at = warp + i * kWarps;
            e[i] = at < live ? m.p[at][lane] : -INFINITY;
            high = fmaxf(high, e[i]);
        }
        high = over_block(high, [](float a, float b) { return fmaxf(a, b); });
#pragma unroll
        for (int i = 0; i < kKeys / kWarps; ++i) {
            e[i] = __expf(e[i] - high);
            more += e[i];
            m.w[lane * kKeys + spread(lane, warp + i * kWarps)] = __half_as_ushort(__float2half_rn(e[i]));
        }
        more = over_block(more, [](float a, float b) { return a + b; });
        const float fade = __expf(top - high);
        sum = fmaf(sum, fade, more), top = high;
        if (warp == 0) m.fade[lane] = fade;
        // values: a warp 32 of them for every query, a slice of the cells at a time
        const int steps = (n + kSlice - 1) / kSlice;
        __syncthreads();
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float f = m.fade[a * 16 + gid + (i / 2) * 8];
#pragma unroll
                for (int j = 0; j < 4; ++j) o[a][j][i] *= f;
            }
#pragma unroll
        for (int step = 0; step < kValueSlices; ++step) {
            if (step >= steps) break;
#pragma unroll
            for (int i = 0; i < kSlice / 8; ++i) *reinterpret_cast<uint4*>(m.v + row * kDim + spread(row, col + i * 8)) = values[step % kAhead][i];
            if (step + kAhead < kValueSlices) read_values(k0, step + kAhead);
            else if (k0 + kKeys < end) read_keys(k0 + kKeys, step + kAhead - kValueSlices);
            __syncthreads();
#pragma unroll
            for (int k = 0; k < kSlice / 16; ++k) {
                uint32_t b[2][4];
                const int line = k * 16 + (lane & 15);
#pragma unroll
                for (int j = 0; j < 2; ++j) load4_turned(b[j], m.v + line * kDim + spread(line, warp * 32 + j * 16 + (lane >> 4) * 8));
#pragma unroll
                for (int a16 = 0; a16 < 2; ++a16) {
                    const int h = a16 * 16 + (lane & 15);
                    uint32_t a[4];
                    load4(a, m.w + h * kKeys + spread(h, step * kSlice + k * 16 + (lane >> 4) * 8));
#pragma unroll
                    for (int j = 0; j < 4; ++j) product(o[a16][j], a, b[j / 2][2 * (j % 2)], b[j / 2][2 * (j % 2) + 1]);
                }
            }
            __syncthreads();
        }
    }
    if (warp == 0) m.sum[lane] = sum;
    __syncthreads();
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int h = a * 16 + gid + (i / 2) * 8;
            if (first + h >= all) continue;
            const size_t at = place(first + h);
            const float inv = 1.0f / m.sum[h];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int value = warp * 32 + j * 8 + lid * 2 + i % 2;
                out[at * kDim + value] = o[a][j][i] * inv * (1.0f / (1.0f + expf(-qg[(2 * at + 1) * kDim + value])));
            }
        }
}

}  // namespace

bool has_cores() {
    int device = 0, major = 0, minor = 0;
    return cudaGetDevice(&device) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
           cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess && 10 * major + minor >= 75;
}

void attend_cores(const Shape& s, const Cache& c, const float* q, const float* qg, int64_t pos0, int rows, float* out, cudaStream_t st) {
    const int all = rows * (s.heads / s.kv_heads);
    cores_kernel<<<dim3(static_cast<unsigned>(s.kv_heads), static_cast<unsigned>((all + kCoreQueries - 1) / kCoreQueries)), kThreads, 0, st>>>(s, c, q, qg, pos0, rows, out);
}

}  // namespace basalt::oldgpu::attention
