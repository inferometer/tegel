// src/oldgpu/attend_cores.cu - a prompt's attention on FP16 tensor cores: a block takes 64 queries of a key/value head
// over all their cells, 64 at a time, and keeps the softmax running. Queries and weights are rounded to FP16, and so are
// the values of int8 cells (a code times its scale).
#include "oldgpu/attend_cores.hpp"

#include "basalt/core/device.hpp"

#include <cuda_fp16.h>

#include <cfloat>

namespace basalt::oldgpu::attention {
namespace {

constexpr int kThreads = 512, kWarps = kThreads / 32;
constexpr int kKeys = 64;                       ///< cells of a step
constexpr int kKeySlice = 64, kCellSlice = 32;  ///< staged at a time: of the keys' values, of the cells whose values are read
constexpr int kSliceLd = kKeySlice + 8;         ///< eight neighbouring rows reach different banks
constexpr int kHalf = kCoreQueries / 32, kOver = kWarps / kHalf;   ///< a lane has a query while the softmax runs, a warp one of its kOver parts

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

struct Smem {   // 60 KB of the 64 a block can have on sm_75
    alignas(16) uint16_t q[kCoreQueries * kDim];
    union {
        alignas(16) float p[kKeys][kCoreQueries];             ///< the scores
        alignas(16) uint16_t v[kCellSlice * kDim];                ///< a slice of the cells, all their values
    };
    union {
        alignas(16) uint16_t k[kKeys][kSliceLd];              ///< every cell's key, a slice of its values
        alignas(16) uint16_t w[kCoreQueries * kKeys];         ///< the weights, a query a row
    };
    float part[kWarps][32];
    float fade[kCoreQueries], sum[kCoreQueries];
};

/// Eight codes of an int8 cell as FP16 values, each code times the scale `by` of their group.
__device__ __forceinline__ uint4 widened(uint2 codes, float by) {
    const uint32_t w[2] = {codes.x, codes.y};
    uint32_t r[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        r[j] = pack(static_cast<float>(static_cast<int8_t>(w[j / 2] >> (16 * (j % 2)))) * by, static_cast<float>(static_cast<int8_t>(w[j / 2] >> (16 * (j % 2) + 8))) * by);
    return make_uint4(r[0], r[1], r[2], r[3]);
}

template <bool I8>
__global__ void __launch_bounds__(kThreads) cores_kernel(Shape s, Cache c, const float* __restrict__ q, const float* __restrict__ qg, int64_t pos0, int rows,
                                                         float* __restrict__ out) {
    extern __shared__ __align__(16) unsigned char room[];
    Smem& m = *reinterpret_cast<Smem*>(room);
    constexpr int kWords = cell_words(I8 ? Cells::int8 : Cells::fp16);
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
    const int over = warp % kOver, query = warp / kOver * 32 + lane;
    const int64_t own = pos0 + min(first + query, all - 1) / per + 1, end = pos0 + (min(first + kCoreQueries, all) - 1) / per + 1;
    const uint16_t *ck = head_keys(c, g), *cv = head_values(c, g);
    float top = -FLT_MAX, sum = 0.0f;
    float o[2][4][4] = {};     // [16 queries][8 values]
    for (int64_t k0 = 0; k0 < end; k0 += kKeys) {
        const int n = static_cast<int>(min(end - k0, static_cast<int64_t>(kKeys)));
        // scores: a warp 16 cells against 16 queries, a slice of the values at a time; a thread stages an eighth of a cell's slice
        float acc[2][4] = {};  // [16 cells][8 queries]
        const int cell = t >> 3, eighth = t & 7;
        const auto load_key = [&](int step) {
            const uint16_t* at = ck + (k0 + min(cell, n - 1)) * kWords;
            if constexpr (I8) {
                const int first = step * kKeySlice + eighth * 8;
                return widened(reinterpret_cast<const uint2*>(at)[first / 8], __half2float(__ushort_as_half(at[kDim / 2 + first / kGroup])));
            } else {
                return reinterpret_cast<const uint4*>(at + step * kKeySlice)[eighth];
            }
        };
        uint4 key = load_key(0);
#pragma unroll 1
        for (int step = 0; step < kDim / kKeySlice; ++step) {
            reinterpret_cast<uint4*>(m.k[cell])[eighth] = key;
            if (step + 1 < kDim / kKeySlice) key = load_key(step + 1);
            __syncthreads();
#pragma unroll
            for (int k = 0; k < kKeySlice / 16; ++k) {
                uint32_t a[4], b[4];
                load4(a, m.k[(warp >> 2) * 16 + (lane & 15)] + k * 16 + (lane >> 4) * 8);
                const int h = (warp & 3) * 16 + (lane & 7) + (lane >> 4) * 8;
                load4(b, m.q + h * kDim + spread(h, step * kKeySlice + k * 16 + ((lane >> 3) & 1) * 8));
                product(acc[0], a, b[0], b[1]);
                product(acc[1], a, b[2], b[3]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) m.p[(warp >> 2) * 16 + gid + (i / 2) * 8][(warp & 3) * 16 + j * 8 + lid * 2 + i % 2] = acc[j][i] * (1.0f / 16.0f);
        __syncthreads();
        // softmax: a query's cells over kOver warps
        const auto join_parts = [&](float x, auto join) {
            m.part[warp][lane] = x;
            __syncthreads();
            x = m.part[warp - over][lane];
#pragma unroll
            for (int w = 1; w < kOver; ++w) x = join(x, m.part[warp - over + w][lane]);
            __syncthreads();
            return x;
        };
        const int live = static_cast<int>(min(max(own - k0, static_cast<int64_t>(0)), static_cast<int64_t>(n)));
        float high = top, more = 0.0f, e[kKeys / kOver];
#pragma unroll
        for (int i = 0; i < kKeys / kOver; ++i) {
            const int at = over + i * kOver;
            e[i] = at < live ? m.p[at][query] : -INFINITY;
            high = fmaxf(high, e[i]);
        }
        high = join_parts(high, [](float a, float b) { return fmaxf(a, b); });
#pragma unroll
        for (int i = 0; i < kKeys / kOver; ++i) {
            e[i] = __expf(e[i] - high);
            more += e[i];
            m.w[query * kKeys + spread(query, over + i * kOver)] = __half_as_ushort(__float2half_rn(e[i]));
        }
        more = join_parts(more, [](float a, float b) { return a + b; });
        const float fade = __expf(top - high);
        sum = fmaf(sum, fade, more), top = high;
        if (over == 0) m.fade[query] = fade;
        // values: a warp 32 of them for 32 queries, a slice of the cells at a time
        const int row = t >> 4, col = (t & 15) * 16, steps = (n + kCellSlice - 1) / kCellSlice;
        uint4 mine[2];
        const auto load_values = [&](int step) {
            const uint16_t* at = cv + (k0 + min(step * kCellSlice + row, n - 1)) * kWords;
            if constexpr (I8) {
                const uint4 codes = reinterpret_cast<const uint4*>(at)[col / 16];
                const float by = __half2float(__ushort_as_half(at[kDim / 2 + col / kGroup]));
                mine[0] = widened(make_uint2(codes.x, codes.y), by), mine[1] = widened(make_uint2(codes.z, codes.w), by);
            } else {
                const uint4* from = reinterpret_cast<const uint4*>(at + col);
                mine[0] = from[0], mine[1] = from[1];
            }
        };
        load_values(0);
        __syncthreads();
        const int part = warp >> 3, across = warp & 7;
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float f = m.fade[part * 32 + a * 16 + gid + (i / 2) * 8];
#pragma unroll
                for (int j = 0; j < 4; ++j) o[a][j][i] *= f;
            }
#pragma unroll 1
        for (int step = 0; step < steps; ++step) {
#pragma unroll
            for (int i = 0; i < 2; ++i) *reinterpret_cast<uint4*>(m.v + row * kDim + spread(row, col + i * 8)) = mine[i];
            if (step + 1 < steps) load_values(step + 1);
            __syncthreads();
#pragma unroll
            for (int k = 0; k < kCellSlice / 16; ++k) {
                uint32_t b[2][4];
                const int line = k * 16 + (lane & 15);
#pragma unroll
                for (int j = 0; j < 2; ++j) load4_turned(b[j], m.v + line * kDim + spread(line, across * 32 + j * 16 + (lane >> 4) * 8));
#pragma unroll
                for (int a16 = 0; a16 < 2; ++a16) {
                    const int h = part * 32 + a16 * 16 + (lane & 15);
                    uint32_t a[4];
                    load4(a, m.w + h * kKeys + spread(h, step * kCellSlice + k * 16 + (lane >> 4) * 8));
#pragma unroll
                    for (int j = 0; j < 4; ++j) product(o[a16][j], a, b[j / 2][2 * (j % 2)], b[j / 2][2 * (j % 2) + 1]);
                }
            }
            __syncthreads();
        }
    }
    if (over == 0) m.sum[query] = sum;
    __syncthreads();
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int h = (warp >> 3) * 32 + a * 16 + gid + (i / 2) * 8;
            if (first + h >= all) continue;
            const size_t at = place(first + h);
            const float inv = 1.0f / m.sum[h];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int value = (warp & 7) * 32 + j * 8 + lid * 2 + i % 2;
                out[at * kDim + value] = o[a][j][i] * inv * (1.0f / (1.0f + expf(-qg[(2 * at + 1) * kDim + value])));
            }
        }
}

}  // namespace

bool has_cores() { return core::device_tensor_cores(); }

void attend_cores(const Shape& s, const Cache& c, const float* q, const float* qg, int64_t pos0, int rows, float* out, cudaStream_t st) {
    const int all = rows * (s.heads / s.kv_heads);
    const dim3 grid(static_cast<unsigned>(s.kv_heads), static_cast<unsigned>((all + kCoreQueries - 1) / kCoreQueries));
    // more than the 48 KB of a static one
    if (c.form == Cells::int8) {
        cudaFuncSetAttribute(cores_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Smem));
        cores_kernel<true><<<grid, kThreads, sizeof(Smem), st>>>(s, c, q, qg, pos0, rows, out);
    } else {
        cudaFuncSetAttribute(cores_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Smem));
        cores_kernel<false><<<grid, kThreads, sizeof(Smem), st>>>(s, c, q, qg, pos0, rows, out);
    }
}

}  // namespace basalt::oldgpu::attention
