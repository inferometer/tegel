// src/models/mistral5/oldgpu/prompt_attend.cu - a prompt's sparse MQA on FP16 tensor cores: kernels.cu's attend, block by
// block. Keys and values are halves already; a query, and a softmax weight, is the sum of two halves, so the products
// lose next to nothing against the FP32 ones.
#include "models/mistral5/oldgpu/attend_part.hpp"

#include <cuda_fp16.h>

namespace basalt::models::mistral5::oldgpu {
namespace {

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kHeads = kSdsaMaxHeads, kDim = kSdsaHeadDim;
constexpr int kSlice = 32;              ///< of the keys' values, then of the keys, a step stages
constexpr int kSliceLd = kSlice + 8;    ///< eight neighbouring rows reach different banks
static_assert(kAttendKeys == kThreads && kHeads == 16 && kDim == 256);

/// Where value `col` of a row of kDim halves lies: eight neighbouring rows reach different banks.
__device__ __forceinline__ int spread(int row, int col) { return col ^ ((row & 7) << 3); }
__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
/// What rounding x to a half leaves over.
__device__ __forceinline__ float left(float x) { return x - __half2float(__float2half_rn(x)); }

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

struct Smem {
    union {
        alignas(16) uint16_t q[2][kHeads * kDim];             ///< the queries' halves
        alignas(16) float p[kAttendKeys][kHeads];             ///< scores, then weights
        alignas(16) uint16_t v[kSlice * kDim];                ///< a slice of keys, all their values
    };
    union {
        alignas(16) uint16_t k[kAttendKeys][kSliceLd];        ///< every key, a slice of its values
        alignas(16) uint16_t w[2][kHeads * kAttendKeys];      ///< the weights' halves, a head a row
    };
    int32_t at[kAttendKeys];
    float top[kHeads], sum[kHeads];
};

__global__ void __launch_bounds__(kThreads) prompt_attend_kernel(const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos,
                                                                 const int32_t* __restrict__ sel, int top_k, float scale,
                                                                 const uint16_t* __restrict__ kv, int chunks,
                                                                 AttendPart* __restrict__ parts) {
    __shared__ Smem s;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, gid = lane >> 2, lid = lane & 3;
    const size_t r = blockIdx.y;
    const int64_t n_keys = static_cast<int64_t>(pos[r]) + 1, k0 = static_cast<int64_t>(blockIdx.x) * kAttendKeys;
    const int32_t* list = n_keys > top_k ? sel + r * top_k : nullptr;
    const int n = static_cast<int>(min(min(n_keys, static_cast<int64_t>(top_k)) - k0, static_cast<int64_t>(kAttendKeys)));
    if (n <= 0) return;
#pragma unroll
    for (int i = 0; i < kHeads * kDim / 4 / kThreads; ++i) {
        const int j = i * kThreads + t, h = j / (kDim / 4), c = j % (kDim / 4) * 4;
        const float4 x = reinterpret_cast<const float4*>(q + r * ld_q)[j];
        *reinterpret_cast<uint2*>(s.q[0] + h * kDim + spread(h, c)) = make_uint2(pack(x.x, x.y), pack(x.z, x.w));
        *reinterpret_cast<uint2*>(s.q[1] + h * kDim + spread(h, c)) = make_uint2(pack(left(x.x), left(x.y)), pack(left(x.z), left(x.w)));
    }
    const int32_t key = t < n ? static_cast<int32_t>(list ? list[k0 + t] : k0 + t) : -1;
    s.at[t] = key;

    // scores: a warp 32 keys against every head, a slice of the values at a time
    float acc[2][2][4] = {};   // [16 keys][8 heads]
    uint4 mine[kSlice / 8];
    const auto load_keys = [&](int step) {
        const uint4* from = reinterpret_cast<const uint4*>(kv + static_cast<size_t>(max(key, 0)) * 2 * kDim + step * kSlice);
#pragma unroll
        for (int i = 0; i < kSlice / 8; ++i) mine[i] = key < 0 ? make_uint4(0u, 0u, 0u, 0u) : from[i];
    };
    load_keys(0);
    for (int step = 0; step < kDim / kSlice; ++step) {
#pragma unroll
        for (int i = 0; i < kSlice / 8; ++i) reinterpret_cast<uint4*>(s.k[t])[i] = mine[i];
        if (step + 1 < kDim / kSlice) load_keys(step + 1);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kSlice / 16; ++k) {
            const int h = (lane & 7) + (lane >> 4) * 8, c = step * kSlice + k * 16 + ((lane >> 3) & 1) * 8;
            uint32_t b[2][4];
            load4(b[0], s.q[0] + h * kDim + spread(h, c));
            load4(b[1], s.q[1] + h * kDim + spread(h, c));
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                uint32_t a[4];
                load4(a, s.k[warp * 32 + g * 16 + (lane & 15)] + k * 16 + (lane >> 4) * 8);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    product(acc[g][j], a, b[0][2 * j], b[0][2 * j + 1]);
                    product(acc[g][j], a, b[1][2 * j], b[1][2 * j + 1]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int g = 0; g < 2; ++g)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int k = warp * 32 + g * 16 + gid + (i / 2) * 8;
                s.p[k][j * 8 + lid * 2 + i % 2] = k < n ? acc[g][j][i] * scale : -INFINITY;
            }
    __syncthreads();
    // softmax: head h on threads 16 i + h
    {
        const int h = t % kHeads;
        __shared__ float part[kWarps][kHeads];
        const auto over_block = [&](float x, auto join) {   // a head's 16 threads are two lanes of each warp
            x = join(x, __shfl_xor_sync(0xffffffffu, x, 16));
            if (lane < kHeads) part[warp][lane] = x;
            __syncthreads();
            float all = part[0][h];
#pragma unroll
            for (int w = 1; w < kWarps; ++w) all = join(all, part[w][h]);
            __syncthreads();
            return all;
        };
        float top = -INFINITY, sum = 0.0f;
        for (int i = t / kHeads; i < kAttendKeys; i += kThreads / kHeads) top = fmaxf(top, s.p[i][h]);
        top = over_block(top, [](float a, float b) { return fmaxf(a, b); });
#pragma unroll
        for (int i = t / kHeads; i < kAttendKeys; i += kThreads / kHeads) {
            const float e = __expf(s.p[i][h] - top);
            sum += e;
            const __half hi = __float2half_rn(e), lo = __float2half_rn(e - __half2float(hi));
            s.w[0][h * kAttendKeys + spread(h, i)] = __half_as_ushort(hi);
            s.w[1][h * kAttendKeys + spread(h, i)] = __half_as_ushort(lo);
        }
        sum = over_block(sum, [](float a, float b) { return a + b; });
        if (t < kHeads) s.top[t] = top, s.sum[t] = sum;
    }
    // values: a warp 32 of them for every head, a slice of the keys at a time
    float o[4][4] = {};        // [16 heads][8 values]
    const auto load_values = [&](int step) {
        const int32_t from = s.at[step * kSlice + t / (kDim / kSlice)];
        const uint4* p = reinterpret_cast<const uint4*>(kv + (static_cast<size_t>(max(from, 0)) * 2 + 1) * kDim + t % (kDim / kSlice) * kSlice);
#pragma unroll
        for (int i = 0; i < kSlice / 8; ++i) mine[i] = from < 0 ? make_uint4(0u, 0u, 0u, 0u) : p[i];
    };
    load_values(0);
    const int steps = (n + kSlice - 1) / kSlice;
    for (int step = 0; step < steps; ++step) {
        const int row = t / (kDim / kSlice), col = t % (kDim / kSlice) * kSlice;
#pragma unroll
        for (int i = 0; i < kSlice / 8; ++i) *reinterpret_cast<uint4*>(s.v + row * kDim + spread(row, col + i * 8)) = mine[i];
        if (step + 1 < steps) load_values(step + 1);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kSlice / 16; ++k) {
            const int h = lane & 15, c = step * kSlice + k * 16 + (lane >> 4) * 8;
            uint32_t a[2][4];
            load4(a[0], s.w[0] + h * kAttendKeys + spread(h, c));
            load4(a[1], s.w[1] + h * kAttendKeys + spread(h, c));
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t b[4];
                const int line = k * 16 + (lane & 15);
                load4_turned(b, s.v + line * kDim + spread(line, warp * 32 + j * 16 + (lane >> 4) * 8));
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    product(o[2 * j + i], a[0], b[2 * i], b[2 * i + 1]);
                    product(o[2 * j + i], a[1], b[2 * i], b[2 * i + 1]);
                }
            }
        }
        __syncthreads();
    }
    AttendPart& out = parts[r * chunks + blockIdx.x];
    if (t < kHeads) out.m[t] = s.top[t], out.l[t] = s.sum[t];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) out.o[gid + (i / 2) * 8][warp * 32 + j * 8 + lid * 2 + i % 2] = o[j][i];
}

}  // namespace

bool has_prompt_attend() {
    int device = 0, major = 0, minor = 0;
    return cudaGetDevice(&device) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
           cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess && 10 * major + minor >= 75;
}

void prompt_attend_parts(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int top_k, float scale,
                         const uint16_t* kv, int chunks, AttendPart* parts, void* stream) {
    prompt_attend_kernel<<<dim3(static_cast<unsigned>(chunks), static_cast<unsigned>(rows)), kThreads, 0, (cudaStream_t) stream>>>(
        q, ld_q, pos, sel, top_k, scale, kv, chunks, parts);
}

}  // namespace basalt::models::mistral5::oldgpu
