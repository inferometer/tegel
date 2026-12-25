// src/models/mistral5/oldgpu/prompt_scores.cu - a prompt's indexer scores on FP16 tensor cores. Queries and keys are E4M3
// codes, exact as halves, and the sums are FP32: against kernels.cu's idx_scores only the order of the sums differs.
#include "models/mistral5/oldgpu/attend_part.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::models::mistral5::oldgpu {
namespace {

constexpr int kThreads = 256, kWarps = kThreads / 32, kIdxHeads = 4;
constexpr int kRows = 16, kQueries = kRows * kIdxHeads;   ///< a block's
constexpr int kWarpKeys = 32, kBlockKeys = 2 * kWarps * kWarpKeys;
constexpr int kLd = kIdxDim + 8;   ///< eight neighbouring queries reach different banks

/// Two E4M3 codes as halves over 2^8, exact.
__device__ __forceinline__ uint32_t halves(uint32_t c) {
    c = (c & 0xffu) | ((c & 0xff00u) << 8);
    return ((c & 0x00800080u) << 8) | ((c & 0x007f007fu) << 7);
}
// Without tensor cores these are empty, and the kernel over them is never launched.
__device__ __forceinline__ void load4(uint32_t (&r)[4], const void* p) {
#if __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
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

/// A block: kBlockKeys keys for kRows rows. A warp takes 32 keys against every query.
__global__ void __launch_bounds__(kThreads) prompt_scores_kernel(const float* __restrict__ qf, const float* __restrict__ qw,
                                                                 const int32_t* __restrict__ pos, int rows, int64_t keys,
                                                                 const uint8_t* __restrict__ idx, float* __restrict__ scores, int64_t ld) {
    __shared__ __align__(16) uint16_t q[kQueries][kLd];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, gid = lane >> 2, lid = lane & 3;
    const int r0 = blockIdx.y * kRows;
#pragma unroll
    for (int i = 0; i < kQueries * kIdxDim / 4 / kThreads; ++i) {
        const int j = i * kThreads + t, h = j / (kIdxDim / 4), c = j % (kIdxDim / 4);
        const float4 x = reinterpret_cast<const float4*>(qf + (static_cast<size_t>(min(r0 + h / kIdxHeads, rows - 1)) * kIdxHeads + h % kIdxHeads) * kIdxDim)[c];
        __half2* to = reinterpret_cast<__half2*>(q[h] + 4 * c);
        to[0] = __floats2half2_rn(x.x, x.y), to[1] = __floats2half2_rn(x.z, x.w);
    }
    // columns 2 lid and 2 lid + 1 of every eight: two heads of a row
    const int pair = lid & 1;
    float weight[kRows / 2][2];
    int32_t last[kRows / 2];
#pragma unroll
    for (int j = 0; j < kQueries / 8; ++j) {
        const int row = min(r0 + 2 * j + (lid >> 1), rows - 1);
        weight[j][0] = qw[static_cast<size_t>(row) * kIdxHeads + 2 * pair], weight[j][1] = qw[static_cast<size_t>(row) * kIdxHeads + 2 * pair + 1];
        last[j] = pos[row];
    }
    __syncthreads();
    const int64_t end = min(keys, (static_cast<int64_t>(blockIdx.x) + 1) * kBlockKeys);
    for (int64_t k0 = static_cast<int64_t>(blockIdx.x) * kBlockKeys + warp * kWarpKeys; k0 < end; k0 += kWarps * kWarpKeys) {
        const uint8_t* key[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) key[i] = idx + static_cast<size_t>(min(k0 + gid + 8 * i, keys - 1)) * kIdxRowBytes;
        float d[2][kQueries / 8][4];
#pragma unroll
        for (int g = 0; g < 2; ++g)
#pragma unroll
            for (int j = 0; j < kQueries / 8; ++j)
#pragma unroll
                for (int i = 0; i < 4; ++i) d[g][j][i] = 0.0f;
#pragma unroll 2
        for (int c = 0; c < kIdxDim; c += 16) {
            uint32_t a[2][4];
#pragma unroll
            for (int g = 0; g < 2; ++g)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    a[g][i] = halves(*reinterpret_cast<const uint16_t*>(key[2 * g + (i & 1)] + c + 8 * (i >> 1) + 2 * lid));
#pragma unroll
            for (int j = 0; j < kQueries / 8; j += 2) {
                uint32_t b[4];   // queries 8 j .. 8 j + 15, a half of the sixteen columns each
                load4(b, q[8 * j + (lane & 7) + 8 * (lane >> 4)] + c + 8 * ((lane >> 3) & 1));
#pragma unroll
                for (int g = 0; g < 2; ++g) product(d[g][j], a[g], b[0], b[1]), product(d[g][j + 1], a[g], b[2], b[3]);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {   // keys k0 + gid + 8 i
            const int64_t at = k0 + gid + 8 * i;
            const float ks = *reinterpret_cast<const float*>(key[i] + kIdxDim) * 256.0f;
#pragma unroll
            for (int j = 0; j < kQueries / 8; ++j) {
                float s = weight[j][0] * fmaxf(d[i >> 1][j][2 * (i & 1)], 0.0f) + weight[j][1] * fmaxf(d[i >> 1][j][2 * (i & 1) + 1], 0.0f);
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                const int row = r0 + 2 * j + (lid >> 1);
                if (pair == 0 && row < rows && at < keys) scores[static_cast<size_t>(row) * ld + at] = at <= last[j] ? s * ks : -INFINITY;
            }
        }
    }
}

}  // namespace

void prompt_scores(const float* qf, const float* qw, const int32_t* pos, int rows, int64_t keys, const uint8_t* idx, float* scores,
                   int64_t ld, void* stream) {
    prompt_scores_kernel<<<dim3(static_cast<unsigned>((keys + kBlockKeys - 1) / kBlockKeys), (rows + kRows - 1) / kRows), kThreads, 0, (cudaStream_t) stream>>>(
        qf, qw, pos, rows, keys, idx, scores, ld);
}

}  // namespace basalt::models::mistral5::oldgpu
