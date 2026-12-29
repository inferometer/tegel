// src/models/lfm3/oldgpu/attend_chunk.cu - a prompt's attention on FP16 tensor cores (kernels.hpp, attend_chunk): sixteen rows
// and one key head a block, their keys in tiles on a fixed grid of positions. A warp holds the four query heads of four rows and
// half of every tile's keys, with an online softmax a query; the two halves join at the end. A key outside a row's sight weighs
// exactly nothing, so a row's bits do not depend on the rows beside it.
#include "models/lfm3/oldgpu/kernels.hpp"

#include "basalt/core/device.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::lfm3::oldgpu {
namespace {

constexpr int kThreads = 256, kDim = basalt::oldgpu::gqa::kDim;
constexpr int kGroup = 4, kQueries = 16;        ///< query heads per key head; the queries of a warp's product
constexpr int kWarpRows = kQueries / kGroup, kWarpsHeld = 4, kBlockRows = kWarpRows * kWarpsHeld;
constexpr int kTile = 64, kHalf = kTile / 2;    ///< keys a block stages, a warp takes of them
constexpr int kLd = kDim + 8;                   ///< eight neighbouring rows reach different banks
constexpr int kLoads = kTile * kDim / 8 / kThreads;
constexpr float kNone = -1e30f;                 ///< the largest score of a query that has seen no key: finite, so exp(kNone - kNone) is 1

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Without tensor cores these are empty, and the kernel over them is never launched.
/// Four 8x8 matrices of shared memory, lane l naming row l % 8 of matrix l / 8; `turned`: their columns as rows.
template <bool Turned>
__device__ __forceinline__ void load4(uint32_t (&r)[4], const void* p) {
#if __CUDA_ARCH__ >= 750
    const uint32_t at = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    if constexpr (Turned) asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
    else asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
#endif
}
/// c [16][8] += a [16][8] b [8][8]: a0 and c[0 .. 1] are row lane / 4, a1 and c[2 .. 3] row lane / 4 + 8.
__device__ __forceinline__ void product(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
#if __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
#endif
}

struct Smem {
    union {
        struct {
            alignas(16) uint16_t k[kTile][kLd];
            alignas(16) uint16_t v[kTile][kLd];
        };
        float o[kWarpsHeld][kQueries][kDim];    ///< the second halves' values, once the keys are done
    };
    float m[kWarpsHeld][kQueries], l[kWarpsHeld][kQueries];
};
static_assert(sizeof(float) * kWarpsHeld * kQueries * kDim <= 2 * sizeof(uint16_t) * kTile * kLd);

__global__ void __launch_bounds__(kThreads) attend_chunk_kernel(Attend a, int rows) {
    __shared__ Smem s;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, gid = lane >> 2, lid = lane & 3;
    const int mine = warp % kWarpsHeld, half = warp / kWarpsHeld, n_kv = a.sh.n_kv;
    const int head = blockIdx.x, r0 = static_cast<int>(blockIdx.y) * kBlockRows, w0 = r0 + mine * kWarpRows;
    const int64_t w = a.sh.window;
    const auto first = [&](int64_t pos) { return w > 0 && pos >= w ? pos - w + 1 : 0; };
    const int64_t tile0 = first(a.pos0 + r0) / kTile, tile1 = (a.pos0 + min(r0 + kBlockRows, rows) - 1) / kTile;
    const bool live = w0 < rows;                ///< the warp has a row
    const int64_t warp_lo = first(a.pos0 + w0), warp_hi = a.pos0 + min(w0 + kWarpRows, rows);

    // the thread's two queries (gid, gid + 8), held as the products read them, and the keys their rows see
    uint32_t q[kDim / 8][2];
    int64_t lo[2], hi[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int g = gid + 8 * i, r = w0 + g / kGroup;
        const bool has = r < rows;
        lo[i] = has ? first(a.pos0 + r) : 0, hi[i] = has ? a.pos0 + r + 1 : 0;
        const float* from = a.q + (static_cast<size_t>(has ? r : 0) * a.sh.n_head + head * kGroup + g % kGroup) * kDim;
#pragma unroll
        for (int k = 0; k < kDim / 8; ++k) {
            const float2 x = reinterpret_cast<const float2*>(from + 8 * k)[lid];
            q[k][i] = pack(x.x, x.y);
        }
    }
    float o[kDim / 8][4];
#pragma unroll
    for (int d = 0; d < kDim / 8; ++d)
#pragma unroll
        for (int i = 0; i < 4; ++i) o[d][i] = 0.0f;
    float m[2] = {kNone, kNone}, l[2] = {0.0f, 0.0f};

    // a tile's keys and values on their way to shared memory
    uint4 next[2][kLoads];
    const auto load = [&](int64_t tile) {
        const size_t cell = static_cast<size_t>(tile * kTile % a.kv.cap);
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int at = i * kThreads + t;
            const size_t from = ((cell + at / (kDim / 8)) * n_kv + head) * kDim + at % (kDim / 8) * 8;
            next[0][i] = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(a.kv.k) + from);
            next[1][i] = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(a.kv.v) + from);
        }
    };
    load(tile0);
    for (int64_t tile = tile0; tile <= tile1; ++tile) {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int at = i * kThreads + t;
            *reinterpret_cast<uint4*>(s.k[at / (kDim / 8)] + at % (kDim / 8) * 8) = next[0][i];
            *reinterpret_cast<uint4*>(s.v[at / (kDim / 8)] + at % (kDim / 8) * 8) = next[1][i];
        }
        if (tile < tile1) load(tile + 1);
        __syncthreads();
        const int64_t k0 = tile * kTile + half * kHalf;
        if (live && k0 < warp_hi && k0 + kHalf > warp_lo) {
            float c[kHalf / 8][4];
#pragma unroll
            for (int j = 0; j < kHalf / 8; ++j)
#pragma unroll
                for (int i = 0; i < 4; ++i) c[j][i] = 0.0f;
#pragma unroll
            for (int k = 0; k < kDim / 8; ++k) {
                uint32_t b[4];
                load4<false>(b, s.k[half * kHalf + lane] + 8 * k);
#pragma unroll
                for (int j = 0; j < kHalf / 8; ++j) product(c[j], q[k][0], q[k][1], b[j]);
            }
            uint32_t p[kHalf / 8][2];
            float keep[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float top = m[i];
#pragma unroll
                for (int j = 0; j < kHalf / 8; ++j)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int64_t key = k0 + 8 * j + 2 * lid + e;
                        if (key < lo[i] || key >= hi[i]) c[j][2 * i + e] = -INFINITY;
                        top = fmaxf(top, c[j][2 * i + e]);
                    }
                top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
                top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
                keep[i] = expf(m[i] - top);
                m[i] = top;
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < kHalf / 8; ++j) {
                    const float x = expf(c[j][2 * i] - top), y = expf(c[j][2 * i + 1] - top);
                    p[j][i] = pack(x, y);
                    sum += x + y;
                }
                sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                l[i] = fmaf(l[i], keep[i], sum);
            }
#pragma unroll
            for (int d = 0; d < kDim / 8; d += 4) {
                uint32_t b[4][4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    load4<true>(b[e], s.v[half * kHalf + lane] + 8 * (d + e));
#pragma unroll
                    for (int i = 0; i < 4; ++i) o[d + e][i] *= keep[i / 2];
                }
#pragma unroll
                for (int j = 0; j < kHalf / 8; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) product(o[d + e], p[j][0], p[j][1], b[e][j]);
            }
        }
        __syncthreads();
    }
    if (half == 1) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (lid == 0) s.m[mine][gid + 8 * i] = m[i], s.l[mine][gid + 8 * i] = l[i];
#pragma unroll
            for (int d = 0; d < kDim / 8; ++d) reinterpret_cast<float2*>(s.o[mine][gid + 8 * i] + 8 * d)[lid] = make_float2(o[d][2 * i], o[d][2 * i + 1]);
        }
    }
    __syncthreads();
    if (half == 1) return;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int g = gid + 8 * i, r = w0 + g / kGroup;
        if (r >= rows) continue;
        const float other = s.m[mine][g], top = fmaxf(m[i], other), f = expf(m[i] - top), h = expf(other - top);
        const float inv = 1.0f / (l[i] * f + s.l[mine][g] * h);
        float2* to = reinterpret_cast<float2*>(a.out + (static_cast<size_t>(r) * a.sh.n_head + head * kGroup + g % kGroup) * kDim);
#pragma unroll
        for (int d = 0; d < kDim / 8; ++d) {
            const float2 y = reinterpret_cast<const float2*>(s.o[mine][g] + 8 * d)[lid];
            to[4 * d + lid] = make_float2((o[d][2 * i] * f + y.x * h) * inv, (o[d][2 * i + 1] * f + y.y * h) * inv);
        }
    }
}

}  // namespace

bool attend_cores() { return core::device_tensor_cores(); }

bool attend_chunk_takes(const basalt::oldgpu::gqa::Shape& sh) { return sh.n_head == kGroup * sh.n_kv && sh.hd == kDim; }

void attend_chunk(const Attend& a, int rows, void* stream) {
    if (rows <= 0) return;
    if (!attend_chunk_takes(a.sh) || a.gate != nullptr || a.last >= 0 || a.first > 0 || a.kv.cap % kTile != 0) throw std::invalid_argument("lfm3 attend_chunk: a shape without a kernel");
    attend_chunk_kernel<<<dim3(static_cast<unsigned>(a.sh.n_kv), static_cast<unsigned>((rows + kBlockRows - 1) / kBlockRows)), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(a, rows);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("lfm3 attend_chunk: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::lfm3::oldgpu
