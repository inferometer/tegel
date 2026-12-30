// src/models/qwen4exp/backend_ext_cores.cuh - the tile of a long prompt's FP16 tensor-core products.
//
// A block of 256 threads multiplies 128 rows by 64 outputs and walks the inputs in steps of 32, as weights_mma_kernel of
// src/backend/common/mx_gemm.cu does: the next step's rows and weights are read while this one's are multiplied.  A
// kernel brings its own rows and weights into the tile and takes the sums from the accumulators.
#pragma once

#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>

#include <cstdint>

namespace basalt::models::qwen4exp::backend_ext::cuda::cores {

constexpr int kThreads = 256, kTileRows = 128, kTileOut = 64, kStep = 32;
constexpr int kLd = kStep + 8;      ///< a tile row's halves: eight neighbouring rows reach different banks
constexpr float kMost = 65504.0f;   ///< the largest FP16 value

template <int kOut, int kRows = kTileRows>
struct TileOf {
    alignas(16) uint16_t x[kRows][kLd];
    alignas(16) uint16_t w[kOut][kLd];
};
using Tile = TileOf<kTileOut>;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void load4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))));
}
/// c[16 x 8] += a[16 x 16] b[16 x 8]
__device__ __forceinline__ void product(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[2]), "r"(a[3]), "r"(b1));
}
#else   // cards without the FP16 tensor cores never launch these kernels
__device__ __forceinline__ void load4(uint32_t (&)[4], const void*) {}
__device__ __forceinline__ void product(float (&)[4], const uint32_t (&)[4], uint32_t, uint32_t) {}
#endif

__device__ __forceinline__ uint32_t halves(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
/// The same for values that may lie beyond FP16.
__device__ __forceinline__ uint32_t halves_within(float lo, float hi) { return halves(basalt::kernels::half_held(lo), basalt::kernels::half_held(hi)); }

/// The step's products of the warp's 16 rows by the first `groups` groups of eight of the tile's outputs join `acc`.
template <int kGroups, int kRows = kTileRows>
__device__ __forceinline__ void multiply(const TileOf<8 * kGroups, kRows>& cur, float (&acc)[kGroups][4], int groups = kGroups) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane & 7, m = lane >> 3;   // ldmatrix: matrix m, its row g
    uint32_t a0[4], a1[4];
    const uint16_t* ar = cur.x[warp * 16 + 8 * (m & 1) + g] + 8 * (m >> 1);
    load4(a0, ar);
    load4(a1, ar + 16);
#pragma unroll
    for (int j = 0; j < kGroups; ++j) {
        if (j >= groups) continue;
        uint32_t b[4];
        load4(b, cur.w[8 * j + g] + 8 * m);
        product(acc[j], a0, b[0], b[1]);
        product(acc[j], a1, b[2], b[3]);
    }
}

}  // namespace basalt::models::qwen4exp::backend_ext::cuda::cores
