// src/backend/arch/turing/kernels/turing_mma.cuh - sm_75 tensor-core lowering helpers and warp reductions.
//
// Turing (sm_75) has FP16 HMMA m16n8k8 and INT8 IMMA m8n8k16; it does NOT have the sm_80+ m16n8k16 FP16 / m16n8k32
// INT8 `mma.sync` shapes and does NOT have the sm_80+ `__reduce_*_sync` intrinsics. This header provides:
//   * tur_mma_s8_m8n8k16 - native sm_75 IMMA m8n8k16 s8 dot.
//   * tur_mma_s8_m16n8k32 - an m16n8k32-shaped (Ampere donor tile) interface lowered to four m8n8k16 calls so the
//     existing Q8_0/I8 shared-memory tile structure runs on Turing.
//   * tur_mma_f16_m16n8k8 - native sm_75 HMMA m16n8k8 f16 dot.
//   * tur_mma_f16_m16n8k16 - an m16n8k16-shaped interface lowered to two m16n8k8 calls (F16 GEMM path).
//   * tur_warp_sum_add - full-warp integer sum via shfl butterfly (no `__reduce_add_sync` on sm_75).
//
// Attribution (MIT; same lineage as Basalt):
//   * jackhax/basalt PR #2991 branch pr1-turing-decode `include/basalt/kernels/turing_mma.cuh` and branch
//     pr2-turing-prompt `src/prefill/mmq/mma.cuh`: the sm_75 `turing_mma_s8` (4x m8n8k16) and `turing_mma_f16`
//     (2x m16n8k8) register mappings and the shfl-based `turing_warp_sum_add`.
//   * llama.cpp ggml-cuda `mma.cuh` Turing branch (as credited by jackhax's header), MIT.
//   * Wixely/Basalt-Turing (Sandstone) `include/basalt/kernels/half_mma.cuh` / `turing_warp.cuh`: the same
//     m16n8k8-for-m16n8k16 lowering and shfl warp reductions.
//
// Fragment layouts (lane l: g = l / 4, t = l % 4):
//   m8n8k16 s8: A 8x16 = 1 reg/lane = row g, k = 4t..4t+3. B 16x8 = 1 reg/lane = k = 4t..4t+3, column g.
//               D 8x8 s32 = 2 regs/lane = row g, columns 2t and 2t+1.
//   m16n8k32 s8 (m16 rows x n8 cols x k32): A 4 regs: a0 = row g, k 0..15 chunk; a1 = row g+8, same k chunk;
//               a2 = row g, k 16..31 chunk; a3 = row g+8, same. B 2 regs: b0 = k 0..15 chunk, b1 = k 16..31 chunk
//               (column g). D 4 regs: d0/d1 = row g, d2/d3 = row g+8; columns 2t/2t+1.
//               Lowering: d[0..1] = a0*b0 + a2*b1; d[2..3] = a1*b0 + a3*b1.
//   m16n8k8 f16: A 16x8 = 2 regs: a0 = row g k 2t..2t+1; a1 = row g+8 same. B 8x8 col-major (stored N x K)
//               = 1 reg: k 2t..2t+1, column g. D 4 floats: d0,d1 = row g cols 2t,2t+1; d2,d3 = row g+8.
//   m16n8k16 f16 (2x m16n8k8): A 4 regs: a0/a1 = rows g/g+8 k 0..7; a2/a3 = rows g/g+8 k 8..15.
//               B 2 regs: b0 = k 0..7, b1 = k 8..15 (column g). Lowering: m16n8k8(d, a0,a1,b0) then
//               m16n8k8(d, a2,a3,b1).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 750
#error "basalt_backend_turing device code must be compiled for sm_75 only (sm_80+ mma shapes are lowered here)"
#endif

namespace basalt::backend::arch::turing {

/// Native Turing IMMA: d[0..1] += A(8x16) * B(16x8), s8 inputs, s32 accumulate. 1 A/B reg per lane.
__device__ __forceinline__ void tur_mma_s8_m8n8k16(int* d, unsigned a, unsigned b) {
#if defined(__CUDA_ARCH__)
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a), "r"(b));
#else
    (void)d;
    (void)a;
    (void)b;
#endif
}

/// m16n8k32-shaped s8 MMA lowered to four sm_75 m8n8k16 instructions (see layout comment above).
__device__ __forceinline__ void tur_mma_s8_m16n8k32(int (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                   unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__)
    // Row group g: k 0..15 (a0) and k 16..31 (a2), column group g with B k 0..15 / 16..31 (b0/b1).
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a0), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a2), "r"(b1));
    // Row group g+8: k 0..15 (a1) and k 16..31 (a3).
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d[2]), "+r"(d[3])
                 : "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d[2]), "+r"(d[3])
                 : "r"(a3), "r"(b1));
#else
    (void)d;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
#endif
}

/// Native Turing HMMA: d[0..3] += A(16x8 f16) * B(8x8 f16), fp32 accumulate. A = 2 regs (half2), B = 1 reg.
__device__ __forceinline__ void tur_mma_f16_m16n8k8(float (&d)[4], unsigned a0, unsigned a1, unsigned b0) {
#if defined(__CUDA_ARCH__)
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(b0));
#else
    (void)d;
    (void)a0;
    (void)a1;
    (void)b0;
#endif
}

/// m16n8k16-shaped f16 MMA lowered to two sm_75 m16n8k8 instructions (A 4 regs, B 2 regs).
__device__ __forceinline__ void tur_mma_f16_m16n8k16(float (&d)[4], const unsigned (&a)[4], unsigned b0,
                                                    unsigned b1) {
#if defined(__CUDA_ARCH__)
    tur_mma_f16_m16n8k8(d, a[0], a[1], b0);
    tur_mma_f16_m16n8k8(d, a[2], a[3], b1);
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

/// Full-warp unsigned sum via shfl_xor butterfly; Turing has no `__reduce_add_sync` (sm_80+).
__device__ __forceinline__ unsigned tur_warp_sum_add(unsigned v) {
    unsigned s = v;
#pragma unroll
    for (int m = 16; m; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m, 32);
    return s;
}

}  // namespace basalt::backend::arch::turing
