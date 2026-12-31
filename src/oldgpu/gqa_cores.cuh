// src/oldgpu/gqa_cores.cuh - the parts of the attention kernels on FP16 tensor cores (gqa_cores.cu, gqa_cores_teams.cu).
#pragma once

#include "oldgpu/gqa_cores.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::oldgpu::gqa {
namespace {

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float2 unpack(uint32_t x) { return __half22float2(*reinterpret_cast<const __half2*>(&x)); }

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
/// c [16][8] += a [16][8] b [8][8]. Lane (g, l) = (lane / 4, lane % 4) holds a0 = a[g][2l, 2l+1], a1 = a[g+8][2l, 2l+1],
/// b = b[2l, 2l+1][g], c = {c[g][2l], c[g][2l+1], c[g+8][2l], c[g+8][2l+1]}.
__device__ __forceinline__ void product(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
#if __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
#endif
}

/// x and y as FP16, and what the rounding left as a second pair.
__device__ __forceinline__ void two_terms(float x, float y, uint32_t& hi, uint32_t& lo) {
    hi = pack(x, y);
    const float2 r = unpack(hi);
    lo = pack(x - r.x, y - r.y);
}
/// Weights as a product leaves them (lane (g, l): key g of queries 2 l and 2 l + 1) as the sums read them: query g's of keys 2 l and 2 l + 1.
__device__ __forceinline__ uint32_t weights_turned(uint32_t w, int g, int l) {
    const uint32_t x = __shfl_sync(0xffffffffu, w, 8 * l + (g >> 1)), y = __shfl_sync(0xffffffffu, w, 8 * l + 4 + (g >> 1));
    return (g & 1) ? (x >> 16) | (y & 0xffff0000u) : (x & 0xffffu) | (y << 16);
}
/// K = rope(V * k_weight): eight of a key's values (x) turn with the ones hd / 2 on (y) by the key's angle, the product of two
/// (cos, sin) in `lo` and `hi` (gqa::rope_tables), two a float4; `weight`: two of x's, two of y's. In two terms.
__device__ __forceinline__ void turn_eight(const float4* lo, const float4* hi, const float4* weight, uint4 xs, uint4 ys, uint32_t (&kx)[2][4], uint32_t (&ky)[2][4]) {
    const uint32_t xv[4] = {xs.x, xs.y, xs.z, xs.w}, yv[4] = {ys.x, ys.y, ys.z, ys.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float2 x = unpack(xv[e]), y = unpack(yv[e]);
        const float4 h = hi[e], w = lo[e], n = weight[e];
        const float x0 = x.x * n.x, x1 = x.y * n.y, y0 = y.x * n.z, y1 = y.y * n.w;
        const float c0 = __fmaf_rn(h.x, w.x, -(h.y * w.y)), s0 = __fmaf_rn(h.y, w.x, h.x * w.y);
        const float c1 = __fmaf_rn(h.z, w.z, -(h.w * w.w)), s1 = __fmaf_rn(h.w, w.z, h.z * w.w);
        two_terms(__fmaf_rn(x0, c0, -(y0 * s0)), __fmaf_rn(x1, c1, -(y1 * s1)), kx[0][e], kx[1][e]);
        two_terms(__fmaf_rn(y0, c0, x0 * s0), __fmaf_rn(y1, c1, x1 * s1), ky[0][e], ky[1][e]);
    }
}

/// 16 bytes from device memory to shared memory, not through a register; copies since the last commit_copies() are a group,
/// and wait_copies() returns when every group has arrived. Empty below sm_80: a kernel with them is not launched there.
__device__ __forceinline__ void copy16(void* to, const void* from) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(to))), "l"(from) : "memory");
#endif
}
__device__ __forceinline__ void commit_copies() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
__device__ __forceinline__ void wait_copies() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
}

}  // namespace
}  // namespace basalt::oldgpu::gqa
