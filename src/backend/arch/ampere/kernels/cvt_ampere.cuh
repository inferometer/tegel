// src/backend/arch/ampere/kernels/cvt_ampere.cuh - software E2M1/E4M3/BF16 helpers for Ampere (sm_80/sm_86).
//
// Ampere has no hardware FP4/FP8 conversion instruction and no `mul.rn.bf16x2` (sm_90+). These exact software
// helpers are adapted from:
//   * 2TimesMeta/basalt-sm86-port patches/basalt-sm86-upstream-main.patch (MIT):
//       narrow_bf16.cuh  anticates `cvt.rn.bf16x2.e4m3x2` (sm_89) and `cvt.rn.f16x2.e2m1x2` (sm_100) with exact
//                        software paths and `bf16x2_mul` via f16/bf16 ops below sm_90.
//       fp4_cvt.cuh      software E2M1 magnitude table and E4M3 `__nv_cvt_fp8x2_to_halfraw2` fallback.
//   * dunkman/Basalt-Ampere commit ccb4bc08f (MIT) which carried the same guards on its sm_86 branch.
//   * include/basalt/artifact/dequant.hpp (MIT, Basalt) for the exact E4M3/E2M1 code semantics.
// The E4M3/E2M1 tables are exact over every code, so the software path is bit-identical to the hardware conversion.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../quant_math.hpp"

namespace basalt::backend::arch::ampere {

/// f16x2 (two FP16 halves in a uint32) as bf16x2, each half through fp32 (exact for E4M3/E2M1 values).
__device__ __forceinline__ unsigned amp_f16x2_bf16x2(unsigned f) {
    const uint32_t lo = f & 0xFFFFu;
    const uint32_t hi = f >> 16;
    const float a = amp_fp16_to_f32(static_cast<uint16_t>(lo));
    const float b = amp_fp16_to_f32(static_cast<uint16_t>(hi));
    return static_cast<unsigned>(amp_f32_to_bf16(a)) | (static_cast<unsigned>(amp_f32_to_bf16(b)) << 16);
}

/// Two E4M3 bytes (low 16 bits of x, low byte in the lower half) as bf16x2, exactly.
__device__ __forceinline__ unsigned amp_e4m3x2_bf16x2(unsigned x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const unsigned short v = static_cast<unsigned short>(x);
    unsigned h;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(v));
    return h;
#else
    const float lo = amp_e4m3_to_f32(static_cast<uint8_t>(x & 0xFFu));
    const float hi = amp_e4m3_to_f32(static_cast<uint8_t>((x >> 8) & 0xFFu));
    return static_cast<unsigned>(amp_f32_to_bf16(lo)) | (static_cast<unsigned>(amp_f32_to_bf16(hi)) << 16);
#endif
}

/// Four bytes of E2M1 codes (two nibbles per byte, low nibble first) as four bf16x2 words, exactly.
__device__ __forceinline__ void amp_e2m1x8_bf16x2(unsigned w, unsigned (&h)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    unsigned f[4];
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3])
        : "r"(w));
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = amp_f16x2_bf16x2(f[i]);
#else
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (w >> (8 * i)) & 0xFFu;
        const uint16_t lo = amp_e2m1_f16_bits(static_cast<uint8_t>(b & 0x0Fu));
        const uint16_t hi = amp_e2m1_f16_bits(static_cast<uint8_t>((b >> 4) & 0x0Fu));
        h[i] = amp_f16x2_bf16x2(static_cast<unsigned>(lo) | (static_cast<unsigned>(hi) << 16));
    }
#endif
}

/// Four E2M1 codes as four f16x2 words (low nibble first), software table below sm_100 (from sm86 port fp4_cvt.cuh).
__device__ __forceinline__ void amp_e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; cvt.rn.f16x2.e2m1x2 %2, b2; "
        "cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(w));
#else
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (w >> (8 * i)) & 0xFFu;
        const uint16_t lo = amp_e2m1_f16_bits(static_cast<uint8_t>(b & 0x0Fu));
        const uint16_t hi = amp_e2m1_f16_bits(static_cast<uint8_t>((b >> 4) & 0x0Fu));
        d[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
#endif
}

/// Two E4M3 bytes as two f16x2 pairs (low byte pair in lo), exact over every code.
__device__ __forceinline__ void amp_e4m3x4_f16x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2; cvt.rn.f16x2.e4m3x2 %0, h0; cvt.rn.f16x2.e4m3x2 %1, h1; }"
        : "=r"(lo), "=r"(hi)
        : "r"(w));
#else
    const __half2 a = __floats2half2_rn(amp_e4m3_to_f32(static_cast<uint8_t>(w & 0xFFu)),
                                        amp_e4m3_to_f32(static_cast<uint8_t>((w >> 8) & 0xFFu)));
    const __half2 b = __floats2half2_rn(amp_e4m3_to_f32(static_cast<uint8_t>((w >> 16) & 0xFFu)),
                                        amp_e4m3_to_f32(static_cast<uint8_t>((w >> 24) & 0xFFu)));
    lo = *reinterpret_cast<const uint32_t*>(&a);
    hi = *reinterpret_cast<const uint32_t*>(&b);
#endif
}

/// The two UE4M3 scale bytes of one NVFP4 block as an f16x2 pair (half the E4M3 magnitude; matches dequant.hpp).
__device__ __forceinline__ __half2 amp_nv4_scale_pair(uint32_t db) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(db), __NV_E4M3);
    const __half2 h = *reinterpret_cast<const __half2*>(&hr);
    return __hmul2(h, __float2half2_rn(0.5f));
#else
    return __floats2half2_rn(amp_ue4m3_to_f32_half(static_cast<uint8_t>(db & 0xFFu)),
                             amp_ue4m3_to_f32_half(static_cast<uint8_t>((db >> 8) & 0xFFu)));
#endif
}

/// bf16x2 multiply rounded once; `mul.rn.bf16x2` needs sm_90, below that each half goes through fp32 (from the
/// 2TimesMeta sm86 patch `bf16x2_mul`).
__device__ __forceinline__ unsigned amp_bf16x2_mul(unsigned a, unsigned b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
#else
    const float a0 = amp_bf16_to_f32(static_cast<uint16_t>(a & 0xFFFFu));
    const float a1 = amp_bf16_to_f32(static_cast<uint16_t>(a >> 16));
    const float b0 = amp_bf16_to_f32(static_cast<uint16_t>(b & 0xFFFFu));
    const float b1 = amp_bf16_to_f32(static_cast<uint16_t>(b >> 16));
    return static_cast<unsigned>(amp_f32_to_bf16(a0 * b0)) |
           (static_cast<unsigned>(amp_f32_to_bf16(a1 * b1)) << 16);
#endif
}

/// E2M1x8 scaled by a bf16x2 scale (exact: a code times a UE4M3 scale has at most five significant bits).
__device__ __forceinline__ void amp_e2m1x8_bf16x2_scaled(unsigned w, unsigned sc, unsigned (&h)[4]) {
    unsigned t[4];
    amp_e2m1x8_bf16x2(w, t);
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = amp_bf16x2_mul(t[i], sc);
}

// Donor-compatible aliases (names used by the sm86 port headers).
__device__ __forceinline__ void e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) { amp_e2m1x8_f16x2(w, d); }
__device__ __forceinline__ void e4m3x4_f16x2(uint32_t w, uint32_t& lo, uint32_t& hi) { amp_e4m3x4_f16x2(w, lo, hi); }
__device__ __forceinline__ unsigned e4m3x2_bf16x2(unsigned x) { return amp_e4m3x2_bf16x2(x); }
__device__ __forceinline__ unsigned bf16x2_mul(unsigned a, unsigned b) { return amp_bf16x2_mul(a, b); }
__device__ __forceinline__ __half2 nv4_scale_pair(uint32_t db) { return amp_nv4_scale_pair(db); }

}  // namespace basalt::backend::arch::ampere
