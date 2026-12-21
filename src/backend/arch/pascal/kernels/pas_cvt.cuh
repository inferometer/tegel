// src/backend/arch/pascal/kernels/pas_cvt.cuh - software E2M1/E4M3/BF16/f16 helpers for Pascal (sm_60/sm_61).
//
// Pascal has no hardware FP4/FP8 conversion instruction (sm_89+/sm_100+), no BF16 arithmetic/conversion hardware
// (`mul.rn.bf16x2` is sm_90+), and no tensor cores. Every converter here is an exact software table/bit path, so the
// results are bit-identical to the hardware conversions on Ada/Blackwell kernels (the E4M3/E2M1 tables are exact over
// every code). FP16 storage conversions use the sm_53+ `__half` builtins (`__float2half_rn`/`__half2float`, which
// compile to F2F on Pascal) but half arithmetic is deliberately avoided: GP104's half ALU is slow and Pascal's fast
// half path (GP100/P100) is not assumed; accumulations stay FP32.
//
// Adapted from the Inferrum Ampere backend's kernels/cvt_ampere.cuh (T4, fork-owned), itself derived from:
//   * 2TimesMeta/basalt-sm86-port patches/basalt-sm86-upstream-main.patch (MIT):
//       narrow_bf16.cuh  exact software E4M3->bf16 and bf16x2 multiply fallback;
//       fp4_cvt.cuh      software E2M1 magnitude table and E4M3 conversion fallback.
//   * dunkman/Basalt-Ampere commit ccb4bc08f (MIT) which carried the same guards on its sm_86 branch.
//   * include/basalt/artifact/dequant.hpp (MIT, Basalt) for the exact E4M3/E2M1 code semantics.
// The hardware-specific `#if __CUDA_ARCH__ >= 890/1000` inline-PTX branches from the Ampere copy are intentionally
// removed: on Pascal they can never be selected and `cuda_fp8.h`/Blackwell PTX would only add compile risk.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../quant_math.hpp"

namespace basalt::backend::arch::pascal {

/// f16x2 (two FP16 halves in a uint32) as bf16x2, each half through fp32 (exact for E4M3/E2M1 values).
__device__ __forceinline__ unsigned pas_f16x2_bf16x2(unsigned f) {
    const uint32_t lo = f & 0xFFFFu;
    const uint32_t hi = f >> 16;
    const float a = pas_fp16_to_f32(static_cast<uint16_t>(lo));
    const float b = pas_fp16_to_f32(static_cast<uint16_t>(hi));
    return static_cast<unsigned>(pas_f32_to_bf16(a)) | (static_cast<unsigned>(pas_f32_to_bf16(b)) << 16);
}

/// Two E4M3 bytes (low 16 bits of x, low byte in the lower half) as bf16x2, exactly (software on every Pascal card).
__device__ __forceinline__ unsigned pas_e4m3x2_bf16x2(unsigned x) {
    const float lo = pas_e4m3_to_f32(static_cast<uint8_t>(x & 0xFFu));
    const float hi = pas_e4m3_to_f32(static_cast<uint8_t>((x >> 8) & 0xFFu));
    return static_cast<unsigned>(pas_f32_to_bf16(lo)) | (static_cast<unsigned>(pas_f32_to_bf16(hi)) << 16);
}

/// Four bytes of E2M1 codes (two nibbles per byte, low nibble first) as four bf16x2 words, exactly.
__device__ __forceinline__ void pas_e2m1x8_bf16x2(unsigned w, unsigned (&h)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (w >> (8 * i)) & 0xFFu;
        const uint16_t lo = pas_e2m1_f16_bits(static_cast<uint8_t>(b & 0x0Fu));
        const uint16_t hi = pas_e2m1_f16_bits(static_cast<uint8_t>((b >> 4) & 0x0Fu));
        h[i] = pas_f16x2_bf16x2(static_cast<unsigned>(lo) | (static_cast<unsigned>(hi) << 16));
    }
}

/// Four E2M1 codes as four f16x2 words (low nibble first), software table on Pascal.
__device__ __forceinline__ void pas_e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (w >> (8 * i)) & 0xFFu;
        const uint16_t lo = pas_e2m1_f16_bits(static_cast<uint8_t>(b & 0x0Fu));
        const uint16_t hi = pas_e2m1_f16_bits(static_cast<uint8_t>((b >> 4) & 0x0Fu));
        d[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
}

/// Two E4M3 bytes as two f16x2 pairs (low byte pair in lo), exact over every code.
__device__ __forceinline__ void pas_e4m3x4_f16x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
    const __half2 a = __floats2half2_rn(pas_e4m3_to_f32(static_cast<uint8_t>(w & 0xFFu)),
                                        pas_e4m3_to_f32(static_cast<uint8_t>((w >> 8) & 0xFFu)));
    const __half2 b = __floats2half2_rn(pas_e4m3_to_f32(static_cast<uint8_t>((w >> 16) & 0xFFu)),
                                        pas_e4m3_to_f32(static_cast<uint8_t>((w >> 24) & 0xFFu)));
    lo = *reinterpret_cast<const uint32_t*>(&a);
    hi = *reinterpret_cast<const uint32_t*>(&b);
}

/// The two UE4M3 scale bytes of one NVFP4 block as an f16x2 pair (half the E4M3 magnitude; matches dequant.hpp).
__device__ __forceinline__ __half2 pas_nv4_scale_pair(uint32_t db) {
    return __floats2half2_rn(pas_ue4m3_to_f32_half(static_cast<uint8_t>(db & 0xFFu)),
                             pas_ue4m3_to_f32_half(static_cast<uint8_t>((db >> 8) & 0xFFu)));
}

/// bf16x2 multiply rounded once; each half goes through fp32 (exact; no bf16x2 multiply on Pascal/Volta).
__device__ __forceinline__ unsigned pas_bf16x2_mul(unsigned a, unsigned b) {
    const float a0 = pas_bf16_to_f32(static_cast<uint16_t>(a & 0xFFFFu));
    const float a1 = pas_bf16_to_f32(static_cast<uint16_t>(a >> 16));
    const float b0 = pas_bf16_to_f32(static_cast<uint16_t>(b & 0xFFFFu));
    const float b1 = pas_bf16_to_f32(static_cast<uint16_t>(b >> 16));
    return static_cast<unsigned>(pas_f32_to_bf16(a0 * b0)) |
           (static_cast<unsigned>(pas_f32_to_bf16(a1 * b1)) << 16);
}

/// E2M1x8 scaled by a bf16x2 scale (exact: a code times a UE4M3 scale has at most five significant bits).
__device__ __forceinline__ void pas_e2m1x8_bf16x2_scaled(unsigned w, unsigned sc, unsigned (&h)[4]) {
    unsigned t[4];
    pas_e2m1x8_bf16x2(w, t);
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = pas_bf16x2_mul(t[i], sc);
}

}  // namespace basalt::backend::arch::pascal
