// src/backend/arch/turing/kernels/cvt_turing.cuh - pure-software E2M1/E4M3/BF16 helpers for Turing (sm_75).
//
// Turing has NO hardware FP4/FP8 conversion instruction (`cvt.rn.f16x2.e2m1x2` is sm_100+, `cvt.rn.f16x2.e4m3x2`
// / `cvt.rn.bf16x2.e4m3x2` are sm_89+) and no `mul.rn.bf16x2` (sm_90+) nor BF16 tensor cores. Every helper below is
// therefore an exact software table/bit path that compiles for sm_75 without any sm80+ instruction or intrinsic.
// The conversions are adapted from:
//   * 2TimesMeta/basalt-sm86-port patches/basalt-sm86-upstream-main.patch (MIT):
//       narrow_bf16.cuh  `cvt.rn.bf16x2.e4m3x2` / `cvt.rn.f16x2.e2m1x2` exact software fallbacks and `bf16x2_mul`.
//       fp4_cvt.cuh      software E2M1 magnitude table and E4M3 table path.
//   * dunkman/Basalt-Ampere commit ccb4bc08f (MIT) which carried the same software E4M3/E2M1 paths on Ampere.
//   * include/basalt/artifact/dequant.hpp (MIT, Basalt) for the exact E4M3/E2M1/UE4M3/UE8M0 code semantics.
// The tables cover every code, so the software path is exact (bit-identical to the hardware conversions where those
// exist). These helpers are available to the generic kernels and future tuned Turing kernels; the current generic
// kernels decode blocks through quant_math.hpp's scalar decoders, which use the same semantics.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../quant_math.hpp"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 750
#error "basalt_backend_turing device code must be compiled for sm_75 only (no cp.async/BF16/FP8/FP4 hardware)"
#endif

namespace basalt::backend::arch::turing {

/// f16x2 (two FP16 halves in a uint32) as bf16x2, each half through fp32 (exact for E4M3/E2M1 values).
__device__ __forceinline__ unsigned tur_f16x2_bf16x2(unsigned f) {
    const uint32_t lo = f & 0xFFFFu;
    const uint32_t hi = f >> 16;
    const float a = tur_fp16_to_f32(static_cast<uint16_t>(lo));
    const float b = tur_fp16_to_f32(static_cast<uint16_t>(hi));
    return static_cast<unsigned>(tur_f32_to_bf16(a)) | (static_cast<unsigned>(tur_f32_to_bf16(b)) << 16);
}

/// Two E4M3 bytes (low 16 bits of x, low byte in the lower half) as bf16x2, exactly, in software.
__device__ __forceinline__ unsigned tur_e4m3x2_bf16x2(unsigned x) {
    const float lo = tur_e4m3_to_f32(static_cast<uint8_t>(x & 0xFFu));
    const float hi = tur_e4m3_to_f32(static_cast<uint8_t>((x >> 8) & 0xFFu));
    return static_cast<unsigned>(tur_f32_to_bf16(lo)) | (static_cast<unsigned>(tur_f32_to_bf16(hi)) << 16);
}

/// Four bytes of E2M1 codes (two nibbles per byte, low nibble first) as four bf16x2 words, exactly, in software.
__device__ __forceinline__ void tur_e2m1x8_bf16x2(unsigned w, unsigned (&h)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (w >> (8 * i)) & 0xFFu;
        const uint16_t lo = tur_e2m1_f16_bits(static_cast<uint8_t>(b & 0x0Fu));
        const uint16_t hi = tur_e2m1_f16_bits(static_cast<uint8_t>((b >> 4) & 0x0Fu));
        h[i] = tur_f16x2_bf16x2(static_cast<unsigned>(lo) | (static_cast<unsigned>(hi) << 16));
    }
}

/// Four E2M1 codes as four f16x2 words (low nibble first), software table (Turing has no cvt.rn.f16x2.e2m1x2).
__device__ __forceinline__ void tur_e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (w >> (8 * i)) & 0xFFu;
        const uint16_t lo = tur_e2m1_f16_bits(static_cast<uint8_t>(b & 0x0Fu));
        const uint16_t hi = tur_e2m1_f16_bits(static_cast<uint8_t>((b >> 4) & 0x0Fu));
        d[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
}

/// Two E4M3 bytes as two f16x2 pairs (low byte pair in lo), exact over every code, in software.
__device__ __forceinline__ void tur_e4m3x4_f16x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
    const __half2 a = __floats2half2_rn(tur_e4m3_to_f32(static_cast<uint8_t>(w & 0xFFu)),
                                        tur_e4m3_to_f32(static_cast<uint8_t>((w >> 8) & 0xFFu)));
    const __half2 b = __floats2half2_rn(tur_e4m3_to_f32(static_cast<uint8_t>((w >> 16) & 0xFFu)),
                                        tur_e4m3_to_f32(static_cast<uint8_t>((w >> 24) & 0xFFu)));
    lo = *reinterpret_cast<const uint32_t*>(&a);
    hi = *reinterpret_cast<const uint32_t*>(&b);
}

/// The two UE4M3 scale bytes of one NVFP4 block as an f16x2 pair (half the E4M3 magnitude; matches dequant.hpp).
/// Software path only on Turing (no `__nv_cvt_fp8x2_to_halfraw2` hardware instruction exists below sm_89).
__device__ __forceinline__ __half2 tur_nv4_scale_pair(uint32_t db) {
    return __floats2half2_rn(tur_ue4m3_to_f32_half(static_cast<uint8_t>(db & 0xFFu)),
                             tur_ue4m3_to_f32_half(static_cast<uint8_t>((db >> 8) & 0xFFu)));
}

/// bf16x2 multiply rounded once; `mul.rn.bf16x2` needs sm_90, so on Turing each half goes through fp32 (from the
/// 2TimesMeta sm86 patch `bf16x2_mul`, which itself is a software fallback below sm_90).
__device__ __forceinline__ unsigned tur_bf16x2_mul(unsigned a, unsigned b) {
    const float a0 = tur_bf16_to_f32(static_cast<uint16_t>(a & 0xFFFFu));
    const float a1 = tur_bf16_to_f32(static_cast<uint16_t>(a >> 16));
    const float b0 = tur_bf16_to_f32(static_cast<uint16_t>(b & 0xFFFFu));
    const float b1 = tur_bf16_to_f32(static_cast<uint16_t>(b >> 16));
    return static_cast<unsigned>(tur_f32_to_bf16(a0 * b0)) |
           (static_cast<unsigned>(tur_f32_to_bf16(a1 * b1)) << 16);
}

/// E2M1x8 scaled by a bf16x2 scale (exact: a code times a UE4M3 scale has at most five significant bits).
__device__ __forceinline__ void tur_e2m1x8_bf16x2_scaled(unsigned w, unsigned sc, unsigned (&h)[4]) {
    unsigned t[4];
    tur_e2m1x8_bf16x2(w, t);
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = tur_bf16x2_mul(t[i], sc);
}

}  // namespace basalt::backend::arch::turing
