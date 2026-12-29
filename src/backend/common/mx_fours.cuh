// src/backend/common/mx_fours.cuh - how the FP32 row products read MXFP8 and Q8_0 weights: four neighbouring values a lane.
#pragma once

#include "backend/common/mx_gemm.hpp"

#include <cuda_fp16.h>

namespace basalt::backend::mx {

/// 2^(e - 127) of a UE8M0 scale.
__device__ __forceinline__ float ue8m0(uint32_t e) { return __uint_as_float(e == 0 ? 0x00400000u : e << 23); }

/// Two E4M3 codes (bits 0-7 and 16-23) as FP16 values scaled by 2^-8, exact.
__device__ __forceinline__ __half2 e4m3x2(uint32_t c) {
    const uint32_t h = ((c & 0x00800080u) << 8) | ((c & 0x007f007fu) << 7);
    return *reinterpret_cast<const __half2*>(&h);
}

/// Four neighbouring weights, values 4 lane.. of 128, whose bytes start at p: their values and their scale, whose product
/// is the weight.
struct Mxfp8Four {
    static constexpr int kBytes = kMxfp8Bytes;
    static constexpr int kTailValues = 128;   ///< a row is whole 128s
    uint32_t c, s;
    __device__ __forceinline__ void read(const uint8_t* p, int lane) {
        const uint32_t* u = reinterpret_cast<const uint32_t*>(p);
        s = u[0], c = u[1 + lane];
    }
    __device__ __forceinline__ float4 values() const {
        const float2 a = __half22float2(e4m3x2((c & 0xffu) | ((c & 0xff00u) << 8)));
        const float2 d = __half22float2(e4m3x2(((c >> 16) & 0xffu) | ((c >> 8) & 0xff0000u)));
        return make_float4(a.x, a.y, d.x, d.y);
    }
    __device__ __forceinline__ float scale(int lane) const { return ue8m0((s >> (8 * (lane >> 3))) & 255u) * 256.0f; }
};
struct Q8Four {
    static constexpr int kBytes = 128 / kQ8Values * kQ8Bytes;
    static constexpr int kTailValues = kQ8Values;   ///< a row may end with 32, 64 or 96 values
    uint16_t lo, hi, s;
    __device__ __forceinline__ void read(const uint8_t* p, int lane) {
        const uint16_t* block = reinterpret_cast<const uint16_t*>(p + (lane >> 3) * kQ8Bytes);
        s = block[0], lo = block[1 + 2 * (lane & 7)], hi = block[2 + 2 * (lane & 7)];
    }
    __device__ __forceinline__ float4 values() const {
        return make_float4(static_cast<int8_t>(lo & 255), static_cast<int8_t>(lo >> 8), static_cast<int8_t>(hi & 255), static_cast<int8_t>(hi >> 8));
    }
    __device__ __forceinline__ float scale(int) const { return __half2float(__ushort_as_half(s)); }
};

}  // namespace basalt::backend::mx
