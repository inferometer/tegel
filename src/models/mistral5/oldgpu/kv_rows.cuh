// src/models/mistral5/oldgpu/kv_rows.cuh - what a kernel reads of a cached position, in either format: the key's and the
// value's 256 values each. An FP8 row is the release's own ("fp8_kv_cache"), as basalt/models/mistral5/kernels.hpp lays it
// out (KvFmt::Fp8): E4M3 codes, then a power-of-two scale for each 128 of them. A code times its scale is exact as a half
// as long as the value is one, so both formats go through the same products.
#pragma once

#include "models/mistral5/oldgpu/kernels.hpp"

#include <cuda_fp16.h>

namespace basalt::models::mistral5::oldgpu {

/// Two E4M3 codes as halves over 2^8, exact.
__device__ __forceinline__ uint32_t e4m3_halves(uint32_t c) {
    c = (c & 0xffu) | ((c & 0xff00u) << 8);
    return ((c & 0x00800080u) << 8) | ((c & 0x007f007fu) << 7);
}
__device__ __forceinline__ float2 floats_of(uint32_t halves) { return __half22float2(*reinterpret_cast<const __half2*>(&halves)); }

template <bool kFp8> struct KvRow {
    static constexpr int kDim = kSdsaHeadDim;
    const uint8_t* at;
    __device__ __forceinline__ KvRow(const uint8_t* kv, int64_t position) : at(kv + static_cast<size_t>(position) * kv_row_bytes(kFp8)) {}

    __device__ __forceinline__ float scale(int part, int i) const { return reinterpret_cast<const float*>(at + 2 * kDim)[2 * part + (i >= kDim / 2 ? 1 : 0)]; }
    /// Values i .. i + 7 of the key (part 0) or the value (1), i a multiple of 8.
    __device__ __forceinline__ void floats(int part, int i, float2 (&v)[4]) const {
        if constexpr (kFp8) {
            const uint2 c = *reinterpret_cast<const uint2*>(at + part * kDim + i);
            const float s = scale(part, i) * 256.0f;
            v[0] = floats_of(e4m3_halves(c.x)), v[1] = floats_of(e4m3_halves(c.x >> 16));
            v[2] = floats_of(e4m3_halves(c.y)), v[3] = floats_of(e4m3_halves(c.y >> 16));
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j].x *= s, v[j].y *= s;
        } else {
            const uint4 h = *reinterpret_cast<const uint4*>(at + (part * kDim + i) * 2);
            v[0] = floats_of(h.x), v[1] = floats_of(h.y), v[2] = floats_of(h.z), v[3] = floats_of(h.w);
        }
    }
    /// One value.
    __device__ __forceinline__ float one(int part, int i) const {
        if constexpr (kFp8) return floats_of(e4m3_halves(at[part * kDim + i])).x * (scale(part, i) * 256.0f);
        else return __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(at)[part * kDim + i]));
    }
    /// Values i .. i + 31 as halves, i a multiple of 32.
    __device__ __forceinline__ void halves(int part, int i, uint4 (&h)[4]) const {
        if constexpr (kFp8) {
            uint32_t* to = reinterpret_cast<uint32_t*>(h);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 v[4];
                floats(part, i + 8 * j, v);
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const __half2 x = __floats2half2_rn(v[l].x, v[l].y);
                    to[4 * j + l] = *reinterpret_cast<const uint32_t*>(&x);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) h[j] = reinterpret_cast<const uint4*>(at + (part * kDim + i) * 2)[j];
        }
    }
};

}  // namespace basalt::models::mistral5::oldgpu
