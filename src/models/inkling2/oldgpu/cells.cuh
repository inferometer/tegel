// src/models/inkling2/oldgpu/cells.cuh - how a cache's cells lie on the card, for the kernels that write and read them
// (kernels.hpp Kv). A cell holds one position's keys or values, kHeadDim of them for each key/value head. The INT8 codes and
// scales are rounded as Basalt's runtime of this model does it (src/models/inkling2/kernels/prep.cuh, int8_scales and store_kv).
#pragma once

#include "models/inkling2/oldgpu/kernels.hpp"

#include <cuda_fp16.h>

namespace basalt::models::inkling2::oldgpu {

constexpr int kScales = kHeadDim / kKvGroup;   ///< of a head

/// A head of a cell is named by the address its values begin at.
struct Fp16Cells {
    typedef half Raw;   ///< a value as it is read
    typedef uint2 Quad; ///< four, from a multiple of four
    static constexpr bool kScaled = false;
    static constexpr size_t kHeadBytes = kHeadDim * sizeof(half);   ///< from a head to the next, and to the next cell's first
    __device__ static __forceinline__ const uint8_t* head(const uint8_t* cache, size_t cell, int heads, int g) { return cache + (cell * heads + g) * (kHeadDim * sizeof(half)); }
    __device__ static __forceinline__ const Raw& at(const uint8_t* h, int d) { return reinterpret_cast<const half*>(h)[d]; }
    __device__ static __forceinline__ Raw raw(const uint8_t* h, int d) { return at(h, d); }
    __device__ static __forceinline__ float value(Raw r) { return __half2float(r); }
    __device__ static __forceinline__ Quad quad(const uint8_t* h, int i) { return *reinterpret_cast<const uint2*>(h + i * sizeof(half)); }
    __device__ static __forceinline__ float4 values(Quad q) {
        const __half2 a = *reinterpret_cast<const __half2*>(&q.x), b = *reinterpret_cast<const __half2*>(&q.y);
        return make_float4(__low2float(a), __high2float(a), __low2float(b), __high2float(b));
    }
    /// Four values from value i, a multiple of 4.
    __device__ static __forceinline__ void four(const uint8_t* h, int i, float* x) {
        const uint2 bits = *reinterpret_cast<const uint2*>(h + i * sizeof(half));
        const __half2 a = *reinterpret_cast<const __half2*>(&bits.x), b = *reinterpret_cast<const __half2*>(&bits.y);
        x[0] = __low2float(a), x[1] = __high2float(a), x[2] = __low2float(b), x[3] = __high2float(b);
    }
    /// Eight from value i, a multiple of 8, as halves.
    __device__ static __forceinline__ uint4 eight(const uint8_t* h, int i) { return *reinterpret_cast<const uint4*>(h + i * sizeof(half)); }
};

/// A head has its codes [kHeadDim], then its scales [kScales] in FP16 and 4 unused bytes: eight codes are one aligned read, and
/// only the blocks that read a head's codes read its scales. A value is code * scale, which FP32 holds exactly.
/// Codes become numbers by their bits, put into the mantissa of a constant: a card converts integers at a quarter of its rate.
struct Int8Cells {
    typedef int8_t Raw;
    typedef uint32_t Quad;
    static constexpr bool kScaled = true;   ///< value() and values() leave the scale out
    static constexpr size_t kHeadBytes = kv_cell_bytes(Kv::Int8, 1);
    __device__ static __forceinline__ const uint8_t* head(const uint8_t* cache, size_t cell, int heads, int g) { return cache + (cell * heads + g) * kv_cell_bytes(Kv::Int8, 1); }
    __device__ static __forceinline__ half* scales(const uint8_t* h) { return reinterpret_cast<half*>(const_cast<uint8_t*>(h) + kHeadDim); }
    __device__ static __forceinline__ const Raw& at(const uint8_t* h, int d) { return reinterpret_cast<const int8_t*>(h)[d]; }
    __device__ static __forceinline__ Raw raw(const uint8_t* h, int d) { return at(h, d); }
    __device__ static __forceinline__ float value(Raw r) { return __int_as_float(0x4b400000 + r) - 12582912.0f; }   // 1.5 * 2^23 + r
    __device__ static __forceinline__ Quad quad(const uint8_t* h, int i) { return *reinterpret_cast<const uint32_t*>(h + i); }
    __device__ static __forceinline__ float4 values(Quad q) {
        return make_float4(value(static_cast<int8_t>(q)), value(static_cast<int8_t>(q >> 8)), value(static_cast<int8_t>(q >> 16)), value(static_cast<int8_t>(q >> 24)));
    }
    __device__ static __forceinline__ void four(const uint8_t* h, int i, float* x) {
        const uint32_t codes = *reinterpret_cast<const uint32_t*>(h + i) ^ 0x80808080u;   // code + 128
        const float s = __half2float(scales(h)[i / kKvGroup]), a = 32768.0f * s, b = -32896.0f * s;
        // 1 + (code + 128) / 2^15, times 2^15 s, less (2^15 + 128) s: exact
        const uint32_t one = 0x3f800000u;
        x[0] = __fmaf_rn(__uint_as_float(__byte_perm(codes, one, 0x7604)), a, b);
        x[1] = __fmaf_rn(__uint_as_float(__byte_perm(codes, one, 0x7614)), a, b);
        x[2] = __fmaf_rn(__uint_as_float(__byte_perm(codes, one, 0x7624)), a, b);
        x[3] = __fmaf_rn(__uint_as_float(__byte_perm(codes, one, 0x7634)), a, b);
    }
    __device__ static __forceinline__ uint4 eight(const uint8_t* h, int i) {
        const uint2 codes = *reinterpret_cast<const uint2*>(h + i);
        const half s = scales(h)[i / kKvGroup];
        const __half2 ss = __halves2half2(s, s), base = __floats2half2_rn(-1664.0f, -1664.0f);
        const auto two = [&](uint32_t c, uint32_t bytes) {   // 1536 + (code + 128) as FP16, less 1664
            const uint32_t bits = __byte_perm(c ^ 0x80808080u, 0x66666666u, bytes);
            const __half2 v = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&bits), base), ss);
            return *reinterpret_cast<const uint32_t*>(&v);
        };
        return make_uint4(two(codes.x, 0x4140), two(codes.x, 0x4342), two(codes.y, 0x4140), two(codes.y, 0x4342));
    }
};

}  // namespace basalt::models::inkling2::oldgpu
