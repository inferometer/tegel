// src/oldgpu/mla_rows.cuh - how the FP32 kernels of mla.hpp (mla.cu, mla_few.cu) read a cached row, FP16 or FP8.
#pragma once

#include "oldgpu/mla.hpp"
#include "oldgpu/mla_math.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::oldgpu::mla {

struct Fp16Row {
    using Pair = __half2;
    static __device__ __forceinline__ size_t bytes(int rank, int rot) { return row_bytes(Row::fp16, rank, rot); }
    static __device__ __forceinline__ float one(const uint8_t* row, int e, int) { return __half2float(reinterpret_cast<const __half*>(row)[e]); }
    /// Latent values e and e + 1, e even: as they lie, and as floats.
    static __device__ __forceinline__ Pair pair(const uint8_t* row, int e, int) { return reinterpret_cast<const __half2*>(row)[e >> 1]; }
    static __device__ __forceinline__ float2 values(const Pair& p) { return __half22float2(p); }
};
struct Fp8Row {
    struct Pair {
        uint32_t codes;
        float scale;
    };
    static __device__ __forceinline__ size_t bytes(int rank, int rot) { return row_bytes(Row::fp8, rank, rot); }
    static __device__ __forceinline__ float scale(const uint8_t* row, int e, int rank) { return reinterpret_cast<const float*>(row + rank)[e >> 7]; }
    static __device__ __forceinline__ float one(const uint8_t* row, int e, int rank) {
        if (e >= rank) return bf16_value(reinterpret_cast<const uint16_t*>(row + rank + (rank >> 7) * 4)[e - rank]);
        return e4m3_value(row[e]) * scale(row, e, rank);   // exact: a code times a power of two
    }
    static __device__ __forceinline__ Pair pair(const uint8_t* row, int e, int rank) { return {reinterpret_cast<const uint16_t*>(row)[e >> 1], scale(row, e, rank)}; }
    static __device__ __forceinline__ float2 values(const Pair& p) {
        return make_float2(e4m3_value(p.codes & 0xffu) * p.scale, e4m3_value(p.codes >> 8) * p.scale);
    }
};

}  // namespace basalt::oldgpu::mla
