// src/oldgpu/zha.cuh - what the kernels of zha_*.cu share: the 4-bit and 8-bit rows as numbers, and which chunks are far.
// Adapted from PolyStrata #336 by CrownedSilverFox (as of commit 8d510bf9e, MIT; its files are named in THIRD_PARTY_LICENSES).
#pragma once

#include "oldgpu/zha_kernels.hpp"

#include <cuda_fp16.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::oldgpu::zha {
namespace {

inline void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("the index, ") + what + ": " + cudaGetErrorString(e));
}
inline unsigned blocks(int64_t n, int per) { return static_cast<unsigned>((n + per - 1) / per); }

constexpr int kScales = kDim / 32;        ///< of a row
constexpr int kCodes = kDim / 2;          ///< bytes of a 4-bit row
constexpr float kQueryScale = 0.08838834764831845f;   ///< 1 / sqrt(kDim)

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
}
__device__ __forceinline__ float half_of(uint16_t bits) { return __half2float(__ushort_as_half(bits)); }
__device__ __forceinline__ uint16_t bits_of(float x) { return __half_as_ushort(__float2half_rn(x)); }
__device__ __forceinline__ void scales_of(const uint16_t* row, float (&s)[kScales]) {
    const uint2 u = *reinterpret_cast<const uint2*>(row);
    s[0] = half_of(u.x & 0xffff), s[1] = half_of(u.x >> 16), s[2] = half_of(u.y & 0xffff), s[3] = half_of(u.y >> 16);
}
/// Code n of a word of eight.
__device__ __forceinline__ float code4(uint32_t w, int n) { return static_cast<float>(static_cast<int>((w >> (4 * n)) & 15) - 8); }
__device__ __forceinline__ float code8(uint32_t w, int n) { return static_cast<float>(static_cast<int8_t>((w >> (8 * n)) & 0xff)); }

/// The recent keys of the row at `own` begin at a chunk, `first`; chunks 1 .. the result lie before them, and chunk 0 is always
/// read.
__host__ __device__ __forceinline__ int far_chunks(int64_t own, int64_t* first) {
    const int64_t from = own + 1 - kRecent > 1 ? own + 1 - kRecent : 1;
    *first = from / kChunk * kChunk;
    return *first / kChunk > 1 ? static_cast<int>(*first / kChunk) - 1 : 0;
}
__device__ __forceinline__ bool bit(const uint32_t* words, int i) { return words[i >> 5] >> (i & 31) & 1u; }

}  // namespace
}  // namespace basalt::oldgpu::zha
