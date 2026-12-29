// src/oldgpu/zha_store.cu - rows into the index: their keys and values in 4 bits in RAM and in 8 on the card, and the summaries
// of the chunks they complete.
// summarize_kernel's arithmetic is adapted from zha_build_kernel of PolyStrata #336 (zha.cuh); it is new here that a chunk is
// brought over the link once, and that a summary always comes from the 4-bit rows, so one made again later has the same bits.
#include "oldgpu/zha.cuh"

#include "basalt/kernels/q8_1_finite.hpp"

namespace basalt::oldgpu::zha {
namespace {

/// A thread has 32 values of a row and rounds them both ways. blockIdx.y: the keys, or the values.
__global__ void store_kernel(const uint16_t* __restrict__ k, const uint16_t* __restrict__ v, int cells, int64_t pos, int rows, int heads, Rows4 to, Ring8 ring) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int per_row = heads * kScales;
    if (i >= static_cast<int64_t>(rows) * per_row) return;
    const bool value = blockIdx.y != 0;
    const int64_t p = pos + i / per_row;
    const int at = static_cast<int>(i % per_row);
    const uint4* from = reinterpret_cast<const uint4*>((value ? v : k) + (static_cast<size_t>(p % cells) * per_row + at) * 32);
    float x[32];
    uint32_t bits = 0;   // infinity and NaN are the largest: such a group's scales are no numbers
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const uint4 h = from[u];
        const uint32_t w[4] = {h.x, h.y, h.z, h.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) x[8 * u + 2 * j] = half_of(w[j] & 0xffff), x[8 * u + 2 * j + 1] = half_of(w[j] >> 16);
    }
#pragma unroll
    for (int j = 0; j < 32; ++j) bits = max(bits, basalt::kernels::magnitude_bits(x[j]));
    const float most = __uint_as_float(bits);
    const float d4 = most / 7.0f, by4 = d4 > 0.0f ? 1.0f / d4 : 0.0f, d8 = most / 127.0f, by8 = d8 > 0.0f ? 1.0f / d8 : 0.0f;
    uint32_t c4[4] = {}, c8[8] = {};
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        c4[j / 8] |= static_cast<uint32_t>(min(15, max(0, static_cast<int>(lrintf(x[j] * by4)) + 8))) << (4 * (j % 8));
        c8[j / 4] |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(lrintf(x[j] * by8)))) << (8 * (j % 4));
    }
    const size_t a = static_cast<size_t>(p) * per_row + at, b = static_cast<size_t>(p % ring.cells) * per_row + at;
    reinterpret_cast<uint4*>(value ? to.v : to.k)[a] = make_uint4(c4[0], c4[1], c4[2], c4[3]);
    (value ? to.vd : to.kd)[a] = bits_of(d4);
    uint4* r = reinterpret_cast<uint4*>(value ? ring.v : ring.k) + 2 * b;
    r[0] = make_uint4(c8[0], c8[1], c8[2], c8[3]), r[1] = make_uint4(c8[4], c8[5], c8[6], c8[7]);
    (value ? ring.vd : ring.kd)[b] = bits_of(d8);
}

/// 32 values as 4-bit codes, four of them a lane of eight neighbours.
__device__ __forceinline__ void put4(const float (&x)[4], uint8_t* codes, uint16_t* scales, int lane) {
    float most = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
    const float d = most / 7.0f, by = d > 0.0f ? 1.0f / d : 0.0f;
    uint32_t c = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) c |= static_cast<uint32_t>(min(15, max(0, static_cast<int>(lrintf(x[i] * by)) + 8))) << (4 * i);
    reinterpret_cast<uint16_t*>(codes)[lane] = static_cast<uint16_t>(c);
    if ((lane & 7) == 0) scales[lane / 8] = bits_of(d);
}

/// A block a chunk and key/value head, a warp a reference query: the softmax of its scores over the chunk's keys weighs their
/// sum and their values'.
__global__ void __launch_bounds__(kRefs * 32) summarize_kernel(const float* __restrict__ refs, Rows4 rows, int from, int heads, int chunks, Sums out) {
    __shared__ __align__(16) uint32_t kc[kChunk][kCodes / 4], vc[kChunk][kCodes / 4];
    __shared__ float kd[kChunk][kScales], vd[kChunk][kScales];
    const int c = from + blockIdx.x, g = blockIdx.y, t = threadIdx.x, lane = t & 31, r = t >> 5;
    const auto row = [&](int j) { return (static_cast<size_t>(c) * kChunk + j) * heads + g; };
    for (int i = t; i < kChunk * kScales; i += blockDim.x) {
        const int j = i / kScales, b = i % kScales;
        const size_t at = row(j) * kScales + b;
        *reinterpret_cast<uint4*>(kc[j] + 4 * b) = reinterpret_cast<const uint4*>(rows.k)[at];
        *reinterpret_cast<uint4*>(vc[j] + 4 * b) = reinterpret_cast<const uint4*>(rows.v)[at];
        kd[j][b] = half_of(rows.kd[at]), vd[j][b] = half_of(rows.vd[at]);
    }
    __syncthreads();
    const float4 q = reinterpret_cast<const float4*>(refs + (static_cast<size_t>(g) * kRefs + r) * kDim)[lane];
    const int word = lane / 2, low = (lane & 1) * 4;
    float top = -INFINITY, sum = 0.0f, key[4] = {}, value[4] = {};
    for (int j = 0; j < kChunk; ++j) {
        const float dk = kd[j][lane / 8], dv = vd[j][lane / 8];
        const uint32_t a = kc[j][word], b = vc[j][word];
        float x[4], y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = code4(a, low + i) * dk, y[i] = code4(b, low + i) * dv;
        const float s = warp_sum(q.x * x[0] + q.y * x[1] + q.z * x[2] + q.w * x[3]) * kQueryScale;
        const float now = fmaxf(top, s), fade = expf(top - now), e = expf(s - now);
        sum = sum * fade + e;
#pragma unroll
        for (int i = 0; i < 4; ++i) key[i] = key[i] * fade + e * x[i], value[i] = value[i] * fade + e * y[i];
        top = now;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) key[i] /= sum, value[i] /= sum;
    const float own = warp_sum(q.x * key[0] + q.y * key[1] + q.z * key[2] + q.w * key[3]) * kQueryScale;
    const size_t to = (static_cast<size_t>(g) * chunks + c) * kRefs + r;
    put4(key, out.at.k + to * kCodes, out.at.kd + to * kScales, lane);
    put4(value, out.at.v + to * kCodes, out.at.vd + to * kScales, lane);
    if (lane == 0) out.bias[to] = top + logf(sum) - own;
}

__global__ void fill_kernel(int* p, int64_t n, int v) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) p[i] = v;
}

}  // namespace

void store(const Feed& f, int kv_heads, const Rows4& rows, const Ring8& ring, cudaStream_t st) {
    store_kernel<<<dim3(blocks(static_cast<int64_t>(f.rows) * kv_heads * kScales, 128), 2), 128, 0, st>>>(f.k, f.v, f.cells, f.pos, f.rows, kv_heads, rows, ring);
    check("storing rows");
}

void summarize(const float* refs, const Rows4& rows, int from, int to, int kv_heads, int chunks, const Sums& sums, cudaStream_t st) {
    if (to <= from) return;
    summarize_kernel<<<dim3(static_cast<unsigned>(to - from), static_cast<unsigned>(kv_heads)), kRefs * 32, 0, st>>>(refs, rows, from, kv_heads, chunks, sums);
    check("the summaries");
}

void forget(const Pool& p, int kv_heads, int chunks, cudaStream_t st) {
    const int64_t places = static_cast<int64_t>(kv_heads) * kPool, all = static_cast<int64_t>(kv_heads) * chunks;
    fill_kernel<<<blocks(places, 256), 256, 0, st>>>(p.owner, places, -1);
    fill_kernel<<<blocks(places, 256), 256, 0, st>>>(p.stamp, places, -1);
    fill_kernel<<<blocks(all, 256), 256, 0, st>>>(p.map, all, -1);
    fill_kernel<<<1, 256, 0, st>>>(p.hand, kv_heads, 0);
    check("clearing the pool");
}

}  // namespace basalt::oldgpu::zha
