// src/oldgpu/gqa_tile.cu - see gqa.hpp, attend_prompt: many rows' attention in FP32, for cards without tensor cores.
//
// A row a block (attend_rows) reads four bytes of shared memory for every multiply-add, and that is what it waits for. Here a
// read of four of a query's values serves four keys, one of four keys' weights four values, and rows share the reads of the cells.
// The form is that of attend.cu's kernel.
#include "oldgpu/gqa_part.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cfloat>
#include <stdexcept>
#include <string>

namespace basalt::oldgpu::gqa {
namespace {

/// Four values a lane of four cells, fetched and then widened: the next cells' reads are under way while these are used.
struct Four {
    uint2 raw[4];
    __device__ __forceinline__ void fetch(const __half* from, size_t stride, int lane) {
#pragma unroll
        for (int i = 0; i < 4; ++i) raw[i] = reinterpret_cast<const uint2*>(from + i * stride)[lane];
    }
    __device__ __forceinline__ void widen(float (&v)[4][4]) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&raw[i].x)), y = __half22float2(*reinterpret_cast<const __half2*>(&raw[i].y));
            v[i][0] = x.x, v[i][1] = x.y, v[i][2] = y.x, v[i][3] = y.y;
        }
    }
};

/// S slots' scores of the cells `at` to at + 3, whose keys' values 4 lane to 4 lane + 3 are k: eight slots at a time.
template <int S, int Step>
__device__ __forceinline__ void scores(const float4 (&q)[S][kDim / 4], const float (&k)[4][4], int at, int lane, float (&p)[S][Step]) {
    for (int from = 0; from < S; from += 8) {
        float v[32];
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float4 x = q[from + h][lane];
#pragma unroll
            for (int c = 0; c < 4; ++c) v[4 * h + c] = fmaf(x.w, k[c][3], fmaf(x.z, k[c][2], fmaf(x.y, k[c][1], x.x * k[c][0])));
        }
        warp_scatter_sum<32>(v, lane);
        p[from + lane / 4][at + lane % 4] = v[0];
    }
}

/// Block (chunk, key head, tile): a chunk's cells, `Step` at a time, against J rows, which share the reads. A row has two warps
/// of its own, whatever J is, and cells it does not see weigh exactly zero, so its bits do not depend on the others.
template <int G, int J, int Step>
__global__ void tile_kernel(Attend a, int64_t c0, int chunks, int rows, Part<G>* __restrict__ parts) {
    constexpr int S = J * G, kWarps = 2 * J, kThreads = 32 * kWarps, H = G / 2;
    __shared__ float4 sq[S][kDim / 4];   // the queries, and at the end the second warps' sums
    __shared__ __align__(16) float p[S][Step];
    __shared__ float fade[S];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, row = warp >> 1, half = warp & 1, n_kv = a.sh.n_kv;
    const int head = blockIdx.y, r0 = blockIdx.z * J, live = min(J, rows - r0);
    const int64_t k0 = (c0 + blockIdx.x) * kKeys;
    const int from = static_cast<int>(max(span_of(a, r0).lo - k0, int64_t{0})), to = static_cast<int>(min(span_of(a, r0 + live - 1).hi - k0, static_cast<int64_t>(kKeys)));
    if (from >= to) return;
#pragma unroll
    for (int i = 0; i < G / 2; ++i) {
        const int j = i * kThreads + t, slot = j / (kDim / 4), r = slot / G;
        sq[slot][lane] = r < live ? reinterpret_cast<const float4*>(a.q + (static_cast<size_t>(r0 + r) * a.sh.n_head + head * G + slot % G) * kDim)[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();
    const size_t cell = static_cast<size_t>(k0 % a.kv.cap), stride = static_cast<size_t>(n_kv) * kDim;
    const __half* keys = static_cast<const __half*>(a.kv.k) + (cell * n_kv + head) * kDim;
    const __half* values = static_cast<const __half*>(a.kv.v) + (cell * n_kv + head) * kDim;
    const Span see = span_of(a, r0 + min(row, live - 1));
    float o[G][4] = {}, top[H], sum[H] = {};
#pragma unroll
    for (int i = 0; i < H; ++i) top[i] = -FLT_MAX;
    Four next;
    for (int s = from / Step * Step; s < to; s += Step) {
        const int now = min(to - s, Step);
        next.fetch(keys + (s + 4 * warp) * stride, stride, lane);
        for (int i = 4 * warp; i < now; i += 4 * kWarps) {
            float k[4][4];
            next.widen(k);
            if (i + 4 * kWarps < now) next.fetch(keys + (s + i + 4 * kWarps) * stride, stride, lane);
            scores(sq, k, i, lane, p);
        }
        __syncthreads();
        next.fetch(values + (s + 4 * half) * stride, stride, lane);
        // softmax: half of the row's heads a warp
        const int first = static_cast<int>(max(see.lo - k0 - s, int64_t{0})), end = static_cast<int>(max(min(see.hi - k0 - s, static_cast<int64_t>(Step)), int64_t{0}));
#pragma unroll
        for (int i = 0; i < H; ++i) {
            float (&at)[Step] = p[row * G + 2 * i + half];
            float high = top[i], more = 0.0f;
#pragma unroll
            for (int j = lane; j < Step; j += 32)
                if (j >= first && j < end) high = fmaxf(high, at[j]);
#pragma unroll
            for (int b = 16; b; b >>= 1) high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, b));
#pragma unroll
            for (int j = lane; j < Step; j += 32) {
                const float e = j >= first && j < end ? __expf(at[j] - high) : 0.0f;
                at[j] = e, more += e;
            }
#pragma unroll
            for (int b = 16; b; b >>= 1) more += __shfl_xor_sync(0xffffffffu, more, b);
            const float f = __expf(top[i] - high);
            sum[i] = fmaf(sum[i], f, more), top[i] = high;
            if (lane == 0) fade[row * G + 2 * i + half] = f;
        }
        __syncthreads();
        // values: every other four cells a warp, four values a lane
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float f = fade[row * G + h];
#pragma unroll
            for (int j = 0; j < 4; ++j) o[h][j] *= f;
        }
        for (int i = 4 * half; i < now; i += 8) {
            float v[4][4];
            next.widen(v);
            if (i + 8 < now) next.fetch(values + (s + i + 8) * stride, stride, lane);
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 w = *reinterpret_cast<const float4*>(&p[row * G + h][i]);
#pragma unroll
                for (int j = 0; j < 4; ++j) o[h][j] = fmaf(w.w, v[3][j], fmaf(w.z, v[2][j], fmaf(w.y, v[1][j], fmaf(w.x, v[0][j], o[h][j]))));
            }
        }
        __syncthreads();
    }
    if (half == 1)
#pragma unroll
        for (int h = 0; h < G; ++h) sq[row * G + h][lane] = make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
    __syncthreads();
    if (row >= live) return;
    Part<G>& out = parts[(static_cast<size_t>(r0 + row) * n_kv + head) * chunks + blockIdx.x];
    if (lane < H) {
#pragma unroll
        for (int i = 0; i < H; ++i)
            if (lane == i) out.m[2 * i + half] = top[i], out.l[2 * i + half] = sum[i];
    }
    if (half == 1) return;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float4 x = sq[row * G + h][lane];
        reinterpret_cast<float4*>(out.o[h])[lane] = make_float4(o[h][0] + x.x, o[h][1] + x.y, o[h][2] + x.z, o[h][3] + x.w);
    }
}

}  // namespace

void attend_prompt(const Attend& a, int rows, void* scratch, void* stream) {
    constexpr int G = 16, J = 2, kStep = 64;
    if (rows <= 0) return;
    if (a.kv.cap % kKeys != 0 || a.sh.n_head != G * a.sh.n_kv) throw std::invalid_argument("oldgpu gqa attend_prompt: a shape without a kernel");
    const int64_t c0 = span_of(a, 0).lo / kKeys;
    const int chunks = static_cast<int>((span_of(a, rows - 1).hi - 1) / kKeys - c0 + 1);
    Part<G>* parts = static_cast<Part<G>*>(scratch);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    tile_kernel<G, J, kStep><<<dim3(static_cast<unsigned>(chunks), static_cast<unsigned>(a.sh.n_kv), static_cast<unsigned>((rows + J - 1) / J)), 64 * J, 0, s>>>(a, c0, chunks, rows, parts);
    merge_kernel<G><<<dim3(static_cast<unsigned>(a.sh.n_head), static_cast<unsigned>(rows)), kDim, 0, s>>>(a, c0, chunks, parts);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("oldgpu gqa attend_prompt: ") + cudaGetErrorString(e));
}

}  // namespace basalt::oldgpu::gqa
