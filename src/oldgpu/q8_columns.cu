// src/oldgpu/q8_columns.cu - see q8_columns.hpp.
#include "oldgpu/q8_columns.hpp"

#include <cuda_fp16.h>

namespace basalt::oldgpu {
namespace {

// ---- the two forms ----------------------------------------------------------------------------------------------------
// A block turns 128 rows of 4 Q8_0 blocks through shared memory, so that both sides are read and written in long pieces.

constexpr int kRows = 128, kBlocks = 4;
constexpr int kHalves = 17;   ///< 16-bit words of a Q8_0 block: its scale, then its codes
constexpr int kRowWords = kBlocks * kHalves / 2;

/// Byte j of w[i] to byte i of w[j].
__device__ __forceinline__ void transpose(uint32_t (&w)[4]) {
    const uint32_t a = __byte_perm(w[0], w[1], 0x5140), b = __byte_perm(w[0], w[1], 0x7362);
    const uint32_t c = __byte_perm(w[2], w[3], 0x5140), d = __byte_perm(w[2], w[3], 0x7362);
    w[0] = __byte_perm(a, c, 0x5410), w[1] = __byte_perm(a, c, 0x7632);
    w[2] = __byte_perm(b, d, 0x5410), w[3] = __byte_perm(b, d, 0x7632);
}

template <bool ToRows>
__global__ void turn_kernel(const uint8_t* __restrict__ in, uint8_t* __restrict__ out, int n_out, int blocks) {
    __shared__ __align__(8) uint32_t tile[kRows][kRowWords];
    const int row0 = blockIdx.x * kRows, rows = min(kRows, n_out - row0), block0 = blockIdx.y * kBlocks, t = threadIdx.x;
    const size_t at_rows = (static_cast<size_t>(row0) * blocks + block0) * 34, row_bytes = static_cast<size_t>(blocks) * 34;
    const size_t at_scales = (static_cast<size_t>(block0) * n_out + row0) * 2;
    const size_t at_codes = static_cast<size_t>(blocks) * n_out * 2 + static_cast<size_t>(block0) * 32 * n_out + row0;
    // between row memory and the tile, 8 neighbouring bytes a thread
    const auto rows_part = [&] {
        for (int i = t; i < rows * (kRowWords / 2); i += kRows) {
            const int r = i / (kRowWords / 2), c = i % (kRowWords / 2);
            uint2* o = reinterpret_cast<uint2*>(tile[r]) + c;
            if (ToRows) reinterpret_cast<uint2*>(out + at_rows + r * row_bytes)[c] = *o;
            else *o = reinterpret_cast<const uint2*>(in + at_rows + r * row_bytes)[c];
        }
    };
    if (!ToRows) rows_part();
    __syncthreads();
    // between column memory and the tile: a warp has 128 rows of its columns, a thread four of them
    const int r4 = (t & 31) * 4;
    if (r4 < rows) {
        for (int c = (t >> 5) * 4; c < 32 * kBlocks; c += kRows / 32 * 4) {
            uint16_t* half = reinterpret_cast<uint16_t*>(tile[r4]) + c / 32 * kHalves + 1 + c % 32 / 2;
            uint32_t w[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                w[i] = ToRows ? reinterpret_cast<const uint32_t*>(in + at_codes + static_cast<size_t>(c + i) * n_out)[t & 31]
                              : half[i * 2 * kRowWords] | (static_cast<uint32_t>(half[i * 2 * kRowWords + 1]) << 16);
            transpose(w);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (ToRows) half[i * 2 * kRowWords] = static_cast<uint16_t>(w[i]), half[i * 2 * kRowWords + 1] = static_cast<uint16_t>(w[i] >> 16);
                else reinterpret_cast<uint32_t*>(out + at_codes + static_cast<size_t>(c + i) * n_out)[t & 31] = w[i];
            }
        }
    }
    for (int i = t; i < rows * kBlocks; i += kRows) {
        const int r = i % rows, b = i / rows;
        uint16_t* o = reinterpret_cast<uint16_t*>(tile[r]) + b * kHalves;
        if (ToRows) *o = reinterpret_cast<const uint16_t*>(in + at_scales)[static_cast<size_t>(b) * n_out + r];
        else reinterpret_cast<uint16_t*>(out + at_scales)[static_cast<size_t>(b) * n_out + r] = *o;
    }
    __syncthreads();
    if (ToRows) rows_part();
}

dim3 tiles(const Q8Shape& m) { return dim3(static_cast<unsigned>((m.n_out + kRows - 1) / kRows), static_cast<unsigned>(m.n_in / 32 / kBlocks)); }

// ---- the product ------------------------------------------------------------------------------------------------------
// q8_rows' lane l of 32 adds up the values 4 l .. 4 l + 3 of every 128. Here a warp is such a lane, for 128 rows, so that it
// passes over a zero as a whole. The 8 lanes that share their scales are a block; lanes_kernel then adds the 32 sums of a row.

constexpr int kLanes = 8;
constexpr int kAhead = 4;   ///< fours of columns read while the ones before are added

__device__ __forceinline__ float4 four(uint32_t c) {
    return make_float4(static_cast<int8_t>(c & 255), static_cast<int8_t>((c >> 8) & 255), static_cast<int8_t>((c >> 16) & 255), static_cast<int8_t>(c >> 24));
}
__device__ __forceinline__ void add(float4& a, const float4& w, float x) {
    a.x = fmaf(w.x, x, a.x), a.y = fmaf(w.y, x, a.y), a.z = fmaf(w.z, x, a.z), a.w = fmaf(w.w, x, a.w);
}

constexpr int kMostFours = Q8Shape::kMostInputs / 128;   ///< of a lane

/// A lane's inputs, four at a time, without the fours of zeros.
struct Found {
    float4 x[kMostFours];
    int at[kMostFours];   ///< which of the lane's fours each was
};

__global__ void by_column_kernel(const uint8_t* __restrict__ w, int n_out, int n_in, const float* __restrict__ x, float* __restrict__ sums) {
    __shared__ Found found[kLanes];
    const int t = threadIdx.x & 31, warp = threadIdx.x >> 5, row = blockIdx.x * kRows + 4 * t, lane = blockIdx.y * kLanes + warp, blocks = n_in / 128;
    const float4* xs = reinterpret_cast<const float4*>(x) + lane;
    int n = 0;
    for (int b = t; b < kMostFours; b += 32) {
        if (b - t >= blocks) break;
        const float4 v = b < blocks ? xs[32 * b] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const bool some = v.x != 0.0f || v.y != 0.0f || v.z != 0.0f || v.w != 0.0f;
        const uint32_t all = __ballot_sync(0xffffffffu, some);
        const int to = n + __popc(all & ((1u << t) - 1u));
        if (some) found[warp].x[to] = v, found[warp].at[to] = b;
        n += __popc(all);
    }
    __syncwarp();
    const uint2* scales = reinterpret_cast<const uint2*>(w + static_cast<size_t>(blockIdx.y) * n_out * 2 + static_cast<size_t>(row) * 2);
    const uint32_t* codes = reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(blocks) * 8 * n_out + static_cast<size_t>(lane) * 4 * n_out + row);
    if (row >= n_out) return;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = 0; i < n; i += kAhead) {
        float4 v[kAhead];
        uint32_t c[kAhead][4];
        uint2 s[kAhead];
#pragma unroll
        for (int k = 0; k < kAhead; ++k) {
            if (i + k >= n) break;
            const int b = found[warp].at[i + k];
            v[k] = found[warp].x[i + k];
            const uint32_t* at = codes + static_cast<size_t>(b) * 32 * n_out;
            s[k] = scales[static_cast<size_t>(b) * n_out];
            if (v[k].x != 0.0f) c[k][0] = at[0];
            if (v[k].y != 0.0f) c[k][1] = at[n_out / 4];
            if (v[k].z != 0.0f) c[k][2] = at[n_out / 2];
            if (v[k].w != 0.0f) c[k][3] = at[n_out / 4 * 3];
        }
#pragma unroll
        for (int k = 0; k < kAhead; ++k) {
            if (i + k >= n) break;
            float4 dot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (v[k].x != 0.0f) add(dot, four(c[k][0]), v[k].x);
            if (v[k].y != 0.0f) add(dot, four(c[k][1]), v[k].y);
            if (v[k].z != 0.0f) add(dot, four(c[k][2]), v[k].z);
            if (v[k].w != 0.0f) add(dot, four(c[k][3]), v[k].w);
            const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&s[k].x)), hi = __half22float2(*reinterpret_cast<const __half2*>(&s[k].y));
            acc.x = fmaf(dot.x, lo.x, acc.x), acc.y = fmaf(dot.y, lo.y, acc.y), acc.z = fmaf(dot.z, hi.x, acc.z), acc.w = fmaf(dot.w, hi.y, acc.w);
        }
    }
    *reinterpret_cast<float4*>(sums + static_cast<size_t>(lane) * n_out + row) = acc;
}

__global__ void lanes_kernel(const float* __restrict__ sums, int n_out, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (4 * i >= n_out) return;
    const auto lane = [&](int l) { return reinterpret_cast<const float4*>(sums + static_cast<size_t>(l) * n_out)[i]; };
    const auto sum = [](const float4& a, const float4& b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); };
    float4 a[8];   // the order of q8_rows' sum over a warp
#pragma unroll
    for (int l = 0; l < 8; ++l) a[l] = sum(sum(lane(l), lane(l + 16)), sum(lane(l + 8), lane(l + 24)));
#pragma unroll
    for (int l = 0; l < 4; ++l) a[l] = sum(a[l], a[l + 4]);
    reinterpret_cast<float4*>(out)[i] = sum(sum(a[0], a[2]), sum(a[1], a[3]));
}

}  // namespace

cudaError_t q8_to_columns(cudaStream_t s, const Q8Shape& m, const uint8_t* rows, uint8_t* columns) {
    turn_kernel<false><<<tiles(m), kRows, 0, s>>>(rows, columns, m.n_out, m.n_in / 32);
    return cudaGetLastError();
}
cudaError_t q8_to_rows(cudaStream_t s, const Q8Shape& m, const uint8_t* columns, uint8_t* rows) {
    turn_kernel<true><<<tiles(m), kRows, 0, s>>>(columns, rows, m.n_out, m.n_in / 32);
    return cudaGetLastError();
}

cudaError_t q8_by_column(cudaStream_t s, const Q8Shape& m, const uint8_t* columns, const float* x, float* out, float* sums) {
    by_column_kernel<<<dim3(static_cast<unsigned>((m.n_out + kRows - 1) / kRows), 32 / kLanes), kLanes * 32, 0, s>>>(columns, m.n_out, m.n_in, x, sums);
    lanes_kernel<<<static_cast<unsigned>((m.n_out / 4 + 127) / 128), 128, 0, s>>>(sums, m.n_out, out);
    return cudaGetLastError();
}

}  // namespace basalt::oldgpu
