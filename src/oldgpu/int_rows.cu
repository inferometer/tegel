// src/oldgpu/int_rows.cu - see int_rows.hpp.
#include "oldgpu/int_rows.hpp"

#include "oldgpu/int_block.cuh"

#include <algorithm>

namespace basalt::oldgpu {
namespace {

using backend::QuantFormat;

constexpr int kSpan = row::kSpan, kWarps = 4;
constexpr int kTileFrom = 5;        // rows from which the tensor cores take a window (same bits either way)
constexpr float kMost = 32639.0f;   // 256 * 127 + 127: the high half stays a signed byte

/// Block (four spans, row): a warp a span, a lane eight values.
__global__ void codes_kernel(const float* __restrict__ x, int n_in, IntCodes to) {
    const int64_t row = static_cast<int64_t>(blockIdx.y) * n_in;
    const int s = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * kSpan, lane = threadIdx.x & 31;
    if (s >= n_in) return;
    const float4 a = reinterpret_cast<const float4*>(x + row + s)[2 * lane], b = reinterpret_cast<const float4*>(x + row + s)[2 * lane + 1];
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float most = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) most = fmaxf(most, fabsf(v[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) most = fmaxf(most, __shfl_xor_sync(0xFFFFFFFFu, most, o));
    const float scale = most / kMost, to_code = most > 0.0f ? kMost / most : 0.0f;
    uint32_t high[2] = {}, low[2] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = static_cast<int>(rintf(v[i] * to_code)), h = (c + 128) >> 8;
        high[i >> 2] |= (static_cast<uint32_t>(h) & 255u) << (8 * (i & 3)), low[i >> 2] |= (static_cast<uint32_t>(c) & 255u) << (8 * (i & 3));
    }
    const int64_t at = row + s;
    const int place = 64 * (lane & 3) + 8 * (lane >> 2);
    *reinterpret_cast<uint2*>(to.high + at + place) = make_uint2(high[0], high[1]);
    *reinterpret_cast<uint2*>(to.low + at + place) = make_uint2(low[0], low[1]);
    if (lane == 0) to.scales[at / kSpan] = scale;
}

struct Call {
    cudaStream_t s;
    const uint8_t* w;
    int64_t row_bytes;
    int n_out, n_in;
    IntCodes x;
    int rows;
    float* out;
    int64_t ld_out;
    bool before_sm80;
    bool tile;   ///< on the tensor cores
};

/// The groups of V rows from `from` on, the last one may be short; returns the first row not taken.
template <QuantFormat F, int M, int V>
int groups(const Call& c, int from, int n) {
    constexpr int T = 128, kRows = T / 4 * M;
    if (n <= 0) return from;
    IntCodes x = c.x;
    const int64_t at = static_cast<int64_t>(from) * c.n_in;
    x.high += at, x.low += at, x.scales += at / kSpan;
    row::int_block_kernel<F, M, V, T><<<dim3(static_cast<unsigned>((c.n_out + kRows - 1) / kRows), static_cast<unsigned>(n)), T, 0, c.s>>>(
        c.w, c.row_bytes, c.n_out, c.n_in, x, c.rows - from, c.out + from * c.ld_out, c.ld_out);
    return std::min(from + n * V, c.rows);
}

/// The rows in sixteens on the int8 tensor cores (sm_75 and later).
template <QuantFormat F>
void tiles(const Call& c) {
    constexpr int T = 128;   // 256 and 512 threads a block were slower at 4,096 and level at 19,968 weight rows (RTX A4000)
    row::int_tile_kernel<F, T><<<dim3(static_cast<unsigned>((c.n_out + T / 4 - 1) / (T / 4)), static_cast<unsigned>((c.rows + row::kTileRows - 1) / row::kTileRows)), T, 0, c.s>>>(
        c.w, c.row_bytes, c.n_out, c.n_in, c.x, c.rows, c.out, c.ld_out);
}

/// Two weight rows a thread share its reads of the codes: that pays on RTX 20, and for eight rows on RTX 30 too.
template <QuantFormat F, int M>
void launch(const Call& c) {
    int at = groups<F, 2, 8>(c, 0, c.rows / 8 + (c.rows % 8 > 4 ? 1 : 0));
    at = groups<F, M, 4>(c, at, (c.rows - at + 1) / 4);   // four, or three
    at = groups<F, M, 2>(c, at, (c.rows - at) / 2);
    groups<F, M, 1>(c, at, c.rows - at);
}

template <QuantFormat F>
bool pick(const Call& c) {
    if (c.tile) tiles<F>(c);
    else if (c.before_sm80) launch<F, 2>(c);
    else launch<F, 1>(c);
    return true;
}

bool dispatch(QuantFormat f, const Call& c) {
    using enum QuantFormat;
    switch (f) {
        case IQ1_S: return pick<IQ1_S>(c);
        case IQ1_M: return pick<IQ1_M>(c);
        case IQ2_XXS: return pick<IQ2_XXS>(c);
        case IQ2_XS: return pick<IQ2_XS>(c);
        case IQ2_S: return pick<IQ2_S>(c);
        case IQ3_XXS: return pick<IQ3_XXS>(c);
        case IQ3_S: return pick<IQ3_S>(c);
        default: return false;
    }
}

}  // namespace

bool int_rows_take(QuantFormat f, int64_t n_in) {
    using enum QuantFormat;
    if (n_in <= 0 || n_in % kSpan != 0) return false;
    return f == IQ1_S || f == IQ1_M || f == IQ2_XXS || f == IQ2_XS || f == IQ2_S || f == IQ3_XXS || f == IQ3_S;
}

uint64_t int_codes_bytes(int rows, int64_t n_in) { return static_cast<uint64_t>(rows) * static_cast<uint64_t>(2 * n_in + n_in / 64); }

IntCodes int_codes_at(void* p, int rows, int64_t n_in) {
    int8_t* b = static_cast<int8_t*>(p);
    const int64_t n = rows * n_in;
    return {b, b + n, reinterpret_cast<float*>(b + 2 * n)};
}

cudaError_t int_codes(cudaStream_t s, const float* x, int rows, int n_in, const IntCodes& to) {
    codes_kernel<<<dim3(static_cast<unsigned>((n_in / kSpan + kWarps - 1) / kWarps), static_cast<unsigned>(rows)), 32 * kWarps, 0, s>>>(x, n_in, to);
    return cudaGetLastError();
}

namespace {
cudaError_t product(cudaStream_t s, QuantFormat f, const uint8_t* w, int n_out, int n_in, const IntCodes& x, int rows, float* out, int64_t ld_out, int tile) {
    int device = 0, major = 0, minor = 0;
    if (const cudaError_t e = cudaGetDevice(&device); e != cudaSuccess) return e;
    if (const cudaError_t e = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device); e != cudaSuccess) return e;
    if (const cudaError_t e = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device); e != cudaSuccess) return e;
    const bool cores = 10 * major + minor >= 75;
    if (tile > 0 && !cores) return cudaErrorNotSupported;
    const Call c{s, w, static_cast<int64_t>(n_in / backend::lowbit::block_elems(f)) * backend::lowbit::block_bytes(f), n_out, n_in, x, rows, out, ld_out, major < 8,
                 tile > 0 || (tile < 0 && cores && rows >= kTileFrom)};
    return dispatch(f, c) ? cudaGetLastError() : cudaErrorInvalidValue;
}
}  // namespace

cudaError_t int_product(cudaStream_t s, QuantFormat f, const uint8_t* w, int n_out, int n_in, const IntCodes& x, int rows, float* out, int64_t ld_out) {
    return product(s, f, w, n_out, n_in, x, rows, out, ld_out, -1);
}

cudaError_t int_product_by(cudaStream_t s, QuantFormat f, const uint8_t* w, int n_out, int n_in, const IntCodes& x, int rows, float* out, int64_t ld_out, int tile) {
    return product(s, f, w, n_out, n_in, x, rows, out, ld_out, tile);
}

}  // namespace basalt::oldgpu
