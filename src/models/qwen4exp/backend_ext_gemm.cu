// src/models/qwen4exp/backend_ext_gemm.cu - portable batched matrix product over packed weight rows.
//
// A warp owns a few output rows.  Lane l reads elements l, l+32, ...: 32 neighbours share a sub-block, so a lane reads a
// block's header once and then only its own codes.  A weight is decoded once for a group of tokens and an activation is
// read once for the warp's rows.  The lane order, the reduction order and each weight's rounding are those of
// backend/common/expert_math.hpp, so neither grouping reaches the result.  Plain sm_60+ CUDA.
#include "models/qwen4exp/backend_ext_gemm.hpp"
#include "models/qwen4exp/backend_ext_prompt.hpp"

#include <algorithm>
#include <limits>
#include <string>

namespace basalt::models::qwen4exp::backend_ext::cuda {
namespace {

using backend::QuantFormat;
using backend::Result;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kGroup = 8;  ///< tokens served by one weight decode
/// Output rows of a warp: a single token is bound by reading weights, a group by reading activations.
template <int J>
constexpr int kRowsPerWarp = J == 1 ? 1 : 4;

__device__ __forceinline__ uint32_t rd16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
__device__ __forceinline__ float half_at(const uint8_t* p) { return __half2float(__ushort_as_half(static_cast<uint16_t>(rd16(p)))); }

/// The 6-bit scale and minimum of sub-block j of a Q4_K / Q5_K header (12 bytes at `q`).
__device__ __forceinline__ void k_scale_min(const uint32_t (&q)[3], int j, float d, float m, float& scale, float& minv) {
    const int s4 = 8 * (j & 3);
    uint32_t sc, mn;
    if (j < 4) {
        sc = (q[0] >> s4) & 63u;
        mn = (q[1] >> s4) & 63u;
    } else {
        sc = ((q[2] >> s4) & 15u) | (((q[0] >> (s4 + 6)) & 3u) << 4);
        mn = ((q[2] >> (s4 + 4)) & 15u) | (((q[1] >> (s4 + 6)) & 3u) << 4);
    }
    scale = d * static_cast<float>(sc);
    minv = m * static_cast<float>(mn);
}
__device__ __forceinline__ void k_header(const uint8_t* blk, float& d, float& m, uint32_t (&q)[3]) {
    d = half_at(blk);
    m = half_at(blk + 2);
#pragma unroll
    for (int i = 0; i < 3; ++i) q[i] = rd16(blk + 4 + 4 * i) | (rd16(blk + 6 + 4 * i) << 16);
}

/// One lane's view of a weight row: `block` reads what its elements of the block at `p` share, then `at(g)`, g
/// ascending, is element 32 * g + lane.  kSpan elements a block.
template <QuantFormat F>
struct Lane {
    static constexpr int kSpan = math::block_elems(F) < 32 ? 32 : static_cast<int>(math::block_elems(F));
    static constexpr int kBytes = static_cast<int>(math::block_bytes(F)) * (kSpan / static_cast<int>(math::block_elems(F)));
    const uint8_t* p;
    int lane;
    __device__ __forceinline__ void block(const uint8_t* at, int l) { p = at, lane = l; }
    __device__ __forceinline__ float at(int g) {
        if constexpr (F == QuantFormat::F32) return reinterpret_cast<const float*>(p)[lane];
        else if constexpr (F == QuantFormat::BF16) return __uint_as_float(rd16(p + 2 * lane) << 16);
        else if constexpr (F == QuantFormat::F16) return half_at(p + 2 * lane);
        else {
            constexpr unsigned elems = static_cast<unsigned>(math::block_elems(F));
            const unsigned k = static_cast<unsigned>(32 * g + lane);
            return backend::lowbit::decode_elem(F, p + (k / elems) * math::block_bytes(F), static_cast<int>(k % elems));
        }
    }
};

template <>
struct Lane<QuantFormat::Q8_0> {
    static constexpr int kSpan = 32, kBytes = 34;
    float v;
    __device__ __forceinline__ void block(const uint8_t* p, int lane) {
        v = static_cast<float>(static_cast<int8_t>(p[2 + lane])) * half_at(p);
    }
    __device__ __forceinline__ float at(int) { return v; }
};

/// Q4_K, and Q5_K with its plane of fifth bits.
template <bool Five>
struct LaneK {
    static constexpr int kSpan = 256, kBytes = Five ? 176 : 144;
    const uint8_t* codes;
    float d, m;
    uint32_t q[3], high, b;
    __device__ __forceinline__ void block(const uint8_t* p, int lane) {
        k_header(p, d, m, q);
        high = Five ? p[16 + lane] : 0u;
        codes = p + (Five ? 48 : 16) + lane;
    }
    __device__ __forceinline__ float at(int g) {
        if ((g & 1) == 0) b = codes[16 * g];
        float scale, minv;
        k_scale_min(q, g, d, m, scale, minv);
        const uint32_t code = ((g & 1) ? b >> 4 : b & 15u) | (((high >> g) & 1u) << 4);
        return fmaf(scale, static_cast<float>(code), -minv);
    }
};
template <> struct Lane<QuantFormat::Q4_K> : LaneK<false> {};
template <> struct Lane<QuantFormat::Q5_K> : LaneK<true> {};

template <>
struct Lane<QuantFormat::Q6_K> {
    static constexpr int kSpan = 256, kBytes = 210;
    const uint8_t* p;
    int lane;
    float d;
    uint32_t b0, b1, top;
    __device__ __forceinline__ void block(const uint8_t* at, int l) {
        p = at, lane = l;
        d = half_at(p + 208);
    }
    __device__ __forceinline__ float at(int g) {
        const int h = g >> 2, i = g & 3;
        if (i == 0) {
            b0 = p[64 * h + lane];
            b1 = p[64 * h + 32 + lane];
            top = p[128 + 32 * h + lane];
        }
        const uint32_t b = (i & 1) ? b1 : b0;
        const int code = static_cast<int>(((i < 2 ? b : b >> 4) & 15u) | (((top >> (2 * i)) & 3u) << 4)) - 32;
        return d * static_cast<float>(static_cast<int8_t>(p[192 + 2 * g + (lane >> 4)])) * static_cast<float>(code);
    }
};

template <>
struct Lane<QuantFormat::IQ4_XS> {
    static constexpr int kSpan = 256, kBytes = 136;
    const uint8_t* codes;
    int shift;
    float d;
    uint32_t hi, lo;
    __device__ __forceinline__ void block(const uint8_t* p, int lane) {
        d = half_at(p);
        hi = rd16(p + 2);
        lo = rd16(p + 4) | (rd16(p + 6) << 16);
        codes = p + 8 + (lane & 15);
        shift = lane < 16 ? 0 : 4;
    }
    __device__ __forceinline__ float at(int g) {
        const int ls = static_cast<int>(((lo >> (4 * g)) & 15u) | (((hi >> (2 * g)) & 3u) << 4)) - 32;
        return d * static_cast<float>(ls) *
               backend::lowbit::iq4nl_value(static_cast<uint8_t>((codes[16 * g] >> shift) & 15u));
    }
};

/// Lanes added at distance 16, 8, 4, 2, 1; the sum is lane 0's.
__device__ __forceinline__ float lane_sum(float a) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
    return a;
}

/// lane_sum() of N sums at once: at each distance a lane keeps half of its sums and gives its partner the other half, so
/// they take about N additions in all and not 5 N.  The sums l * N / 32 and on end in lane l's a[0], a[1], ...
template <int N, int Off = 16>
__device__ __forceinline__ void lane_sums(float* a) {
    if constexpr (Off > 0) {
        static_assert(N % (2 * Off) == 0);
        const bool high = (threadIdx.x & Off) != 0;
#pragma unroll
        for (int i = 0; i < N / 2; ++i) {
            const float low = a[i], up = a[N / 2 + i];
            a[i] = (high ? up : low) + __shfl_xor_sync(0xFFFFFFFFu, high ? low : up, Off);
        }
        lane_sums<N / 2, Off / 2>(a);
    }
}

template <>
struct Lane<QuantFormat::IQ4_NL> {
    static constexpr int kSpan = 32, kBytes = 18;
    float v;
    __device__ __forceinline__ void block(const uint8_t* p, int lane) {
        const uint32_t b = p[2 + (lane & 15)];
        v = half_at(p) * backend::lowbit::iq4nl_value(static_cast<uint8_t>(lane < 16 ? b & 15u : b >> 4));
    }
    __device__ __forceinline__ float at(int) { return v; }
};

/// What the grid formats share: a lane is byte j of 8-element group l in every sub-block, so its grid entry gives one
/// byte and its sign is one bit.  The sign flip and the products round as decode_elem's.
struct LaneGrid {
    static constexpr int kSpan = 256;
    const uint8_t* p;
    float d;
    int l, j;
    __device__ __forceinline__ void block(const uint8_t* at, int lane) {
        p = at, l = lane >> 3, j = lane & 7;
        d = half_at(p);
    }
    /// Bit j of the 8 signs coded by 7 bits, the eighth being their parity.
    __device__ __forceinline__ uint32_t parity_sign(uint32_t s7) const { return j < 7 ? s7 >> j : __popc(s7 & 127u); }
    template <typename T>
    __device__ __forceinline__ static float value(float scale, const T& entry, int byte, uint32_t negative) {
        const float v = scale * static_cast<float>(reinterpret_cast<const uint8_t*>(&entry)[byte]);
        return __uint_as_float(__float_as_uint(v) ^ (negative << 31));
    }
};

template <>
struct Lane<QuantFormat::IQ2_XXS> : LaneGrid {
    static constexpr int kBytes = 66;
    __device__ __forceinline__ float at(int g) const {
        const uint8_t* q = p + 2 + 8 * g;
        const uint32_t aux = rd16(q + 4) | (rd16(q + 6) << 16);
        return value(d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f, iq2xxs_grid[q[l]], j, parity_sign(aux >> (7 * l)));
    }
};

template <>
struct Lane<QuantFormat::IQ2_XS> : LaneGrid {
    static constexpr int kBytes = 74;
    __device__ __forceinline__ float at(int g) const {
        const uint32_t q = rd16(p + 2 + 8 * g + 2 * l);
        const uint32_t sc = (p[66 + g] >> (l < 2 ? 0 : 4)) & 15u;
        return value(d * (0.5f + static_cast<float>(sc)) * 0.25f, iq2xs_grid[q & 511u], j, parity_sign(q >> 9));
    }
};

template <>
struct Lane<QuantFormat::IQ2_S> : LaneGrid {
    static constexpr int kBytes = 82;
    __device__ __forceinline__ float at(int g) const {
        const uint32_t q = p[2 + 4 * g + l] | ((static_cast<uint32_t>(p[66 + g]) << (8 - 2 * l)) & 0x300u);
        const uint32_t sc = (p[74 + g] >> (l < 2 ? 0 : 4)) & 15u;
        return value(d * (0.5f + static_cast<float>(sc)) * 0.25f, iq2s_grid[q], j, p[34 + 4 * g + l] >> j);
    }
};

template <>
struct Lane<QuantFormat::IQ3_XXS> : LaneGrid {
    static constexpr int kBytes = 98;
    __device__ __forceinline__ float at(int g) const {
        const uint8_t* a = p + 66 + 4 * g;
        const uint32_t aux = rd16(a) | (rd16(a + 2) << 16);
        return value(d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f, iq3xxs_grid[p[2 + 8 * g + 2 * l + (j >> 2)]], j & 3,
                     parity_sign(aux >> (7 * l)));
    }
};

template <>
struct Lane<QuantFormat::IQ3_S> : LaneGrid {
    static constexpr int kBytes = 110;
    __device__ __forceinline__ float at(int g) const {
        const int hi = j >> 2;
        const uint32_t q = p[2 + 8 * g + 2 * l + hi] | ((static_cast<uint32_t>(p[66 + g]) << (8 - 2 * l - hi)) & 256u);
        const uint32_t sc = (p[106 + (g >> 1)] >> (4 * (g & 1))) & 15u;
        return value(d * static_cast<float>(1 + 2 * sc), iq3s_grid[q], j & 3, p[74 + 4 * g + l] >> j);
    }
};

/// out[j][o + m] = xt[j] . (row o + m of w) for the warp's M rows and J tokens.
template <QuantFormat F, bool Round, int J, int M>
__device__ __forceinline__ void warp_dot(const uint8_t* w, int64_t row_bytes, int cols, int64_t o, int64_t out_rows,
                                         const float* const (&xt)[J], float* const (&out)[J]) {
    const int lane = threadIdx.x & 31;
    const uint8_t* row[M];
    float acc[M][J];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        row[m] = w + min(o + m, out_rows - 1) * row_bytes;
#pragma unroll
        for (int j = 0; j < J; ++j) acc[m][j] = 0.0f;
    }
    using L = Lane<F>;
    for (int base = 0, blk = 0; base < cols; base += L::kSpan, blk += L::kBytes) {
        L r[M];
#pragma unroll
        for (int m = 0; m < M; ++m) r[m].block(row[m] + blk, lane);
#pragma unroll
        for (int g = 0; g < L::kSpan / 32; ++g) {
            const int k = base + 32 * g + lane;
            if (L::kSpan == 32 && k >= cols) break;
            float xk[J];
#pragma unroll
            for (int j = 0; j < J; ++j) xk[j] = xt[j][k];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float v = Round ? math::round_bf16(r[m].at(g)) : r[m].at(g);
#pragma unroll
                for (int j = 0; j < J; ++j) acc[m][j] = fmaf(v, xk[j], acc[m][j]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const float a = lane_sum(acc[m][j]);
            if (lane == 0 && o + m < out_rows) out[j][o + m] = a;
        }
}

template <QuantFormat F, bool Round, int J>
__global__ void gemm_kernel(const uint8_t* w, int64_t row_bytes, int cols, int64_t out_rows, const float* x,
                            float* out) {
    constexpr int M = kRowsPerWarp<J>;
    const int64_t o = (static_cast<int64_t>(blockIdx.x) * kWarps + (threadIdx.x >> 5)) * M;
    if (o >= out_rows) return;
    const float* xt[J];
    float* ot[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int64_t t = static_cast<int64_t>(blockIdx.y) * J + j;
        xt[j] = x + t * cols;
        ot[j] = out + t * out_rows;
    }
    warp_dot<F, Round, J, M>(w, row_bytes, cols, o, out_rows, xt, ot);
}

/// A long batch against weights a lane reads one at a time.  Nothing but the reads bounds it, so a warp takes a tile large
/// enough for five products a read, and reads kWideSteps groups of 32 elements before it uses them.
constexpr int kWideThreads = 128, kWideTokens = 16, kWideRows = 8, kWideSteps = 2;

template <QuantFormat F, bool Round>
__global__ void gemm_wide_kernel(const uint8_t* w, int64_t row_bytes, int cols, int64_t out_rows, const float* x,
                                 float* out) {
    const int64_t o = (static_cast<int64_t>(blockIdx.x) * (kWideThreads / 32) + (threadIdx.x >> 5)) * kWideRows;
    if (o >= out_rows) return;
    const int lane = threadIdx.x & 31;
    const int64_t t = static_cast<int64_t>(blockIdx.y) * kWideTokens;
    float acc[kWideTokens * kWideRows];
#pragma unroll
    for (int i = 0; i < kWideTokens * kWideRows; ++i) acc[i] = 0.0f;
    for (int base = 0; base < cols; base += 32 * kWideSteps) {
        float xk[kWideSteps][kWideTokens], v[kWideSteps][kWideRows];
#pragma unroll
        for (int n = 0; n < kWideSteps; ++n) {
            const int at = base + 32 * n;
            const bool in = at + lane < cols;
#pragma unroll
            for (int j = 0; j < kWideTokens; ++j) xk[n][j] = in ? x[(t + j) * cols + at + lane] : 0.0f;
#pragma unroll
            for (int m = 0; m < kWideRows; ++m) {
                v[n][m] = 0.0f;
                if (!in) continue;
                Lane<F> l;
                l.block(w + min(o + m, out_rows - 1) * row_bytes + at / 32 * Lane<F>::kBytes, lane);
                v[n][m] = Round ? math::round_bf16(l.at(0)) : l.at(0);
            }
        }
#pragma unroll
        for (int n = 0; n < kWideSteps; ++n)
#pragma unroll
            for (int m = 0; m < kWideRows; ++m)
#pragma unroll
                for (int j = 0; j < kWideTokens; ++j) acc[j * kWideRows + m] = fmaf(v[n][m], xk[n][j], acc[j * kWideRows + m]);
    }
    constexpr int kSums = kWideTokens * kWideRows;
    lane_sums<kSums>(acc);
#pragma unroll
    for (int i = 0; i < kSums / 32; ++i) {
        const int at = lane * (kSums / 32) + i, m = at % kWideRows;
        if (o + m < out_rows) out[(t + at / kWideRows) * out_rows + o + m] = acc[i];
    }
}

/// BF16 weights again, for many tokens (tiles_from): a block reads kTileRows weight rows and kTileTokens tokens once into
/// shared memory, kTileCols elements at a time and one step ahead, and a warp takes 8 of the rows by 16 of the tokens.
/// Elements k and k + 32, a lane's next two, lie side by side.
constexpr int kTileRows = 32, kTileTokens = 32, kTileCols = 64;

__device__ __forceinline__ void put_pairs(float4* at, const float4& a, const float4& b) {
    at[0] = make_float4(a.x, b.x, a.y, b.y);
    at[1] = make_float4(a.z, b.z, a.w, b.w);
}
__device__ __forceinline__ float4 bf16x4(const uint2& u) {
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16),
                       __uint_as_float(u.y & 0xffff0000u));
}

__global__ void __launch_bounds__(kThreads, 1)
    gemm_tile_kernel(const uint8_t* w, int64_t row_bytes, int cols, int64_t out_rows, const float* x, float* out) {
    constexpr int M = 8, J = 16;
    __shared__ float4 xs[kTileTokens][kTileCols / 4], ws[kTileRows][kTileCols / 4];
    const int line = threadIdx.x >> 3, q = threadIdx.x & 7, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int m0 = (warp >> 1) * M, j0 = (warp & 1) * J;
    const int64_t o = static_cast<int64_t>(blockIdx.x) * kTileRows, t = static_cast<int64_t>(blockIdx.y) * kTileTokens;
    const float4* xg = reinterpret_cast<const float4*>(x + (t + line) * cols) + q;
    const uint2* wg = reinterpret_cast<const uint2*>(w + (o + line) * row_bytes) + q;
    float acc[J * M];
#pragma unroll
    for (int i = 0; i < J * M; ++i) acc[i] = 0.0f;
    float4 xa = xg[0], xb = xg[8];
    uint2 wa = wg[0], wb = wg[8];
    for (int left = cols; left > 0; left -= kTileCols) {
        put_pairs(xs[line] + 2 * q, xa, xb);
        put_pairs(ws[line] + 2 * q, bf16x4(wa), bf16x4(wb));
        __syncthreads();
        if (left > kTileCols) {
            xg += kTileCols / 4, wg += kTileCols / 4;
            xa = xg[0], xb = xg[8], wa = wg[0], wb = wg[8];
        }
        float2 v[M], xk[J];
#pragma unroll
        for (int m = 0; m < M; ++m) v[m] = reinterpret_cast<const float2*>(ws[m0 + m])[lane];
#pragma unroll
        for (int j = 0; j < J; ++j) xk[j] = reinterpret_cast<const float2*>(xs[j0 + j])[lane];
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
            for (int j = 0; j < J; ++j) acc[j * M + m] = fmaf(v[m].y, xk[j].y, fmaf(v[m].x, xk[j].x, acc[j * M + m]));
        __syncthreads();
    }
    lane_sums<J * M>(acc);
#pragma unroll
    for (int i = 0; i < J * M / 32; ++i) {
        const int at = lane * (J * M / 32) + i;
        out[(t + j0 + at / M) * out_rows + o + m0 + at % M] = acc[i];
    }
}

/// J neighbouring items share a blob.
template <QuantFormat F, int J>
__global__ void gemm_items_kernel(const ExpertItem* items, int64_t offset, int64_t row_bytes, int cols, int64_t out_rows,
                                  const float* x, bool by_row, float* out) {
    constexpr int M = kRowsPerWarp<J>;
    const int64_t o = (static_cast<int64_t>(blockIdx.x) * kWarps + (threadIdx.x >> 5)) * M;
    if (o >= out_rows) return;
    const int64_t i = static_cast<int64_t>(blockIdx.y) * J;
    const float* xt[J];
    float* ot[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        xt[j] = x + (by_row ? items[i + j].row : i + j) * cols;
        ot[j] = out + (i + j) * out_rows;
    }
    warp_dot<F, false, J, M>(items[i].blob + offset, row_bytes, cols, o, out_rows, xt, ot);
}

/// The tokens from which gemm_tile_kernel is the faster one.  On sm_75 it is slower for some widths (320 and 2560 columns).
int64_t tiles_from() {
    int device = 0, major = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess || major == 7)
        return std::numeric_limits<int64_t>::max();
    return major < 7 ? kTileTokens : 512;
}

template <int J>
unsigned row_blocks(int64_t out_rows) {
    constexpr int64_t n = kWarps * kRowsPerWarp<J>;
    return static_cast<unsigned>((out_rows + n - 1) / n);
}

template <QuantFormat F, bool Round>
Result launch(cudaStream_t s, const detail::MatView& w, const float* x, float* out, int64_t rows, const char* what) {
    constexpr int64_t kMaxY = 65535;
    const int cols = static_cast<int>(w.cols);
    int64_t t = 0;
    if constexpr (F == QuantFormat::BF16) {
        const int64_t groups = std::min(rows / kTileTokens, kMaxY);
        if (rows >= tiles_from() && w.rows % kTileRows == 0 && cols % kTileCols == 0 &&
            (reinterpret_cast<uintptr_t>(x) | (reinterpret_cast<uintptr_t>(w.data) | static_cast<uintptr_t>(w.row_bytes)) << 1) % 16 == 0) {
            gemm_tile_kernel<<<dim3(static_cast<unsigned>(w.rows / kTileRows), static_cast<unsigned>(groups)), kThreads, 0, s>>>(
                w.data, w.row_bytes, cols, w.rows, x, out);
            t = groups * kTileTokens;
        }
    }
    if constexpr (Lane<F>::kSpan == 32) {
        while (rows - t >= kWideTokens) {
            const int64_t groups = std::min((rows - t) / kWideTokens, kMaxY);
            constexpr int64_t n = kWideThreads / 32 * kWideRows;
            gemm_wide_kernel<F, Round><<<dim3(static_cast<unsigned>((w.rows + n - 1) / n), static_cast<unsigned>(groups)), kWideThreads, 0, s>>>(
                w.data, w.row_bytes, cols, w.rows, x + t * w.cols, out + t * w.rows);
            t += groups * kWideTokens;
        }
    }
    while (rows - t >= kGroup) {
        int64_t groups = (rows - t) / kGroup;
        if (groups > kMaxY) groups = kMaxY;
        gemm_kernel<F, Round, kGroup><<<dim3(row_blocks<kGroup>(w.rows), static_cast<unsigned>(groups)), kThreads, 0, s>>>(
            w.data, w.row_bytes, cols, w.rows, x + t * w.cols, out + t * w.rows);
        t += groups * kGroup;
    }
    if (t < rows)
        gemm_kernel<F, Round, 1><<<dim3(row_blocks<1>(w.rows), static_cast<unsigned>(rows - t)), kThreads, 0, s>>>(
            w.data, w.row_bytes, cols, w.rows, x + t * w.cols, out + t * w.rows);
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return {};
    return backend::error(std::string("qwen4exp extension: ") + what + ": " + cudaGetErrorString(e));
}

template <QuantFormat F, int J>
void launch_runs(cudaStream_t s, const ItemMatrix& m, const ExpertItem* items, int64_t from, int64_t n, const float* x,
                 bool by_row, float* out) {
    if (n <= 0) return;
    gemm_items_kernel<F, J><<<dim3(row_blocks<J>(m.rows), static_cast<unsigned>(n / J)), kThreads, 0, s>>>(
        items + from, m.offset, math::row_bytes(F, m.cols), static_cast<int>(m.cols), m.rows,
        by_row ? x : x + from * m.cols, by_row, out + from * m.rows);
}

template <QuantFormat F>
Result launch_items(cudaStream_t s, const ItemMatrix& m, const ExpertItem* items, int64_t n, const int (&in_runs)[3],
                    const float* x, bool by_row, float* out, const char* what) {
    const int64_t a = in_runs[0], b = a + in_runs[1], c = b + in_runs[2];
    launch_runs<F, 8>(s, m, items, 0, a, x, by_row, out);
    launch_runs<F, 4>(s, m, items, a, b - a, x, by_row, out);
    launch_runs<F, 2>(s, m, items, b, c - b, x, by_row, out);
    launch_runs<F, 1>(s, m, items, c, n - c, x, by_row, out);
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return {};
    return backend::error(std::string("qwen4exp extension: ") + what + ": " + cudaGetErrorString(e));
}

/// run.operator()<F>() for the format, or a refusal.
template <typename Run>
Result for_format(QuantFormat fmt, const char* what, Run run) {
    switch (fmt) {
#define Q4_FORMAT_CASE(F) \
    case QuantFormat::F: return run.template operator()<QuantFormat::F>();
        Q4_FORMAT_CASE(F32)
        Q4_FORMAT_CASE(F16)
        Q4_FORMAT_CASE(BF16)
        Q4_FORMAT_CASE(Q8_0)
        Q4_FORMAT_CASE(Q4_K)
        Q4_FORMAT_CASE(Q5_K)
        Q4_FORMAT_CASE(Q6_K)
        Q4_FORMAT_CASE(IQ2_XXS)
        Q4_FORMAT_CASE(IQ2_XS)
        Q4_FORMAT_CASE(IQ2_S)
        Q4_FORMAT_CASE(IQ3_XXS)
        Q4_FORMAT_CASE(IQ3_S)
        Q4_FORMAT_CASE(IQ4_NL)
        Q4_FORMAT_CASE(IQ4_XS)
        Q4_FORMAT_CASE(Q2_0)
#undef Q4_FORMAT_CASE
        default: return backend::error(std::string("qwen4exp extension: ") + what + ": unsupported weight format");
    }
}

}  // namespace

Result gemm(cudaStream_t s, const detail::MatView& w, const float* x, float* out, int64_t rows, const char* what,
            const detail::MatView* before) {
    const auto bad = [&](const char* why) {
        return backend::error(std::string("qwen4exp extension: ") + what + ": " + why);
    };
    if (rows <= 0) return {};
    if (w.cols > std::numeric_limits<int>::max() || w.rows > std::numeric_limits<int>::max())
        return bad("matrix exceeds the kernel's index range");
    const uintptr_t align = w.fmt == QuantFormat::F32 ? 4 : 2;
    if (reinterpret_cast<uintptr_t>(w.data) % align != 0 || static_cast<uintptr_t>(w.row_bytes) % align != 0)
        return bad("weight rows are not aligned");
    if (prompt_covers(w, rows)) return prompt_product(s, w, x, out, rows, before);
    if (w.as_bf16 && !rounds_to_bf16(w.fmt)) return bad("the weights have no BF16 form");
    return for_format(w.fmt, what, [&]<QuantFormat F>() {
        if constexpr (rounds_to_bf16(F))
            if (w.as_bf16) return launch<F, true>(s, w, x, out, rows, what);
        return launch<F, false>(s, w, x, out, rows, what);
    });
}

Result gemm_items(cudaStream_t s, const ItemMatrix& m, const ExpertItem* items, int64_t n, const int (&in_runs)[3],
                  const float* x, bool by_row, float* out, const char* what) {
    if (n <= 0) return {};
    if (in_runs[0] % 8 != 0 || in_runs[1] % 4 != 0 || in_runs[2] % 2 != 0 || in_runs[0] < 0 || in_runs[1] < 0 ||
        in_runs[2] < 0 || static_cast<int64_t>(in_runs[0]) + in_runs[1] + in_runs[2] > n)
        return backend::error(std::string("qwen4exp extension: ") + what + ": invalid runs");
    if (n > 65535 || m.rows <= 0 || m.cols <= 0 || m.cols % math::block_elems(m.fmt) != 0 || m.offset % 4 != 0)
        return backend::error(std::string("qwen4exp extension: ") + what + ": invalid item matrix");
    return for_format(m.fmt, what,
                      [&]<QuantFormat F>() { return launch_items<F>(s, m, items, n, in_runs, x, by_row, out, what); });
}

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
