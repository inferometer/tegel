// src/models/qwen4exp/backend_ext_hc_chunk.cu - see backend_ext_hc_chunk.hpp.
//
// Both kernels fill the tile of backend_ext_cores.cuh.
#include "models/qwen4exp/backend_ext_hc_chunk.hpp"

#include "models/qwen4exp/backend_ext_cores.cuh"
#include "models/qwen4exp/backend_ext_math.cuh"
#include "oldgpu/load_kernels.hpp"

#include <type_traits>

namespace basalt::models::qwen4exp::backend_ext::cuda {
namespace {

using namespace cores;

constexpr int kQ8Bytes = 34;     ///< a Q8_0 block: an FP16 scale, 32 codes
constexpr int kQ6Bytes = 210;    ///< a Q6_K block: 128 bytes of low bits, 64 of high bits, 16 scales, an FP16 scale
constexpr int kTallRows = 256;   ///< a tall tile's rows (HcChunkArgs::tall): half the times a weight is decoded
constexpr int kInjects = 4;      ///< the injection's outputs (hc_chunk_covers)

template <int kOut, int kRows>
constexpr size_t kShared = 2 * sizeof(TileOf<kOut, kRows>);

/// Pairs of BF16 weights as they lie, and as FP16.
template <int N>
__device__ __forceinline__ void load_pairs(uint32_t (&to)[N], const uint32_t* from) {
    static_assert(N == 4, "a thread's weights are one 16-byte load");
    const uint4 v = *reinterpret_cast<const uint4*>(from);
    to[0] = v.x, to[1] = v.y, to[2] = v.z, to[3] = v.w;
}
__device__ __forceinline__ uint32_t bf16_halves(uint32_t pair) { return halves(__uint_as_float(pair << 16), __uint_as_float(pair & 0xffff0000u)); }

/// Block (64 outputs, kRows rows, kHcSegment inputs).  A thread copies 16 values of a row and 8 or 4 codes of a weight row a
/// step.  The matrix has few outputs, so its inputs are divided among blocks to fill the card; a block leaves its sums in
/// a.work, [segment][row][width], and hc_down_sum_kernel adds the segments in their order.  The last block of `down` takes
/// the injection's outputs too, in eight columns more: a tile of their own costs what 64 outputs do.  `Bf16`: weights in BF16.
template <int kRows, bool Bf16>
__global__ void __launch_bounds__(2 * kRows) hc_down_kernel(HcChunkArgs a, int width) {
    constexpr int kParts = 2 * kRows / kTileOut, kEach = kStep / kParts / 2;   // threads a weight row, pairs of codes a thread
    constexpr int kGroups = kTileOut / 8 + 1;
    extern __shared__ __align__(16) uint8_t shared[];
    auto* const tile = reinterpret_cast<TileOf<8 * kGroups, kRows>*>(shared);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int o0 = blockIdx.x * kTileOut, r0 = blockIdx.y * kRows, D = a.hc * a.n_embd;
    const bool wide = a.inject != nullptr && blockIdx.x + 1 == gridDim.x;
    const int xrow = t >> 1, wrow = t / kParts, part = t % kParts;
    const size_t rb = Bf16 ? static_cast<size_t>(D) * 2 : static_cast<size_t>(D / 32) * kQ8Bytes;
    const uint4* xp = reinterpret_cast<const uint4*>(a.xn + static_cast<size_t>(min(r0 + xrow, a.rows - 1)) * D) + 2 * (t & 1);
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(a.down + (o0 + wrow) * rb);
    const bool more = wide && wrow < kInjects;   // these threads bring a row of the injection too
    const uint16_t* ip = reinterpret_cast<const uint16_t*>(a.inject + (more ? wrow : 0) * rb);
    const int first = blockIdx.z * (kHcSegment / kStep), steps = kHcSegment / kStep;
    struct Codes { uint16_t code[kEach], scale; };
    struct Pairs { uint32_t pair[kEach]; };
    std::conditional_t<Bf16, Pairs, Codes> wc, ic;
    uint4 xa, xb;
    const auto codes = [&](auto& c, const uint16_t* row, int k) {
        if constexpr (Bf16) {
            load_pairs(c.pair, reinterpret_cast<const uint32_t*>(row + k * kStep) + kEach * part);
        } else {
            const uint16_t* block = row + k * (kQ8Bytes / 2);
            c.scale = block[0];
#pragma unroll
            for (int i = 0; i < kEach; ++i) c.code[i] = block[1 + kEach * part + i];
        }
    };
    const auto load = [&](int k) {
        xa = xp[4 * k], xb = xp[4 * k + 1];
        codes(wc, wp, k);
        if (more) codes(ic, ip, k);
    };
    const auto put = [&](uint16_t* row, const auto& c) {
        uint32_t* ws = reinterpret_cast<uint32_t*>(row) + kEach * part;
        if constexpr (Bf16) {
#pragma unroll
            for (int i = 0; i < kEach; ++i) ws[i] = bf16_halves(c.pair[i]);
        } else {
            const float f = __half2float(__ushort_as_half(c.scale));
#pragma unroll
            for (int i = 0; i < kEach; ++i) ws[i] = halves(static_cast<float>(static_cast<int8_t>(c.code[i] & 255)) * f, static_cast<float>(static_cast<int8_t>(c.code[i] >> 8)) * f);
        }
    };
    if (more)   // the last group's other outputs
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < kEach; ++j) reinterpret_cast<uint32_t*>(tile[i].w[kTileOut + kInjects + wrow])[kEach * part + j] = 0;
    float acc[kGroups][4];
#pragma unroll
    for (int j = 0; j < kGroups; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;
    load(first);
    for (int k = 0; k < steps; ++k) {
        TileOf<8 * kGroups, kRows>& cur = tile[k & 1];
        uint4* xs = reinterpret_cast<uint4*>(cur.x[xrow]) + 2 * (t & 1);
        xs[0] = xa, xs[1] = xb;
        put(cur.w[wrow], wc);
        if (more) put(cur.w[kTileOut + wrow], ic);
        if (k + 1 < steps) load(first + k + 1);
        __syncthreads();
        multiply<kGroups, kRows>(cur, acc, wide ? kGroups : kGroups - 1);
    }
    const int g = lane >> 2, c = 2 * (lane & 3);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = r0 + warp * 16 + g + 8 * h;
        if (r >= a.rows) continue;
        float* to = a.work + (static_cast<size_t>(blockIdx.z) * a.rows + r) * width + o0 + c;
#pragma unroll
        for (int j = 0; j < kGroups; ++j)
            if (j < kGroups - 1 || wide) *reinterpret_cast<float2*>(to + 8 * j) = make_float2(acc[j][2 * h], acc[j][2 * h + 1]);
    }
}

/// Where the low-rank rows lie in FP16 for `up`: behind the segments' sums.
__host__ __device__ __forceinline__ uint16_t* lo_half(const HcChunkArgs& a, int width, int segments) {
    return reinterpret_cast<uint16_t*>(a.work + static_cast<size_t>(segments) * a.rows * width);
}

/// lo, in FP32 and in FP16, and inject_out from the segments' sums: a thread an output of a row.
__global__ void hc_down_sum_kernel(HcChunkArgs a, int width, int segments) {
    const int outs = a.lr + (a.inject_out != nullptr ? a.hc : 0);
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<int64_t>(a.rows) * outs) return;
    const int r = static_cast<int>(i / outs), o = static_cast<int>(i - static_cast<int64_t>(r) * outs);
    float sum = 0.0f;
    for (int s = 0; s < segments; ++s) sum += a.work[(static_cast<size_t>(s) * a.rows + r) * width + o];
    if (o < a.lr) {
        const float v = math::silu(sum / static_cast<float>(a.hc));
        a.lo[static_cast<size_t>(r) * a.lr + o] = v;
        lo_half(a, width, segments)[static_cast<size_t>(r) * a.lr + o] = __half_as_ushort(__float2half_rn(basalt::kernels::half_held(v)));
    } else {
        a.inject_out[static_cast<size_t>(r) * a.hc + o - a.lr] = sum;
    }
}

/// Block (16 residual columns, kRows rows): its 64 outputs are the 16 columns of each of the 4 streams, which it mixes.
template <int kRows, bool Bf16>
__global__ void __launch_bounds__(2 * kRows) hc_up_kernel(HcChunkArgs a, const uint16_t* __restrict__ lo) {
    using T = TileOf<kTileOut, kRows>;
    constexpr int kParts = 2 * kRows / kTileOut, kEach = kStep / kParts;   // threads a weight row, codes a thread
    extern __shared__ __align__(16) uint8_t shared[];
    T* const tile = reinterpret_cast<T*>(shared);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * 16, r0 = blockIdx.y * kRows, N = a.n_embd;
    const int xrow = t >> 1, wrow = t / kParts, part = t % kParts;
    const size_t rb = Bf16 ? static_cast<size_t>(a.lr) * 2 : static_cast<size_t>(a.lr / 256) * kQ6Bytes;
    const uint4* xp = reinterpret_cast<const uint4*>(lo + static_cast<size_t>(min(r0 + xrow, a.rows - 1)) * a.lr) + 2 * (t & 1);
    const uint8_t* wp = a.up + (static_cast<size_t>(wrow >> 4) * N + d0 + (wrow & 15)) * rb;
    const int steps = a.lr / kStep;
    uint4 xa, xb;
    uint8_t low[kEach], high[kEach];
    float scale;   // of the 16 values this thread's lie in
    uint32_t pair[kEach / 2];   // of BF16 weights, in place of the codes
    const auto load = [&](int k) {
        xa = xp[4 * k], xb = xp[4 * k + 1];
        if constexpr (Bf16) {
            load_pairs(pair, reinterpret_cast<const uint32_t*>(wp) + k * (kStep / 2) + kEach / 2 * part);
            return;
        }
        const uint8_t* block = wp + (k >> 3) * kQ6Bytes;
        const int half = (k >> 2) & 1, quarter = k & 3;
        const uint8_t* ql = block + half * 64 + (quarter & 1) * 32 + kEach * part;
        const uint8_t* qh = block + 128 + half * 32 + kEach * part;
#pragma unroll
        for (int i = 0; i < kEach; ++i) low[i] = ql[i], high[i] = qh[i];
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(block[208] | (block[209] << 8))));
        scale = d * static_cast<float>(static_cast<int8_t>(block[192 + half * 8 + quarter * 2 + part / (kParts / 2)]));
    };
    const auto store = [&](T& d, int k) {
        uint4* xs = reinterpret_cast<uint4*>(d.x[xrow]) + 2 * (t & 1);
        xs[0] = xa, xs[1] = xb;
        uint32_t* ws = reinterpret_cast<uint32_t*>(d.w[wrow]) + kEach / 2 * part;
        if constexpr (Bf16) {
#pragma unroll
            for (int i = 0; i < kEach / 2; ++i) ws[i] = bf16_halves(pair[i]);
            return;
        }
        const int quarter = k & 3, nib = (quarter >> 1) * 4, up2 = 2 * quarter;
        const auto value = [&](int i) { return static_cast<float>(static_cast<int>(((low[i] >> nib) & 15) | (((high[i] >> up2) & 3) << 4)) - 32) * scale; };
#pragma unroll
        for (int i = 0; i < kEach / 2; ++i) ws[i] = halves(value(2 * i), value(2 * i + 1));
    };
    float acc[kTileOut / 8][4];
#pragma unroll
    for (int j = 0; j < kTileOut / 8; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;
    load(0);
    for (int k = 0; k < steps; ++k) {
        T& cur = tile[k & 1];
        store(cur, k);
        if (k + 1 < steps) load(k + 1);
        __syncthreads();
        multiply<kTileOut / 8, kRows>(cur, acc);
    }
    // output 16 c + i of the tile is column d0 + i of stream c: group j holds stream j / 2, columns 8 (j % 2) + 0..7
    const float inv_hc = 1.0f / static_cast<float>(a.hc);
    const int g = lane >> 2, c2 = 2 * (lane & 3);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = r0 + warp * 16 + g + 8 * h;
        if (r >= a.rows) continue;
#pragma unroll
        for (int side = 0; side < 2; ++side) {
            const int d = d0 + 8 * side + c2;
            float2 sum = make_float2(0.0f, 0.0f);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float2 xn = __half22float2(*reinterpret_cast<const __half2*>(a.xn + (static_cast<size_t>(r) * a.hc + s) * N + d));
                sum.x += xn.x * math::sigmoid(acc[2 * s + side][2 * h]);
                sum.y += xn.y * math::sigmoid(acc[2 * s + side][2 * h + 1]);
            }
            *reinterpret_cast<float2*>(a.mixed + static_cast<size_t>(r) * N + d) = make_float2(sum.x * inv_hc, sum.y * inv_hc);
        }
    }
}

template <int kRows, bool Bf16>
void launch_products(cudaStream_t stream, const HcChunkArgs& a) {
    const unsigned row_tiles = static_cast<unsigned>((a.rows + kRows - 1) / kRows);
    const int outs = a.lr + (a.inject != nullptr ? a.hc : 0), width = (outs + kTileOut - 1) / kTileOut * kTileOut, segments = a.hc * a.n_embd / kHcSegment;
    hc_down_kernel<kRows, Bf16><<<dim3(static_cast<unsigned>(a.lr / kTileOut), row_tiles, static_cast<unsigned>(segments)), 2 * kRows, kShared<kTileOut + 8, kRows>, stream>>>(a, width);
    hc_down_sum_kernel<<<static_cast<unsigned>((static_cast<int64_t>(a.rows) * outs + kThreads - 1) / kThreads), kThreads, 0, stream>>>(a, width, segments);
    hc_up_kernel<kRows, Bf16><<<dim3(static_cast<unsigned>(a.n_embd / 16), row_tiles), 2 * kRows, kShared<kTileOut, kRows>, stream>>>(a, lo_half(a, width, segments));
}

}  // namespace

void hc_chunk_products(cudaStream_t stream, const HcChunkArgs& a) {
    if (a.bf16) launch_products<kTileRows, true>(stream, a);   // BF16 weights in the usual tiles only: tall ones were not tried
    else if (a.tall && a.rows > kTileRows) launch_products<kTallRows, false>(stream, a);
    else launch_products<kTileRows, false>(stream, a);
}

cudaError_t load_hc_chunk(bool tall) {
    oldgpu::load_kernels(hc_down_kernel<kTileRows, false>, hc_down_kernel<kTileRows, true>, hc_down_sum_kernel, hc_up_kernel<kTileRows, false>, hc_up_kernel<kTileRows, true>);
    if (!tall) return cudaSuccess;
    // tall tiles take more shared memory than a kernel gets unasked: 51 and 52 KB, of the 64 KB these cards have
    cudaError_t e = cudaFuncSetAttribute(hc_down_kernel<kTallRows, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kShared<kTileOut + 8, kTallRows>));
    if (e == cudaSuccess) e = cudaFuncSetAttribute(hc_up_kernel<kTallRows, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kShared<kTileOut, kTallRows>));
    if (e == cudaSuccess) oldgpu::load_kernels(hc_down_kernel<kTallRows, false>, hc_up_kernel<kTallRows, false>);
    return e;
}

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
