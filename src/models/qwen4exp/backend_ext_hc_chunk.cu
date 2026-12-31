// src/models/qwen4exp/backend_ext_hc_chunk.cu - see backend_ext_hc_chunk.hpp.
//
// The kernels that decode weights fill the tile of backend_ext_cores.cuh.  Those for decoded weights have the tiles of Basalt-Ampere's
// prompt path (v0.12.0-ampere.3, MIT): thin_kernel of src/models/qwen4exp/prefill/gemm.cu (36faa99ea) and gr_up_mix_kernel of
// kernels_body_hc.inc (10f338cc0), written new for FP16 and for the sums of the other form.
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

/// Two codes of a Q8_0 block in FP16.
__device__ __forceinline__ uint32_t q8_halves(uint16_t codes, float scale) {
    return halves(static_cast<float>(static_cast<int8_t>(codes & 255)) * scale, static_cast<float>(static_cast<int8_t>(codes >> 8)) * scale);
}

/// Where values `first`.. of step `k` (of 32) of a Q6_K row lie, inside 16 values that share a scale.
struct Q6Values {
    const uint8_t *low, *high;
    float scale;
    int quarter;
    __device__ __forceinline__ Q6Values(const uint8_t* row, int k, int first) {
        const uint8_t* block = row + (k >> 3) * kQ6Bytes;
        const int half = (k >> 2) & 1;
        quarter = k & 3;
        low = block + half * 64 + (quarter & 1) * 32 + first;
        high = block + 128 + half * 32 + first;
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(block[208] | (block[209] << 8))));
        scale = d * static_cast<float>(static_cast<int8_t>(block[192 + half * 8 + quarter * 2 + first / 16]));
    }
};
__device__ __forceinline__ float q6_value(uint8_t low, uint8_t high, int quarter, float scale) {
    return static_cast<float>(static_cast<int>(((low >> (quarter >> 1) * 4) & 15) | (((high >> 2 * quarter) & 3) << 4)) - 32) * scale;
}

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
            for (int i = 0; i < kEach; ++i) ws[i] = q8_halves(c.code[i], f);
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
        const Q6Values v(wp, k, kEach * part);
#pragma unroll
        for (int i = 0; i < kEach; ++i) low[i] = v.low[i], high[i] = v.high[i];
        scale = v.scale;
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
#pragma unroll
        for (int i = 0; i < kEach / 2; ++i) ws[i] = halves(q6_value(low[2 * i], high[2 * i], k & 3, scale), q6_value(low[2 * i + 1], high[2 * i + 1], k & 3, scale));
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

// ---- weights decoded beforehand ----------------------------------------------------------------------------------

/// `down` and behind it `inject` in FP16: a thread eight codes.
__global__ void hc_decode_q8_kernel(const uint8_t* down, const uint8_t* inject, uint16_t* to, int lr, int outs, int D) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<int64_t>(outs) * (D / 8)) return;
    const int o = static_cast<int>(i / (D / 8)), at = static_cast<int>(i % (D / 8));   // the row, and which eight of it
    const uint8_t* row = (o < lr ? down : inject) + static_cast<size_t>(o < lr ? o : o - lr) * (D / 32) * kQ8Bytes;
    const uint16_t* block = reinterpret_cast<const uint16_t*>(row + at / 4 * kQ8Bytes);
    const float scale = __half2float(__ushort_as_half(block[0]));
    const uint16_t* c = block + 1 + 4 * (at % 4);
    reinterpret_cast<uint4*>(to)[i] = make_uint4(q8_halves(c[0], scale), q8_halves(c[1], scale), q8_halves(c[2], scale), q8_halves(c[3], scale));
}

/// `up` in FP16, likewise.
__global__ void hc_decode_q6_kernel(const uint8_t* up, uint16_t* to, int lr, int D) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<int64_t>(D) * (lr / 8)) return;
    const int64_t row = i / (lr / 8);
    const int at = static_cast<int>(i % (lr / 8));
    const Q6Values v(up + row * (lr / 256) * kQ6Bytes, at / 4, 8 * (at % 4));
    uint32_t h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        h[j] = halves(q6_value(v.low[2 * j], v.high[2 * j], v.quarter, v.scale), q6_value(v.low[2 * j + 1], v.high[2 * j + 1], v.quarter, v.scale));
    reinterpret_cast<uint4*>(to)[i] = make_uint4(h[0], h[1], h[2], h[3]);
}

constexpr int kStages = 3;   ///< steps of inputs a block holds: one multiplied, two on their way
/// Shared memory of a block, 48 KB for both kernels: two blocks a multiprocessor.
constexpr int kDownRows = 64, kDownStep = 64, kDownThreads = 128, kDownShared = kStages * (kDownRows + kTileOut) * kDownStep * 2;
constexpr int kUpRows = 128, kUpColumns = 32, kUpStep = 32, kUpThreads = 256, kUpShared = kStages * (kUpRows + 4 * kUpColumns) * kUpStep * 2;
static_assert(kDownShared == 48 << 10 && kUpShared == 48 << 10 && kHcSegment % kDownStep == 0);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
/// 16 bytes from the card's memory to shared memory, not waited for.
__device__ __forceinline__ void copy_ahead(void* to, const void* from) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(to))), "l"(from));
}
__device__ __forceinline__ void close_step() { asm volatile("cp.async.commit_group;\n" ::); }
/// Waits for all steps closed but the newest.
__device__ __forceinline__ void wait_for_step() { asm volatile("cp.async.wait_group 1;\n" ::); }
__device__ __forceinline__ void ask_ahead(const void* at) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(at)); }

/// A row's place in a stage, eight halves at a time: the order of the eights changes from row to row, so that the eight rows an
/// ldmatrix reads lie in different banks.
template <int kIn>
__device__ __forceinline__ int staged(int row, int eight) {
    return row * kIn + ((kIn == 64 ? eight ^ (row & 7) : eight ^ ((row >> 1) & 3)) << 3);
}

/// Copies step k of `kRows` rows to a stage, a thread kRows * kIn / 8 / kThr eights; from(row) is where a row begins.
template <int kRows, int kIn, int kThr, class From>
__device__ __forceinline__ void stage_rows(uint16_t* to, int k, From from) {
#pragma unroll
    for (int i = 0; i < kRows * kIn / 8 / kThr; ++i) {
        const int id = threadIdx.x + i * kThr, row = id / (kIn / 8), eight = id % (kIn / 8);
        copy_ahead(to + staged<kIn>(row, eight), from(row) + k * kIn + 8 * eight);
    }
}
#endif

/// Block (64 outputs, 64 rows): all inputs in one walk, a segment's sums joining the row's at its end, in the order of
/// hc_down_sum_kernel, whose results it writes.  A warp has 32 rows by 32 outputs; the last block's upper warps multiply the
/// injection's four too, with weights straight from registers, which leaves the block its 48 KB.
__global__ void __launch_bounds__(kDownThreads, 2) hc_down_half_kernel(HcChunkArgs a, uint16_t* lo_half) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t shared[];
    constexpr int kStageX = kDownRows * kDownStep, kStageW = kTileOut * kDownStep, kPerSegment = kHcSegment / kDownStep;
    uint16_t *const xs = reinterpret_cast<uint16_t*>(shared), *const ws = xs + kStages * kStageX;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, rows32 = warp >> 1, outs32 = warp & 1;
    const int r0 = blockIdx.y * kDownRows, o0 = blockIdx.x * kTileOut, D = a.hc * a.n_embd, steps = D / kDownStep;
    const bool wide = a.inject_out != nullptr && blockIdx.x + 1 == gridDim.x && outs32 == 1;
    const auto load = [&](int k) {
        const int s = k % kStages;
        stage_rows<kDownRows, kDownStep, kDownThreads>(xs + s * kStageX, k, [&](int row) { return a.xn + static_cast<size_t>(min(r0 + row, a.rows - 1)) * D; });
        stage_rows<kTileOut, kDownStep, kDownThreads>(ws + s * kStageW, k, [&](int row) { return a.half + static_cast<size_t>(o0 + row) * D; });
    };
    // this lane's pairs of an injection row, one for each eight inputs of a step; lanes 16.. have the four outputs that are none
    const int g = lane >> 2, q = lane & 3;
    const uint32_t* const inject = reinterpret_cast<const uint32_t*>(a.half + static_cast<size_t>(a.lr + g) * D) + q;
    uint32_t in[kDownStep / 8] = {};
    const auto inject_ahead = [&](int k) {
        if (g >= kInjects) return;
#pragma unroll
        for (int i = 0; i < kDownStep / 8; ++i) in[i] = inject[k * (kDownStep / 2) + 4 * i];
    };
    float acc[2][5][4] = {}, sum[2][5][4] = {};   // by 16 rows, by 8 outputs: the injection's last
    load(0), close_step();
    load(1), close_step();
    if (wide) inject_ahead(0);
    for (int k = 0; k < steps; ++k) {
        wait_for_step();
        __syncthreads();
        if (k + 2 < steps) load(k + 2);
        close_step();
        uint32_t now[kDownStep / 8];
#pragma unroll
        for (int i = 0; i < kDownStep / 8; ++i) now[i] = in[i];
        if (wide && k + 1 < steps) inject_ahead(k + 1);
        const uint16_t *const x = xs + k % kStages * kStageX, *const w = ws + k % kStages * kStageW;
#pragma unroll
        for (int i = 0; i < kDownStep / 16; ++i) {
            uint32_t xa[2][4], wb[2][4];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                load4(xa[m], x + staged<kDownStep>(rows32 * 32 + m * 16 + (lane & 15), 2 * i + (lane >> 4)));
                load4(wb[m], w + staged<kDownStep>(outs32 * 32 + m * 16 + (lane & 7) + (lane >> 4) * 8, 2 * i + ((lane >> 3) & 1)));
            }
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int j = 0; j < 4; ++j) product(acc[m][j], xa[m], wb[j >> 1][2 * (j & 1)], wb[j >> 1][2 * (j & 1) + 1]);
                if (wide) product(acc[m][4], xa[m], now[2 * i], now[2 * i + 1]);
            }
        }
        if ((k + 1) % kPerSegment == 0)
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int j = 0; j < 5; ++j)
#pragma unroll
                    for (int i = 0; i < 4; ++i) sum[m][j][i] += acc[m][j][i], acc[m][j][i] = 0.0f;
    }
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = r0 + rows32 * 32 + m * 16 + h * 8 + g;
            if (r >= a.rows) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const size_t at = static_cast<size_t>(r) * a.lr + o0 + outs32 * 32 + j * 8 + 2 * q;
                const float2 v = make_float2(math::silu(sum[m][j][2 * h] / static_cast<float>(a.hc)), math::silu(sum[m][j][2 * h + 1] / static_cast<float>(a.hc)));
                *reinterpret_cast<float2*>(a.lo + at) = v;
                *reinterpret_cast<uint32_t*>(lo_half + at) = halves_within(v.x, v.y);
            }
            if (wide && 2 * q < kInjects) *reinterpret_cast<float2*>(a.inject_out + static_cast<size_t>(r) * a.hc + 2 * q) = make_float2(sum[m][4][2 * h], sum[m][4][2 * h + 1]);
        }
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
/// The residual column of output `g` of a stream's 32: a lane's pairs of two groups of eight outputs are four neighbours.
__device__ __forceinline__ int column_of(int g) {
    const int eight = (g >> 3) & 1, c = g & 7;
    return (g & 16) + 4 * (c >> 1) + 2 * eight + (c & 1);
}
#endif

/// Block (32 residual columns, 128 rows): its 128 outputs are the columns of each of the 4 streams, which it mixes.  A warp
/// has 32 rows by 16 columns.
__global__ void __launch_bounds__(kUpThreads, 2) hc_up_half_kernel(HcChunkArgs a, const uint16_t* __restrict__ lo) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t shared[];
    constexpr int kStageX = kUpRows * kUpStep, kStageW = 4 * kUpColumns * kUpStep;
    uint16_t *const xs = reinterpret_cast<uint16_t*>(shared), *const ws = xs + kStages * kStageX;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, rows32 = warp & 3, columns16 = warp >> 2;
    const int r0 = blockIdx.y * kUpRows, d0 = blockIdx.x * kUpColumns, N = a.n_embd, steps = a.lr / kUpStep;
    const uint16_t* const up = a.half + static_cast<size_t>(a.lr + a.hc) * a.hc * N;
    const auto load = [&](int k) {
        const int s = k % kStages;
        stage_rows<kUpRows, kUpStep, kUpThreads>(xs + s * kStageX, k, [&](int row) { return lo + static_cast<size_t>(min(r0 + row, a.rows - 1)) * a.lr; });
        stage_rows<4 * kUpColumns, kUpStep, kUpThreads>(ws + s * kStageW, k,
                                                        [&](int row) { return up + (static_cast<size_t>(row / kUpColumns) * N + d0 + column_of(row % kUpColumns)) * a.lr; });
    };
    // the rows the mix reads, into the L2 while the product runs
#pragma unroll
    for (int i = 0; i < kUpRows * 4 / kUpThreads; ++i) {
        const int id = t + i * kUpThreads, r = r0 + id / 4;
        if (r < a.rows) ask_ahead(a.xn + (static_cast<size_t>(r) * a.hc + id % 4) * N + d0);
    }
    float acc[2][4][2][4] = {};   // by 16 rows, stream, 8 columns
    load(0), close_step();
    load(1), close_step();
    for (int k = 0; k < steps; ++k) {
        wait_for_step();
        __syncthreads();
        if (k + 2 < steps) load(k + 2);
        close_step();
        const uint16_t *const x = xs + k % kStages * kStageX, *const w = ws + k % kStages * kStageW;
#pragma unroll
        for (int i = 0; i < kUpStep / 16; ++i) {
            uint32_t xa[2][4], wb[4][4];
#pragma unroll
            for (int m = 0; m < 2; ++m) load4(xa[m], x + staged<kUpStep>(rows32 * 32 + m * 16 + (lane & 15), 2 * i + (lane >> 4)));
#pragma unroll
            for (int c = 0; c < 4; ++c) load4(wb[c], w + staged<kUpStep>(c * kUpColumns + columns16 * 16 + (lane & 7) + (lane >> 4) * 8, 2 * i + ((lane >> 3) & 1)));
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int c = 0; c < 4; ++c)
#pragma unroll
                    for (int j = 0; j < 2; ++j) product(acc[m][c][j], xa[m], wb[c][2 * j], wb[c][2 * j + 1]);
        }
    }
    const float inv_hc = 1.0f / static_cast<float>(a.hc);
    const int g = lane >> 2, d = d0 + columns16 * 16 + 4 * (lane & 3);
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = r0 + rows32 * 32 + m * 16 + h * 8 + g;
            if (r >= a.rows) continue;
            float sum[4] = {};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint2 pairs = *reinterpret_cast<const uint2*>(a.xn + (static_cast<size_t>(r) * a.hc + c) * N + d);
                const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&pairs.x)), x1 = __half22float2(*reinterpret_cast<const __half2*>(&pairs.y));
                sum[0] += x0.x * math::sigmoid(acc[m][c][0][2 * h]);
                sum[1] += x0.y * math::sigmoid(acc[m][c][0][2 * h + 1]);
                sum[2] += x1.x * math::sigmoid(acc[m][c][1][2 * h]);
                sum[3] += x1.y * math::sigmoid(acc[m][c][1][2 * h + 1]);
            }
            *reinterpret_cast<float4*>(a.mixed + static_cast<size_t>(r) * N + d) = make_float4(sum[0] * inv_hc, sum[1] * inv_hc, sum[2] * inv_hc, sum[3] * inv_hc);
        }
#endif
}

void launch_half_products(cudaStream_t stream, const HcChunkArgs& a) {
    const auto tiles = [&](int rows) { return static_cast<unsigned>((a.rows + rows - 1) / rows); };
    auto* const lo_half = reinterpret_cast<uint16_t*>(a.work);
    hc_down_half_kernel<<<dim3(static_cast<unsigned>(a.lr / kTileOut), tiles(kDownRows)), kDownThreads, kDownShared, stream>>>(a, lo_half);
    hc_up_half_kernel<<<dim3(static_cast<unsigned>(a.n_embd / kUpColumns), tiles(kUpRows)), kUpThreads, kUpShared, stream>>>(a, lo_half);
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
    if (a.half != nullptr) launch_half_products(stream, a);
    else if (a.bf16) launch_products<kTileRows, true>(stream, a);   // BF16 weights in the usual tiles only: tall ones were not tried
    else if (a.tall && a.rows > kTileRows) launch_products<kTallRows, false>(stream, a);
    else launch_products<kTileRows, false>(stream, a);
}

void hc_chunk_decode(cudaStream_t stream, const uint8_t* down, const uint8_t* inject, const uint8_t* up, uint16_t* to, int hc, int n_embd, int lr) {
    const int D = hc * n_embd, outs = lr + (inject != nullptr ? hc : 0);
    const auto blocks = [](int64_t halves) { return static_cast<unsigned>((halves / 8 + kThreads - 1) / kThreads); };
    hc_decode_q8_kernel<<<blocks(static_cast<int64_t>(outs) * D), kThreads, 0, stream>>>(down, inject, to, lr, outs, D);
    hc_decode_q6_kernel<<<blocks(static_cast<int64_t>(D) * lr), kThreads, 0, stream>>>(up, to + static_cast<size_t>(lr + hc) * D, lr, D);
}

cudaError_t load_hc_chunk(bool tall, bool half) {
    if (half) oldgpu::load_kernels(hc_decode_q8_kernel, hc_decode_q6_kernel, hc_down_half_kernel, hc_up_half_kernel);
    oldgpu::load_kernels(hc_down_kernel<kTileRows, false>, hc_down_kernel<kTileRows, true>, hc_down_sum_kernel, hc_up_kernel<kTileRows, false>, hc_up_kernel<kTileRows, true>);
    if (!tall) return cudaSuccess;
    // tall tiles take more shared memory than a kernel gets unasked: 51 and 52 KB, of the 64 KB these cards have
    cudaError_t e = cudaFuncSetAttribute(hc_down_kernel<kTallRows, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kShared<kTileOut + 8, kTallRows>));
    if (e == cudaSuccess) e = cudaFuncSetAttribute(hc_up_kernel<kTallRows, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kShared<kTileOut, kTallRows>));
    if (e == cudaSuccess) oldgpu::load_kernels(hc_down_kernel<kTallRows, false>, hc_up_kernel<kTallRows, false>);
    return e;
}

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
