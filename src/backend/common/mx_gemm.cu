// src/backend/common/mx_gemm.cu - see mx_gemm.hpp.
#include "backend/common/mx_gemm.hpp"

#include "backend/common/expert_math.hpp"
#include "basalt/core/device.hpp"

#include <cuda_fp16.h>

#include <algorithm>

namespace basalt::backend::mx {
namespace {

bool launched(const char* what, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

__device__ __forceinline__ float lane_sum(float a) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
    return a;
}

/// 2^(e - 127) of a UE8M0 scale.
__device__ __forceinline__ float ue8m0(uint32_t e) { return __uint_as_float(e == 0 ? 0x00400000u : e << 23); }

/// Two E4M3 codes (bits 0-7 and 16-23) as FP16 values scaled by 2^-8, exact.
__device__ __forceinline__ __half2 e4m3x2(uint32_t c) {
    const uint32_t h = ((c & 0x00800080u) << 8) | ((c & 0x007f007fu) << 7);
    return *reinterpret_cast<const __half2*>(&h);
}

// ---- MXFP8 and Q8_0, FP32 ---------------------------------------------------------------------------------------------

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kRowThreads = 128;   ///< of a block of the FP32 row products: small blocks fill the card more evenly
constexpr int kRowsPerWarp = 2;
constexpr int kReadAhead = 4;   ///< blocks of a row product read while the ones before are summed

/// Four neighbouring weights, values 4 lane.. of 128, whose bytes start at p: their values and their scale, whose product
/// is the weight.
struct Mxfp8Four {
    static constexpr int kBytes = kMxfp8Bytes;
    static constexpr int kTailValues = 128;   ///< a row is whole 128s
    uint32_t c, s;
    __device__ __forceinline__ void read(const uint8_t* p, int lane) {
        const uint32_t* u = reinterpret_cast<const uint32_t*>(p);
        s = u[0], c = u[1 + lane];
    }
    __device__ __forceinline__ float4 values() const {
        const float2 a = __half22float2(e4m3x2((c & 0xffu) | ((c & 0xff00u) << 8)));
        const float2 d = __half22float2(e4m3x2(((c >> 16) & 0xffu) | ((c >> 8) & 0xff0000u)));
        return make_float4(a.x, a.y, d.x, d.y);
    }
    __device__ __forceinline__ float scale(int lane) const { return ue8m0((s >> (8 * (lane >> 3))) & 255u) * 256.0f; }
};
struct Q8Four {
    static constexpr int kBytes = 128 / kQ8Values * kQ8Bytes;
    static constexpr int kTailValues = kQ8Values;   ///< a row may end with 32, 64 or 96 values
    uint16_t lo, hi, s;
    __device__ __forceinline__ void read(const uint8_t* p, int lane) {
        const uint16_t* block = reinterpret_cast<const uint16_t*>(p + (lane >> 3) * kQ8Bytes);
        s = block[0], lo = block[1 + 2 * (lane & 7)], hi = block[2 + 2 * (lane & 7)];
    }
    __device__ __forceinline__ float4 values() const {
        return make_float4(static_cast<int8_t>(lo & 255), static_cast<int8_t>(lo >> 8), static_cast<int8_t>(hi & 255), static_cast<int8_t>(hi >> 8));
    }
    __device__ __forceinline__ float scale(int) const { return __half2float(__ushort_as_half(s)); }
};

/// Lane l reads the four neighbours 4l..4l+3 of every 128 values, with kReadAhead. A row that ends with fewer than 128
/// values (whole blocks of W::kTailValues) gives them to its first lanes; the others add nothing for that step.
template <class W>
struct FourLane {
    float4 x;
    W w[kRowsPerWarp];
};
template <class W>
__global__ void fours_kernel(const uint8_t* __restrict__ w, int n_out, int n_in, const float* __restrict__ x,
                             float* __restrict__ out, int ld_out) {
    constexpr int M = kRowsPerWarp;
    const int o = (blockIdx.x * (kRowThreads / 32) + (threadIdx.x >> 5)) * M, lane = threadIdx.x & 31, blocks = n_in / 128;
    if (o >= n_out) return;
    const int tail = n_in - blocks * 128;
    const size_t rb = static_cast<size_t>(blocks) * W::kBytes + static_cast<size_t>(tail / W::kTailValues) * (W::kBytes * W::kTailValues / 128);
    const uint8_t* row[M];
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) row[m] = w + min(o + m, n_out - 1) * rb, acc[m] = 0.0f;
    const float4* xr = reinterpret_cast<const float4*>(x + static_cast<size_t>(blockIdx.y) * n_in) + lane;
    const auto read = [&](FourLane<W>& l, int b) {
        l.x = xr[32 * b];
#pragma unroll
        for (int m = 0; m < M; ++m) l.w[m].read(row[m] + b * W::kBytes, lane);
    };
    const auto sum = [&](const FourLane<W>& l) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 v = l.w[m].values();
            const float dot = fmaf(v.w, l.x.w, fmaf(v.z, l.x.z, fmaf(v.y, l.x.y, v.x * l.x.x)));
            acc[m] = fmaf(dot, l.w[m].scale(lane), acc[m]);
        }
    };
    int b = 0;
    if (blocks >= kReadAhead) {
        FourLane<W> cur[kReadAhead], next[kReadAhead];
#pragma unroll
        for (int i = 0; i < kReadAhead; ++i) read(cur[i], i);
        for (b = kReadAhead; b + kReadAhead <= blocks; b += kReadAhead) {
#pragma unroll
            for (int i = 0; i < kReadAhead; ++i) read(next[i], b + i);
#pragma unroll
            for (int i = 0; i < kReadAhead; ++i) sum(cur[i]);
#pragma unroll
            for (int i = 0; i < kReadAhead; ++i) cur[i] = next[i];
        }
#pragma unroll
        for (int i = 0; i < kReadAhead; ++i) sum(cur[i]);
    }
    for (; b < blocks; ++b) {
        FourLane<W> l;
        read(l, b);
        sum(l);
    }
    if (4 * lane < tail) {
        FourLane<W> l;
        read(l, blocks);
        sum(l);
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float a = lane_sum(acc[m]);
        if (lane == 0 && o + m < n_out) out[static_cast<size_t>(blockIdx.y) * ld_out + o + m] = a;
    }
}

// ---- MXFP8, FP16 tensor cores -----------------------------------------------------------------------------------------

__global__ void to_half_kernel(const float* __restrict__ x, uint16_t* __restrict__ h, int64_t n) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const __half v = __float2half_rn(x[i]);
        h[i] = __half_as_ushort(v);
    }
}
/// A block a row.
__global__ void swiglu_to_half_kernel(const float* __restrict__ gate_up, uint16_t* __restrict__ h, int width) {
    const float* gate = gate_up + static_cast<size_t>(blockIdx.x) * 2 * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const __half v = __float2half_rn(expert_math::silu(gate[i]) * gate[width + i]);
        h[static_cast<size_t>(blockIdx.x) * width + i] = __half_as_ushort(v);
    }
}
__global__ void rows_to_half_kernel(const float* __restrict__ x, const int32_t* __restrict__ from, uint16_t* __restrict__ h, int width) {
    const float4* row = reinterpret_cast<const float4*>(x + static_cast<size_t>(from[blockIdx.x]) * width);
    uint2* to = reinterpret_cast<uint2*>(h + static_cast<size_t>(blockIdx.x) * width);
    for (int i = threadIdx.x; i < width / 4; i += blockDim.x) {
        const float4 v = row[i];
        const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
        to[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
    }
}

constexpr int kTileRows = 128, kTileOut = 64, kStep = 32;
constexpr int kLd = kStep + 8;   ///< a tile row's halves: eight neighbouring rows reach different banks

struct Tile {
    alignas(16) uint16_t x[kTileRows][kLd];
    alignas(16) uint16_t w[kTileOut][kLd];
};

// Without tensor cores these are empty and the kernel over them is never launched.
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))));
#endif
}

/// c += A [16][16] B^T [8][16], fragments as mma.m16n8k16 lays them out.
__device__ __forceinline__ void mma16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[2]), "r"(a[3]), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

/// Eight neighbouring weights of a row, step k and quarter `part` of it, and their FP16 values over 2^(top - 142).
struct Fp8Weights {
    uint32_t c0, c1, s;
    static __device__ constexpr size_t row_bytes(int n_in) { return static_cast<size_t>(n_in / kMxfp8Values) * kMxfp8Bytes; }
    __device__ __forceinline__ void load(const uint8_t* row, int k, int part) {
        const uint8_t* blk = row + (k >> 2) * kMxfp8Bytes;
        const uint32_t* codes = reinterpret_cast<const uint32_t*>(blk + 4) + 8 * (k & 3) + 2 * part;
        c0 = codes[0], c1 = codes[1];
        s = blk[k & 3];
    }
    /// The codes' own values.
    __device__ __forceinline__ void store(__half2* ws) const {
        ws[0] = e4m3x2((c0 & 0xffu) | ((c0 & 0xff00u) << 8)), ws[1] = e4m3x2(((c0 >> 16) & 0xffu) | ((c0 >> 8) & 0xff0000u));
        ws[2] = e4m3x2((c1 & 0xffu) | ((c1 & 0xff00u) << 8)), ws[3] = e4m3x2(((c1 >> 16) & 0xffu) | ((c1 >> 8) & 0xff0000u));
    }
    __device__ __forceinline__ void store(__half2* ws, int top) const {
        const int e = static_cast<int>(s) - top + 15;   // 1.75 * 2^15 is the largest weight
        const __half2 f = __float2half2_rn(e < -24 ? 0.0f : __uint_as_float(static_cast<uint32_t>(e + 127) << 23));
        __half2 v[4];
        store(v);
#pragma unroll
        for (int i = 0; i < 4; ++i) ws[i] = __hmul2(v[i], f);
    }
    static constexpr int kShift = 8;   ///< e4m3x2's
};
struct Bf16Weights {
    uint32_t c[4];
    static __device__ constexpr size_t row_bytes(int n_in) { return static_cast<size_t>(n_in) * 2; }
    __device__ __forceinline__ void load(const uint8_t* row, int k, int part) {
        const uint4 v = reinterpret_cast<const uint4*>(row)[4 * k + part];
        c[0] = v.x, c[1] = v.y, c[2] = v.z, c[3] = v.w;
    }
    __device__ __forceinline__ void store(__half2* ws, int top) const {
        const float f = __uint_as_float(static_cast<uint32_t>(15 - top + 127 + 127) << 23);
#pragma unroll
        for (int i = 0; i < 4; ++i) ws[i] = __floats2half2_rn(__uint_as_float(c[i] << 16) * f, __uint_as_float(c[i] & 0xffff0000u) * f);
    }
    static constexpr int kShift = 0;
};

/// A tile of kTileRows rows by kTileOut outputs. The weights are scaled by one power of two (top), so one accumulator
/// takes every block; warp i holds 16 rows against all of the tile's outputs.
template <class W>
__global__ void __launch_bounds__(kThreads) weights_mma_kernel(const uint8_t* __restrict__ w, int n_out, int n_in, int top,
                                                             const uint16_t* __restrict__ x, float* __restrict__ out,
                                                             int ld_out, int rows) {
    __shared__ Tile tile[2];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int o0 = blockIdx.x * kTileOut, r0 = blockIdx.y * kTileRows;
    const size_t rb = W::row_bytes(n_in);
    const int xrow = t >> 1, wrow = t >> 2, part = t & 3;
    const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<size_t>(min(r0 + xrow, rows - 1)) * n_in) + 2 * (t & 1);
    const uint8_t* wp = w + min(o0 + wrow, n_out - 1) * rb;
    const int steps = n_in / kStep;

    uint4 xa, xb;
    W wk;
    const auto load = [&](int k) {
        xa = xp[4 * k], xb = xp[4 * k + 1];
        wk.load(wp, k, part);
    };
    const auto store = [&](Tile& d) {
        uint4* xs = reinterpret_cast<uint4*>(d.x[xrow]) + 2 * (t & 1);
        xs[0] = xa, xs[1] = xb;
        wk.store(reinterpret_cast<__half2*>(d.w[wrow]) + 4 * part, top);
    };

    float acc[kTileOut / 8][4];
#pragma unroll
    for (int j = 0; j < kTileOut / 8; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;
    load(0);
    for (int k = 0; k < steps; ++k) {
        Tile& cur = tile[k & 1];
        store(cur);
        if (k + 1 < steps) load(k + 1);
        __syncthreads();
        uint32_t a0[4], a1[4];
        const int g = lane & 7, m = lane >> 3;   // ldmatrix: matrix m, its row g
        const uint16_t* ar = cur.x[warp * 16 + 8 * (m & 1) + g] + 8 * (m >> 1);
        ldsm4(a0, ar);
        ldsm4(a1, ar + 16);
#pragma unroll
        for (int j = 0; j < kTileOut / 8; ++j) {
            uint32_t b[4];
            ldsm4(b, cur.w[8 * j + g] + 8 * m);
            mma16(acc[j], a0, b[0], b[1]);
            mma16(acc[j], a1, b[2], b[3]);
        }
    }
    const float unit = __uint_as_float(static_cast<uint32_t>(top - 127 - 15 + W::kShift + 127) << 23);
    const int g = lane >> 2, c = 2 * (lane & 3);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = r0 + warp * 16 + g + 8 * h;
        if (r >= rows) continue;
        float* dst = out + static_cast<size_t>(r) * ld_out + o0;
#pragma unroll
        for (int j = 0; j < kTileOut / 8; ++j) {
            const int at = 8 * j + c;
            if (o0 + at < n_out) dst[at] = acc[j][2 * h] * unit;
            if (o0 + at + 1 < n_out) dst[at + 1] = acc[j][2 * h + 1] * unit;
        }
    }
}

/// A block of W warps multiplies up to 16 W rows by kTileOut outputs of one matrix. A scale belongs to 32 values, so the
/// cores' sum of a step takes its scale before it joins the row's.
template <int W>
struct PartTile {
    alignas(16) uint16_t x[16 * W][kLd];
    alignas(16) uint16_t w[kTileOut][kLd];
    float scale[kTileOut];
};
template <int W>
__global__ void __launch_bounds__(32 * W) mxfp8_parts_kernel(const Part* __restrict__ parts, int n_out, int n_in, const uint16_t* __restrict__ x,
                                                           const int32_t* __restrict__ dst, float* __restrict__ out, int ld_out) {
    constexpr int kGroups = kTileOut / 8, U = kGroups / W;   // quarters of weight rows a thread copies
    __shared__ PartTile<W> tile[2];
    const Part p = parts[blockIdx.y];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, o0 = blockIdx.x * kTileOut;
    const int xrow = t >> 1, quarter = t & 3;
    const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<size_t>(p.first + min(xrow, p.rows - 1)) * n_in) + 2 * (t & 1);
    const uint8_t* wp[U];
#pragma unroll
    for (int u = 0; u < U; ++u) wp[u] = p.w + min(o0 + (t >> 2) + 8 * W * u, n_out - 1) * Fp8Weights::row_bytes(n_in);
    const int steps = n_in / kStep;

    uint4 xa, xb;
    Fp8Weights wk[U];
    const auto load = [&](int k) {
        xa = xp[4 * k], xb = xp[4 * k + 1];
#pragma unroll
        for (int u = 0; u < U; ++u) wk[u].load(wp[u], k, quarter);
    };
    float acc[kGroups][4];
#pragma unroll
    for (int j = 0; j < kGroups; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;
    load(0);
    for (int k = 0; k < steps; ++k) {
        PartTile<W>& cur = tile[k & 1];
        uint4* xs = reinterpret_cast<uint4*>(cur.x[xrow]) + 2 * (t & 1);
        xs[0] = xa, xs[1] = xb;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int row = (t >> 2) + 8 * W * u;
            wk[u].store(reinterpret_cast<__half2*>(cur.w[row]) + 4 * quarter);
            if (quarter == 0) cur.scale[row] = ue8m0(wk[u].s) * 256.0f;   // 2^Fp8Weights::kShift
        }
        if (k + 1 < steps) load(k + 1);
        __syncthreads();
        uint32_t a0[4], a1[4];
        const int g = lane & 7, m = lane >> 3;
        const uint16_t* ar = cur.x[warp * 16 + 8 * (m & 1) + g] + 8 * (m >> 1);
        ldsm4(a0, ar);
        ldsm4(a1, ar + 16);
#pragma unroll
        for (int j = 0; j < kGroups; ++j) {
            uint32_t b[4];
            float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            ldsm4(b, cur.w[8 * j + g] + 8 * m);
            mma16(c, a0, b[0], b[1]);
            mma16(c, a1, b[2], b[3]);
            const float2 s = *reinterpret_cast<const float2*>(cur.scale + 8 * j + 2 * (lane & 3));
            acc[j][0] = fmaf(c[0], s.x, acc[j][0]), acc[j][1] = fmaf(c[1], s.y, acc[j][1]);
            acc[j][2] = fmaf(c[2], s.x, acc[j][2]), acc[j][3] = fmaf(c[3], s.y, acc[j][3]);
        }
    }
    const int g = lane >> 2, c = 2 * (lane & 3);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = warp * 16 + g + 8 * h;
        if (r >= p.rows) continue;
        float* to = out + static_cast<size_t>(dst[p.first + r]) * ld_out + o0;
#pragma unroll
        for (int j = 0; j < kGroups; ++j) {
            const int at = 8 * j + c;
            if (o0 + at < n_out) to[at] = acc[j][2 * h];
            if (o0 + at + 1 < n_out) to[at + 1] = acc[j][2 * h + 1];
        }
    }
}

// ---- lanes of 32: BF16 ------------------------------------------------------------------------------------------------

/// Element 32 b + lane of a row.
struct Bf16Lane {
    static constexpr int kBytes = 64;
    static __device__ __forceinline__ float at(const uint8_t* block, int lane) {
        return __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(block)[lane]) << 16);
    }
};

/// out[j][o + m] = xt[j] . (row o + m of w) in the lane and reduction order of expert_math.hpp.
template <class L, int J, int M>
__device__ __forceinline__ void lanes_dot(const uint8_t* w, int n_in, int o, int n_out, const float* const (&xt)[J],
                                          float* const (&out)[J]) {
    const int lane = threadIdx.x & 31;
    const size_t rb = static_cast<size_t>(n_in / 32) * L::kBytes;
    const uint8_t* row[M];
    float acc[M][J];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        row[m] = w + min(o + m, n_out - 1) * rb;
#pragma unroll
        for (int j = 0; j < J; ++j) acc[m][j] = 0.0f;
    }
    // each kReadAhead blocks are read while the ones before are summed
    struct Read {
        float x[J], w[M];
    };
    const auto read = [&](Read& r, int b) {
#pragma unroll
        for (int j = 0; j < J; ++j) r.x[j] = xt[j][32 * b + lane];
#pragma unroll
        for (int m = 0; m < M; ++m) r.w[m] = L::at(row[m] + b * L::kBytes, lane);
    };
    const auto sum = [&](const Read& r) {
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
            for (int j = 0; j < J; ++j) acc[m][j] = fmaf(r.w[m], r.x[j], acc[m][j]);
    };
    const int blocks = n_in / 32;
    int b = 0;
    if (blocks >= kReadAhead) {
        Read cur[kReadAhead], next[kReadAhead];
#pragma unroll
        for (int i = 0; i < kReadAhead; ++i) read(cur[i], i);
        for (b = kReadAhead; b + kReadAhead <= blocks; b += kReadAhead) {
#pragma unroll
            for (int i = 0; i < kReadAhead; ++i) read(next[i], b + i);
#pragma unroll
            for (int i = 0; i < kReadAhead; ++i) sum(cur[i]);
#pragma unroll
            for (int i = 0; i < kReadAhead; ++i) cur[i] = next[i];
        }
#pragma unroll
        for (int i = 0; i < kReadAhead; ++i) sum(cur[i]);
    }
    for (; b < blocks; ++b) {
        Read r;
        read(r, b);
        sum(r);
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const float a = lane_sum(acc[m][j]);
            if (lane == 0 && o + m < n_out) out[j][o + m] = a;
        }
}

template <int J>
constexpr int kLaneRows = J == 1 ? 2 : 4;
template <int J>
unsigned lane_blocks(int n_out) {
    return static_cast<unsigned>((n_out + kWarps * kLaneRows<J> - 1) / (kWarps * kLaneRows<J>));
}

template <int J>
__global__ void bf16_kernel(const uint8_t* __restrict__ w, int n_out, int n_in, const float* __restrict__ x,
                            float* __restrict__ out, int ld_out) {
    constexpr int M = kLaneRows<J>;
    const int o = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * M;
    if (o >= n_out) return;
    const float* xt[J];
    float* ot[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const size_t r = static_cast<size_t>(blockIdx.y) * J + j;
        xt[j] = x + r * n_in, ot[j] = out + r * ld_out;
    }
    lanes_dot<Bf16Lane, J, M>(w, n_in, o, n_out, xt, ot);
}

// ---- MXFP4: four of the 32 lanes to a thread --------------------------------------------------------------------------

constexpr int kQuadThreads = 8;   ///< threads of a row
constexpr int kQuadsAhead = 6;    ///< as kReadAhead

/// The weights of lanes 2t, 2t + 16, 2t + 1 and 2t + 17 of a block: codes 2t and 2t + 1 hold them, in this order.
struct Mxfp4Quad {
    uint32_t codes, e;
    __device__ __forceinline__ void read(const uint8_t* block, int t) {
        e = block[0], codes = block[1 + 2 * t] | (static_cast<uint32_t>(block[2 + 2 * t]) << 8);
    }
    /// Exact for scales up to 2^125. A quarter of an E2M1 magnitude is 0 or has one of the exponents -3 to 0, so bits 22 to
    /// 29 of its FP32 form are all of it: a byte of the table, and one permute looks up four.
    __device__ __forceinline__ void weights(float (&w)[4]) const {
        constexpr uint32_t kBits = 0x3fc00000u;
        const uint32_t m = __byte_perm(0xfbfaf800u, 0xfffefdfcu, codes & 0x7777u), sign = codes & 0x8888u;
        const float scale = __uint_as_float((e + 2) << 23);
        w[0] = __uint_as_float(((m << 22) & kBits) | ((sign << 28) & ~kBits)) * scale;
        w[1] = __uint_as_float(((m << 14) & kBits) | ((sign << 24) & ~kBits)) * scale;
        w[2] = __uint_as_float(((m << 6) & kBits) | ((sign << 20) & ~kBits)) * scale;
        w[3] = __uint_as_float(((m >> 2) & kBits) | (((sign & 0x8000u) << 16) & ~kBits)) * scale;
    }
};

/// out[j][o + m] = xt[j] . (row o + m of w), as lanes_dot; eight threads hold rows o to o + M - 1, a warp four such groups.
template <int J, int M>
__device__ __forceinline__ void quads_dot(const uint8_t* w, int n_in, int o, int n_out, const float* const (&xt)[J],
                                          float* const (&out)[J]) {
    const int t = threadIdx.x & (kQuadThreads - 1);
    const size_t rb = static_cast<size_t>(n_in / kMxfp4Values) * kMxfp4Bytes;
    const uint8_t* row[M];
    float acc[M][J][4];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        row[m] = w + min(o + m, n_out - 1) * rb;
#pragma unroll
        for (int j = 0; j < J; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][j][i] = 0.0f;
    }
    struct Read {
        float2 lo[J], hi[J];
        Mxfp4Quad q[M];
    };
    const auto read = [&](Read& r, int b) {
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const float2* x = reinterpret_cast<const float2*>(xt[j] + 32 * b) + t;
            r.lo[j] = x[0], r.hi[j] = x[8];
        }
#pragma unroll
        for (int m = 0; m < M; ++m) r.q[m].read(row[m] + b * kMxfp4Bytes, t);
    };
    const auto sum = [&](const Read& r) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v[4];
            r.q[m].weights(v);
#pragma unroll
            for (int j = 0; j < J; ++j) {
                float(&a)[4] = acc[m][j];
                a[0] = fmaf(v[0], r.lo[j].x, a[0]), a[1] = fmaf(v[1], r.hi[j].x, a[1]);
                a[2] = fmaf(v[2], r.lo[j].y, a[2]), a[3] = fmaf(v[3], r.hi[j].y, a[3]);
            }
        }
    };
    const int blocks = n_in / kMxfp4Values;
    int b = 0;
    if (blocks >= kQuadsAhead) {
        Read cur[kQuadsAhead], next[kQuadsAhead];
#pragma unroll
        for (int i = 0; i < kQuadsAhead; ++i) read(cur[i], i);
        for (b = kQuadsAhead; b + kQuadsAhead <= blocks; b += kQuadsAhead) {
#pragma unroll
            for (int i = 0; i < kQuadsAhead; ++i) read(next[i], b + i);
#pragma unroll
            for (int i = 0; i < kQuadsAhead; ++i) sum(cur[i]);
#pragma unroll
            for (int i = 0; i < kQuadsAhead; ++i) cur[i] = next[i];
        }
#pragma unroll
        for (int i = 0; i < kQuadsAhead; ++i) sum(cur[i]);
    }
    for (; b < blocks; ++b) {
        Read r;
        read(r, b);
        sum(r);
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const float(&a)[4] = acc[m][j];
            float even = a[0] + a[1], odd = a[2] + a[3];   // lane_sum's order: lanes 16 apart, then 8, 4, 2 and 1
#pragma unroll
            for (int off = kQuadThreads / 2; off > 0; off >>= 1) {
                even += __shfl_down_sync(0xFFFFFFFFu, even, off);
                odd += __shfl_down_sync(0xFFFFFFFFu, odd, off);
            }
            if (t == 0 && o + m < n_out) out[j][o + m] = even + odd;
        }
}

template <int J>
constexpr int kQuadRows = J <= 2 ? 2 : 1;   ///< rows a thread sums at once
template <int J>
constexpr int kQuadBlockRows = kRowThreads / kQuadThreads * kQuadRows<J>;

/// J neighbouring items share a blob. The up product reads x at the item's row and writes h at the item; the down
/// product reads h at the item and writes out at its dst.
template <int J, bool Down>
__global__ void experts_kernel(const Item* __restrict__ items, int first, int n_in, int n_ff, const float* __restrict__ x,
                               float* __restrict__ out) {
    const int cols = Down ? n_ff : n_in, n_out = Down ? n_in : n_ff;
    const int o = blockIdx.x * kQuadBlockRows<J> + threadIdx.x / kQuadThreads * kQuadRows<J>;
    const int i = first + blockIdx.y * J;
    const float* xt[J];
    float* ot[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        xt[j] = x + static_cast<size_t>(Down ? i + j : items[i + j].row) * cols;
        ot[j] = out + static_cast<size_t>(Down ? items[i + j].dst : i + j) * n_out;
    }
    const size_t offset = Down ? static_cast<size_t>(n_ff) * (n_in / kMxfp4Values) * kMxfp4Bytes : 0;
    quads_dot<J, kQuadRows<J>>(items[i].blob + offset, cols, o, n_out, xt, ot);
}

__global__ void relu2_kernel(float* h, int64_t n, float cap) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        h[i] = expert_math::relu2_capped(h[i], cap);
}

unsigned value_blocks(int64_t n) { return static_cast<unsigned>(std::min<int64_t>((n + kThreads - 1) / kThreads, 65535)); }

template <int J, bool Down>
void launch_runs(cudaStream_t s, const Item* items, int first, int runs, int n_in, int n_ff, const float* x, float* out) {
    if (runs > 0)
        experts_kernel<J, Down><<<dim3(static_cast<unsigned>(((Down ? n_in : n_ff) + kQuadBlockRows<J> - 1) / kQuadBlockRows<J>), static_cast<unsigned>(runs)), kRowThreads, 0, s>>>(
            items, first, n_in, n_ff, x, out);
}
template <bool Down>
void launch_product(cudaStream_t s, const Item* items, const Runs& r, int n_in, int n_ff, const float* x, float* out) {
    int at = 0;
    launch_runs<8, Down>(s, items, at, r.n8, n_in, n_ff, x, out);
    launch_runs<4, Down>(s, items, at += 8 * r.n8, r.n4, n_in, n_ff, x, out);
    launch_runs<2, Down>(s, items, at += 4 * r.n4, r.n2, n_in, n_ff, x, out);
    launch_runs<1, Down>(s, items, at += 2 * r.n2, r.n1, n_in, n_ff, x, out);
}

template <class W>
void launch_fours(cudaStream_t s, const uint8_t* w, int n_out, int n_in, const float* x, float* out, int ld_out, int rows) {
    constexpr int per_block = kRowThreads / 32 * kRowsPerWarp;
    if (rows > 0) fours_kernel<W><<<dim3((n_out + per_block - 1) / per_block, rows), kRowThreads, 0, s>>>(w, n_out, n_in, x, out, ld_out > 0 ? ld_out : n_out);
}

template <class W>
void launch_mma(cudaStream_t s, const uint8_t* w, int n_out, int n_in, int top, const float* x, float* out, int ld_out, int rows, uint16_t* scratch) {
    const int64_t n = static_cast<int64_t>(rows) * n_in;
    to_half_kernel<<<value_blocks(n), kThreads, 0, s>>>(x, scratch, n);
    weights_mma_kernel<W><<<dim3((n_out + kTileOut - 1) / kTileOut, (rows + kTileRows - 1) / kTileRows), kThreads, 0, s>>>(w, n_out, n_in, top, scratch, out, ld_out > 0 ? ld_out : n_out, rows);
}

template <int W>
void launch_parts(cudaStream_t s, const Part* parts, int n, int n_out, int n_in, const uint16_t* x, const int32_t* dst, float* out, int ld_out) {
    constexpr int kMostGrid = 65535;
    for (int at = 0; at < n; at += kMostGrid)
        mxfp8_parts_kernel<W><<<dim3((n_out + kTileOut - 1) / kTileOut, std::min(n - at, kMostGrid)), 32 * W, 0, s>>>(parts + at, n_out, n_in, x, dst, out, ld_out);
}

}  // namespace

bool to_half(cudaStream_t s, const float* x, const int32_t* from, uint16_t* y, int rows, int width, std::string& err) {
    if (rows <= 0) return true;
    const int64_t n = static_cast<int64_t>(rows) * width;
    if (from == nullptr) to_half_kernel<<<value_blocks(n), kThreads, 0, s>>>(x, y, n);
    else rows_to_half_kernel<<<rows, kThreads, 0, s>>>(x, from, y, width);
    return launched("to_half", err);
}

bool swiglu_to_half(cudaStream_t s, const float* gate_up, uint16_t* y, int rows, int width, std::string& err) {
    if (rows > 0) swiglu_to_half_kernel<<<rows, kThreads, 0, s>>>(gate_up, y, width);
    return launched("swiglu_to_half", err);
}

bool mxfp8_parts(cudaStream_t s, const Part* parts, int n128, int n64, int n32, int n_out, int n_in, const uint16_t* x, const int32_t* dst, float* out, int ld_out, std::string& err) {
    launch_parts<8>(s, parts, n128, n_out, n_in, x, dst, out, ld_out);
    launch_parts<4>(s, parts + n128, n64, n_out, n_in, x, dst, out, ld_out);
    launch_parts<2>(s, parts + n128 + n64, n32, n_out, n_in, x, dst, out, ld_out);
    return launched("mxfp8_parts", err);
}

bool mxfp8_top(const uint8_t* host, Mxfp8& m) {
    int lo = 255, hi = 0;
    const int64_t blocks = static_cast<int64_t>(m.n_out) * (m.n_in / kMxfp8Values);
    for (int64_t b = 0; b < blocks; ++b) {
        const uint8_t* p = host + b * kMxfp8Bytes;
        for (int i = 0; i < 4; ++i) {
            if (p[i] == 0) {   // the scale of a block of zeros
                const uint8_t* c = p + 4 + 32 * i;
                if (std::all_of(c, c + 32, [](uint8_t v) { return (v & 127) == 0; })) continue;
            }
            lo = std::min<int>(lo, p[i]), hi = std::max<int>(hi, p[i]);
        }
    }
    m.top = std::max(hi, 8);
    return hi < 255 && hi - lo <= 22;
}

bool mxfp8_rows(cudaStream_t s, const Mxfp8& m, const float* x, float* out, int rows, std::string& err, int ld_out) {
    launch_fours<Mxfp8Four>(s, m.w, m.n_out, m.n_in, x, out, ld_out, rows);
    return launched("mxfp8_rows", err);
}

bool q8_rows(cudaStream_t s, const Q8& m, const float* x, float* out, int rows, std::string& err, int ld_out) {
    launch_fours<Q8Four>(s, m.w, m.n_out, m.n_in, x, out, ld_out, rows);
    return launched("q8_rows", err);
}

bool mxfp8_batch(cudaStream_t s, const Mxfp8& m, const float* x, float* out, int rows, uint16_t* scratch, std::string& err, int ld_out) {
    if (rows <= 0) return true;
    if (!core::device_tensor_cores()) return mxfp8_rows(s, m, x, out, rows, err, ld_out);
    launch_mma<Fp8Weights>(s, m.w, m.n_out, m.n_in, m.top, x, out, ld_out, rows, scratch);
    return launched("mxfp8_batch", err);
}

void bf16_top(const uint16_t* host, Bf16& m) {
    int hi = 0;
    for (int64_t i = 0; i < static_cast<int64_t>(m.n_out) * m.n_in; ++i) hi = std::max(hi, (host[i] >> 7) & 255);
    m.top = std::max(hi, 16);
}

bool bf16_rows(cudaStream_t s, const Bf16& m, const float* x, float* out, int rows, std::string& err, int ld_out) {
    const uint8_t* b = reinterpret_cast<const uint8_t*>(m.w);
    if (ld_out == 0) ld_out = m.n_out;
    const int groups = rows / 8, rest = rows % 8;
    if (groups > 0) bf16_kernel<8><<<dim3(lane_blocks<8>(m.n_out), groups), kThreads, 0, s>>>(b, m.n_out, m.n_in, x, out, ld_out);
    const size_t at = static_cast<size_t>(rows - rest);
    if (rest > 0)
        bf16_kernel<1><<<dim3(lane_blocks<1>(m.n_out), rest), kThreads, 0, s>>>(b, m.n_out, m.n_in, x + at * m.n_in, out + at * ld_out, ld_out);
    return launched("bf16_rows", err);
}

bool bf16_batch(cudaStream_t s, const Bf16& m, const float* x, float* out, int rows, uint16_t* scratch, std::string& err, int ld_out) {
    if (rows <= 0) return true;
    if (!core::device_tensor_cores()) return bf16_rows(s, m, x, out, rows, err, ld_out);
    launch_mma<Bf16Weights>(s, reinterpret_cast<const uint8_t*>(m.w), m.n_out, m.n_in, m.top, x, out, ld_out, rows, scratch);
    return launched("bf16_batch", err);
}

bool mxfp4_hidden(cudaStream_t s, const Item* items, const Runs& runs, int n_in, int n_ff, float cap, const float* x, float* h, std::string& err) {
    const int64_t values = static_cast<int64_t>(runs.items()) * n_ff;
    if (values <= 0) return true;
    launch_product<false>(s, items, runs, n_in, n_ff, x, h);
    relu2_kernel<<<value_blocks(values), kThreads, 0, s>>>(h, values, cap);
    return launched("mxfp4_hidden", err);
}
bool mxfp4_experts(cudaStream_t s, const Item* items, const Runs& runs, int n_in, int n_ff, float cap, const float* x,
                   float* h, float* out, std::string& err) {
    if (!mxfp4_hidden(s, items, runs, n_in, n_ff, cap, x, h, err)) return false;
    launch_product<true>(s, items, runs, n_in, n_ff, h, out);
    return launched("mxfp4_experts", err);
}

}  // namespace basalt::backend::mx
