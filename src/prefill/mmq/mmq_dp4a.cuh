// The MMQ tile products on byte dot products (dp4a), for cards without int8 tensor cores.
//
// The integer sums, and the order in which their scaled values are added, are those of the tensor-core dots in
// mmq_vec_dot.cuh, so both give the same bits.  A warp takes 32 rows of x and J/2 rows of y; a thread takes every eighth
// of the one and every fourth of the other.  Equal steps of k in eight rows of x, or in four of y, lie in different
// shared memory banks.
#pragma once

#include "mmq_common.cuh"

namespace mmq_dp4a {

// A sum that starts here is, read as a float, kFloatZero plus its value (below 2^22 either way): no conversion is needed.
constexpr int   kIntZero   = 0x4B400000;
constexpr float kFloatZero = 12582912.0f;

template <ggml_type type, int J, bool fallback>
struct place {
    static_assert(ggml_cuda_mmq_get_nthreads(type, J, fallback) == 256 && ggml_cuda_mmq_get_I(type, J, fallback) == 128, "bad tile");
    static constexpr int NX = 4;       // x rows a thread
    static constexpr int NY = J / 8;   // y rows a thread
    static constexpr int stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    static __device__ __forceinline__ int x_row(int u) { return (threadIdx.y / 2) * 32 + u * 8 + (threadIdx.x & 7); }
    static __device__ __forceinline__ int y_row(int v) { return (threadIdx.y % 2) * (J / 2) + v * 4 + (threadIdx.x >> 3); }
};

// Adds the dots of W words of K from x_at[u] and y_at[v] on.
template <int W, int NX, int NY>
static __device__ __forceinline__ void add_dots(int (&c)[NY][NX], const int * const (&x_at)[NX], const int * const (&y_at)[NY], const int kx, const int ky) {
#pragma unroll
    for (int k = 0; k < W; k += 2) {
        int2 a[NX], b[NY];
#pragma unroll
        for (int u = 0; u < NX; ++u) a[u] = *(const int2 *) (x_at[u] + kx + k);
#pragma unroll
        for (int v = 0; v < NY; ++v) b[v] = *(const int2 *) (y_at[v] + ky + k);
#pragma unroll
        for (int v = 0; v < NY; ++v)
#pragma unroll
            for (int u = 0; u < NX; ++u) c[v][u] = ggml_cuda_dp4a(a[u].y, b[v].y, ggml_cuda_dp4a(a[u].x, b[v].x, c[v][u]));
    }
}

// The dots as floats.
template <int W, int NX, int NY>
static __device__ __forceinline__ void dots(float (&out)[NY][NX], const int * const (&x_at)[NX], const int * const (&y_at)[NY], const int kx, const int ky) {
    int c[NY][NX];
#pragma unroll
    for (int v = 0; v < NY; ++v)
#pragma unroll
        for (int u = 0; u < NX; ++u) c[v][u] = kIntZero;
    add_dots<W>(c, x_at, y_at, kx, ky);
#pragma unroll
    for (int v = 0; v < NY; ++v)
#pragma unroll
        for (int u = 0; u < NX; ++u) out[v][u] = __int_as_float(c[v][u]) - kFloatZero;
}

// sm_60 has no byte dot products but multiplies 16 bits by 16 in one instruction. So a tile keeps 16-bit codes whole there, two
// to a word: of four codes, 0 and 1 where the others hold the high halves, 2 and 3 where they hold the low ones.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
constexpr bool kWholeCodes = true;
#else
constexpr bool kWholeCodes = false;
#endif

static __device__ __forceinline__ int code16(const int high, const int low, const int i) {
    return 256 * (int8_t) (high >> (8 * i)) + (int8_t) (low >> (8 * i));
}
static __device__ __forceinline__ int whole_codes(const int high, const int low, const int first) {
    return (code16(high, low, first) & 0xffff) | (code16(high, low, first + 1) << 16);
}

// add_dots with whole codes, whose halves are at y_at and low_at: a word of K at a time, unpacked once for all sums.
template <int W, int NX, int NY>
static __device__ __forceinline__ void add_whole_dots(int (&c)[NY][NX], const int * const (&x_at)[NX], const int * const (&y_at)[NY],
                                                      const int * const (&low_at)[NY], const int kx, const int ky) {
#pragma unroll 1
    for (int k = 0; k < W; ++k) {
        int a[4][NX], b[2][NY];
#pragma unroll
        for (int u = 0; u < NX; ++u) {
            const int w = x_at[u][kx + k];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i][u] = (int8_t) (w >> (8 * i));
        }
#pragma unroll
        for (int v = 0; v < NY; ++v) b[0][v] = y_at[v][ky + k], b[1][v] = low_at[v][ky + k];
#pragma unroll
        for (int v = 0; v < NY; ++v)
#pragma unroll
            for (int u = 0; u < NX; ++u)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    c[v][u] += (int16_t) a[2 * h][u] * (int16_t) b[h][v];
                    c[v][u] += (int16_t) a[2 * h + 1][u] * (int16_t) (b[h][v] >> 16);
                }
    }
}

// The same for 16-bit codes, 256 times their high halves plus the low ones, in one sum (below 2^28): the low halves' dots
// go on from the high halves', so that a thread holds one set of sums.
template <int W, int NX, int NY>
static __device__ __forceinline__ void dots(float (&out)[NY][NX], const int * const (&x_at)[NX], const int * const (&y_at)[NY],
                                            const int * const (&low_at)[NY], const bool wide, const int kx, const int ky) {
    if (!wide) return dots<W>(out, x_at, y_at, kx, ky);
    int c[NY][NX] = {};
    if constexpr (kWholeCodes) {
        add_whole_dots<W>(c, x_at, y_at, low_at, kx, ky);
    } else {
        add_dots<W>(c, x_at, y_at, kx, ky);
#pragma unroll
        for (int v = 0; v < NY; ++v)
#pragma unroll
            for (int u = 0; u < NX; ++u) c[v][u] *= 256;
        add_dots<W>(c, x_at, low_at, kx, ky);
    }
#pragma unroll
    for (int v = 0; v < NY; ++v)
#pragma unroll
        for (int u = 0; u < NX; ++u) out[v][u] = (float) c[v][u];
}

template <ggml_type type, int J, bool fallback>
static __device__ __forceinline__ void vec_dot(
        const int * __restrict__ x, const int * __restrict__ y, const int * __restrict__ y_low, float * __restrict__ sum, const int k00) {
    using P = place<type, J, fallback>;
    constexpr int NX = P::NX, NY = P::NY;
    constexpr ggml_cuda_mmq_sram_layout layout = ggml_cuda_mmq_get_sram_layout(type, J, fallback);
    constexpr bool minimum = layout == GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1 || type == GGML_TYPE_IQ1_S;

    const int * x_at[NX], * scale_at[NX], * y_at[NY], * low_at[NY];
#pragma unroll
    for (int u = 0; u < NX; ++u) {
        x_at[u] = x + P::x_row(u) * P::stride + k00;
        scale_at[u] = x + P::x_row(u) * P::stride + 2 * MMQ_TILE_NE_K;
    }
#pragma unroll
    for (int v = 0; v < NY; ++v) {
        y_at[v] = y + P::y_row(v) * MMQ_TILE_Y_K;
        low_at[v] = y_low ? y_low + P::y_row(v) * MMQ_TILE_Y_K : nullptr;
    }

// not unrolled: these cards' instruction cache holds one such step, not the tile's eight
#pragma unroll 1
    for (int k = 0; k < MMQ_TILE_NE_K; k += 8) {
        if constexpr (minimum) {   // a scale and a minimum per 32 values
            float c[NY][NX];
            float2 dx[NX];
            dots<8>(c, x_at, y_at, low_at, y_low != nullptr, k, 4 + k);
#pragma unroll
            for (int u = 0; u < NX; ++u) dx[u] = __half22float2(((const half2 *) scale_at[u])[(k00 + k) / 8]);
#pragma unroll
            for (int v = 0; v < NY; ++v) {
                float2 dy = __half22float2(((const half2 *) y_at[v])[k / 8]);
                if (y_low) {
                    dy.x *= 1.0f / 256.0f;
                    dy.y += __high2float(((const half2 *) low_at[v])[k / 8]);
                }
#pragma unroll
                for (int u = 0; u < NX; ++u) {
                    sum[v * NX + u] = __fmaf_rn(dx[u].x * dy.x, c[v][u], sum[v * NX + u]);
                    sum[v * NX + u] = __fmaf_rn(dx[u].y, dy.y, sum[v * NX + u]);
                }
            }
        } else if constexpr (layout == GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0) {   // a scale per 32 values
            float c[NY][NX], dx[NX];
            dots<8>(c, x_at, y_at, low_at, y_low != nullptr, k, 4 + k);
#pragma unroll
            for (int u = 0; u < NX; ++u) dx[u] = ((const float *) scale_at[u])[(k00 + k) / 8];
#pragma unroll
            for (int v = 0; v < NY; ++v) {
                const float dy = ((const float *) (y_low ? low_at[v] : y_at[v]))[k / 8];
#pragma unroll
                for (int u = 0; u < NX; ++u) sum[v * NX + u] = __fmaf_rn(c[v][u] * dx[u], dy, sum[v * NX + u]);
            }
        } else if constexpr (layout == GGML_CUDA_MMQ_SRAM_LAYOUT_Q3_K) {   // a scale per 16 values
            float c[2][NY][NX], dx[2][NX];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                dots<4>(c[h], x_at, y_at, low_at, y_low != nullptr, k + 4 * h, 4 + k + 4 * h);
#pragma unroll
                for (int u = 0; u < NX; ++u) dx[h][u] = ((const float *) scale_at[u])[(k00 + k) / 4 + h];
            }
#pragma unroll
            for (int v = 0; v < NY; ++v) {
                const float dy = ((const float *) (y_low ? low_at[v] : y_at[v]))[k / 8];
#pragma unroll
                for (int u = 0; u < NX; ++u) sum[v * NX + u] += dy * (c[0][v][u] * dx[0][u] + c[1][v][u] * dx[1][u]);
            }
        } else {   // Q2_K: a scale and a minimum per 16 values, the last minimums' activation sums taken here
            float c[2][NY][NX];
            float2 dx[2][NX];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                dots<4>(c[h], x_at, y_at, k + 4 * h, 4 + k + 4 * h);
#pragma unroll
                for (int u = 0; u < NX; ++u) dx[h][u] = __half22float2(((const half2 *) scale_at[u])[(k00 + k) / 4 + h]);
            }
#pragma unroll
            for (int v = 0; v < NY; ++v) {
                const float2 scales = __half22float2(((const half2 *) y_at[v])[0]);
                float ones[2] = {0.0f, 0.0f};
                if (k >= MMQ_TILE_NE_K * 3 / 4) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        int n = kIntZero;
#pragma unroll
                        for (int w = 0; w < 4; ++w) n = ggml_cuda_dp4a(0x01010101, y_at[v][4 + k + 4 * h + w], n);
                        ones[h] = __int_as_float(n) - kFloatZero;
                    }
                }
#pragma unroll
                for (int u = 0; u < NX; ++u) {
                    float tmp = c[0][v][u] * dx[0][u].x + c[1][v][u] * dx[1][u].x;
                    if (k >= MMQ_TILE_NE_K * 3 / 4) tmp -= ones[0] * dx[0][u].y + ones[1] * dx[1][u].y;
                    sum[v * NX + u] += tmp * (k < MMQ_TILE_NE_K / 2 ? scales.x : scales.y);
                }
            }
        }
    }
    if constexpr (layout == GGML_CUDA_MMQ_SRAM_LAYOUT_Q2_K) {
#pragma unroll
        for (int k = 0; k < MMQ_TILE_NE_K * 3 / 4; k += 8)
#pragma unroll
            for (int v = 0; v < NY; ++v) {
                const float2 sy = __half22float2(((const half2 *) y_at[v])[1 + k / 8]);
#pragma unroll
                for (int u = 0; u < NX; ++u) {
                    const half2 * dm = (const half2 *) scale_at[u] + (k00 + k) / 4;
                    sum[v * NX + u] -= __high2float(dm[0]) * sy.x;
                    sum[v * NX + u] -= __high2float(dm[1]) * sy.y;
                }
            }
    }
}

template <ggml_type type, int J, bool fallback>
static __device__ __forceinline__ void write_back(
        const float * __restrict__ sum, const int * __restrict__ ids_dst, float * __restrict__ dst, const int stride, const int i_max, const int j_max) {
    using P = place<type, J, fallback>;
#pragma unroll
    for (int v = 0; v < P::NY; ++v) {
        const int j = P::y_row(v);
        if (j > j_max) continue;
#pragma unroll
        for (int u = 0; u < P::NX; ++u) {
            const int i = P::x_row(u);
            if (!fallback || i <= i_max) dst[ids_dst[j] * stride + i] = sum[v * P::NX + u];
        }
    }
}

}  // namespace mmq_dp4a
