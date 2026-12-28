// src/oldgpu/int_block.cuh - products of packed weight rows with a few rows of 16-bit activations, in integers, for the types
// whose weights are entries of a table (row_grid.cuh).
//
// A code is 256 high + low, both signed bytes. The products of 256 values (a span) are summed exactly, whoever adds them, and
// each span's sum is one float step in the order of the row, so a row's result is the same in any call and on any card.
// Reading the weights is row_block.cuh's.
#pragma once

#include "oldgpu/int_rows.hpp"
#include "oldgpu/row_grid.cuh"

namespace basalt::oldgpu::row {

/// Four magnitudes of at least 1, a byte each, negative where the sign has its bit 2 in the selector `signs`.
ROW_FN uint32_t under_sign(uint32_t levels, uint32_t signs) {
    const uint32_t mask = permuted(0u, 0x80808080u, signs | 0x8888u);
    return (levels ^ mask) + (mask & 0x01010101u);
}
/// d * (2 f + 1) for the float forms, 2 f + 1 here.
ROW_FN int odd(uint32_t f) { return static_cast<int>(2 * (f & 15u) + 1); }

/// at(b, grid, g, l, v, f): the values 32 g + 8 l to 32 g + 8 l + 7 of the span at b are v's signed bytes times f, in steps of unit(b).
template <QuantFormat F>
struct IntSpan;

template <QuantFormat F>
struct IntGrid2 {   // GridIq2's entries: levels 8, 25, 43
    ROW_FN static void values(uint32_t e, uint32_t signs, uint32_t (&v)[2]) {
        const uint32_t sel = (e | (e << 14)) & 0x33333333u, s = spread<2>(signs);
        v[0] = under_sign(__byte_perm(0x002B1908u, 0u, sel), s), v[1] = under_sign(__byte_perm(0x002B1908u, 0u, sel >> 16), s >> 16);
    }
    ROW_FN static float unit(const uint8_t* b) { return Packed<F>::unit_of(b); }
};
template <QuantFormat F>
struct IntGrid3 {
    ROW_FN static void values(uint32_t e0, uint32_t e1, uint32_t signs, uint32_t p0, uint32_t p1, uint32_t (&v)[2]) {
        const uint32_t s = spread<2>(signs);
        v[0] = under_sign(__byte_perm(p0, p1, e0), s), v[1] = under_sign(__byte_perm(p0, p1, e1), s >> 16);
    }
    ROW_FN static float unit(const uint8_t* b) { return Packed<F>::unit_of(b); }
};
template <QuantFormat F>
struct IntGrid1 {   // eight times -1, 0 or 1, and one more or less
    ROW_FN static void values(uint32_t e, bool lower, uint32_t (&v)[2]) {
        const uint32_t sel = (e | (e << 14)) & 0x33333333u, levels = lower ? 0x0007FFF7u : 0x000901F9u;
        v[0] = __byte_perm(levels, 0u, sel), v[1] = __byte_perm(levels, 0u, sel >> 16);
    }
    ROW_FN static float unit(const uint8_t* b) { return Packed<F>::unit_of(b) * 0.125f; }
};

template <>
struct IntSpan<QuantFormat::IQ1_S> : IntGrid1<QuantFormat::IQ1_S> {
    ROW_FN static void at(const uint8_t* b, const uint16_t* grid, int s, int l, uint32_t (&v)[2], int& f) {
        const uint32_t h = u16(b + 34 + 2 * s);
        values(grid[b[2 + 4 * s + l] | (turned(h, 8 - 3 * l) & 0x700u)], (h & 0x8000u) != 0, v);
        f = static_cast<int>(2 * ((h >> 12) & 7u) + 1);
    }
};
template <>
struct IntSpan<QuantFormat::IQ1_M> : IntGrid1<QuantFormat::IQ1_M> {
    ROW_FN static void at(const uint8_t* b, const uint16_t* grid, int g, int l, uint32_t (&v)[2], int& f) {
        const uint32_t h = static_cast<uint32_t>(b[32 + 2 * g + (l >> 1)]) >> (4 * (l & 1));
        const uint32_t s = u16(b + 48 + 2 * (g >> 1)) >> (6 * (g & 1) + 3 * (l >> 1));
        values(grid[b[4 * g + l] | ((h & 7u) << 8)], (h & 8u) != 0, v);
        f = static_cast<int>(2 * (s & 7u) + 1);
    }
};
template <>
struct IntSpan<QuantFormat::IQ2_XXS> : IntGrid2<QuantFormat::IQ2_XXS> {
    ROW_FN static void at(const uint8_t* b, const uint16_t* grid, int g, int l, uint32_t (&v)[2], int& f) {
        const uint32_t aux = u32(b + 6 + 8 * g), s = (aux >> (7 * l)) & 127u;
        values(grid[b[2 + 8 * g + l]], s | (__popc(s) << 7), v);
        f = odd(aux >> 28);
    }
};
template <>
struct IntSpan<QuantFormat::IQ2_XS> : IntGrid2<QuantFormat::IQ2_XS> {
    ROW_FN static void at(const uint8_t* b, const uint16_t* grid, int g, int l, uint32_t (&v)[2], int& f) {
        const uint32_t q = u16(b + 2 + 8 * g + 2 * l), s = q >> 9;
        values(grid[q & 511u], s | (__popc(s) << 7), v);
        f = odd(static_cast<uint32_t>(b[66 + g]) >> (4 * (l >> 1)));
    }
};
template <>
struct IntSpan<QuantFormat::IQ2_S> : IntGrid2<QuantFormat::IQ2_S> {
    ROW_FN static void at(const uint8_t* b, const uint16_t* grid, int g, int l, uint32_t (&v)[2], int& f) {
        const uint32_t i = b[2 + 4 * g + l] | ((static_cast<uint32_t>(b[66 + g]) << (8 - 2 * l)) & 0x300u);
        values(grid[i], b[34 + 4 * g + l], v);
        f = odd(static_cast<uint32_t>(b[74 + g]) >> (4 * (l >> 1)));
    }
};
template <>
struct IntSpan<QuantFormat::IQ3_XXS> : IntGrid3<QuantFormat::IQ3_XXS> {
    ROW_FN static void at(const uint8_t* b, const uint16_t* grid, int g, int l, uint32_t (&v)[2], int& f) {
        const uint32_t aux = u32(b + 66 + 4 * g), s = (aux >> (7 * l)) & 127u, q = u16(b + 2 + 8 * g + 2 * l);
        values(grid[q & 255u], grid[q >> 8], s | (__popc(s) << 7), 0x1C140C04u, 0x3E342C24u, v);
        f = odd(aux >> 28);
    }
};
template <>
struct IntSpan<QuantFormat::IQ3_S> : IntGrid3<QuantFormat::IQ3_S> {
    ROW_FN static void at(const uint8_t* b, const uint16_t* grid, int g, int l, uint32_t (&v)[2], int& f) {
        const uint32_t q = u16(b + 2 + 8 * g + 2 * l), high = static_cast<uint32_t>(b[66 + g]) << (8 - 2 * l);
        values(grid[(q & 255u) | (high & 256u)], grid[(q >> 8) | ((high >> 1) & 256u)], b[74 + 4 * g + l], 0x07050301u, 0x0F0D0B09u, v);
        f = odd(static_cast<uint32_t>(b[106 + (g >> 1)]) >> (4 * (g & 1)));
    }
};

/// Block (b, r) of T threads: T / 4 * M weight rows with the V rows of activations from V r on, those past `rows` left out.
template <QuantFormat F, int M, int V, int T>
__global__ void __launch_bounds__(T) int_block_kernel(const uint8_t* __restrict__ w, int64_t row_bytes, int n_out, int n_in, IntCodes x, int rows,
                                                     float* __restrict__ out, int64_t ld_out) {
    using Type = Packed<F>;
    using Span = IntSpan<F>;
    constexpr int kFours = 2 * V * kSpan / 16;   // the window's codes of a span, in 16 bytes
    constexpr int kMine = (kFours + T - 1) / T;
    __shared__ BlockRoom<F, M, T> room;
    __shared__ uint4 held[2][2][V][4][kSpan / 64];   // [span & 1][high, low][row][thread][]
    room.fill();
    const int first = (blockIdx.x * (T / 32) + (threadIdx.x >> 5)) * kBlockGroups * M, r0 = blockIdx.y * V;
    const auto at = [=](int i) { return w + min(first + i, n_out - 1) * row_bytes; };
    const int lane = threadIdx.x & 31, l = lane & 3;
    typename Copy<F, M>::Room& mine = room.rows[threadIdx.x >> 5];
    const Copy<F, M> copy(at, lane);
    uint32_t start[M];
#pragma unroll
    for (int m = 0; m < M; ++m) start[m] = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(at(kBlockGroups * m + (lane >> 2))));
    // the next span's weights and codes are on their way while one is summed
    typename Copy<F, M>::Words next;
    uint4 codes[kMine];
    const auto read = [&](int s) {
        copy.load(next, s / kSpan * Type::kBytes, Type::kBytes);
#pragma unroll
        for (int i = 0; i < kMine; ++i) {
            const int j = min(i * T + static_cast<int>(threadIdx.x), kFours - 1), k = j / (kSpan / 16) % V;
            const int8_t* from = j < kFours / 2 ? x.high : x.low;
            codes[i] = reinterpret_cast<const uint4*>(from + static_cast<int64_t>(min(r0 + k, rows - 1)) * n_in + s)[j % (kSpan / 16)];
        }
    };
    float acc[M][V] = {};
    read(0);
    for (int s = 0; s < n_in; s += kSpan) {
        const int off = s / kSpan * Type::kBytes;
        uint4 (&now)[2][V][4][kSpan / 64] = held[s / kSpan & 1];
        copy.store(next, off, lane, mine);
#pragma unroll
        for (int i = 0; i < kMine; ++i)
            if (const int j = i * T + threadIdx.x; j < kFours) (&now[0][0][0][0])[j] = codes[i];
        if (s + kSpan < n_in) read(s + kSpan);
        __syncthreads();
        const uint8_t* b[M];
        int high[M][V] = {}, low[M][V] = {};
#pragma unroll
        for (int m = 0; m < M; ++m) b[m] = reinterpret_cast<const uint8_t*>(mine[kBlockGroups * m + (lane >> 2)]) + Copy<F, M>::begin(start[m] + off);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint32_t v[M][2];
            int f[M];
#pragma unroll
            for (int m = 0; m < M; ++m) Span::at(b[m], room.table, g, l, v[m], f[m]);
#pragma unroll
            for (int k = 0; k < V; ++k) {
                const int *h = reinterpret_cast<const int*>(now[0][k][l]) + 2 * g, *o = reinterpret_cast<const int*>(now[1][k][l]) + 2 * g;
                const int h0 = h[0], h1 = h[1], o0 = o[0], o1 = o[1];
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const int v0 = static_cast<int>(v[m][0]), v1 = static_cast<int>(v[m][1]);
                    high[m][k] += f[m] * __dp4a(v1, h1, __dp4a(v0, h0, 0)), low[m][k] += f[m] * __dp4a(v1, o1, __dp4a(v0, o0, 0));
                }
            }
        }
#pragma unroll
        for (int k = 0; k < V; ++k) {
            const float scale = x.scales[static_cast<int64_t>(min(r0 + k, rows - 1)) * (n_in / kSpan) + s / kSpan];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const auto whole = [](int c) {   // of the group's four threads
                    c += __shfl_xor_sync(0xFFFFFFFFu, c, 1);
                    return c + __shfl_xor_sync(0xFFFFFFFFu, c, 2);
                };
                const long long sum = 256 * static_cast<long long>(whole(high[m][k])) + whole(low[m][k]);
                acc[m][k] = fmaf(scale, Span::unit(b[m]) * static_cast<float>(sum), acc[m][k]);
            }
        }
        __syncwarp();   // the weights are read before the next are stored
    }
    if (l != 0) return;
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int k = 0; k < V; ++k)
            if (const int o = first + kBlockGroups * m + (lane >> 2); o < n_out && r0 + k < rows) out[static_cast<int64_t>(r0 + k) * ld_out + o] = acc[m][k];
}

// ---- a window's rows on the int8 tensor cores -----------------------------------------------------------------------------
//
// The same sums as int_block_kernel, so the same bits: a group of 32 values is one product of 16 rows of codes (the A
// operand, read from shared memory, where the window's codes of a span are staged once) with 8 weight rows (the B operand,
// which a thread decodes straight into its two registers: a weight never passes shared memory). Rows after the first cost a
// product's time, not a decode's. The shape (activations staged once, weights decoded into registers, 16 rows a product) is
// that of Strata's 16-row tiles for sm_86 (Niko1221/Strata #10799, MIT) and of Basalt's window_gemm; the arithmetic and the
// code are this file's.

/// Whether a type's integer factor changes within a group of 32 values (it then holds for 16: the threads l < 2 and l >= 2).
template <QuantFormat F>
inline constexpr bool kFactorOf16 = F == QuantFormat::IQ1_M || F == QuantFormat::IQ2_XS || F == QuantFormat::IQ2_S;

/// c[row][col] = the sum over 32 bytes of a[row][] b[][col]: rows g and g + 8 of 16, columns 2 l and 2 l + 1 of 8, on thread 4 g + l.
/// a: the thread's bytes 4 l to 4 l + 3 of rows g (a[0]) and g + 8 (a[1]), and 16 further (a[2], a[3]); b: of column g, likewise.
ROW_FN void mma_bytes(int (&c)[4], const int (&a)[4], const int (&b)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(c[0]), "+r"(c[1]) : "r"(a[2]), "r"(b[1]));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(c[2]), "+r"(c[3]) : "r"(a[1]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};" : "+r"(c[2]), "+r"(c[3]) : "r"(a[3]), "r"(b[1]));
#endif
}

inline constexpr int kTileRows = 16;   ///< rows of activations a product takes

/// Block (b, r) of T threads: T / 4 weight rows with the 16 rows of activations from 16 r on, those past `rows` left out.
template <QuantFormat F, int T>
__global__ void __launch_bounds__(T) int_tile_kernel(const uint8_t* __restrict__ w, int64_t row_bytes, int n_out, int n_in, IntCodes x, int rows,
                                                    float* __restrict__ out, int64_t ld_out) {
    using Type = Packed<F>;
    using Span = IntSpan<F>;
    constexpr int V = kTileRows, M = 1;
    constexpr int kRow = kSpan / 16;             // a row's codes of a span, in 16 bytes
    constexpr int kFours = 2 * V * kRow;         // the window's, both planes
    constexpr int kMine = (kFours + T - 1) / T;
    __shared__ BlockRoom<F, M, T> room;
    __shared__ uint4 held[2][V][2][4][kSpan / 64];   // [span & 1][row][high, low][thread][]
    room.fill();
    const int first = (blockIdx.x * (T / 32) + (threadIdx.x >> 5)) * kBlockGroups, r0 = blockIdx.y * V;
    const auto at = [=](int i) { return w + min(first + i, n_out - 1) * row_bytes; };
    const int lane = threadIdx.x & 31, l = lane & 3, g4 = lane >> 2;
    typename Copy<F, M>::Room& mine = room.rows[threadIdx.x >> 5];
    const Copy<F, M> copy(at, lane);
    const uint32_t start = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(at(g4)));
    typename Copy<F, M>::Words next;
    uint4 codes[kMine];
    const auto read = [&](int s) {
        copy.load(next, s / kSpan * Type::kBytes, Type::kBytes);
#pragma unroll
        for (int i = 0; i < kMine; ++i) {   // 16 bytes j: row j / (2 kRow), plane j / kRow % 2; a row past the last is the last again
            const int j = min(i * T + static_cast<int>(threadIdx.x), kFours - 1);
            const int8_t* from = j / kRow & 1 ? x.low : x.high;
            codes[i] = reinterpret_cast<const uint4*>(from + static_cast<int64_t>(min(r0 + j / (2 * kRow), rows - 1)) * n_in + s)[j % kRow];
        }
    };
    const int64_t scales0 = static_cast<int64_t>(min(r0 + g4, rows - 1)) * (n_in / kSpan), scales1 = static_cast<int64_t>(min(r0 + g4 + 8, rows - 1)) * (n_in / kSpan);
    float acc[4] = {};   // rows g4 and g4 + 8 of the window, weight rows 2 l and 2 l + 1 of the warp: [2 row + column]
    read(0);
    for (int s = 0; s < n_in; s += kSpan) {
        const int off = s / kSpan * Type::kBytes;
        uint4 (&now)[V][2][4][kSpan / 64] = held[s / kSpan & 1];
        copy.store(next, off, lane, mine);
#pragma unroll
        for (int i = 0; i < kMine; ++i)
            if (const int j = i * T + static_cast<int>(threadIdx.x); j < kFours) (&now[0][0][0][0])[j] = codes[i];
        if (s + kSpan < n_in) read(s + kSpan);
        __syncthreads();
        const uint8_t* b = reinterpret_cast<const uint8_t*>(mine[g4]) + Copy<F, M>::begin(start + off);
        int high[4] = {}, low[4] = {};
        const uint4 *h0 = now[g4][0][l], *h1 = now[g4 + 8][0][l], *o0 = now[g4][1][l], *o1 = now[g4 + 8][1][l];
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {   // two groups' codes in one read of 16 bytes
            const uint4 wh0 = h0[pair], wh1 = h1[pair], wo0 = o0[pair], wo1 = o1[pair];
#pragma unroll
            for (int half_pair = 0; half_pair < 2; ++half_pair) {
                const int g = 2 * pair + half_pair;
                uint32_t v[2];
                int f;
                Span::at(b, room.table, g, l, v, f);
                const int ah[4] = {static_cast<int>(half_pair ? wh0.z : wh0.x), static_cast<int>(half_pair ? wh1.z : wh1.x), static_cast<int>(half_pair ? wh0.w : wh0.y),
                                   static_cast<int>(half_pair ? wh1.w : wh1.y)};
                const int al[4] = {static_cast<int>(half_pair ? wo0.z : wo0.x), static_cast<int>(half_pair ? wo1.z : wo1.x), static_cast<int>(half_pair ? wo0.w : wo0.y),
                                   static_cast<int>(half_pair ? wo1.w : wo1.y)};
#pragma unroll
                for (int half = 0; half < (kFactorOf16<F> ? 2 : 1); ++half) {
                    const bool in = !kFactorOf16<F> || (l >> 1) == half;
                    const int bw[2] = {in ? static_cast<int>(v[0]) : 0, in ? static_cast<int>(v[1]) : 0};
                    // the factors of the weight rows 2 l and 2 l + 1, which their own threads hold
                    const int f0 = __shfl_sync(0xFFFFFFFFu, f, 8 * l + 2 * half), f1 = __shfl_sync(0xFFFFFFFFu, f, 8 * l + 4 + 2 * half);
                    int ch[4] = {}, cl[4] = {};
                    mma_bytes(ch, ah, bw);
                    mma_bytes(cl, al, bw);
                    high[0] += f0 * ch[0], high[1] += f1 * ch[1], high[2] += f0 * ch[2], high[3] += f1 * ch[3];
                    low[0] += f0 * cl[0], low[1] += f1 * cl[1], low[2] += f0 * cl[2], low[3] += f1 * cl[3];
                }
            }
        }
        const float unit = Span::unit(b), u0 = __shfl_sync(0xFFFFFFFFu, unit, 8 * l), u1 = __shfl_sync(0xFFFFFFFFu, unit, 8 * l + 4);
        const float s0 = x.scales[scales0 + s / kSpan], s1 = x.scales[scales1 + s / kSpan];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const long long sum = 256 * static_cast<long long>(high[i]) + low[i];
            acc[i] = fmaf(i < 2 ? s0 : s1, (i & 1 ? u1 : u0) * static_cast<float>(sum), acc[i]);
        }
        __syncwarp();   // the weights are read before the next are stored
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (const int o = first + 2 * l + (i & 1), r = r0 + g4 + (i < 2 ? 0 : 8); o < n_out && r < rows) out[static_cast<int64_t>(r) * ld_out + o] = acc[i];
}

}  // namespace basalt::oldgpu::row
