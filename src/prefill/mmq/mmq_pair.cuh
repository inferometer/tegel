// src/prefill/mmq/mmq_pair.cuh - the gate and up products of a launch's experts and the SwiGLU between them and the down product in one
// kernel: rows of 8-bit codes in, the hidden values' codes out.
//
// The tile is mmq.cuh's: its loaders, its dots, the order of its sums.  Three things are its own.  A tile's 128 weight rows are the gate
// and the up rows of 64 hidden values, eight of the one and eight of the other by turns, so that a thread holds both sums of a value.  Its
// rows of activations are read where they lie in the chunk's codes, not gathered first.  And the products, multiplied, go through shared
// memory into codes for the down matrix: the bytes swiglu_clamped_quantize_exact_mmq_q8_1 writes for them.
//
// The order of the weight rows and the SwiGLU at a tile's end are the idea of Basalt's fused kernel (d9915bbc8; v2_kernel in
// src/models/qwen4exp/prefill/moe_fused_iq_v2.cuh), which Basalt-Ampere (dunkman, MIT, bb67667a2) runs on Ampere cards.
#pragma once

#include "mmq.cuh"
#include "rounding.cuh"

#include <cstdint>
#include <type_traits>

namespace mmq_pair {

// Rows of a tile by i * order: hidden value 8 (i / 16) + i % 8, its gate row, or where bit 3 is set its up row.
struct Order {
    int row, up;   // blocks from a row to the next, and from the gate rows to the up rows
};
__device__ __forceinline__ int operator*(const int i, const Order & o) { return (8 * (i >> 4) + (i & 7)) * o.row + (i & 8 ? o.up : 0); }

constexpr int kValues = 64;    // hidden values of a tile
constexpr int kExperts = 64;   // the most experts of a launch

// Single operations as a file without -use_fast_math has them: these flush nothing.
__device__ __forceinline__ float times(const float a, const float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float fused(const float a, const float b, const float c) { float r; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
__device__ __forceinline__ float over(const float a, const float b) { float r; asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float about(const float a, const float b) { float r; asm("div.approx.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }

// g / (1 + expf(-g)), both as nvcc compiles them without that flag, but for the quotient: div.rn.f32 tests its operands and branches, which
// keeps a thread's 32 of them from overlapping.  The steps here give its result for every g with plain(g), a test over all of them says.
__device__ __forceinline__ float grown(const float g) {   // the divisor
    float t, e;
    asm("cvt.sat.f32.f32 %0, %1;" : "=f"(t) : "f"(fused(-g, __uint_as_float(0x3bbb989du), 0.5f)));
    asm("fma.rm.f32 %0, %1, %2, %3;" : "=f"(t) : "f"(t), "f"(252.0f), "f"(__uint_as_float(0x4b400001u)));   // the power of two in its last bits
    const float whole = t - 12583039.0f;
    const float part = fused(-g, __uint_as_float(0x32a57060u), fused(-g, __uint_as_float(0x3fb8aa3bu), -whole));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(part));
    return fused(e, __uint_as_float(__float_as_uint(t) << 23), 1.0f);
}
__device__ __forceinline__ bool plain(const float g) { return fabsf(g) < 80.0f && fabsf(g) > 1e-20f; }
__device__ __forceinline__ float silu(const float g) {
    const float d = grown(g);
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(d));
    y = fused(fused(-d, y, 1.0f), y, y);
    const float q = times(g, y);
    return fused(fused(-d, q, g), y, q);
}
__device__ __forceinline__ float any_silu(const float g) { return over(g, grown(g)); }

// The code of x, |x| < 2^22: to the next whole number, halves away from zero, as mmq_q8_clamp.
__device__ __forceinline__ uint32_t code(const float x) {
    float t;
    asm("add.rz.f32 %0, %1, %2;" : "=f"(t) : "f"(fabsf(x)), "f"(0.5f));
    asm("add.rm.f32 %0, %1, %2;" : "=f"(t) : "f"(t), "f"(8388608.0f));
    const int sign = __float_as_int(x) >> 31;
    return (uint32_t) (((__float_as_int(t) & 255) ^ sign) - sign);
}

// The largest `most` of a group's lanes: eight of four values each, or 16.
template <mmq_q8_1_ds_layout layout>
__device__ __forceinline__ uint32_t of_group(uint32_t most) {
#pragma unroll
    for (int offset = layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 8 : 4; offset > 0; offset >>= 1) most = max(most, __shfl_xor_sync(0xffffffff, most, offset));
    return most;
}

// Four neighbouring codes of a row, and where a group begins its scale and sum, to their place.  Every lane has to come here; one whose
// row is not `real` stores nothing.
template <mmq_q8_1_ds_layout layout>
__device__ __forceinline__ void store(block_q8_1_mmq & b, const int at, const bool real, const uint32_t codes, const float d, int sum) {
    using basalt::kernels::q8_1_finite;
    if constexpr (layout != MMQ_Q8_1_DS_LAYOUT_D4)
#pragma unroll
        for (int offset = layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 2 : 4; offset > 0; offset >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, offset);
    if (!real) return;
    ((uint32_t *) b.qs)[at / 4] = codes;
    if constexpr (layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        if (at % 16 == 0 && at < 96) b.d2s6[2 + at / 16] = __float2half(q8_1_finite(times(d, (float) sum)));
        if (at % 64 == 0) b.d2s6[at / 64] = __float2half(q8_1_finite(d));
    } else if (at % 32 == 0) {
        if constexpr (layout == MMQ_Q8_1_DS_LAYOUT_DS4) b.ds4[at / 32] = basalt::kernels::q8_1_ds(d, times(d, (float) sum));
        else b.d4[at / 32] = d;
    }
}

// Four neighbouring hidden values of a row to codes, for a group of any values: the steps of swiglu_clamped_quantize_exact_mmq_q8_1.
template <mmq_q8_1_ds_layout layout>
__device__ __forceinline__ void round_any(const float4 & v, block_q8_1_mmq & b, const int at, const bool real) {
    const auto size = [](const float x) {   // fmaxf leaves a NaN out
        const uint32_t m = basalt::kernels::magnitude_bits(x);
        return m > basalt::kernels::kNoNumber ? 0u : m;
    };
    const uint32_t most = of_group<layout>(max(max(size(v.x), size(v.y)), max(size(v.z), size(v.w))));
    float d = 0.0f;
    char4 q = make_char4(0, 0, 0, 0);
    if (most > 0) {
        float d_inv = about(127.0f, __uint_as_float(most));
        d = about(1.0f, d_inv);
        if (layout != MMQ_Q8_1_DS_LAYOUT_D4 && d > basalt::kernels::kHalfMax) d = basalt::kernels::kHalfMax, d_inv = about(1.0f, d);
        q = make_char4(mmq_q8_clamp(times(v.x, d_inv)), mmq_q8_clamp(times(v.y, d_inv)), mmq_q8_clamp(times(v.z, d_inv)), mmq_q8_clamp(times(v.w, d_inv)));
    }
    store<layout>(b, at, real, *(const uint32_t *) &q, d, q.x + q.y + q.z + q.w);
}

// round_any for a group whose largest magnitude is an ordinary number, without its branches; false, and nothing of use stored, for another.
template <mmq_q8_1_ds_layout layout>
__device__ __forceinline__ bool round_plain(const float4 & v, block_q8_1_mmq & b, const int at, const bool real) {
    using basalt::kernels::magnitude_bits;
    const uint32_t most = of_group<layout>(max(max(magnitude_bits(v.x), magnitude_bits(v.y)), max(magnitude_bits(v.z), magnitude_bits(v.w))));
    const float d_inv = about(127.0f, __uint_as_float(most));
    const uint32_t q[4] = {code(times(v.x, d_inv)), code(times(v.y, d_inv)), code(times(v.z, d_inv)), code(times(v.w, d_inv))};
    store<layout>(b, at, real, (q[0] & 255) | (q[1] & 255) << 8 | (q[2] & 255) << 16 | q[3] << 24, about(1.0f, d_inv), (int) (q[0] + q[1] + q[2] + q[3]));
    return most - 0x20000000u < 0x4a000000u - 0x20000000u;   // from 1e-19 to 2 million: the scale stays within FP16
}

// A tile's hidden values h, [J][kValues], to one half of its rows' blocks; row 0's is `out`, the last one an expert has is `last`.
template <mmq_q8_1_ds_layout layout, int J>
static __device__ __forceinline__ void to_codes(const float4 * h, block_q8_1_mmq * out, const int half, const int last) {
    constexpr int fours = kValues / 4;   // a lane takes four values at a time, a warp two rows
    const int thread = threadIdx.y * 32 + threadIdx.x;
    bool odd = false;
#pragma unroll
    for (int i = thread; i < J * fours; i += 256) {
        const int row = i / fours;
        odd |= !round_plain<layout>(h[i], out[row], kValues * half + 4 * (i % fours), row <= last) && row <= last;
    }
    if (!__any_sync(0xffffffff, odd)) return;
#pragma unroll 1
    for (int i = thread; i < J * fours; i += 256) {
        const int row = i / fours;
        round_any<layout>(h[i], out[row], kValues * half + 4 * (i % fours), row <= last);
    }
}

// Four words from global to shared memory: on sm_80 and later without a register, behind the thread's other work.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
constexpr bool kAhead = true;
static __device__ __forceinline__ void copy_four(int4 * to, const int4 * from) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((unsigned) __cvta_generic_to_shared(to)), "l"(from) : "memory");
}
static __device__ __forceinline__ void copies_end() { asm volatile("cp.async.commit_group;" ::: "memory"); }
static __device__ __forceinline__ void copies_wait() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
#else
constexpr bool kAhead = false;
#endif

// What a tile reads.
struct Tile {
    const char * x;             // the expert's gate rows
    Order order;
    int first_x;                // the tile's first block of x
    const int4 * y;             // the chunk's codes, y_rows blocks in a column
    int y_rows;
    const int * ids;            // in shared memory: the rows of y it takes; those past the last one name it again
    int blocks;                 // of a row of x
};

// The sums of a tile of J rows, and at `shared`, where it has its tiles before, [J][kValues] hidden values.
template <ggml_type type, int J>
static __device__ __forceinline__ void run(const Tile & t, int * const shared) {
    constexpr int warp_size = 32, threads = 256, I = 2 * kValues, qk = ggml_cuda_type_traits<type>::qk;
    static_assert(ggml_cuda_mmq_get_nthreads(type, J, false) == threads && ggml_cuda_mmq_get_I(type, J, false) == I && ggml_cuda_mmq_get_K_vram(type, J, false) == 2 * QK8_1_MMQ);
    constexpr ggml_cuda_mmq_load_tiles_t<Order> load_tiles = ggml_cuda_mmq_get_load_tiles<type, J, false, Order>();
    constexpr ggml_cuda_mmq_vec_dot_t vec_dot = ggml_cuda_mmq_get_vec_dot<type, J, false>();
    constexpr int row = MMQ_TILE_Y_K / 4, words = J * row, copies = (words + threads - 1) / threads;   // a block of codes, its scales included, is nine times four words

    int4 * const tile_y = (int4 *) shared;
    int * const tile_x = (int *) (tile_y + (kAhead ? 2 : 1) * words);
    const int thread = threadIdx.y * warp_size + threadIdx.x;
    float sum[J * I / threads] = {0.0f};

    const auto from = [&](const int kb, const int half, const int at) { return t.y + (int64_t) t.y_rows * ((kb * qk / QK8_1_MMQ + half) * row) + t.ids[at / row] * row + at % row; };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const auto copy = [&](const int kb, const int half) {   // each half block of K has a place of its own, filled while the other's dots run
#pragma unroll
        for (int k = 0; k < copies; ++k)
            if (thread + k * threads < words) copy_four(tile_y + half * words + thread + k * threads, from(kb, half, thread + k * threads));
        copies_end();
    };
    copy(0, 0);
#endif
    for (int kb = 0; kb < t.blocks; kb += 2 * QK8_1_MMQ / qk) {
        load_tiles(t.x, tile_x, t.first_x + kb, I - 1, t.order);
#pragma unroll (mmq_on_dp4a ? 1 : 2)
        for (int half = 0; half < 2; ++half) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            copies_wait();
            __syncthreads();
            if (half == 0) copy(kb, 1);
            else if (kb + 2 * QK8_1_MMQ / qk < t.blocks) copy(kb + 2 * QK8_1_MMQ / qk, 0);
            vec_dot(tile_x, (const int *) (tile_y + half * words), nullptr, false, sum, half * MMQ_TILE_NE_K);
            if (half == 1) __syncthreads();
#else
            int4 v[copies];   // every read asked for before the first one is waited for
#pragma unroll
            for (int k = 0; k < copies; ++k)
                if (thread + k * threads < words) v[k] = *from(kb, half, thread + k * threads);
#pragma unroll
            for (int k = 0; k < copies; ++k)
                if (thread + k * threads < words) tile_y[thread + k * threads] = v[k];
            __syncthreads();
            vec_dot(tile_x, (const int *) tile_y, nullptr, false, sum, half * MMQ_TILE_NE_K);
            __syncthreads();
#endif
        }
    }

    float * const h = (float *) shared;   // [J][kValues]
    const auto each = [&](auto && gated) {   // of this thread's sums
        if constexpr (mmq_on_dp4a) {
            using P = mmq_dp4a::place<type, J, false>;
#pragma unroll
            for (int v = 0; v < P::NY; ++v)
#pragma unroll
                for (int u = 0; u < P::NX; u += 2) {
                    const int i = P::x_row(u);
                    h[P::y_row(v) * kValues + 8 * (i >> 4) + (i & 7)] = gated(sum[v * P::NX + u], sum[v * P::NX + u + 1]);
                }
        } else {
            constexpr int ntx = ggml_cuda_mmq_get_rows_per_warp(type, J, false) / 16;   // as in the tensor-core dots, whose tile of sums has the rows g and g + 8
            const int lane = threadIdx.x, value = threadIdx.y / ntx * ntx * 8 + lane / 4;
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += 8 * ntx)
#pragma unroll
                for (int n = 0; n < ntx; ++n)
#pragma unroll
                    for (int l = 0; l < 2; ++l) {
                        const int c = 4 * (j0 / 8 + n) + l;
                        h[(j0 + threadIdx.y % ntx * 8 + lane % 4 * 2 + l) * kValues + value + 8 * n] = gated(sum[c], sum[c + 2]);
                    }
        }
    };
    bool odd = false;
    each([&](const float g, const float u) {
        odd |= !plain(g);
        return times(silu(g), u);
    });
    if (odd) each([&](const float g, const float u) { return times(any_silu(g), u); });
}

struct Args {
    const char * const * w;       // [n]: each expert's gate rows, the up rows behind them
    const void * y;               // y_rows rows of codes
    const int32_t * rows;         // [items]: the row of y each one takes
    const int32_t * bounds;       // [n + 1]
    void * out;                   // the codes of `items` rows of n_ff hidden values
    int n, items, y_rows;
    int w_cols, n_ff, columns;    // columns: the blocks of a row of `out`, with those of zeros behind its last value
    mmq_q8_1_ds_layout layout;    // of the down matrix
};

// The shared memory of a tile, by the card's compute capability.
static constexpr __host__ __device__ size_t shared_bytes(const ggml_type type, const int J, const int cc) {
    return J * sizeof(int) + (cc >= 80 ? 2 : 1) * J * sizeof(block_q8_1_mmq) + ggml_cuda_mmq_get_nbytes_shared_x(ggml_cuda_mmq_get_config(type, J, false));
}
// Whether the architecture being compiled has this tile: before sm_70, where a block has 48 KiB of shared memory, the one of 64 rows, else
// the one of 128, which fits the 64 KiB of an sm_75 card for every type.
static constexpr __device__ bool built(const ggml_type type, const int J) {
    return (J == 128) == (shared_bytes(type, 128, 75) <= mmq_arch_smem);
}

// A grid of n_ff / kValues by items / J + n blocks: expert e's tiles begin at slot e + bounds[e] / J, as in mul_mat_q's compact one.
template <ggml_type type, int J>
__launch_bounds__(256, mmq_blocks_per_sm(type, J, false))
static __global__ void kernel(const Args a) {
    if (!built(type, J)) {
        __trap();
        return;
    }
    const int lane = threadIdx.x, slot = blockIdx.y;
    int before = 0;
#pragma unroll
    for (int first = 0; first < kExperts; first += 32) {
        const int e = first + lane;
        if (first < a.n) before += __popc(__ballot_sync(0xffffffff, e < a.n && slot > e + a.bounds[e + 1] / J));
    }
    if (before == a.n) return;
    const int col = a.bounds[before], n = a.bounds[before + 1] - col, first = J * (slot - before - col / J);
    if (first < 0 || first >= n) return;

    extern __shared__ int pair_shared[];
#pragma unroll
    for (int k = 0; k < (J + 255) / 256; ++k) {
        const int j = threadIdx.y * 32 + lane + 256 * k;
        if (j < J) pair_shared[j] = a.rows[col + min(first + j, n - 1)];
    }
    const int blocks = a.w_cols / ggml_cuda_type_traits<type>::qk, it = blockIdx.x, thread = threadIdx.y * 32 + lane, last = n - first - 1;
    Tile t;
    t.x = a.w[before];
#if defined(__CUDA_ARCH__)
    __builtin_assume(__isGlobal(t.x));
#endif
    t.order = {blocks, a.n_ff * blocks};
    t.first_x = it * kValues * blocks;
    t.y = (const int4 *) a.y, t.y_rows = a.y_rows, t.ids = pair_shared, t.blocks = blocks;
    __syncthreads();
    int * const tiles = pair_shared + J;
    const int half = it % 2;
    block_q8_1_mmq * const out = (block_q8_1_mmq *) a.out + (int64_t) (it / 2) * a.items + col + first;
    const auto tile = [&](auto rows) {
        constexpr int W = decltype(rows)::value;
        run<type, W>(t, tiles);
        __syncthreads();
        const float4 * const h = (const float4 *) tiles;
        switch (a.layout) {
            case MMQ_Q8_1_DS_LAYOUT_D4:   to_codes<MMQ_Q8_1_DS_LAYOUT_D4, W>(h, out, half, last); break;
            case MMQ_Q8_1_DS_LAYOUT_DS4:  to_codes<MMQ_Q8_1_DS_LAYOUT_DS4, W>(h, out, half, last); break;
            case MMQ_Q8_1_DS_LAYOUT_D2S6: to_codes<MMQ_Q8_1_DS_LAYOUT_D2S6, W>(h, out, half, last); break;
        }
    };
    // the last rows of an expert seldom fill a tile
    if (last < 32) tile(std::integral_constant<int, 32>{});
    else if (J == 64 || last < 64) tile(std::integral_constant<int, 64>{});
    else tile(std::integral_constant<int, J>{});

    if ((it + 1) * kValues < a.n_ff) return;
    // the down product reads whole steps of values: zeros behind the last one
    for (int c = 1; c < a.columns - it / 2; ++c)
        for (int w = thread; w < min(J, last + 1) * 9; w += 256) ((int4 *) (out + (int64_t) c * a.items))[w] = make_int4(0, 0, 0, 0);
}

// f(J) for the widest tile that fits the current card, its limit raised; false where none does.
template <ggml_type type, typename F>
static bool with_tile(F && f) {
    const ggml_cuda_device_info::cuda_device_info & card = ggml_cuda_info().devices[ggml_cuda_get_device()];
    const auto with = [&](auto rows) {
        constexpr int J = decltype(rows)::value;
        const size_t bytes = shared_bytes(type, J, card.cc);
        if (bytes > card.smpbo) return false;
        CUDA_SET_SHARED_MEMORY_LIMIT((kernel<type, J>), bytes);
        f(rows, bytes);
        return true;
    };
    return with(std::integral_constant<int, 128>{}) || with(std::integral_constant<int, 64>{});
}

}  // namespace mmq_pair

template <ggml_type type, bool dots>
bool mmq_pair_run(const mmq_pair::Args & a, cudaStream_t stream) {
    return mmq_pair::with_tile<type>([&](auto rows, const size_t bytes) {
        constexpr int J = decltype(rows)::value;
        mmq_pair::kernel<type, J><<<dim3(a.n_ff / mmq_pair::kValues, a.items / J + a.n), dim3(32, 8), bytes, stream>>>(a);
    });
}

template <ggml_type type, bool dots>
void mmq_pair_load() {
    mmq_pair::with_tile<type>([&](auto rows, size_t) { ggml_cuda_func_load((const void *) mmq_pair::kernel<type, decltype(rows)::value>); });
}

// explicit instantiations live in instances/
#define MMQ_PAIR_INSTANCES(prefix, type, dots) \
    prefix template bool mmq_pair_run<type, dots>(const mmq_pair::Args & a, cudaStream_t stream); \
    prefix template void mmq_pair_load<type, dots>()
#if defined(MMQ_DOTS)
#define DECL_MMQ_PAIR(type) MMQ_PAIR_INSTANCES(, type, true)
#else
#define DECL_MMQ_PAIR(type) MMQ_PAIR_INSTANCES(, type, false)
#endif
#define MMQ_PAIR_ELSEWHERE(type) MMQ_PAIR_INSTANCES(extern, type, false); MMQ_PAIR_INSTANCES(extern, type, true)

MMQ_PAIR_ELSEWHERE(GGML_TYPE_IQ1_M);
MMQ_PAIR_ELSEWHERE(GGML_TYPE_IQ1_S);
MMQ_PAIR_ELSEWHERE(GGML_TYPE_IQ2_S);
MMQ_PAIR_ELSEWHERE(MMQ_TYPE_IQ2_S_BYTES);
MMQ_PAIR_ELSEWHERE(GGML_TYPE_IQ2_XS);
MMQ_PAIR_ELSEWHERE(MMQ_TYPE_IQ2_XS_BYTES);
MMQ_PAIR_ELSEWHERE(GGML_TYPE_IQ2_XXS);
MMQ_PAIR_ELSEWHERE(GGML_TYPE_IQ3_S);
MMQ_PAIR_ELSEWHERE(GGML_TYPE_IQ3_XXS);
MMQ_PAIR_ELSEWHERE(GGML_TYPE_IQ4_NL);
MMQ_PAIR_ELSEWHERE(GGML_TYPE_IQ4_XS);
MMQ_PAIR_ELSEWHERE(GGML_TYPE_MXFP4);
MMQ_PAIR_ELSEWHERE(GGML_TYPE_Q2_0);
MMQ_PAIR_ELSEWHERE(GGML_TYPE_Q2_K);
MMQ_PAIR_ELSEWHERE(MMQ_TYPE_Q2_K_BYTES);
MMQ_PAIR_ELSEWHERE(GGML_TYPE_Q3_K);
MMQ_PAIR_ELSEWHERE(GGML_TYPE_Q4_0);
MMQ_PAIR_ELSEWHERE(GGML_TYPE_Q4_1);
MMQ_PAIR_ELSEWHERE(GGML_TYPE_Q4_K);
MMQ_PAIR_ELSEWHERE(GGML_TYPE_Q5_0);
MMQ_PAIR_ELSEWHERE(GGML_TYPE_Q5_1);
MMQ_PAIR_ELSEWHERE(GGML_TYPE_Q5_K);
MMQ_PAIR_ELSEWHERE(GGML_TYPE_Q6_K);
MMQ_PAIR_ELSEWHERE(GGML_TYPE_Q8_0);
