// SPDX-License-Identifier: MIT
// The MMQ kernel: quantized weights times q8_1 activations on int8 tensor cores or dp4a, grouped by expert (stream-k work
// partitioning), for the formats Basalt uses.
// llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d (https://github.com/ggml-org/llama.cpp),
// ggml/src/ggml-cuda/mmq.cuh.  Copyright (c) 2023-2026 The ggml authors.  MIT licence: see THIRD_PARTY_LICENSES.
#pragma once

#include "mmq_common.cuh"

#include <climits>
#include <cstdint>
#include <type_traits>
#include "basalt/log.hpp"

#define MMQ_ITER_K             256
#define MMQ_NWARPS               8

// S: how far row i of a tile lies from its first, in blocks, as i * stride: an int, or the order of rows a kernel wants (mmq_pair.cuh).
template <typename S>
using ggml_cuda_mmq_load_tiles_t = void (*)(const char * __restrict__ x, int * x_tile, const int kbx0, const int i_max, const S stride);
typedef void (*ggml_cuda_mmq_vec_dot_t)(const int * __restrict__ x, const int * __restrict__ y, const int * __restrict__ y_low, bool wide, float * __restrict__ sum, const int k00);
typedef void (*ggml_cuda_mmq_write_back_t)(const float * __restrict__ sum, const int32_t * __restrict__ get_rows_to_sorted,
    float * __restrict__ dst, const int stride, const int i_max, const int j_max);

// Layout of the scales and partial sums in a block_q8_1_mmq; D4 is one 32 bit scale per 32 values, DS4 one 16 bit
// scale and one 16 bit partial sum per 32 values (the formats with a per-block minimum need the sums), D2S6 one 16 bit
// scale per 64 values and one 16 bit partial sum per 16 of the first 96 values (Q2_K's minimum per 16 values).
enum mmq_q8_1_ds_layout {
    MMQ_Q8_1_DS_LAYOUT_D4,
    MMQ_Q8_1_DS_LAYOUT_DS4,
    MMQ_Q8_1_DS_LAYOUT_D2S6,
};

static constexpr int QK8_1_MMQ  = 4*QK8_1;

struct block_q8_1_mmq {
    // The y float data is converted to a data layout that can simply be copied to shared memory as a contiguous block.
    // The y float data is first grouped as blocks of 128 values.
    // These blocks are then treated as individual data values and transposed.
    //
    // To avoid shared memory bank conflicts each block is padded with 16 bytes.
    // This padding is also used to store block scales/partial sums.
    // The scales multiplied with the quantized data are equal to the unquantized values.
    // The partial sums are obtained by summing up a subgroup of the contained values (prior to quantization)
    //     and are only needed for performance reasons.
    //
    // The exact data stored depends on the x data type.
    union {
        float d4[4];    // 1 32 bit scale per 32 values, stored as d0,d1,d2,d3
        half2 ds4[4];   // 1 16 bit scale + 1 16 bit partial sum per 32 values, stored as d0,s0,d1,s1,d2,s2,d3,s3
        half  d2s6[8];  // 1 16 bit scale per 64 values + 1 16 bit partial sum per 16 values for the first 96 values,
                        //     stored as d0,d1,s1,s2,s3,s4,s5,s6
    };
    int8_t qs[QK8_1_MMQ];
};

static_assert(sizeof(block_q8_1_mmq) == QK8_1_MMQ + 4*sizeof(half2), "Unexpected block_q8_1_mmq size");
static_assert(sizeof(block_q8_1_mmq) == 4*sizeof(block_q8_1),      "Unexpected block_q8_1_mmq size");

static mmq_q8_1_ds_layout mmq_get_q8_1_ds_layout(const ggml_type type_x) {
    switch (type_x) {
        case GGML_TYPE_Q2_0:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_Q8_0:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_Q4_0:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_Q5_0:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_Q2_K:
            return MMQ_Q8_1_DS_LAYOUT_D2S6;
        case MMQ_TYPE_Q2_K_BYTES:   // the Q8_0 tile has no offsets, so no sums of activations
        case MMQ_TYPE_IQ2_XS_BYTES:
        case MMQ_TYPE_IQ2_S_BYTES:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_IQ1_S:
            return MMQ_Q8_1_DS_LAYOUT_DS4;
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

struct tile_x_sizes {
    int qs;
    int dm;
    int sc;
};

// Decouple shared memory tile sizes from WARP_SIZE to allow for different warp sizes.
// The K dimension of the tiles has either,
// 1*MMQ_TILE_NE_K==32 (always for TILE_Y_K) or 2*MMQ_TILE_NE_K==64 (typically for TILE_X_K),
// 32 bit elements for the quantized data (does not include scales).
// In other words, the size of the quantized data in the K dimension is a multiple of MMQ_TILE_NE_K.
// The final tile size in K direction is padded to avoid shared memory bank conflicts,
// in terms of 32 bit elements that means K % 8 == 4.
#define MMQ_TILE_NE_K 32

// block_q8_1_mmq has (128 8-bit ints == 32 32-bit ints + 4 32-bit scales)
#define MMQ_TILE_Y_K     (MMQ_TILE_NE_K + MMQ_TILE_NE_K / QI8_1)

enum ggml_cuda_mmq_sram_layout {
    GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0,
    GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1,
    GGML_CUDA_MMQ_SRAM_LAYOUT_Q2_K,
    GGML_CUDA_MMQ_SRAM_LAYOUT_Q3_K,
};

static constexpr __host__ __device__ int ggml_cuda_mmq_get_sram_stride(ggml_cuda_mmq_sram_layout sram_layout) {
    switch (sram_layout) {
        case GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0:
            return 2*MMQ_TILE_NE_K + 2*MMQ_TILE_NE_K/QI8_0 + 4;
        case GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1:
            return 2*MMQ_TILE_NE_K + 2*MMQ_TILE_NE_K/QI8_1 + 4;
        case GGML_CUDA_MMQ_SRAM_LAYOUT_Q2_K:
            // a scale and a minimum as a half2 per 16 values: 16 ints a row (llama.cpp keeps 32, of which its loader and
            // dots use these 16). With them a tile's 128 rows take 43,008 bytes and fit a block of 48 KiB (GTX 10, P100).
            return 2*MMQ_TILE_NE_K + MMQ_TILE_NE_K/2       + 4;
        case GGML_CUDA_MMQ_SRAM_LAYOUT_Q3_K:
            return 2*MMQ_TILE_NE_K + MMQ_TILE_NE_K/2       + 4;
        default:
            return -1;
    }
}

static_assert(ggml_cuda_mmq_get_sram_stride(GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0)  % 8 == 4, "Wrong padding.");
static_assert(ggml_cuda_mmq_get_sram_stride(GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1)  % 8 == 4, "Wrong padding.");
static_assert(ggml_cuda_mmq_get_sram_stride(GGML_CUDA_MMQ_SRAM_LAYOUT_Q2_K)  % 8 == 4, "Wrong padding.");
static_assert(ggml_cuda_mmq_get_sram_stride(GGML_CUDA_MMQ_SRAM_LAYOUT_Q3_K)  % 8 == 4, "Wrong padding.");

// Config options for the MMQ kernel.
// Should not affect results, only speed/register pressure/shared memory use.
struct ggml_cuda_mmq_config {
    ggml_type                 type;        // src0->type
    int                       nthreads;    // Number of threads per CUDA block.
    int                       occupancy;   // Targeted occupancy for the MMA kernel.
    int                       I;           // SRAM tile width in src0->ne[1]/dst->ne[0] direction.
    int                       J;           // SRAM tile width in src1->ne[1]/dst->ne[1] direction.
    ggml_cuda_mmq_sram_layout sram_layout; // SRAM tile length in src0->ne[0]/src1->ne[0] direction (physical 32 bit elements).
    int                       K_vram;      // VRAM tile length in src0->ne[0]/src1->ne[0] direction (logical elements).
    bool                      stream_k;    // Whether or not to use stream-k decomposition.
    bool                      fallback;    // Whether a fallback for out-of-bounds check in src0->ne[1] direction is needed.

    constexpr __host__ __device__ ggml_cuda_mmq_config(
            ggml_type type, int nthreads, int occupancy, int I, int J, ggml_cuda_mmq_sram_layout sram_layout, int K_vram, bool stream_k, bool fallback) :
        type(type), nthreads(nthreads), occupancy(occupancy), I(I), J(J), sram_layout(sram_layout), K_vram(K_vram), stream_k(stream_k), fallback(fallback) {}

    constexpr __device__ int rows_per_warp() const {
        return J >= 48 && J % 16 == 0 ? 32 : 16;
    }
};

#define CASE(type_, nthreads_, occupancy_, I_, J_, sram_layout_, K_vram_, stream_k_, fallback_)                                           \
    if (type == (type_) && J == (J_) && fallback == (fallback_)) {                                                                        \
        static_assert((nthreads_) %  32 == 0 && (nthreads_)       <= 512, "bad nthreads");                                                \
        static_assert(                          (occupancy_)      <=   8, "bad occupancy");                                               \
        static_assert((I_)        %  32 == 0,                             "bad I");                                                       \
        static_assert((J_)        %   8 == 0,                             "bad J");                                                       \
        static_assert((K_vram_)   % 256 == 0,                             "bad K_vram");                                                  \
        return ggml_cuda_mmq_config((type_), (nthreads_), (occupancy_), (I_), (J_), (sram_layout_), (K_vram_), (stream_k_), (fallback_)); \
    }                                                                                                                                     \

#include "mmq_config.cuh"

#undef CASE

#define GGML_CUDA_MMQ_ACCESSOR(ret, name, field)                                                   \
    static constexpr __host__ __device__ ret ggml_cuda_mmq_get_##name(ggml_type type, int J, bool fallback) { \
        return ggml_cuda_mmq_get_config(type, J, fallback).field;                                  \
    }

GGML_CUDA_MMQ_ACCESSOR(int, type, type)
GGML_CUDA_MMQ_ACCESSOR(int, nthreads, nthreads)
GGML_CUDA_MMQ_ACCESSOR(int, occupancy, occupancy)
GGML_CUDA_MMQ_ACCESSOR(int, I, I)
GGML_CUDA_MMQ_ACCESSOR(int, J, J)
GGML_CUDA_MMQ_ACCESSOR(ggml_cuda_mmq_sram_layout, sram_layout, sram_layout)
GGML_CUDA_MMQ_ACCESSOR(int, K_vram, K_vram)
GGML_CUDA_MMQ_ACCESSOR(bool, stream_k, stream_k)
GGML_CUDA_MMQ_ACCESSOR(int, fallback, fallback)

#undef GGML_CUDA_MMQ_ACCESSOR

static constexpr __host__ __device__ int ggml_cuda_mmq_get_sram_stride(ggml_type type, int J, bool fallback) {
    return ggml_cuda_mmq_get_sram_stride(ggml_cuda_mmq_get_sram_layout(type, J, fallback));
}

static constexpr __device__ int ggml_cuda_mmq_get_rows_per_warp(ggml_type type, int J, bool fallback) {
    return ggml_cuda_mmq_get_config(type, J, fallback).rows_per_warp();
}

static constexpr __host__ __device__ int ggml_cuda_mmq_get_nbytes_shared_x(const ggml_cuda_mmq_config & config) {
    return config.I * ggml_cuda_mmq_get_sram_stride(config.sram_layout) * 4;
}

#include "mmq_load_tiles.cuh"
#include "mmq_vec_dot.cuh"
#include "mmq_dp4a.cuh"

// A card without int8 tensor cores takes the dots of mmq_dp4a.cuh: every one before sm_75, two tiles an SM, and an sm_75 one
// that has none (core::device_tensor_cores). For the latter the library mmq_dots compiles the instances again with MMQ_DOTS,
// in modules of their own: no other card loads them. An sm_75 SM has 64 KiB of shared memory, of which a tile's x alone
// takes 39: one tile an SM there, so that a thread has the registers for its sums (128 held them only on the stack).
#if defined(MMQ_DOTS) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750)
static constexpr bool mmq_on_dp4a = true;
#else
static constexpr bool mmq_on_dp4a = false;
#endif
static constexpr __host__ __device__ int mmq_blocks_per_sm(ggml_type type, int J, bool fallback) {
#if defined(MMQ_DOTS)
    return 1;
#else
    return mmq_on_dp4a ? 2 : ggml_cuda_mmq_get_occupancy(type, J, fallback);
#endif
}

// Before sm_70 a block has 48 KiB of shared memory, where 16-bit codes would leave room for the narrowest tiles only: there
// a wide tile takes its rows of y in parts, each against the x it has unpacked once.
static constexpr size_t MMQ_SMEM_BEFORE_VOLTA = 48 * 1024;
static constexpr __host__ __device__ bool mmq_in_parts(const bool wide, const size_t smem) {
    return wide && smem <= MMQ_SMEM_BEFORE_VOLTA;
}
// The rows of y a tile holds at once.
static constexpr __host__ __device__ int mmq_held_rows(const ggml_cuda_mmq_config & config, const bool wide, const size_t smem) {
    if (!mmq_in_parts(wide, smem)) return config.J;
    const size_t x_and_ids = ggml_cuda_mmq_get_nbytes_shared_x(config) + config.J*sizeof(int);
    const int held = x_and_ids + 32 * 2*sizeof(block_q8_1_mmq) <= MMQ_SMEM_BEFORE_VOLTA ? 32 : 16;
    // beyond 64 rows a thread's sums no longer fit its registers
    return config.J > held && config.J % held == 0 && config.J <= 64 ? held : config.J;
}
// The ints of each half of its codes there.
static constexpr __host__ __device__ int mmq_held_ints(const ggml_cuda_mmq_config & config, const bool wide, const size_t smem) {
    const int n = mmq_held_rows(config, wide, smem) * MMQ_TILE_Y_K;
    return mmq_in_parts(wide, smem) ? n : GGML_PAD(n, config.nthreads);
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
static constexpr size_t mmq_arch_smem = MMQ_SMEM_BEFORE_VOLTA;
#else
static constexpr size_t mmq_arch_smem = SIZE_MAX;
#endif

// The tiles mmq_dp4a::q8_wide_tile takes: it holds all rows of y at once (sm_60 keeps 16-bit codes whole instead).
static constexpr __device__ bool mmq_q8_wide(ggml_type type, int J, bool wide) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 700
    return type == GGML_TYPE_Q8_0 && wide && J == 64;
#else
    return false;
#endif
}

template<ggml_type type, int J, bool fallback>
static __device__ __forceinline__ void ggml_cuda_mmq_write_back_mma(
            const float * __restrict__ sum, const int * __restrict__ ids_dst, float * __restrict__ dst,
            const int stride, const int i_max, const int j_max) {

    typedef tile<16,  8, int> tile_C;

    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    const int i0 = (threadIdx.y / ntx) * (ntx*tile_C::I);

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                const int j = j0 + (threadIdx.y % ntx) * tile_C::J + tile_C::get_j(l);

                if (j > j_max) {
                    continue;
                }

                const int i = i0 + n*tile_C::I + tile_C::get_i(l);

                if (fallback && i > i_max) {
                    continue;
                }

                dst[ids_dst[j]*stride + i] = sum[(j0/tile_C::J + n)*tile_C::ne + l];
            }
        }
    }
}

// The functions that load a tile, take dot products over it and write the result back, for one format.
template <typename S>
struct ggml_cuda_mmq_util_funcs {
    ggml_cuda_mmq_load_tiles_t<S> load_tiles;
    ggml_cuda_mmq_vec_dot_t    vec_dot;
    ggml_cuda_mmq_write_back_t write_back;

    constexpr __host__ __device__ ggml_cuda_mmq_util_funcs(
            ggml_cuda_mmq_load_tiles_t<S> load_tiles, ggml_cuda_mmq_vec_dot_t vec_dot, ggml_cuda_mmq_write_back_t write_back) :
        load_tiles(load_tiles), vec_dot(vec_dot), write_back(write_back) {}
};

template <ggml_type type, int J, bool fallback, typename S = int>
static constexpr __device__ ggml_cuda_mmq_util_funcs<S> ggml_cuda_mmq_get_util_funcs() {
    switch (type) {
        case GGML_TYPE_Q2_0:
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_q2_0<type, J, fallback, S>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        case GGML_TYPE_Q8_0:
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_q8_0<type, J, fallback, S>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        case GGML_TYPE_Q4_0:
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_q4_0<type, J, fallback, S>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        case GGML_TYPE_Q4_1:
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_q4_1<type, J, fallback, S>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        case GGML_TYPE_Q5_0:
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_q5_0<type, J, fallback, S>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        case GGML_TYPE_Q5_1:
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_q5_1<type, J, fallback, S>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        case GGML_TYPE_Q2_K:
        case MMQ_TYPE_Q2_K_BYTES:
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_q2_K<type, J, fallback, S>,
                ggml_cuda_mmq_get_sram_layout(type, J, fallback) == GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0
                    ? ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>
                    : ggml_cuda_mmq_vec_dot_q2_K_q8_1_mma<type, J, fallback>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        case GGML_TYPE_Q3_K:    // one scale per 16 values: the Q3_K-layout dot, or the Q8_0 one where the loader multiplied the scales in
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_q3_K<type, J, fallback, S>,
                ggml_cuda_mmq_get_sram_layout(type, J, fallback) == GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0
                    ? ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>
                    : ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma<type, J, fallback>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        case GGML_TYPE_Q4_K:
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_q4_K<type, J, fallback, S>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        case GGML_TYPE_Q5_K:
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_q5_K<type, J, fallback, S>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        case GGML_TYPE_Q6_K:    // one scale per 16 values: the Q3_K-layout dot
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_q6_K<type, J, fallback, S>,
                ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma<type, J, fallback>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        case GGML_TYPE_IQ1_S:
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_iq1_s<type, J, fallback, S>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        case GGML_TYPE_IQ1_M:   // one scale per 16 values: the Q3_K-layout dot
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_iq1_m<type, J, fallback, S>,
                ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma<type, J, fallback>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        case GGML_TYPE_IQ2_XXS:
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_iq2_xxs<type, J, fallback, S>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        case GGML_TYPE_IQ2_XS:
        case MMQ_TYPE_IQ2_XS_BYTES:
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_iq2_xs<type, J, fallback, S>,
                ggml_cuda_mmq_get_sram_layout(type, J, fallback) == GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0
                    ? ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>
                    : ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma<type, J, fallback>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        case GGML_TYPE_IQ2_S:
        case MMQ_TYPE_IQ2_S_BYTES:
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_iq2_s<type, J, fallback, S>,
                ggml_cuda_mmq_get_sram_layout(type, J, fallback) == GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0
                    ? ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>
                    : ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma<type, J, fallback>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        case GGML_TYPE_IQ3_XXS:
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_iq3_xxs<type, J, fallback, S>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        case GGML_TYPE_IQ3_S:
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_iq3_s<type, J, fallback, S>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        case GGML_TYPE_IQ4_XS:
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_iq4_xs<type, J, fallback, S>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        case GGML_TYPE_IQ4_NL:
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_iq4_nl<type, J, fallback, S>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        case GGML_TYPE_MXFP4:   // one float scale per 32 values: the IQ4_NL tile layout and dot
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_mxfp4<type, J, fallback, S>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        case GGML_TYPE_NVFP4:   // one scale per 16 values: the Q3_K-layout dot
            return ggml_cuda_mmq_util_funcs<S>(
                ggml_cuda_mmq_load_tiles_nvfp4<type, J, fallback, S>,
                ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma<type, J, fallback>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback>);
        default:
            return ggml_cuda_mmq_util_funcs<S>(nullptr, nullptr, nullptr);
    }
}

template <ggml_type type, int J, bool fallback, typename S = int>
static constexpr __device__ ggml_cuda_mmq_load_tiles_t<S> ggml_cuda_mmq_get_load_tiles() {
    return ggml_cuda_mmq_get_util_funcs<type, J, fallback, S>().load_tiles;
}

template <ggml_type type, int J, bool fallback>
static constexpr __device__ ggml_cuda_mmq_vec_dot_t ggml_cuda_mmq_get_vec_dot() {
    if constexpr (mmq_on_dp4a) return mmq_dp4a::vec_dot<type, J, fallback>;
    else return ggml_cuda_mmq_get_util_funcs<type, J, fallback>().vec_dot;
}

template <ggml_type type, int J, bool fallback>
static constexpr __device__ ggml_cuda_mmq_write_back_t ggml_cuda_mmq_get_write_back() {
    if constexpr (mmq_on_dp4a) return mmq_dp4a::write_back<type, J, fallback>;
    else return ggml_cuda_mmq_get_util_funcs<type, J, fallback>().write_back;
}

// `fixup`: the tile's sums go whole to this block's slot of the fixup buffer, not to dst.
// y and dst come as a base and the tile's offset: these kernels use every register a thread can have, and a 64-bit
// sum formed before the K loop is one more value held through it.  The offset into y is an int with the K step's
// added (y holds fewer than 2^31 ints, 8 GiB of activations a launch).
// `wide`: the activation codes have 16 bits, their high halves at y and the low ones at y_low, in y's layout.
template <ggml_type type, int J, bool fallback, bool wide>
static __device__ __forceinline__ void mul_mat_q_process_tile(
        const char * __restrict__ x, const int offset_x, const int * __restrict__ y, const int * __restrict__ y_low, const int offset_y,
        const int * __restrict__ ids_dst, float * __restrict__ dst, const int offset_dst, float * __restrict__ tmp_fixup,
        const int stride_row_x, const int ncols_y, const int stride_col_dst,
        const int tile_x_max_i, const int tile_y_max_j, const int kb0_start, const int kb0_stop, const bool fixup) {

    constexpr int              warp_size  = ggml_cuda_get_physical_warp_size();
    constexpr int              nwarps     = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int              qk         = ggml_cuda_type_traits<type>::qk;
    constexpr int              I          = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback);
    constexpr int              held       = mmq_held_rows(config, wide, mmq_arch_smem);
    constexpr ggml_cuda_mmq_load_tiles_t<int> load_tiles = ggml_cuda_mmq_get_load_tiles<type, J, fallback>();
    constexpr ggml_cuda_mmq_vec_dot_t    vec_dot    = ggml_cuda_mmq_get_vec_dot<type, held, fallback>();
    constexpr ggml_cuda_mmq_write_back_t write_back = ggml_cuda_mmq_get_write_back<type, held, fallback>();

    extern __shared__ int data_mul_mat_q[];
    int * tile_y = data_mul_mat_q + J;
    if constexpr (mmq_q8_wide(type, J, wide)) {   // no old-GPU build splits a tile: no fixup
        float sum[J*I / (nwarps*warp_size)] = {0.0f};
        mmq_dp4a::q8_wide_tile<J, fallback>((const block_q8_0 *) x + offset_x, stride_row_x, y + offset_y, y_low + offset_y,
                                            ncols_y * (int) (sizeof(block_q8_1_mmq) / sizeof(int)), tile_y, sum, tile_x_max_i, kb0_start, kb0_stop);
        mmq_dp4a::write_back<type, J, fallback>(sum, ids_dst, dst + offset_dst, stride_col_dst, tile_x_max_i, tile_y_max_j);
        return;
    }

    constexpr int ny = mmq_held_ints(config, wide, mmq_arch_smem);
    int * tile_x = tile_y + (wide ? 2 : 1) * ny;

    constexpr int ne_block = QK8_1_MMQ;

    constexpr int ITER_K          = ggml_cuda_mmq_get_K_vram(type, J, fallback);
    constexpr int blocks_per_iter = ITER_K / qk;

    constexpr int nsum = held*I / (nwarps*warp_size);   // of a thread, for the rows held
    float sum[J/held * nsum] = {0.0f};

    constexpr int sz = sizeof(block_q8_1_mmq) / sizeof(int);

    for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {
        load_tiles(x, tile_x, offset_x + kb0, tile_x_max_i, stride_row_x);

#pragma unroll (mmq_on_dp4a ? 1 : 2)
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int part = 0; part < J/held; ++part) {
#pragma unroll
                for (int set = 0; set < (wide ? 2 : 1); ++set) {
                    const int * by0 = (set == 0 ? y : y_low) + (offset_y + part * held*MMQ_TILE_Y_K + ncols_y * ((kb0 * qk / ne_block) * sz + half * sz));
#pragma unroll
                    for (int l0 = 0; l0 < held * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                        int l = l0 + threadIdx.y*warp_size + threadIdx.x;

                        if (l0 + nwarps*warp_size > ny && l >= ny) {
                            break;
                        }

                        tile_y[set*ny + l] = by0[l];
                        if constexpr (wide && mmq_dp4a::kWholeCodes) {
                            // a row's first words are its scales
                            if (set == 1 && l % MMQ_TILE_Y_K >= MMQ_TILE_Y_K - MMQ_TILE_NE_K) {
                                const int high = tile_y[l], low = by0[l];
                                tile_y[l]      = mmq_dp4a::whole_codes(high, low, 0);
                                tile_y[ny + l] = mmq_dp4a::whole_codes(high, low, 2);
                            }
                        }
                    }
                }

                __syncthreads();

                vec_dot(tile_x, tile_y, tile_y + ny, wide, sum + part * nsum, half * MMQ_TILE_NE_K);

                __syncthreads();
            }
        }
    }

#pragma unroll
    for (int part = 0; part < J/held; ++part) {
        write_back(sum + part * nsum, ids_dst + part * held, fixup ? tmp_fixup + blockIdx.x*(J*I) : dst + offset_dst,
                   fixup ? I : stride_col_dst, fixup ? I : tile_x_max_i, (fixup ? J : tile_y_max_j) - part * held);
    }
}

static constexpr __host__ __device__ size_t mmq_get_nbytes_shared(const ggml_cuda_mmq_config & config, const bool wide, const size_t smem) {
    const size_t nbs_ids = config.J*sizeof(int);
    const size_t nbs_x = ggml_cuda_mmq_get_nbytes_shared_x(config);
    return nbs_ids + nbs_x + (wide ? 2 : 1) * mmq_held_ints(config, wide, smem)*sizeof(int);
}

// Whether the kernel exists for the arch being compiled: a tile has a configuration, and before sm_70 a block has 48 KiB
// of shared memory.
static constexpr __device__ bool mmq_tile_built(ggml_type type, int J, bool fallback, bool wide) {
    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback);
    return config.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(config, wide, mmq_arch_smem) <= mmq_arch_smem;
}

// The rows of the narrowest tile that a kernel with J rows of activations a tile runs in place of its own for an expert's last rows, which
// seldom fill one; J where it runs only its own.  An sm_75 card loses more in full tiles than the 32 rows bring.
static constexpr __device__ int mmq_least_rows(const int J, const bool has_x_ptrs) {
#if defined(BASALT_TEGEL_OLDGPU) && defined(__CUDA_ARCH__)
    return has_x_ptrs && J == 128 && !mmq_on_dp4a ? (__CUDA_ARCH__ >= 800 ? 32 : 64) : J;
#else
    return J;
#endif
}

// The compact grid of a launch over n experts: expert e's tiles begin at slot e + floor(bounds[e]/J). The expert of a slot, n for one behind
// the last; the lanes of a warp look at an expert each, of 32 at a time.
constexpr int MMQ_COMPACT_EXPERTS = 256;
template <int J>
static __device__ __forceinline__ int mmq_expert_of_slot(const int slot, const int32_t * __restrict__ bounds, const int n) {
    int before = 0;
#pragma unroll 1
    for (int first = 0; first < n; first += 32) {
        const int e = first + (int) threadIdx.x;
        const int end = e < n ? bounds[e + 1] : 0;
        before += __popc(__ballot_sync(0xffffffff, e < n && slot > e + end / J));
    }
    return before;
}

// The mul_mat_q kernel implements "stream-k" work partitioning as described in https://arxiv.org/abs/2301.03598

// The flat path uses `x` and channel/sample strides. The per-expert path loads a matrix base from `x_ptrs`; that generic
// pointer needs a global-address assertion so the compiler emits LDG instead of serialized generic loads against tile
// stores. The launch specializes the two paths so the flat base keeps its original address space.
static __device__ __forceinline__ const char * mmq_load_x_ptr(const char * __restrict__ x, uint32_t idx) {
    const char * xp = reinterpret_cast<const char * const *>(x)[idx];
#if defined(__CUDA_ARCH__)
    __builtin_assume(__isGlobal(xp));
#endif
    return xp;
}

template <ggml_type type, int J, bool fallback, bool has_x_ptrs, bool wide = false>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(type, J, fallback), mmq_blocks_per_sm(type, J, fallback))
static __global__ void mul_mat_q(
        const char * __restrict__ x, const int * __restrict__ y, const int * __restrict__ y_low, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, float * __restrict__ dst, float * __restrict__ tmp_fixup,
        const uint3 blocks_per_ne00, const int nrows_x, const int ncols_dst, const int stride_row_x, const int ncols_y, const int stride_col_dst,
        const uint3 channel_ratio, const uint3 nchannels_y, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const uint3 nsamples_y, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const uint3 ntx) {

    // Skip unused template specializations for faster compilation:
    if (!mmq_tile_built(type, J, fallback, wide)) {
        __trap();
        return;
    }

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int qk        = ggml_cuda_type_traits<type>::qk;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback);

    const uint32_t nty = (nrows_x + I - 1) / I; // Number of tiles y

    // Initialize the ids for writing back data with just the index.
    // For regular matrix multiplications this is never changed.
    // For MoE the correct indices are loaded from ids_dst.
    extern __shared__ int ids_dst_shared[]; // Stored at beginning of shared memory.
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
        const int j = j0 + threadIdx.y*warp_size + threadIdx.x;

        if (j0 + nwarps*warp_size > J && j >= J) {
            break;
        }

        ids_dst_shared[j] = j;
    }
    __syncthreads();

    if constexpr (!ggml_cuda_mmq_get_stream_k(type, J, fallback)) {
        const uint2 tmp2 = fast_div_modulo(blockIdx.z, nchannels_y);
        const int wt = tmp2.x;
        const int zt = tmp2.y;
        const int jt = blockIdx.y;
        const int it = blockIdx.x;

        // Defaults for regular matrix multiplication:
        int col_low    = 0;
        int col_high   = ncols_dst;
        int col_diff   = ncols_dst;
        int offset_y       = wt*stride_sample_y   + zt*stride_channel_y;
        int offset_dst     = wt*stride_sample_dst + zt*stride_channel_dst + jt*J*stride_col_dst;

        if (ids_dst) {
            col_low  = expert_bounds[zt + 0];
            col_high = expert_bounds[zt + 1];
            col_diff = col_high - col_low;

            offset_y   = 0;
            offset_dst = 0;

            if (jt*J >= col_diff) {
                return;
            }

            // __syncthreads(); // There is no previous tile that could cause a race condition.
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
                const int j = j0 + threadIdx.y*warp_size + threadIdx.x;

                if (j0 + nwarps*warp_size > J && j >= J) {
                    break;
                }

                if (jt*J + j < col_diff) {
                    ids_dst_shared[j] = ids_dst[col_low + jt*J + j];
                }
            }
            __syncthreads();
        }

        offset_y   += (col_low + jt*J)*(sizeof(block_q8_1_mmq)/sizeof(int));
        offset_dst += it*I;

        const int tile_x_max_i = nrows_x  - it*I - 1;
        const int tile_y_max_j = col_diff - jt*J - 1;

        const char * xp = x;
        int offset_x = it*I*stride_row_x;
        if constexpr (has_x_ptrs) {
            xp = mmq_load_x_ptr(x, fastdiv(zt, channel_ratio));
        } else {
            offset_x += fastdiv(wt, sample_ratio)*stride_sample_x + fastdiv(zt, channel_ratio)*stride_channel_x;
        }

        mul_mat_q_process_tile<type, J, fallback, wide>
            (xp, offset_x, y, y_low, offset_y, ids_dst_shared, dst, offset_dst, tmp_fixup,
             stride_row_x, ncols_y, stride_col_dst,
             tile_x_max_i, tile_y_max_j, 0, blocks_per_ne00.z, false);
        return;
    }

    constexpr int ITER_K          = ggml_cuda_mmq_get_K_vram(type, J, fallback);
    constexpr int blocks_per_iter = ITER_K / qk;

    // kbc == k block continuous, current index in continuous ijk space.
    int kbc, kbc_stop;
    if (has_x_ptrs && gridDim.y > 1) {
        // The compact grid owns whole tiles.
        const int slot = blockIdx.y;
        const int n = nchannels_y.z;
        const int expert = mmq_expert_of_slot<J>(slot, expert_bounds, n);
        if (expert == n) return;
        const int first = expert_bounds[expert];
        const int col = slot - expert - first / J;
        if (col < 0 || col * J >= expert_bounds[expert + 1] - first) return;
        // Map back to the ordinary tile number before the stream-k loop.
        const int tile = (blockIdx.x * n + expert) * ntx.z + col;
        kbc = tile * blocks_per_ne00.z;
        kbc_stop = kbc + blocks_per_ne00.z;
    } else {
        kbc      = int64_t(blockIdx.x)    *(nsamples_y.z*nchannels_y.z*ntx.z*nty*blocks_per_ne00.z) / gridDim.x;
        kbc_stop = int64_t(blockIdx.x + 1)*(nsamples_y.z*nchannels_y.z*ntx.z*nty*blocks_per_ne00.z) / gridDim.x;
    }

    kbc      -= fastmodulo(kbc,      blocks_per_ne00) % blocks_per_iter;
    kbc_stop -= fastmodulo(kbc_stop, blocks_per_ne00) % blocks_per_iter;

    // kb0 == k index when doing the matrix multiplication for an output tile.
    int kb0_start = fastmodulo(kbc, blocks_per_ne00);
    int kb0_stop  = min(blocks_per_ne00.z, uint32_t(kb0_start + kbc_stop - kbc));
    // The tiles this block takes to their end go to dst; then at most one it leaves unfinished, whose partial sums go
    // to the fixup buffer (to avoid data races with other blocks).  One pass of the loop a tile, the unfinished one last.
    for (;;) {
        const bool fixup = !(kbc < kbc_stop && kb0_stop == int(blocks_per_ne00.z));
        if (fixup && kbc >= kbc_stop) {
            return;
        }

        int tmp = fastdiv(kbc, blocks_per_ne00);
        uint2 tmp2 = fast_div_modulo(tmp, ntx);
        const int jt = tmp2.y;
        tmp = tmp2.x;
        tmp2 = fast_div_modulo(tmp, nchannels_y);
        const int zt = tmp2.y;
        tmp = tmp2.x;
        tmp2 = fast_div_modulo(tmp, nsamples_y);
        const int wt = tmp2.y;
        const int it = tmp2.x;

        // Defaults for regular matrix multiplication:
        int col_low    = 0;
        int col_high   = ncols_dst;
        int col_diff   = ncols_dst;
        int offset_y       = wt*stride_sample_y   + zt*stride_channel_y;
        int offset_dst     = wt*stride_sample_dst + zt*stride_channel_dst + jt*J*stride_col_dst;

        if (ids_dst) {
            col_low  = expert_bounds[zt + 0];
            col_high = expert_bounds[zt + 1];
            col_diff = col_high - col_low;

            offset_y   = 0;
            offset_dst = 0;

            if (jt*J >= col_diff) {
                if (fixup) {
                    return;
                }

                kbc += blocks_per_ne00.z;
                kbc -= fastmodulo(kbc, blocks_per_ne00);

                kb0_start = 0;
                kb0_stop  = min(blocks_per_ne00.z, uint32_t(kbc_stop - kbc));

                continue;
            }

            __syncthreads();
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
                const int j = j0 + threadIdx.y*warp_size + threadIdx.x;

                if (j0 + nwarps*warp_size > J && j >= J) {
                    break;
                }

                if (fixup) {
                    ids_dst_shared[j] = j; // The memory layout for the fixup buffer is always contiguous, therefore reset ids.
                } else if (jt*J + j < col_diff) {
                    ids_dst_shared[j] = ids_dst[col_low + jt*J + j];
                }
            }
            __syncthreads();
        }

        offset_y += (col_low + jt * J) * (sizeof(block_q8_1_mmq) / sizeof(int));
        offset_dst += it*I;

        const int tile_x_max_i = nrows_x  - it*I - 1;
        const int tile_y_max_j = col_diff - jt*J - 1;

        const char * xp = x;
        int offset_x = it*I*stride_row_x;
        if constexpr (has_x_ptrs) {
            xp = mmq_load_x_ptr(x, fastdiv(zt, channel_ratio));
        } else {
            offset_x += fastdiv(wt, sample_ratio)*stride_sample_x + fastdiv(zt, channel_ratio)*stride_channel_x;
        }

        // The rows of a tile are ids_dst_shared's first: a narrower one takes the last rows of an expert in the same launch.
        const auto process = [&](auto rows) {
            mul_mat_q_process_tile<type, decltype(rows)::value, fallback, wide>
                (xp, offset_x, y, y_low, offset_y, ids_dst_shared, dst, offset_dst, tmp_fixup,
                 stride_row_x, ncols_y, stride_col_dst,
                 tile_x_max_i, tile_y_max_j, kb0_start, kb0_stop, fixup);
        };
        constexpr int least = mmq_least_rows(J, has_x_ptrs);
        if (least < J && tile_y_max_j < least) process(std::integral_constant<int, least>{});
        else if (least < J && tile_y_max_j < 64) process(std::integral_constant<int, 64 < J && least < J ? 64 : J>{});
        else process(std::integral_constant<int, J>{});

        if (fixup) {
            return;
        }

        kbc += blocks_per_ne00.z;
        kbc -= fastmodulo(kbc, blocks_per_ne00);

        kb0_start = 0;
        kb0_stop  = min(blocks_per_ne00.z, uint32_t(kbc_stop - kbc));
    }
}

template <ggml_type type, int J, bool fallback>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(type, J, fallback)/2, 1)
static __global__ void mul_mat_q_stream_k_fixup(
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds, float * __restrict__ dst,
        float * __restrict__ tmp_last_tile, const uint3 blocks_per_ne00, const int nrows_x, const int ncols_dst,
        const int stride_col_dst, const uint3 nchannels_y, const int stride_channel_dst, const uint3 nsamples_y,
        const int stride_sample_dst, const uint3 ntx) {
    constexpr int warp_size       = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps          = (ggml_cuda_mmq_get_nthreads(type, J, fallback) / 2) / warp_size;
    constexpr int I               = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int qk              = ggml_cuda_type_traits<type>::qk;
    constexpr int ITER_K          = ggml_cuda_mmq_get_K_vram(type, J, fallback);
    constexpr int blocks_per_iter = ITER_K / qk;

    float sum[J / nwarps] = {0.0f};
    const int i = blockIdx.y*warp_size + threadIdx.x;

    const int nty = (nrows_x + I - 1) / I;

    const int bidx0 = blockIdx.x;

    // kbc == k block continuous, current index in continuous ijk space.
    int kbc0      = int64_t(blockIdx.x)    *(nsamples_y.z*nchannels_y.z*ntx.z*nty*blocks_per_ne00.z) / gridDim.x;
    int kbc0_stop = int64_t(blockIdx.x + 1)*(nsamples_y.z*nchannels_y.z*ntx.z*nty*blocks_per_ne00.z) / gridDim.x;

    kbc0      -= fastmodulo(kbc0,      blocks_per_ne00) % blocks_per_iter;
    kbc0_stop -= fastmodulo(kbc0_stop, blocks_per_ne00) % blocks_per_iter;

    const bool did_not_have_any_data   = kbc0 == kbc0_stop;
    const bool wrote_beginning_of_tile = fastmodulo(kbc0, blocks_per_ne00) == 0;
    const bool did_not_write_last      = fastdiv(kbc0, blocks_per_ne00) == fastdiv(kbc0_stop, blocks_per_ne00) && fastmodulo(kbc0_stop, blocks_per_ne00) != 0;
    if (did_not_have_any_data || wrote_beginning_of_tile || did_not_write_last) {
        return;
    }

    bool any_fixup = false;

    // Iterate over previous blocks and sum up partial sums written to fixup buffer.
    // All CUDA blocks that get here must have a previous block that needs a fixup.
    int bidx = bidx0 - 1;
    int kbc_stop = kbc0;
    while(true) {
        int kbc = int64_t(bidx)*(nsamples_y.z*nchannels_y.z*ntx.z*nty*blocks_per_ne00.z) / gridDim.x;
        kbc -= fastmodulo(kbc, blocks_per_ne00) % blocks_per_iter;

        if (kbc == kbc_stop) { // Did not have any data.
            bidx--;
            kbc_stop = kbc;
            continue;
        }

        any_fixup = true;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

            sum[j0/nwarps] += tmp_last_tile[bidx*(J*I) + j*I + i];
        }

        // If this block started in a previous tile we are done and don't need to combine additional partial results.
        if (fastmodulo(kbc, blocks_per_ne00) == 0 || fastdiv(kbc, blocks_per_ne00) < fastdiv(kbc0, blocks_per_ne00)) {
            break;
        }
        bidx--;
        kbc_stop = kbc;
    }

    if (!any_fixup) {
        return;
    }

    int tmp = fastdiv(kbc0, blocks_per_ne00);
    uint2 tmp2 = fast_div_modulo(tmp, ntx);
    const int jt = tmp2.y;
    tmp = tmp2.x;
    tmp2 = fast_div_modulo(tmp, nchannels_y);
    const int zt = tmp2.y;
    tmp = tmp2.x;
    tmp2 = fast_div_modulo(tmp, nsamples_y);
    const int wt = tmp2.y;
    const int it = tmp2.x;

    if (!ids_dst) {
        const int offset_dst = wt*stride_sample_dst + zt*stride_channel_dst + jt*J*stride_col_dst + it*I;
        dst += offset_dst;

        const int i_max = nrows_x   - it*I - 1;
        const int j_max = ncols_dst - jt*J - 1;
        if (fallback && i > i_max) {
            return;
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

            if (j > j_max) {
                return;
            }

            dst[j*stride_col_dst + i] += sum[j0/nwarps];
        }
        return;
    }

    __shared__ int ids_dst_shared[J];
    const int col_low  = expert_bounds[zt + 0];
    const int col_high = expert_bounds[zt + 1];
    const int col_diff = col_high - col_low;

    // a tile past the expert's last row: the main kernel left it out and nothing is added to it (its ids lie beyond the buffer)
    if (jt*J >= col_diff) {
        return;
    }

    for (int j = threadIdx.y*warp_size + threadIdx.x; j < J; j += nwarps*warp_size) {
        if (jt*J + j < col_diff) {
            ids_dst_shared[j] = ids_dst[col_low + jt*J + j];
        }
    }
    __syncthreads();

    const int offset_dst = it*I;
    dst += offset_dst;

    const int i_max = nrows_x  - it*I - 1;
    const int j_max = col_diff - jt*J - 1;
    if (fallback && i > i_max) {
        return;
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps) {
        const int j = j0 + threadIdx.y;

        if (j > j_max) {
            return;
        }

        dst[ids_dst_shared[j]*stride_col_dst + i] += sum[j0/nwarps];
    }
}

struct mmq_args {
    const char * x; ggml_type type_x; const int * y; const int32_t * ids_dst; const int32_t * expert_bounds; float * dst;
    int64_t ncols_x; int64_t nrows_x; int64_t ncols_dst; int64_t stride_row_x; int64_t ncols_y; int64_t nrows_dst;
    int64_t nchannels_x; int64_t nchannels_y; int64_t stride_channel_x; int64_t stride_channel_y; int64_t stride_channel_dst;
    int64_t nsamples_x; int64_t nsamples_y; int64_t stride_sample_x; int64_t stride_sample_y; int64_t stride_sample_dst;
    int64_t ncols_max;
    int64_t ncols_opt; // value to optimize the tile size against, launch grid still uses ncols_max
    const char * const * x_ptrs = nullptr; // optional per-expert device pointer array
    const int * y_low = nullptr;           // optional low halves of 16-bit activation codes (flat weights only)
};

// Raises the tile's dynamic shared memory limit once per device (the launches and `mul_mat_q_load` share the flags).
template <ggml_type type, int J, bool fallback, bool has_x_ptrs, bool wide = false>
static void mul_mat_q_raise_smem(const int nbytes_shared) {
    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q<type, J, fallback, has_x_ptrs, wide>), nbytes_shared);
}

template <ggml_type type, int J, bool fallback, bool has_x_ptrs, bool wide = false>
static void launch_mul_mat_q_impl(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    const int id = ggml_cuda_get_device();
    const int nsm = ggml_cuda_info().devices[id].nsm;
    const int warp_size = ggml_cuda_info().devices[id].warp_size;

    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback);
    GGML_ASSERT(config.nthreads % warp_size == 0);
    const int nwarps = config.nthreads / warp_size;
    const int nbytes_shared = mmq_get_nbytes_shared(config, wide, ggml_cuda_info().devices[id].smpbo);

    const dim3 block_dims(warp_size, nwarps, 1);

    mul_mat_q_raise_smem<type, J, fallback, has_x_ptrs, wide>(nbytes_shared);
    const char * x_arg = has_x_ptrs ? reinterpret_cast<const char *>(args.x_ptrs) : args.x;

    const int nty  = (args.nrows_x   + config.I - 1) / config.I;
    const int ntx  = (args.ncols_max + config.J - 1) / config.J;
    const int ntzw = args.nchannels_y * args.nsamples_y;
    const dim3 block_nums_xy_tiling(nty, ntx, ntzw);

    GGML_ASSERT(args.nchannels_y % args.nchannels_x == 0);
    GGML_ASSERT(args.nsamples_y  % args.nsamples_x  == 0);
    const int channel_ratio = args.nchannels_y / args.nchannels_x;
    const int sample_ratio  = args.nsamples_y  / args.nsamples_x;

    const uint3 blocks_per_ne00_fd = init_fastdiv_values(args.ncols_x / ggml_cuda_type_traits<type>::qk);
    const uint3 ntx_fd             = init_fastdiv_values(ntx);
    const uint3 nchannels_y_fd     = init_fastdiv_values(args.nchannels_y);
    const uint3 nsamples_y_fd      = init_fastdiv_values(args.nsamples_y);
    const uint3 channel_ratio_fd   = init_fastdiv_values(channel_ratio);
    const uint3 sample_ratio_fd    = init_fastdiv_values(sample_ratio);

    if (!ggml_cuda_mmq_get_stream_k(type, J, fallback)) {
        mul_mat_q<type, J, fallback, has_x_ptrs, wide><<<block_nums_xy_tiling, block_dims, nbytes_shared, stream>>>
            (x_arg, args.y, args.y_low, args.ids_dst, args.expert_bounds, args.dst, nullptr,
             blocks_per_ne00_fd, args.nrows_x, args.ncols_dst, args.stride_row_x, args.ncols_y, args.nrows_dst,
             channel_ratio_fd, nchannels_y_fd, args.stride_channel_x, args.stride_channel_y, args.stride_channel_dst,
             sample_ratio_fd, nsamples_y_fd, args.stride_sample_x, args.stride_sample_y, args.stride_sample_dst,
             ntx_fd);
        return;
    }

    // For the stream-k kernel it is possible to run it with tiling by setting the number of CUDA blocks equal to the number of tiles.
    // This is worthwhile if the efficiency of tiling is high and skipping the fixup kernel is more important.
    const int ntiles_dst = ntx * nty * ntzw;
    const int tiles_nwaves = (ntiles_dst + nsm - 1) / nsm;
    const int tiles_efficiency_percent = 100 * ntiles_dst / (nsm*tiles_nwaves);
#if defined(BASALT_TEGEL_OLDGPU)
    // TEGEL: a tile is never split, so its sums do not depend on how many others share the launch.
    const bool whole = true;
    GGML_UNUSED(tiles_efficiency_percent);
#else
    const bool whole = tiles_efficiency_percent >= 90;
#endif
    dim3 block_nums_stream_k(whole ? ntiles_dst : nsm, 1, 1);
    if constexpr (has_x_ptrs) {
        if (whole && args.ids_dst && args.nsamples_y == 1 && args.nchannels_y <= MMQ_COMPACT_EXPERTS) {
            // Reserve an extra tile per expert to cover unaligned boundaries. A single grid row means stream-k.
            const int64_t slots = args.ncols_y / J + args.nchannels_y;
            if (slots > 1 && slots <= 65535 && slots < (int64_t) ntx * ntzw) {
                block_nums_stream_k = dim3(nty, (unsigned) slots, 1);
            }
        }
    }

    GGML_ASSERT(ntiles_dst * blocks_per_ne00_fd.z < (1 << 30)); // Assert that variable kbc will not overflow.

    const bool fixup_needed = !whole && ntiles_dst % nsm != 0;

    ggml_cuda_pool & pool = ctx.pool(id);
    ggml_cuda_pool_alloc<float> tmp_fixup(pool);
    if (fixup_needed) {
        tmp_fixup.alloc(block_nums_stream_k.x * config.J*config.I);
    }

    mul_mat_q<type, J, fallback, has_x_ptrs, wide><<<block_nums_stream_k, block_dims, nbytes_shared, stream>>>
        (x_arg, args.y, args.y_low, args.ids_dst, args.expert_bounds, args.dst, tmp_fixup.ptr,
         blocks_per_ne00_fd, args.nrows_x, args.ncols_dst, args.stride_row_x, args.ncols_y, args.nrows_dst,
         channel_ratio_fd, nchannels_y_fd, args.stride_channel_x, args.stride_channel_y, args.stride_channel_dst,
         sample_ratio_fd, nsamples_y_fd, args.stride_sample_x, args.stride_sample_y, args.stride_sample_dst,
         ntx_fd);

#if !defined(BASALT_TEGEL_OLDGPU)   // TEGEL: no tile is split there (whole, above), so the launch that adds split tiles up is left out
    if (!fixup_needed) {
        return;
    }

    const dim3 block_nums_fixup(block_nums_stream_k.x, config.I/warp_size, 1);
    const dim3 block_dims_fixup(block_dims.x, block_dims.y/2, block_dims.z);

    CUDA_CHECK(cudaGetLastError());
    mul_mat_q_stream_k_fixup<type, J, fallback><<<block_nums_fixup, block_dims_fixup, 0, stream>>>
        (args.ids_dst, args.expert_bounds, args.dst, tmp_fixup.ptr, blocks_per_ne00_fd, args.nrows_x, args.ncols_dst,
         args.nrows_dst, nchannels_y_fd, args.stride_channel_dst, nsamples_y_fd, args.stride_sample_dst,
         ntx_fd);
#endif
}

template <ggml_type type, int J, bool fallback>
static void launch_mul_mat_q(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    // A tile size without a config (half of them) has no kernel and no launch code: mul_mat_q_switch_J never picks it.
    if constexpr (ggml_cuda_mmq_get_config(type, J, fallback).type == GGML_TYPE_COUNT) {
        GGML_ABORT("mul_mat_q: no config for J=%d", J);
#if defined(BASALT_TEGEL_OLDGPU)
    } else if (args.y_low != nullptr) {   // TEGEL
        GGML_ASSERT(args.x_ptrs == nullptr);
        launch_mul_mat_q_impl<type, J, fallback, false, true>(ctx, args, stream);
#endif
    } else if (args.x_ptrs != nullptr) {
        launch_mul_mat_q_impl<type, J, fallback, true>(ctx, args, stream);
    } else {
        launch_mul_mat_q_impl<type, J, fallback, false>(ctx, args, stream);
    }
}

// What a product costs with tiles of config.J activation rows, to compare tile widths by.
static int64_t mmq_tile_cost(const mmq_args & args, const ggml_cuda_mmq_config & config, const int nsm) {
    const int64_t J = config.J;
    const int64_t ntiles_x = (args.ncols_opt + J - 1) / J;
#if defined(BASALT_TEGEL_OLDGPU)
    // TEGEL: a tile is one block, so a product of few tiles leaves most of the card idle, and matrices of few rows each
    // fill little of a wide tile. The card runs nsm tiles at a time; a tile takes its J rows and a fixed part, unpacking
    // the weights, worth about 55 more. Several matrices: their rows divide into whole tiles and half a tile over each.
    if (args.ncols_opt == args.ncols_max) {
        const int64_t n = args.nchannels_y * args.nsamples_y;
        const int64_t ntiles = (args.nrows_x + config.I - 1) / config.I * (n == 1 ? ntiles_x : args.ncols_y / J + (n + 1) / 2);
        return (ntiles + nsm - 1) / nsm * (J * (args.y_low != nullptr ? 2 : 1) + 55);
    }
#else
    GGML_UNUSED(nsm);
#endif
    return ntiles_x;
}

template <ggml_type type, bool fallback>
static void mul_mat_q_switch_J(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    const int    id    = ggml_cuda_get_device();
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    int     J_best    = 0;
    int64_t cost_best = INT64_MAX;

    for (int J = 8; J <= 128; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }

        if (mmq_get_nbytes_shared(config, args.y_low != nullptr, smpbo) > smpbo) {
            continue;
        }

        const int64_t cost = mmq_tile_cost(args, config, ggml_cuda_info().devices[id].nsm);

        if (cost < cost_best) {
            J_best    = J;
            cost_best = cost;
        }
    }

    switch (J_best) {
        case   8:
            launch_mul_mat_q<type,   8, fallback>(ctx, args, stream);
            break;
        case  16:
            launch_mul_mat_q<type,  16, fallback>(ctx, args, stream);
            break;
        case  24:
            launch_mul_mat_q<type,  24, fallback>(ctx, args, stream);
            break;
        case  32:
            launch_mul_mat_q<type,  32, fallback>(ctx, args, stream);
            break;
        case  40:
            launch_mul_mat_q<type,  40, fallback>(ctx, args, stream);
            break;
        case  48:
            launch_mul_mat_q<type,  48, fallback>(ctx, args, stream);
            break;
        case  56:
            launch_mul_mat_q<type,  56, fallback>(ctx, args, stream);
            break;
        case  64:
            launch_mul_mat_q<type,  64, fallback>(ctx, args, stream);
            break;
        case  72:
            launch_mul_mat_q<type,  72, fallback>(ctx, args, stream);
            break;
        case  80:
            launch_mul_mat_q<type,  80, fallback>(ctx, args, stream);
            break;
        case  88:
            launch_mul_mat_q<type,  88, fallback>(ctx, args, stream);
            break;
        case  96:
            launch_mul_mat_q<type,  96, fallback>(ctx, args, stream);
            break;
        case 104:
            launch_mul_mat_q<type, 104, fallback>(ctx, args, stream);
            break;
        case 112:
            launch_mul_mat_q<type, 112, fallback>(ctx, args, stream);
            break;
        case 120:
            launch_mul_mat_q<type, 120, fallback>(ctx, args, stream);
            break;
        case 128:
            launch_mul_mat_q<type, 128, fallback>(ctx, args, stream);
            break;
        default:
            basalt::log::error("basalt", "J_best=%d", J_best);
            GGML_ABORT("fatal error");
            break;
    }
}

// `dots`: the instance of mmq_dots.
template <ggml_type type, bool dots>
void mul_mat_q_case(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    if (args.nrows_x % 128 == 0) {
        constexpr bool fallback = false;
        mul_mat_q_switch_J<type, fallback>(ctx, args, stream);
    } else {
        constexpr bool fallback = true;
        mul_mat_q_switch_J<type, fallback>(ctx, args, stream);
    }
}

// Readies every tile mul_mat_q_case may launch for weights of `nrows_x` rows on the current device: loads its kernels
// and raises their shared memory limit. Done at a tile's first launch instead, either waits for the copies queued on
// the card.
template <ggml_type type, bool fallback, int J>
static void mul_mat_q_load_J(const size_t smpbo, bool pointer_weights, bool wide) {
    if constexpr (J <= 128) {
        if constexpr (ggml_cuda_mmq_get_config(type, J, fallback).type != GGML_TYPE_COUNT) {   // a tile size with a config
            // the limit of each kernel by its own codes: a wide tile may hold fewer rows at once and need less
            const auto nbytes_shared = [&](const bool w) { return mmq_get_nbytes_shared(ggml_cuda_mmq_get_config(type, J, fallback), w, smpbo); };
            if (nbytes_shared(false) <= smpbo) {
                // Flat weights and per-expert pointers use distinct kernels but share the stream-k fixup.
                ggml_cuda_func_load((const void *) mul_mat_q<type, J, fallback, false>);
                mul_mat_q_raise_smem<type, J, fallback, false>((int) nbytes_shared(false));
                if (pointer_weights) {
                    ggml_cuda_func_load((const void *) mul_mat_q<type, J, fallback, true>);
                    mul_mat_q_raise_smem<type, J, fallback, true>((int) nbytes_shared(false));
                }
                if (ggml_cuda_mmq_get_stream_k(type, J, fallback))
                    ggml_cuda_func_load((const void *) mul_mat_q_stream_k_fixup<type, J, fallback>);
            }
#if defined(BASALT_TEGEL_OLDGPU)
            if (wide && nbytes_shared(true) <= smpbo) {
                ggml_cuda_func_load((const void *) mul_mat_q<type, J, fallback, false, true>);
                mul_mat_q_raise_smem<type, J, fallback, false, true>((int) nbytes_shared(true));
                if (ggml_cuda_mmq_get_stream_k(type, J, fallback))
                    ggml_cuda_func_load((const void *) mul_mat_q_stream_k_fixup<type, J, fallback>);
            }
#else
            GGML_UNUSED(wide);
#endif
        }
        mul_mat_q_load_J<type, fallback, J + 8>(smpbo, pointer_weights, wide);
    }
}

template <ggml_type type, bool dots>
void mul_mat_q_load(int64_t nrows_x, bool pointer_weights, bool wide) {
    const size_t smpbo = ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo;
    if (nrows_x % 128 == 0) mul_mat_q_load_J<type, false, 8>(smpbo, pointer_weights, wide);
    else mul_mat_q_load_J<type, true, 8>(smpbo, pointer_weights, wide);
}

// explicit instantiations live in instances/
#define MMQ_INSTANCES(prefix, type, dots) \
    prefix template void mul_mat_q_case<type, dots>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream); \
    prefix template void mul_mat_q_load<type, dots>(int64_t nrows_x, bool pointer_weights, bool wide)
#if defined(MMQ_DOTS)
#define DECL_MMQ_CASE(type) MMQ_INSTANCES(, type, true)
#else
#define DECL_MMQ_CASE(type) MMQ_INSTANCES(, type, false)
#endif
#define MMQ_ELSEWHERE(type) MMQ_INSTANCES(extern, type, false); MMQ_INSTANCES(extern, type, true)

MMQ_ELSEWHERE(GGML_TYPE_Q2_0);
MMQ_ELSEWHERE(GGML_TYPE_Q8_0);
MMQ_ELSEWHERE(GGML_TYPE_Q4_0);
MMQ_ELSEWHERE(GGML_TYPE_Q4_1);
MMQ_ELSEWHERE(GGML_TYPE_Q5_0);
MMQ_ELSEWHERE(GGML_TYPE_Q5_1);
MMQ_ELSEWHERE(GGML_TYPE_Q2_K);
MMQ_ELSEWHERE(MMQ_TYPE_Q2_K_BYTES);
MMQ_ELSEWHERE(GGML_TYPE_Q3_K);
MMQ_ELSEWHERE(GGML_TYPE_Q4_K);
MMQ_ELSEWHERE(GGML_TYPE_Q5_K);
MMQ_ELSEWHERE(GGML_TYPE_Q6_K);
MMQ_ELSEWHERE(GGML_TYPE_IQ1_S);
MMQ_ELSEWHERE(GGML_TYPE_IQ1_M);
MMQ_ELSEWHERE(GGML_TYPE_IQ2_XXS);
MMQ_ELSEWHERE(GGML_TYPE_IQ2_XS);
MMQ_ELSEWHERE(MMQ_TYPE_IQ2_XS_BYTES);
MMQ_ELSEWHERE(GGML_TYPE_IQ2_S);
MMQ_ELSEWHERE(MMQ_TYPE_IQ2_S_BYTES);
MMQ_ELSEWHERE(GGML_TYPE_IQ3_XXS);
MMQ_ELSEWHERE(GGML_TYPE_IQ3_S);
MMQ_ELSEWHERE(GGML_TYPE_IQ4_NL);
MMQ_ELSEWHERE(GGML_TYPE_MXFP4);
MMQ_ELSEWHERE(GGML_TYPE_IQ4_XS);
MMQ_ELSEWHERE(GGML_TYPE_NVFP4);
