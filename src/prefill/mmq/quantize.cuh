// SPDX-License-Identifier: MIT
// llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d (https://github.com/ggml-org/llama.cpp),
// ggml/src/ggml-cuda/quantize.cuh.  Copyright (c) 2023-2026 The ggml authors.  MIT licence: see THIRD_PARTY_LICENSES.
#pragma once

#include "mmq.cuh"
#include "mmq_common.cuh"

#include <cstdint>

#define CUDA_QUANTIZE_BLOCK_SIZE_MMQ 128

static_assert(MATRIX_ROW_PADDING % (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ) == 0, "Risk of out-of-bounds access.");

// Quantizes `ne1` rows of `ne0` floats (row i taken from x + ids[i] * s01 when `ids` is given) to block_q8_1_mmq,
// in the scale layout the weights of `type_x` multiply against.  `vlow` (or null): the codes get 16 bits, whose low halves go
// there in vy's layout and whose high halves go to vy.
void quantize_mmq_q8_1_cuda(
        const float * x, const int32_t * ids, void * vy, void * vlow, ggml_type type_x,
        int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream, bool relu2 = false);

// Fused clamped SwiGLU + block_q8_1_mmq quantization (requires ne00 % 4 == 0): if up == nullptr, gate is split
// [r][2*ne00] (gate then up); otherwise gate and up are separate [r][ne00] matrices. Optional per-expert NVFP4 scale
// tails apply s_gate/s_up/s_down.
void swiglu_clamped_quantize_mmq_q8_1_cuda(
        const float * gate, const float * up, void * vy, ggml_type type_x,
        int64_t ne00, int64_t ne0, int64_t rows, float limit,
        const uint8_t * const * tail_ptrs, const uint8_t * tail_blobs, size_t tail_stride, size_t tail_off,
        const int32_t * tail_bounds, int tail_n, cudaStream_t stream);

// Same as above, compiled without -use_fast_math (IEEE expf / division; unclamped when limit <= 0).
void swiglu_clamped_quantize_exact_mmq_q8_1_cuda(
        const float * gate, const float * up, void * vy, ggml_type type_x,
        int64_t ne00, int64_t ne0, int64_t rows, float limit,
        const uint8_t * const * tail_ptrs, const uint8_t * tail_blobs, size_t tail_stride, size_t tail_off,
        const int32_t * tail_bounds, int tail_n, cudaStream_t stream);

// Rows a stage computes from FP32 ones, rounded to the bytes quantize_mmq_q8_1_cuda writes for them in 8-bit codes; compiled without
// -use_fast_math. False, and nothing launched, for a layout whose scales are not 32 values' each (Q2_K).
// silu(gate) * up, `cols` values a row and zeros up to `padded`:
bool swiglu_quantize_mmq_q8_1_cuda(
        const float * gate, const float * up, void * vy, ggml_type type_x,
        int64_t cols, int64_t padded, int64_t rows, cudaStream_t stream);
// `heads` heads of 128 values a row, a multiple of 4: y over the root of its mean square, times norm_w [128], times silu(z) or sigmoid(z):
bool gated_norm_quantize_mmq_q8_1_cuda(
        const float * y, const float * z, const float * norm_w, void * vy, ggml_type type_x,
        int64_t rows, int64_t heads, bool gate_silu, float eps, cudaStream_t stream);
