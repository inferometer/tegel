// src/oldgpu/row_formats.cuh - every row the FP32 products read. A further quantized format is its Span in a file of its own,
// included here, its block in backend/common/lowbit_geometry.hpp and its name in the list.
#pragma once

#include "oldgpu/row_spans_fp.cuh"
#include "oldgpu/row_spans_k.cuh"
#include "oldgpu/row_tile.cuh"

/// X(name) for each, a QuantFormat.
#define OLDGPU_ROW_FORMATS(X) \
    X(Q8_0) X(Q2_K) X(Q3_K) X(Q4_K) X(Q5_K) X(Q6_K) X(Q4_0) X(Q4_1) X(Q5_0) X(Q5_1) \
    X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ3_XXS) X(IQ3_S) X(IQ4_NL) X(IQ4_XS) X(Q2_0) \
    X(IQ1_S) X(IQ1_M) X(NVFP4) X(MXFP4) X(MXFP8) X(F32) X(F16) X(BF16)
