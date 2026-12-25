// src/oldgpu/row_formats.cuh - every row the FP32 products read. A further quantized format is its Span in a file of its own,
// included here, its block in backend/common/lowbit_geometry.hpp and its name in the list of row_types.hpp.
#pragma once

#include "oldgpu/row_spans_fp.cuh"
#include "oldgpu/row_spans_k.cuh"
#include "oldgpu/row_tile.cuh"
#include "oldgpu/row_types.hpp"
