// src/oldgpu/by_column.hpp - what the routed experts' down products with a matrix by columns share, whatever its type
// (mxfp4_by_column.hpp, q4_by_column.hpp): a launch adds up each of the 32 lanes of the rows' product for up to kByColumnItems
// items, over the columns whose hidden value is not zero, and a second one adds the lanes in the rows' order.
#pragma once

#include "backend/common/mx_gemm.hpp"

#include <cuda_runtime.h>

#include <cstddef>

namespace basalt::oldgpu {

constexpr int kMostByColumn = 4096;   ///< inputs a matrix may have
constexpr int kByColumnItems = 32;    ///< items of a launch
/// Floats of the products' `sums`: the lanes of a launch's items.
size_t by_column_sums(int n_out);
/// out[items[i].dst] = the sum over the 32 lanes of item i's row sums, for the `count` items of a launch.
void by_column_lanes(cudaStream_t s, const backend::mx::Item* items, unsigned count, const float* sums, int n_out, float* out);

}  // namespace basalt::oldgpu
