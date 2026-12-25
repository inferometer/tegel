// src/oldgpu/mxfp4_by_column.hpp - the routed experts' down product with that matrix by columns (mxfp4_columns.hpp).
#pragma once

#include "backend/common/mx_gemm.hpp"
#include "oldgpu/mxfp4_columns.hpp"

#include <cstddef>
#include <string>

namespace basalt::oldgpu {

constexpr int kMostByColumn = 4096;   ///< inputs a matrix may have
/// Floats of `sums` below.
size_t by_column_sums(int n_out);

/// out[items[i].dst] = the matrix `at` bytes into items[i].blob times h[i], for n items, with the bits of mx::mxfp4_experts.
bool mxfp4_by_column(cudaStream_t s, const Mxfp4Shape& m, const backend::mx::Item* items, int n, size_t at, const float* h, float* sums, float* out,
                     std::string& err);

}  // namespace basalt::oldgpu
