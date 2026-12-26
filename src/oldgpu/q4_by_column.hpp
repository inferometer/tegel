// src/oldgpu/q4_by_column.hpp - the routed experts' down product with a Q4_0 matrix by columns (q4_columns.hpp).
#pragma once

#include "oldgpu/by_column.hpp"
#include "oldgpu/q4_columns.hpp"

#include <cstddef>
#include <string>

namespace basalt::oldgpu {

/// out[items[i].dst] = the matrix `at` bytes into items[i].blob times h[i], for n items, with the bits of the rows' product
/// (row_experts). Up to kItemsInLaunch items of a matrix up to 1,984 values wide travel with the launch; more, or a wider
/// one's, are copied to `on_card`, from page-locked memory that stays as it is until then. `sums`: by_column_sums(m.n_out)
/// floats; m.n_in is at most kMostByColumn.
bool q4_0_by_column(cudaStream_t s, const Q4Shape& m, const backend::mx::Item* items, backend::mx::Item* on_card, int n, size_t at, const float* h,
                    float* sums, float* out, std::string& err);

}  // namespace basalt::oldgpu
