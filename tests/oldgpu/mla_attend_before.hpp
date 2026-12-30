// tests/oldgpu/mla_attend_before.hpp - mla::attend() as it was before a few rows went a way of their own (mla_few.cu): the
// kernel of a block per row and 16 heads for any number of rows, for mla_parity.cpp.
#pragma once

#include "oldgpu/mla.hpp"

namespace before {

/// `work`: rows x heads x most_cells floats.
void attend(const basalt::oldgpu::mla::Shape& s, const basalt::oldgpu::mla::Cache& c, const float* q, const basalt::oldgpu::mla::Cells& cells, const float* sinks, int rows,
            int most_cells, void* work, float* out, void* stream);

}  // namespace before
