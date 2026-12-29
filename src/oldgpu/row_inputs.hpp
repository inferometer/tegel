// src/oldgpu/row_inputs.hpp - what the written rows of a model whose MLPs may lie in host memory read (--row-inputs).
#pragma once

#include <string_view>

namespace basalt::oldgpu {

enum class RowInputs { Fp32, Int16, Int8 };

/// The form a flag value names; `own` for "auto" and for an empty one.
constexpr RowInputs row_inputs_of(std::string_view flag, RowInputs own) {
    return flag == "int16" ? RowInputs::Int16 : flag == "int8" ? RowInputs::Int8 : flag == "fp32" ? RowInputs::Fp32 : own;
}

/// The form the run uses: the one asked for on cards with FP16 tensor cores (`cores`), and FP32 for every matrix as soon as
/// one MLP lies in host memory. The CPU's rows are FP32 (it has neither 8-bit nor 16-bit ones), and an MLP's arithmetic must
/// not hang on where it lies; so with rounded rows no matrix is the CPU's, and Dense rounds for all of them.
constexpr RowInputs row_inputs(RowInputs asked, bool cores, int hosted) { return cores && hosted == 0 ? asked : RowInputs::Fp32; }

}  // namespace basalt::oldgpu
