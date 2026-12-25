// src/oldgpu/pack_form.hpp - matrices in forms made for newer cards, as blocks of a type that has products here.
//
// Every weight stays exact: the FP32 scale that lies beside such a matrix, one or one a row, is a factor of the outputs
// (Matrix::scale and Matrix::scales).
//   NVFP4_PLANES (kernels/nvfp4_planes.hpp)   NVFP4
//   F8_E4M3 [rows][cols]                      MXFP8, its scales 1
//   I8 [rows][cols]                           Q8_0, its scales 1
#pragma once

#include <cstdint>

namespace basalt::oldgpu {

/// The blocks' type; a type that is blocks already is its own.
int block_type(int type);
/// Whether a matrix of `type` has whole blocks (and planes) in this size.
bool has_blocks(int type, int64_t rows, int64_t cols);
/// The bytes of [rows][cols] in `type`.
uint64_t form_bytes(int type, int64_t rows, int64_t cols);
/// Rows `first` to `first + n` of the matrix `from` as blocks: matrix_bytes(block_type(type), n, cols) bytes to `to`.
void to_blocks(int type, const uint8_t* from, int64_t rows, int64_t cols, int64_t first, int64_t n, uint8_t* to);

}  // namespace basalt::oldgpu
