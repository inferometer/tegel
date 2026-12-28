// src/oldgpu/table_row.hpp - rows of a pack's tables (token embedding, n-gram and Engram rows) as FP32 on the host, for
// every runtime of the older cards. Qwen4's reader of its embedding and n-gram rows, made shared when Hy4-flash needed
// the same rows for its Engram table.
#pragma once

#include "basalt/backend/types.hpp"

#include <cstdint>
#include <string>

namespace basalt::oldgpu {

/// One row of `cols` elements in its stored format, with the bits of backend::lowbit::decode_elem: F32, F16, BF16, E4M3
/// (a byte a value, no scale; the NaN codes 0x7f and 0xff read as 0) and the block formats of GGUF tables. False with a
/// sentence for a format without a reader, a width that is not whole blocks, or another row size.
bool table_row(backend::QuantFormat fmt, const uint8_t* src, int64_t cols, int64_t row_bytes, float* dst, std::string& err);

/// The bytes of such a row, 0 where table_row() would refuse the format or the width.
int64_t table_row_bytes(backend::QuantFormat fmt, int64_t cols);

}  // namespace basalt::oldgpu
