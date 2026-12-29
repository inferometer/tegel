// src/models/qwen4exp/host_rows.hpp - rows of a pack's tables (token embedding, n-gram rows) as FP32 on the host.
#pragma once

#include "basalt/backend/types.hpp"

#include <cstdint>
#include <string>

namespace basalt::models::qwen4exp {

/// One row of `cols` elements in its stored format, with the bits of backend::lowbit::decode_elem.
bool dequantize_row_host(backend::QuantFormat fmt, const uint8_t* src, int64_t cols, int64_t row_bytes, float* dst, std::string& err);

}  // namespace basalt::models::qwen4exp
