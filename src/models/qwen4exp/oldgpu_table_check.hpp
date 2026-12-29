// src/models/qwen4exp/oldgpu_table_check.hpp - whether a row of the n-gram table can be one: the table is far larger than what a
// start reads, so that a damaged file, or a page the system read wrongly, first shows in a reply. Only the scales are looked at.
#pragma once

#include "backend/common/lowbit_geometry.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>

namespace basalt::models::qwen4exp::oldgpu {

/// The largest scale a block may have. Of all blocks of four tables the largest is 0.055 (IQ4_NL, codes up to 127: Hy4.1-flash; 0.018 in
/// Qwen4-35B-A3B's, 0.0007 in Qwen3.8-Flash-Next's), which would be 0.87 for Q4_0's codes up to 8. Other data in a row's place exceeds the
/// limit in about every second block.
constexpr float most_table_scale(backend::QuantFormat f) {
    return f == backend::QuantFormat::IQ4_NL || f == backend::QuantFormat::Q8_0 ? 1.0f : 8.0f;
}

/// The first scale of a row beyond most_table_scale(), or infinite or NaN; none in a sound row, and for a type whose scales lie elsewhere
/// than at its blocks' heads.
inline std::optional<float> odd_table_scale(backend::QuantFormat f, const uint8_t* row, int64_t row_bytes) {
    using enum backend::QuantFormat;
    if (f != IQ4_NL && f != Q4_0 && f != Q5_0 && f != Q5_1 && f != Q8_0) return {};
    const int64_t block = backend::lowbit::block_bytes(f);
    for (int64_t at = 0; at + block <= row_bytes; at += block) {
        uint16_t bits;
        std::memcpy(&bits, row + at, 2);
        if (const float d = kernels::f32_from_f16(bits); !(std::fabs(d) <= most_table_scale(f))) return d;   // NaN too
    }
    return {};
}

inline std::string table_row_error(const std::string& path, uint64_t row, uint64_t file_offset, backend::QuantFormat f, float scale) {
    char value[96];
    std::snprintf(value, sizeof value, "%g, where at most %g is expected", static_cast<double>(scale), static_cast<double>(most_table_scale(f)));
    return "the model file " + path + " seems damaged or was read wrongly: row " + std::to_string(row) + " of its n-gram table, at byte " +
           std::to_string(file_offset) + ", has a scale of " + value + ". Compare the file's checksum with the publisher's. If it is right, restart the "
           "computer, which reads the file anew; if the same row is refused again, the limit is wrong for this model: please report this message";
}

}  // namespace basalt::models::qwen4exp::oldgpu
