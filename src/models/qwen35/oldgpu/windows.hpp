// src/models/qwen35/oldgpu/windows.hpp - the rows a window of copies holds.
#pragma once

#include "oldgpu/copy_windows.hpp"

namespace basalt::models::qwen35::oldgpu {

inline constexpr int kCopies = 16;   ///< the rows the few-row kernel takes in one pass

/// Beside drafted windows of `drafted` rows, with prompt chunks of `chunk`. `few_rows`: every card checks a window by that kernel;
/// elsewhere copies are as wide as drafts.
constexpr basalt::oldgpu::DecodeWindows windows(int drafted, bool few_rows, int chunk) {
    return basalt::oldgpu::exact_copies(drafted, few_rows ? std::min(kCopies, chunk) : 0);
}

}  // namespace basalt::models::qwen35::oldgpu
