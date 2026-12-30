// src/models/museglimmer/oldgpu/windows.hpp - the rows a window of copies holds.
#pragma once

#include "oldgpu/copy_windows.hpp"

namespace basalt::models::museglimmer::oldgpu {

inline constexpr int kCopies = 32;   ///< the widest the server's draft policy prices

/// Beside drafted windows of `drafted` rows (1: no drafter), with prompt chunks of `chunk`.
constexpr basalt::oldgpu::DecodeWindows windows(int drafted, int chunk) { return basalt::oldgpu::exact_copies(drafted, std::min(kCopies, chunk)); }

}  // namespace basalt::models::museglimmer::oldgpu
