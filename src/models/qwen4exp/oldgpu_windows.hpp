// src/models/qwen4exp/oldgpu_windows.hpp - the rows a window of copies holds.
#pragma once

#include "oldgpu/copy_windows.hpp"

namespace basalt::models::qwen4exp {

/// Beside drafted windows of `drafted` rows, with --copy-window `rows` (0: off). Every window wider than a drafted one is read as a
/// prompt, so the draft policy never widens one.
constexpr basalt::oldgpu::DecodeWindows copy_windows(int drafted, int rows) { return {drafted, std::max(drafted, rows), rows > drafted}; }

}  // namespace basalt::models::qwen4exp
