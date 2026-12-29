// src/models/nemotronh/oldgpu/windows.hpp - the rows a decoded window holds.
#pragma once

#include "oldgpu/copy_windows.hpp"

namespace basalt::models::nemotronh::oldgpu {

inline constexpr int kWindow = 8;    ///< rows a drafted window has at most
/// And one of copies: they widen as they hold; a match of 8 tokens starts at 8 rows, a periodic series at 16 (spec::WideCopy).
/// The room for all of them is taken at the start, used or not: 1.4 MiB a row, 17 MiB more than for 4 (calculated).
inline constexpr int kCopies = 16;

/// For `--spec` `spec`.
constexpr basalt::oldgpu::DecodeWindows windows(int spec) { return basalt::oldgpu::exact_copies(std::clamp(spec, 1, kWindow), kCopies); }

}  // namespace basalt::models::nemotronh::oldgpu
