// src/models/nemotronh/oldgpu/windows.hpp - the rows a decoded window holds.
#pragma once

#include "oldgpu/copy_windows.hpp"

namespace basalt::models::nemotronh::oldgpu {

inline constexpr int kWindow = 8;    ///< rows a drafted window has at most
inline constexpr int kCopies = 16;   ///< and one of copies, which the server's draft policy reaches only where copies have held

/// For `--spec` `spec`.
constexpr basalt::oldgpu::DecodeWindows windows(int spec) { return basalt::oldgpu::exact_copies(std::clamp(spec, 1, kWindow), kCopies); }

}  // namespace basalt::models::nemotronh::oldgpu
