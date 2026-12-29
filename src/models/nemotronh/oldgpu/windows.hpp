// src/models/nemotronh/oldgpu/windows.hpp - the rows a decoded window holds.
#pragma once

#include "oldgpu/copy_windows.hpp"

namespace basalt::models::nemotronh::oldgpu {

inline constexpr int kWindow = 8;    ///< rows a drafted window has at most
/// And one of copies: they widen as they hold; a match of 8 tokens starts at 8 rows, a periodic series at 16 (spec::WideCopy).
/// They take room for their logits alone: what the recurrence read of them lies in a prompt's buffers (Stage::buffers).
inline constexpr int kCopies = 16;

/// For `--spec` `spec`.
constexpr basalt::oldgpu::DecodeWindows windows(int spec) { return basalt::oldgpu::exact_copies(std::clamp(spec, 1, kWindow), kCopies); }

}  // namespace basalt::models::nemotronh::oldgpu
