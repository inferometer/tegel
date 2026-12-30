// src/oldgpu/reserve.hpp - what an old GPU's runtime leaves free on each card.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::oldgpu {

/// Bytes: --vram-reserve-mib where it is given, 0 included; else `least` MiB, raised on Windows and WSL2, whose driver pages
/// device memory (models::old_gpu_reserve_mib).
inline uint64_t reserve_bytes(const model::LoadRequest& req, int least) {
    const int mib = req.vram_reserve_given ? req.vram_reserve_mib : models::old_gpu_reserve_mib(least, platform::gpu_memory_pages());
    return static_cast<uint64_t>(std::max(0, mib)) << 20;
}

}  // namespace basalt::oldgpu
