// src/oldgpu/window.hpp - what a runtime with a recurrent state needs around a decoded window of several rows, of which a
// session keeps the first ones: the state before the window set aside, and the count of the rows that stay.
#pragma once

#include "basalt/core/checkpoint_regions.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::oldgpu {

/// The rows of the last feed, `decoded` rows that ended at `pos`, which stay when the conversation goes back to
/// `position`; 0 where that is not behind one of them.
inline int kept_rows(int64_t pos, int decoded, int64_t position) {
    const int64_t kept = decoded - (pos - position);
    return position > pos || kept < 1 ? 0 : static_cast<int>(kept);
}

/// The state's regions into `aside`, back to back, or back from there. On the current card, a pure enqueue.
inline cudaError_t copy_state(const std::vector<core::DeviceRegion>& state, uint8_t* aside, bool back, cudaStream_t s) {
    for (const core::DeviceRegion& r : state) {
        const cudaError_t e = cudaMemcpyAsync(back ? r.dev : aside, back ? aside : r.dev, r.bytes, cudaMemcpyDeviceToDevice, s);
        if (e != cudaSuccess) return e;
        aside += r.bytes;
    }
    return cudaSuccess;
}

/// The share of the routed experts that no card of `stages` has a place for, which a window's cost grows with.
template <class Stages>
double off_card_share(const Stages& stages) {
    int64_t places = 0, all = 0;
    for (const auto* s : stages) places += s->experts().slots(), all += s->experts().total();
    return all > 0 ? 1.0 - static_cast<double>(std::min(places, all)) / static_cast<double>(all) : 0.0;
}

}  // namespace basalt::oldgpu
