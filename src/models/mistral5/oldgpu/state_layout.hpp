// src/models/mistral5/oldgpu/state_layout.hpp - the recurrent blocks' state, on a card and in a checkpoint.
#pragma once

#include "basalt/core/checkpoint_regions.hpp"

#include <cstddef>
#include <utility>
#include <vector>

namespace basalt::models::mistral5::oldgpu {

/// In floats: what a block's scan carries, then its convolution's last inputs, block after block. So a checkpoint has the same
/// bytes however the blocks divide over the cards, and one that was written to disk fits a start with another division.
struct StateLayout {
    size_t scan = 0, history = 0;
    size_t block() const { return scan + history; }
    size_t scan_at(int i) const { return static_cast<size_t>(i) * block(); }
    size_t history_at(int i) const { return scan_at(i) + scan; }
};

/// What one card holds of a conversation's state.
struct CardState {
    std::vector<core::DeviceRegion> regions;
    void* stream = nullptr;
    int device = -1;                      ///< -1: there is no such part
    core::LeavingState* leaving = nullptr;   ///< the card's
};

/// The parts of a state in the order of its bytes: the recurrent blocks of the first card, those of the second, and behind
/// all of them the drafter's context, whichever card holds it.
inline void lay_state(core::RunningState& s, CardState first, CardState second, CardState context) {
    s.regions = std::move(first.regions), s.stream = first.stream, s.leaving = first.leaving;
    for (CardState* c : {&second, &context}) {
        if (c->device < 0) continue;
        const bool here = c->device == first.device;
        std::vector<core::DeviceRegion>& to = here ? s.regions : s.peer_regions;
        to.insert(to.end(), c->regions.begin(), c->regions.end());
        if (!here) s.peer_stream = c->stream, s.peer_device = c->device, s.peer_leaving = c->leaving;
    }
}

}  // namespace basalt::models::mistral5::oldgpu
