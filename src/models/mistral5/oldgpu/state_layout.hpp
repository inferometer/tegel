// src/models/mistral5/oldgpu/state_layout.hpp - the recurrent blocks' state, on a card and in a checkpoint.
#pragma once

#include <cstddef>

namespace basalt::models::mistral5::oldgpu {

/// In floats: what a block's scan carries, then its convolution's last inputs, block after block. So a checkpoint has the same
/// bytes however the blocks divide over the cards, and one that was written to disk fits a start with another division.
struct StateLayout {
    size_t scan = 0, history = 0;
    size_t block() const { return scan + history; }
    size_t scan_at(int i) const { return static_cast<size_t>(i) * block(); }
    size_t history_at(int i) const { return scan_at(i) + scan; }
};

}  // namespace basalt::models::mistral5::oldgpu
