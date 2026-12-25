// include/basalt/core/tensor_cores.hpp - which cards compute a long prompt on tensor cores, and one choice for a run of several.
#pragma once

#include <algorithm>
#include <span>

namespace basalt::core {

struct CardChip {
    int cc = 0;    ///< compute capability, 75 for 7.5
    int sms = 0;   ///< streaming multiprocessors
};

/// Whether the FP16 and int8 matrix instructions (mma) run on tensor cores: from sm_75 on, but not on the TU116 and TU117
/// (GTX 16, MX450, T400 to T1200). Those report sm_75 too and compute the same bits, but slower than with FP32 and byte dot
/// products. Their SM count tells them: 24 at most, a Turing card with tensor cores has 30 or more.
constexpr bool has_tensor_cores(CardChip c) {
    constexpr int kMostWithout = 24;
    return c.cc > 75 || (c.cc == 75 && c.sms > kMostWithout);
}

/// The choice for a run on `cards`. FP16 attention rounds otherwise than FP32, so one card without tensor cores takes them from
/// all: a prompt's bits do not depend on which card holds a layer.
constexpr bool all_have_tensor_cores(std::span<const CardChip> cards) { return std::ranges::all_of(cards, has_tensor_cores); }

}  // namespace basalt::core
