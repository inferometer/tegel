// include/basalt/core/tensor_cores.hpp - which cards compute a long prompt on tensor cores, and one choice for a run of several.
#pragma once

#include <algorithm>
#include <span>
#include <string_view>

namespace basalt::core {

struct CardChip {
    int cc = 0;                  ///< compute capability, 75 for 7.5
    int sms = 0;                 ///< streaming multiprocessors the process may use
    std::string_view name = {};  ///< as the driver gives it
};

/// Whether the FP16 and int8 matrix instructions (mma) run on tensor cores: from sm_75 on, but not on the TU116 and TU117
/// (GTX 16, MX450, T400 to T1200). Those report sm_75 too and compute the same bits, but slower than with FP32 and byte dot
/// products. They have 24 SMs at most, a Turing card with tensor cores 30 or more. MPS can show a process fewer SMs than the
/// card has, so a small count alone does not tell: the name of an RTX or Tesla T card does.
constexpr bool has_tensor_cores(CardChip c) {
    constexpr int kMostWithout = 24;
    if (c.cc != 75) return c.cc > 75;
    return c.sms > kMostWithout || c.name.find("RTX") != c.name.npos || c.name.find("Tesla T") != c.name.npos;
}

/// The choice for a run on `cards`. FP16 attention rounds otherwise than FP32, so one card without tensor cores takes them from
/// all: a prompt's bits do not depend on which card holds a layer.
constexpr bool all_have_tensor_cores(std::span<const CardChip> cards) { return std::ranges::all_of(cards, has_tensor_cores); }

}  // namespace basalt::core
