// src/oldgpu/copy_windows.hpp - how many rows a model checks at once: drafts, and copies of the conversation's text.
#pragma once

#include <algorithm>

namespace basalt::oldgpu {

struct DecodeWindows {
    int drafted = 1;      ///< Conversation::window_rows()
    int copies = 1;       ///< Conversation::lookup_rows()
    bool held = false;    ///< Conversation::lookup_held(): the wider window is read as a prompt, by copies that have held (spec::HeldCopy)

    /// Whether the draft policy widens a request's copies as they hold (spec::WideCopy): what ModelSession::policy_window() leaves it.
    constexpr bool grow() const { return copies > drafted && !held; }
};

/// Copies of up to `most` rows beside drafted windows of `drafted`, exact rows as every written one; a model without windows
/// checks no copies either.
constexpr DecodeWindows exact_copies(int drafted, int most) { return {drafted, drafted > 1 ? std::max(drafted, most) : 1, false}; }

}  // namespace basalt::oldgpu
