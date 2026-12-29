// src/models/inkling2/oldgpu/zha_notice.hpp - what a start with --kv zha says where --kv int8 would start too. Host text.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::models::inkling2::oldgpu {

/// How a start with int8 K/V would run: `chunk` tokens of a prompt at a time where this card and context allow, and `experts`
/// of all `total` on the card once the context is full.
struct Int8Start {
    int64_t context = 0;
    int chunk = 0, whole_chunk = 0;
    int64_t experts = 0, total = 0;
};

inline std::string zha_notice(const Int8Start& s) {
    std::string t = "--kv zha is for chats too long for the card: --kv int8 also starts with " + std::to_string(s.context) + " tokens on it and changes answers less; with a full context about " +
                    std::to_string(s.experts) + " of " + std::to_string(s.total) + " experts stay on the card";
    if (s.chunk < s.whole_chunk) t += ", and prompts are read " + std::to_string(s.chunk) + " tokens at a time, not " + std::to_string(s.whole_chunk);
    return t;
}

}  // namespace basalt::models::inkling2::oldgpu
