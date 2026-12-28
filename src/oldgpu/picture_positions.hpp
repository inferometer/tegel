// src/oldgpu/picture_positions.hpp - the rotary positions of a conversation's cells with pictures in it, by its pictures.
//
// The rule is Qwen3-VL's (basalt/vision/mrope_positions.hpp): a text cell has one position on all three axes; the cell
// in row y and column x of a picture that begins at position p has t = p, h = p + y, w = p + x; the text after a picture
// goes on at p + max(nx, ny). A runtime keeps the pictures of its conversation and asks for any range of cells, so a
// reply's cells and a chat that goes on need no token of the prompt.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace basalt::oldgpu {

struct Picture {
    int32_t start = 0, n = 0;   ///< its first cell and its cells
    int32_t nx = 0, ny = 0;     ///< its grid; without one (nx * ny != n) its cells count on like text
    bool grid() const { return nx > 0 && ny > 0 && static_cast<int64_t>(nx) * ny == n; }
    bool operator==(const Picture&) const = default;
};

/// pos[3 * (c - from)] = t, h, w of the cells c of [from, end). `pics` rise by `start` and do not overlap.
inline void picture_positions(std::span<const Picture> pics, int64_t from, int64_t end, int64_t* pos) {
    size_t k = 0;
    int64_t shift = 0;   // what the pictures before a cell add to its position
    for (int64_t c = from; c < end; ++c, pos += 3) {
        while (k < pics.size() && static_cast<int64_t>(pics[k].start) + pics[k].n <= c) {
            if (pics[k].grid()) shift += std::max(pics[k].nx, pics[k].ny) - pics[k].n;
            ++k;
        }
        pos[0] = pos[1] = pos[2] = c + shift;
        if (k == pics.size() || c < pics[k].start) continue;
        const Picture& q = pics[k];
        const int64_t p = q.start + shift, j = c - q.start;
        if (q.grid()) pos[0] = p, pos[1] = p + j / q.nx, pos[2] = p + j % q.nx;
    }
}

/// The rotary table's rows of the cells [from, end): out[((c - from) * pairs + i) * 2] = cos and sin of the cell's position on
/// axis[i] (0 t, 1 h, 2 w) times theta^(-i / pairs), a position past `last` taken as `last`. Without pictures these are the
/// bits of a text's table made the same way (double cos and sin of position x step, rounded to float).
inline void picture_turns(std::span<const Picture> pics, int64_t from, int64_t end, double theta, int pairs, const int* axis, int64_t last, float* out) {
    std::vector<int64_t> at(static_cast<size_t>(std::max<int64_t>(end - from, 0)) * 3);
    picture_positions(pics, from, end, at.data());
    for (int i = 0; i < pairs; ++i) {
        const double step = std::pow(theta, -static_cast<double>(i) / pairs);
        const size_t a = static_cast<size_t>(std::clamp(axis[i], 0, 2));
        for (int64_t c = 0; c < end - from; ++c) {
            const double p = static_cast<double>(std::min(at[static_cast<size_t>(c) * 3 + a], last));
            float* const o = out + (static_cast<size_t>(c) * static_cast<size_t>(pairs) + static_cast<size_t>(i)) * 2;
            o[0] = static_cast<float>(std::cos(p * step)), o[1] = static_cast<float>(std::sin(p * step));
        }
    }
}

/// The most pictures of a conversation: Basalt's limit for a state's head (core::kRunningMaxImages).
inline constexpr int kMostPictures = 4096;
/// A saved state names its conversation's pictures in so many bytes: their count, then each one's four numbers.
inline constexpr size_t kPicturesHead = sizeof(int32_t) * (1 + 4 * static_cast<size_t>(kMostPictures));
inline void write_pictures(std::span<const Picture> pics, uint8_t* head) {
    std::memset(head, 0, kPicturesHead);
    const int32_t n = static_cast<int32_t>(std::min(pics.size(), static_cast<size_t>(kMostPictures)));
    std::memcpy(head, &n, sizeof n);
    if (n > 0) std::memcpy(head + sizeof n, pics.data(), static_cast<size_t>(n) * sizeof(Picture));
}
/// The pictures of such a head that start below `position`.
inline void read_pictures(const uint8_t* head, int64_t position, std::vector<Picture>& pics) {
    int32_t n = 0;
    std::memcpy(&n, head, sizeof n);
    pics.assign(static_cast<size_t>(std::clamp(n, 0, kMostPictures)), Picture{});
    if (!pics.empty()) std::memcpy(pics.data(), head + sizeof n, pics.size() * sizeof(Picture));
    std::erase_if(pics, [&](const Picture& q) { return q.start >= position; });
}

}  // namespace basalt::oldgpu
