// src/oldgpu/picture_positions.hpp - the rotary positions of a conversation's cells with pictures in it, by its pictures.
//
// The rule is Qwen3-VL's (basalt/vision/mrope_positions.hpp): a text cell has one position on all three axes; the cell
// in row y and column x of a picture that begins at position p has t = p, h = p + y, w = p + x; the text after a picture
// goes on at p + max(nx, ny). A runtime keeps the pictures of its conversation and asks for any range of cells, so a
// reply's cells and a chat that goes on need no token of the prompt.
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>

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

}  // namespace basalt::oldgpu
