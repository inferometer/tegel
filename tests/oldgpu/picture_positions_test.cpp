// tests/oldgpu/picture_positions_test.cpp - a conversation's positions by its pictures against the prompt's by its tokens
// (vision::mrope_positions, itself checked against the reference), whole and from any cell on. CPU only.
#include "basalt/vision/mrope_positions.hpp"
#include "oldgpu/picture_positions.hpp"

#include <cstdio>
#include <string>
#include <vector>

using basalt::oldgpu::Picture;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("picture positions %-48s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}

struct Case {
    const char* name;
    std::vector<int64_t> ids;
    std::vector<basalt::vision::MediaGrid> grids;
};

void one(const Case& c, int64_t after) {
    const int64_t n = static_cast<int64_t>(c.ids.size()), cells = n + after;
    std::vector<int32_t> want(static_cast<size_t>(cells) * 3);
    std::vector<int64_t> runs;
    const std::string err = basalt::vision::mrope_positions(c.ids.data(), n, {900, 901}, c.grids, cells, want.data(), runs);
    check(err.empty() && runs.size() == c.grids.size(), std::string(c.name) + ": the reference reads it");
    if (!err.empty() || runs.size() != c.grids.size()) return;
    std::vector<Picture> pics;
    for (size_t i = 0; i < runs.size(); ++i)
        pics.push_back({static_cast<int32_t>(runs[i]), static_cast<int32_t>(c.grids[i].rows), static_cast<int32_t>(c.grids[i].nx),
                        static_cast<int32_t>(c.grids[i].ny)});
    bool same = true;
    for (int64_t from = 0; from < cells; ++from) {
        std::vector<int64_t> got(static_cast<size_t>(cells - from) * 3);
        basalt::oldgpu::picture_positions(pics, from, cells, got.data());
        for (size_t i = 0; i < got.size(); ++i) same = same && got[i] == want[static_cast<size_t>(from) * 3 + i];
    }
    check(same, std::string(c.name) + ": every cell, from every cell on");
}
}  // namespace

int main() {
    const std::vector<Case> cases = {
        {"text", {5, 5, 5, 5}, {}},
        {"picture", {5, 5, 5, 900, 900, 900, 900, 900, 900, 5, 5, 5, 5}, {{6, 3, 2}}},
        {"tall picture", {5, 900, 900, 900, 900, 900, 900, 900, 900, 5}, {{8, 2, 4}}},
        {"picture first", {900, 900, 900, 900, 5, 5}, {{4, 2, 2}}},
        {"two pictures", {5, 900, 900, 900, 900, 900, 900, 5, 900, 900, 900, 900, 900, 900, 900, 900, 900, 900, 900, 900, 5, 5},
         {{6, 2, 3}, {12, 4, 3}}},
        {"video", {5, 5, 5, 5, 5, 5, 901, 901, 901, 901, 901, 901, 5, 5, 5, 5, 5, 901, 901, 901, 901, 901, 901, 5, 5, 5, 5, 5,
                   901, 901, 901, 901, 901, 901, 5, 5, 5},
         {{6, 3, 2}, {6, 3, 2}, {6, 3, 2}}},
        {"picture and video", {5, 5, 900, 900, 900, 900, 900, 900, 5, 5, 5, 5, 5, 901, 901, 901, 901, 5, 5, 5, 901, 901, 901, 901, 5, 5},
         {{6, 2, 3}, {4, 4, 1}, {4, 4, 1}}},
    };
    for (const Case& c : cases) one(c, 9);
    // no grid: the cells count on, as text does
    const Picture plain{2, 5, 0, 0};
    int64_t got[8 * 3];
    basalt::oldgpu::picture_positions({&plain, 1}, 0, 8, got);
    bool counts = true;
    for (int i = 0; i < 24; ++i) counts = counts && got[i] == i / 3;
    check(counts, "a picture without a grid");
    return failures;
}
