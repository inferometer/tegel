// tests/oldgpu/picture_positions_test.cpp - a conversation's positions by its pictures against the prompt's by its tokens
// (vision::mrope_positions, itself checked against the reference), whole and from any cell on. CPU only.
#include "basalt/vision/mrope_positions.hpp"
#include "oldgpu/picture_positions.hpp"

#include <algorithm>
#include <cmath>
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
    // the rotary table's rows: each pair's angle from its own axis, as the reference's positions give it; a text's rows are a
    // text table's bits; a position past the table's last row takes the last
    const int pairs = 12, axis[pairs] = {0, 1, 2, 0, 1, 2, 0, 1, 0, 0, 0, 0};
    const double theta = 10000.0;
    bool turns = true;
    for (const int64_t last : {cells + 100, cells / 2}) {
        for (const int64_t from : {int64_t{0}, cells / 3}) {
            std::vector<float> rows(static_cast<size_t>(cells - from) * pairs * 2);
            basalt::oldgpu::picture_turns(pics, from, cells, theta, pairs, axis, last, rows.data());
            for (int64_t cell = from; cell < cells; ++cell)
                for (int i = 0; i < pairs; ++i) {
                    const double p = static_cast<double>(std::min<int64_t>(want[static_cast<size_t>(cell) * 3 + static_cast<size_t>(axis[i])], last));
                    const double ang = p * std::pow(theta, -static_cast<double>(i) / pairs);
                    const float* got = &rows[(static_cast<size_t>(cell - from) * pairs + static_cast<size_t>(i)) * 2];
                    turns = turns && got[0] == static_cast<float>(std::cos(ang)) && got[1] == static_cast<float>(std::sin(ang));
                    if (pics.empty()) {   // a text's table by the cell's own number
                        const double text = static_cast<double>(std::min(cell, last)) * std::pow(theta, -static_cast<double>(i) / pairs);
                        turns = turns && got[0] == static_cast<float>(std::cos(text)) && got[1] == static_cast<float>(std::sin(text));
                    }
                }
        }
    }
    check(turns, std::string(c.name) + ": the rotary rows by axis");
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
