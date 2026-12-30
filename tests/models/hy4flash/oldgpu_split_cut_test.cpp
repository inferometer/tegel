// tests/models/hy4flash/oldgpu_split_cut_test.cpp - the rooms a split is cut by: each card counted with its own layers, the
// second with the output matrix and all it needs beside them.
#include "models/hy4flash/oldgpu/split_cut.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::models::hy4flash::oldgpu;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += !ok;
}

int main() {
    constexpr int kLayers = 12;
    constexpr double kBuffers = 300.0, kHead = 1000.0, kLent = 200.0, kDense = 40.0, kGrows = 10.0;
    const std::vector<core::CutLayer> layers(kLayers, core::CutLayer{kDense, 400.0, 1.0, 1.0, kGrows});
    std::vector<std::vector<int>> counted;
    // as Stage::need(): a stage without layers takes next to nothing, and the last layers' stage holds the output matrix
    const auto need = [&](int card, int first, int last, CardNeed& out) {
        counted.push_back({card, first, last});
        const int n = last - first;
        out = {n > 0 ? n * (kDense + kGrows) + kBuffers + (last == kLayers ? kHead : 0.0) + kLent : 0.0, n > 0 ? kLent : 0.0};
        return true;
    };
    core::CutCard card[2];
    check(cut_rooms(layers, 5, {3000.0, 3500.0}, need, card), "both cards are counted");
    check(counted == std::vector<std::vector<int>>{{0, 0, 5}, {1, 5, kLayers}}, "each with its own layers");
    check(card[0].room == 3000.0 - kBuffers && card[0].lent == kLent && card[0].keeps == kLent, "the first card's room is without its buffers");
    check(card[1].room == 3500.0 - kBuffers - kHead && card[1].lent == kLent && card[1].keeps == kLent, "the second's also without the output matrix");
    // equal cards but for the matrix: the first takes more layers; with the second counted as empty the cut would be even
    check(cut_rooms(layers, 6, {3000.0, 3000.0}, need, card), "equal cards");
    for (core::CutCard& c : card) c.speed = 1.0, c.link = 100.0, c.ahead = false;
    const core::LayerCut c = core::layer_cut(layers, card[0], card[1], 1, kLayers);
    check(c.first == 7, "the card with the output matrix gets fewer layers: cut at " + std::to_string(c.first));
    check(!cut_rooms(layers, 6, {3000.0, 3000.0}, [](int i, int, int, CardNeed&) { return i == 0; }, card), "a card that cannot be counted leaves no rooms");
    std::printf(failures ? "FAILED\n" : "passed\n");
    return failures != 0;
}
