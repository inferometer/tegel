// tests/oldgpu/mistral5_state_layout_test.cpp - a checkpoint of NemoChonk's recurrent state has the same bytes for every division of the blocks.
#include "models/mistral5/oldgpu/state_layout.hpp"

#include <cstdio>
#include <vector>

int main() {
    using basalt::models::mistral5::oldgpu::StateLayout;
    constexpr int kBlocks = 32;
    const StateLayout s{48, 7};
    // each card's state as its stage lays it out, the first card's before the second's, as a checkpoint takes them
    const auto checkpoint = [&](std::vector<int> cards) {
        std::vector<int> all;
        int first = 0;
        for (const int n : cards) {
            std::vector<int> card(static_cast<size_t>(n) * s.block(), -1);
            for (int i = 0; i < n; ++i) {
                for (size_t k = 0; k < s.scan; ++k) card[s.scan_at(i) + k] = (first + i) * 1000 + static_cast<int>(k);
                for (size_t k = 0; k < s.history; ++k) card[s.history_at(i) + k] = (first + i) * 1000 + 500 + static_cast<int>(k);
            }
            all.insert(all.end(), card.begin(), card.end());
            first += n;
        }
        return all;
    };
    const std::vector<int> one = checkpoint({kBlocks});   // one card, with a helper or without
    int failed = 0;
    for (const int v : one) failed += v < 0;
    for (const int cut : {13, 16, 31}) failed += checkpoint({cut, kBlocks - cut}) != one;
    std::printf("mistral5_state_layout_test: %s\n", failed == 0 ? "ok" : "FAILED");
    return failed == 0 ? 0 : 1;
}
