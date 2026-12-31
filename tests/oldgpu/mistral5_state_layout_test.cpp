// tests/oldgpu/mistral5_state_layout_test.cpp - a checkpoint of NemoChonk's recurrent state has the same bytes for every division of the blocks,
// with the drafter's context behind them on whichever card.
#include "models/mistral5/oldgpu/state_layout.hpp"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

int main() {
    using basalt::models::mistral5::oldgpu::CardState, basalt::models::mistral5::oldgpu::lay_state, basalt::models::mistral5::oldgpu::StateLayout;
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

    // blocks 0 to 3 and the context's two parts, each a byte with its number: in the order in which a checkpoint takes the cards' regions
    char state[] = "0123ab";
    const auto part = [&](size_t from, size_t to, int device) {
        CardState c;
        c.device = device, c.stream = state + device, c.leaving = reinterpret_cast<basalt::core::LeavingState*>(state + device);   // a name, never used
        for (size_t i = from; i < to; ++i) c.regions.push_back({state + i, 1});
        return c;
    };
    const auto bytes = [&](CardState first, CardState second, CardState context, int peer) {
        basalt::core::RunningState s;
        lay_state(s, std::move(first), std::move(second), std::move(context));
        failed += s.stream != state || s.peer_device != peer || s.peer_stream != (peer < 0 ? nullptr : state + peer) || static_cast<void*>(s.leaving) != s.stream || static_cast<void*>(s.peer_leaving) != s.peer_stream || s.peer_regions.empty() != (peer < 0);
        std::string all;
        for (const auto* regions : {&s.regions, &s.peer_regions})
            for (const auto& r : *regions) all += *static_cast<const char*>(r.dev);
        return all;
    };
    failed += bytes(part(0, 4, 0), {}, part(4, 6, 0), -1) != state;                 // one card
    failed += bytes(part(0, 4, 0), {}, part(4, 6, 1), 1) != state;                  // the context on the helper
    for (const size_t cut : {1, 3}) failed += bytes(part(0, cut, 0), part(cut, 4, 1), part(4, 6, 1), 1) != state;   // a split
    failed += bytes(part(0, 2, 0), part(2, 4, 1), {}, 1) != "0123";                 // without a drafter
    std::printf("mistral5_state_layout_test: %s\n", failed == 0 ? "ok" : "FAILED");
    return failed == 0 ? 0 : 1;
}
