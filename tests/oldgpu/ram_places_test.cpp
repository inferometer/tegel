// tests/oldgpu/ram_places_test.cpp - who is held in RAM and the places that change hands (host only).
#include "oldgpu/ram_experts.hpp"

#include <cstdio>
#include <set>

using basalt::oldgpu::RamPlaces;

namespace {
int failed = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what);
    ++failed;
}
}  // namespace

int main() {
    const std::vector<uint64_t> bytes = {512, 640, 512};
    const int n_expert = 4;
    const std::vector<RamPlaces::Expert> order = {{1, 3}, {0, 2}, {2, 0}, {0, 1}, {1, 0}, {2, 3}, {0, 0}, {0, 3}, {1, 1}, {1, 2}, {2, 1}, {2, 2}};
    RamPlaces p;
    check(p.open(bytes, n_expert, order, 1000, 1) == 0 && p.at(1, 3) == RamPlaces::kNowhere, "too little room holds nobody");
    // 640 + 512 + 512 + 512 beside a spare of 640 and one of 512
    check(p.open(bytes, n_expert, order, 3400, 1) == 3328 && p.started().size() == 4, "as many as fit beside the spares");
    check(p.at(1, 3) != RamPlaces::kNowhere && p.at(0, 2) != RamPlaces::kNowhere && p.at(2, 0) != RamPlaces::kNowhere && p.at(0, 1) != RamPlaces::kNowhere && p.at(1, 0) == RamPlaces::kNowhere,
          "the first of the order are held");
    check(p.at(0, 2) == p.at(0, 1) + 512, "neighbours in the file are neighbours in RAM");
    check(p.empty() == 2, "a spare for each size");

    // (0, 1) goes to the card and (1, 0) comes back: it takes the spare, and the place left is too small for (1, 1)
    check(p.enter(1, 0) == 2176 && p.empty() == 1, "a large one takes the large spare");
    const uint64_t left = p.at(0, 1);
    p.leave(0, 1);
    p.leave(0, 1);
    check(p.empty() == 2 && p.at(0, 1) == RamPlaces::kNowhere, "a place is left once");
    check(p.enter(1, 1) == RamPlaces::kNowhere && p.empty() == 2, "no place that is too small");
    check(p.enter(2, 2) == 2816 && p.enter(2, 3) == left && p.at(2, 3) == left && p.room_of(2, 3) == 512, "any layer's of that size may have it");

    // the smallest that is large enough
    p.leave(1, 3);
    p.leave(2, 0);
    check(p.enter(0, 0) != RamPlaces::kNowhere && p.room_of(0, 0) == 512 && p.enter(1, 2) != RamPlaces::kNowhere, "a small one leaves the large place alone");

    // (0, 0) goes to the card and its place to the one that comes back from there
    const uint64_t place = p.at(0, 0);
    check(p.hand_over({0, 0}, {1, 1}) == RamPlaces::kNowhere && p.at(0, 0) == place, "a place too small is not handed over");
    check(p.hand_over({0, 0}, {2, 1}) == place && p.at(2, 1) == place && p.at(0, 0) == RamPlaces::kNowhere, "one large enough is");
    check(p.hand_over({0, 0}, {2, 2}) == RamPlaces::kNowhere, "who has none hands none over");

    // each size has spares of its own, however near another is
    const std::vector<uint64_t> apart = {512, 1024, 500};
    check(RamPlaces::spare_bytes(apart, 2) == 2 * (1024 + 512 + 500) && p.open(apart, n_expert, order, 1 << 20, 2) == 6 * (512 + 1024 + 500) && p.empty() == 6 && p.spares() == 6,
          "two spares for each size");
    p.leave(0, 3);
    check(p.enter(0, 3) != RamPlaces::kNowhere && p.room_of(0, 3) == 512 && p.empty() == 6, "a small one takes a small spare");
    // as many change places as there are spares, again and again: each finds one, whatever the others' size
    bool found = true;
    for (int r = 0; r < 12; ++r) {
        const int a = r % 2 ? 0 : 2, i = r / 2 % 2;
        p.leave(a, i), p.leave(a, i + 2);
        found &= p.enter(a, i) != RamPlaces::kNowhere && p.enter(a, i + 2) != RamPlaces::kNowhere && p.room_of(a, i) == apart[static_cast<size_t>(a)];
    }
    check(found && p.empty() == 6, "places of near sizes do not run out");

    // room for all: everyone, in one run as in the file
    check(p.open(bytes, n_expert, order, 6656, 0) == 6656 && p.started().size() == order.size() && p.empty() == 0, "room for all holds all");
    check(p.at(0, 0) == 0 && p.at(1, 0) == 2048 && p.at(2, 3) == 6656 - 512, "laid out as the file is");

    if (failed == 0) std::printf("ram_places_test: ok\n");
    return failed == 0 ? 0 : 1;
}
