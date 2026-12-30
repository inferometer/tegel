// src/models/hy4flash/oldgpu/split_cut.hpp - what each card of a split has for its layers, for core::layer_cut().
#pragma once

#include "basalt/core/layer_cut.hpp"

#include <vector>

namespace basalt::models::hy4flash::oldgpu {

/// What a card takes for the layers it was counted with, and of that what a long chunk borrows of the experts' places.
struct CardNeed {
    double all = 0.0, lent = 0.0;
};

/// The rooms of both cards, counted at the cut `even`: the first with the layers [0, even), the second with [even, all of
/// them). `free`: bytes free on a card; `need(card, first, last, out)` counts a card with such layers, or says false. What a
/// card needs beside its layers hardly changes with the cut, so layer_cut() may move it.
template <class Count>
bool cut_rooms(const std::vector<core::CutLayer>& layers, int even, const double (&free)[2], const Count& need, core::CutCard (&card)[2]) {
    const int ends[] = {0, even, static_cast<int>(layers.size())};
    for (int i = 0; i < 2; ++i) {
        CardNeed n;
        if (!need(i, ends[i], ends[i + 1], n)) return false;
        double beside = n.all - n.lent;
        for (int l = ends[i]; l < ends[i + 1]; ++l) beside -= layers[static_cast<size_t>(l)].dense + layers[static_cast<size_t>(l)].grows;
        card[i].room = free[i] - beside, card[i].lent = card[i].keeps = n.lent;
    }
    return true;
}

}  // namespace basalt::models::hy4flash::oldgpu
