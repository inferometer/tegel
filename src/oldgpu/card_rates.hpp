// src/oldgpu/card_rates.hpp - what a card does in a second, timed in a few milliseconds before a model's stages open: its
// link from the host and its products for a prompt's chunk. A two-card split cuts the layers by them (core::layer_cut) and
// the experts' tier shares a long feed's uploads by the same link rate (RoutedExperts::Setup::link).
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace basalt::oldgpu {

/// The work a second of `run`, which enqueues `work` on `s` of the current card and says whether it could: the best of
/// `rounds`, of which the first ones wake the card's clocks. 0 where a round fails.
template <class Run>
double best_rate(cudaStream_t s, double work, int rounds, Run&& run) {
    double best = 0.0;
    for (int round = 0; round < rounds; ++round) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!run() || cudaStreamSynchronize(s) != cudaSuccess) return 0.0;
        best = std::max(best, work / std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    return best;
}

/// Bytes a second the current card takes from page-locked memory; 0 where it cannot tell.
double link_rate(cudaStream_t s);

/// Weights times rows a second of the current card's products for a long prompt chunk (Dense::run at Dense::kPiece rows)
/// with a matrix of the pack, `host` its [n_out][n_in] rows in `type`. `cores`, `half_cores`: as the model's chunks ask
/// for them (Dense::run, Dense::Room). 0 where it cannot tell.
double product_rate(cudaStream_t s, int type, const uint8_t* host, int n_out, int n_in, bool cores, bool half_cores);

}  // namespace basalt::oldgpu
