// src/oldgpu/card_rates.hpp - what a card does in a second, timed in a few milliseconds before a model's stages open: its
// link from the host and its products for a prompt's chunk. A two-card split cuts the layers by them (core::layer_cut) and
// the experts' tier shares a long feed's uploads by the same link rate (RoutedExperts::Setup::link).
#pragma once

#include "oldgpu/mla.hpp"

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

/// `seconds` of `run` on `s`, so that a card that was idle has raised its clock (kClockWait) before it is timed; false where a round fails.
template <class Run>
bool warm_up(cudaStream_t s, double seconds, Run&& run) {
    for (const auto t0 = std::chrono::steady_clock::now(); std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds;)
        if (!run() || cudaStreamSynchronize(s) != cudaSuccess) return false;
    return true;
}

/// Bytes a second the current card takes from page-locked memory; 0 where it cannot tell.
double link_rate(cudaStream_t s);

/// Weights times rows a second of the current card's products for a long prompt chunk (Dense::run at Dense::kPiece rows)
/// with a matrix of the pack, `host` its [n_out][n_in] rows in `type`. `cores`, `half_cores`: as the model's chunks ask
/// for them (Dense::run, Dense::Room). 0 where it cannot tell.  `warm`: seconds of the same work before the timing; a card
/// that was idle raises its clock only after some work (kClockWait), and a prompt runs at the raised one.
double product_rate(cudaStream_t s, int type, const uint8_t* host, int n_out, int n_in, bool cores, bool half_cores, double warm = 0.0);

/// Rows a second of a long prompt over which the current card attends, `rows` a launch and `cells` cells each, FP16 rows:
/// mla::attend_cores() with `cores` where the card has them, else mla::attend(). 0 where it cannot tell.
double attention_rate(cudaStream_t s, const mla::Shape& shape, int cells, int rows, bool cores);

/// Multiply-adds a second of the current card's FP16 tensor cores with FP32 sums (`wide`) and with FP16 sums (`half`),
/// products of eight terms on registers; zeros without the cores. Some cards sum in FP32 at half the rate of FP16 sums
/// (an RTX 3070 and an RTX 2070 SUPER did, an RTX 3060 and an RTX A4000 did not): a kernel that may take either form
/// chooses by these, never by a card's name.
struct CoreSums {
    double wide = 0.0, half = 0.0;
};
CoreSums core_sum_rates(cudaStream_t s, double warm = 0.0);

/// Work after which an idle card's clock has risen.  Timed in groups of 27 to 43 ms, an RTX 3070 gave 12,780 G weights a
/// second for 136 ms and 14,080 from 163 ms on (1,725 to 1,950 MHz), an RTX 2070 SUPER 8,080 for 173 ms and 9,660 from
/// 211 ms on (1,605 to 1,995 MHz).
inline constexpr double kClockWait = 0.3;

}  // namespace basalt::oldgpu
