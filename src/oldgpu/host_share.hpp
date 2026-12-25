// src/oldgpu/host_share.hpp - which of a long feed's experts that are off the card the CPU computes with the card's
// integers (prompt_host) while the link brings the others.  Both work at once, so the CPU takes those with the fewest
// rows until both would end together, by the times its last layers took: a busy CPU gets less, a slow one nothing.
// An expert's output has the same bits on either side.  Free of CUDA, so a CPU test drives it.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::oldgpu {

class HostShare {
public:
    static constexpr double kExpertUs = 59.0;    ///< the CPU's threads reading and unpacking 1 MB of an expert, until timed
    static constexpr double kRowUs = 10.0;       ///< a row with 1 MB
    static constexpr double kStepsUs = 300.0;    ///< the card's two steps between the CPU's, until timed
    static constexpr double kMostSlow = 64.0;    ///< against the first guess
    /// The CPU's time for its share against the links' time for the same experts, at most. The division below takes the
    /// links for the layer's bound; where the card is, a share that costs the CPU several times what it saves the links
    /// holds the layer up. Counted (26b0ec12d): 4.3 in Nemotron Cascade 3's 4,096-row chunks on one card, which that share
    /// made 12 to 16 % slower; 0.5 to 1.1 in its 300-token turns and in NemoChonk's turns and chunks, which it made faster.
    static constexpr double kMostLinks = 2.0;

    /// What the CPU needs for `experts` of `bytes` each with `rows` rows in all.
    double cpu_us(int experts, int64_t rows, uint64_t bytes) const { return slow_ * guess(experts, rows, bytes); }
    double steps_us() const { return steps_us_; }

    /// Of `n` experts of `bytes` each, those with the most rows first, how many the link takes.  It needs `link_us` for
    /// each after `busy_us`; the CPU computes the others, of at most `most_rows` rows in all, or none where that share
    /// would take it more than kMostLinks times as long as the links.
    int to_link(const int32_t* rows, int n, uint64_t bytes, double link_us, double busy_us, int64_t most_rows) const {
        int best = n;
        double least = busy_us + n * link_us, cpu = 0.0;
        int64_t sum = 0;
        for (int k = n - 1; k >= 0; --k) {   // the experts from k on are the CPU's
            sum += rows[k];
            if (sum > most_rows) break;
            const double share = cpu_us(n - k, sum, bytes), us = std::max(busy_us + k * link_us, steps_us_ + share);
            if (us < least) least = us, best = k, cpu = share;
        }
        return cpu > kMostLinks * (n - best) * link_us ? n : best;
    }

    /// The CPU needed `us` for `experts` of `bytes` each with `rows` rows in all, and waited `steps_us` for the card between.
    void took(int experts, int64_t rows, uint64_t bytes, double us, double steps_us) {
        // one layer held up by something else counts for little: a time above twice the usual one is taken as that
        if (experts > 0) slow_ = std::min(kMostSlow, slow_ + (std::min(us / guess(experts, rows, bytes), 2.0 * slow_) - slow_) / 4.0);
        steps_us_ += (std::min(steps_us, 2.0 * steps_us_) - steps_us_) / 4.0;
    }
    /// A layer left the CPU nothing: its time drifts to the first guess, so that it is tried again.
    void idle() { slow_ += (1.0 - slow_) / 256.0; }

private:
    static double guess(int experts, int64_t rows, uint64_t bytes) {
        return static_cast<double>(bytes) * 1e-6 * (kExpertUs * experts + kRowUs * static_cast<double>(rows));
    }

    double slow_ = 1.0;   // the CPU's time against the first guess
    double steps_us_ = kStepsUs;
};

}  // namespace basalt::oldgpu
