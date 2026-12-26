// src/oldgpu/mlp_pace.hpp - who has a part in a few rows of the MLPs that lie in host memory: the CPU, the link that brings
// an MLP to the card, or both at once. It follows the times both took. The CPU's time for a row count it has not had yet
// comes from the row counts it has had, so a drafter's windows of many lengths cost no walks of their own. Free of CUDA, so
// a CPU test drives it. The same purpose as host_share.hpp serves for a long feed's experts.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::oldgpu {

class MlpPace {
public:
    static constexpr int kMost = 64;            ///< rows
    static constexpr double kFurther = 0.6;     ///< a further row's part of the first row's time on the CPU, until two row counts are timed
    static constexpr double kWorth = 0.03;      ///< what both together have to save against the link alone: less is noise
    enum Way : uint8_t { kCpu, kBoth, kLink, kWays };

    /// The CPU took `byte` seconds a byte of an MLP for `rows` rows.
    void cpu_took(int rows, double byte) {
        double& to = cpu_[rows];
        to = to == 0 ? byte : to + (byte - to) / 4;
        constexpr double kKeep = 63.0 / 64.0;
        n_ = kKeep * n_ + 1, r_ = kKeep * r_ + rows, rr_ = kKeep * rr_ + static_cast<double>(rows) * rows, t_ = kKeep * t_ + byte, rt_ = kKeep * rt_ + rows * byte;
    }
    /// The CPU's seconds a byte for `rows` rows as timed, 0: not yet. forget(): it is timed anew.
    double timed(int rows) const { return cpu_[rows]; }
    void forget(int rows) { cpu_[rows] = 0; }
    /// The same, for a row count not timed by the line through those that were, the last ones counting most; 0: none was.
    double cpu_byte(int rows) const {
        if (cpu_[rows] > 0) return cpu_[rows];
        if (n_ == 0) return 0;
        const double det = n_ * rr_ - r_ * r_, mean_r = r_ / n_, mean_t = t_ / n_;
        double further = kFurther * mean_t / (1 + kFurther * (mean_r - 1));   // of one more row
        if (det > 1e-6 * n_ * rr_) further = std::max(0.0, (n_ * rt_ - r_ * t_) / det);
        return std::max(mean_t + further * (rows - mean_r), mean_t * std::min(1.0, rows / mean_r));
    }
    /// The way of several rows, the link taking `link_byte` seconds a byte. With c the CPU's time for an MLP and l the link's,
    /// both together need c l / (c + l) an MLP, and c / 3 at least, since two places wait for the CPU; the link alone needs l.
    /// The CPU alone is never the answer here: the link is free to bring what it can.
    Way way(int rows, double link_byte) const {
        const double c = cpu_byte(rows), l = link_byte;
        if (c == 0 || l == 0) return kBoth;   // the first MLP on either side shows its time
        return std::max(c * l / (c + l), c / 3) < (1 - kWorth) * l ? kBoth : kLink;
    }

private:
    double cpu_[kMost + 1] = {};
    double n_ = 0, r_ = 0, rr_ = 0, t_ = 0, rt_ = 0;   // least squares: seconds a byte against the rows
};

}  // namespace basalt::oldgpu
