// src/oldgpu/miss_share.hpp - what to do about the experts a layer misses while decoding.  The CPU computes
// some where they are and the card the others once their weights have crossed the link, both at once; and while a layer's
// other stages run, the link brings what the next one is likely to miss.  Free of CUDA, so a CPU test drives it.  An
// expert's output has the same bits on either side, so these choices move nothing but time.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::oldgpu {

class MissShare {
public:
    static constexpr double kCardUs = 30.0;       ///< the card's launches after the weights have arrived
    static constexpr double kCpuRate = 20000.0;   ///< bytes a microsecond, until the CPU has been timed
    static constexpr double kStagesUs = 300.0;    ///< a layer's other stages, until they have been
    static constexpr int kMostAhead = 6;          ///< experts sent for the next layer

    /// `layer_bytes`: one expert of each layer.  `link_rate`: bytes a microsecond to the card, 0 leaves all to the CPU.
    void open(const std::vector<uint64_t>& layer_bytes, double link_rate) {
        cpu_us_.clear(), link_us_.clear();
        link_ = link_rate > 0.0;
        for (const uint64_t bytes : layer_bytes) {
            cpu_us_.push_back(static_cast<double>(bytes) / kCpuRate);
            link_us_.push_back(link_ ? static_cast<double>(bytes) / link_rate : 0.0);
        }
        stages_us_.assign(layer_bytes.size(), kStagesUs);
    }
    bool link() const { return link_; }
    const std::vector<double>& link_us() const { return link_us_; }

    /// How many of `misses` experts the card takes for the layer to be done soonest, the link being `busy` for that long.
    int to_card(int64_t layer, int misses, double busy) const {
        if (!link()) return 0;
        const double cpu = cpu_us_[at(layer)], send = link_us_[at(layer)];
        int best = 0;
        double least = misses * cpu;
        for (int n = 1; n <= misses; ++n) {
            const double us = std::max((misses - n) * cpu, busy + n * send + kCardUs);
            if (us < least) least = us, best = n;
        }
        return best;
    }

    /// Whether the CPU, with `on_cpu` of the layer's experts already, ends sooner with one more than the card with one that
    /// lands in `rest`.
    bool sooner_on_cpu(int64_t layer, int on_cpu, double rest) const { return (on_cpu + 1) * cpu_us_[at(layer)] < rest + kCardUs; }

    /// How many experts the link can bring for the layer after `layer` by the time that one routes, with `on_cpu` of this
    /// layer's experts yet to be computed: whole ones, for a late one holds that layer up.  None after the last layer.
    int ahead(int64_t layer, int on_cpu, double busy) const {
        if (!link() || at(layer + 1) >= link_us_.size() || link_us_[at(layer + 1)] <= 0.0) return 0;
        const double window = std::max(on_cpu * cpu_us_[at(layer)], busy) + stages_us_[at(layer + 1)];
        return std::clamp(static_cast<int>((window - busy) / link_us_[at(layer + 1)]), 0, kMostAhead);
    }

    /// The CPU computed `experts` of the layer's in `us`; its other stages took `us`.
    void cpu_took(int64_t layer, int experts, double us) {
        if (experts > 0) follow(cpu_us_[at(layer)], us / experts);
    }
    void stages_took(int64_t layer, double us) { follow(stages_us_[at(layer)], us); }

private:
    static size_t at(int64_t layer) { return static_cast<size_t>(layer); }
    /// One slow run counts as four times the usual at most.
    static void follow(double& usual, double us) { usual += (std::min(us, 4.0 * usual) - usual) / 8.0; }
    bool link_ = false;
    std::vector<double> cpu_us_, link_us_, stages_us_;   // an expert's by layer, and a layer's
};

}  // namespace basalt::oldgpu
