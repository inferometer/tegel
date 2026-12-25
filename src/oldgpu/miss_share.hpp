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
    static constexpr double kHeldUs = 12.0;       ///< the card computes an expert it holds: 10 to 12 on RTX 30, RTX 20 and GTX 10
    static constexpr double kGuessUs = 20.0;      ///< a guess costs this: its share of a router and of the link
    static constexpr double kCpuRate = 20000.0;   ///< bytes a microsecond, until the CPU has been timed
    static constexpr double kStagesUs = 300.0;    ///< a layer's other stages, until they have been
    static constexpr double kRight = 0.5;         ///< the part of the guesses that is used, until some have been sent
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
        saves_us_.assign(layer_bytes.size(), 4.0 * kGuessUs);
        guesses_.assign(layer_bytes.size(), 1);
        right_ = kRight;
    }
    bool link() const { return link_; }
    const std::vector<double>& link_us() const { return link_us_; }

    /// How many of `misses` experts the card takes for the layer to be done soonest, the link being `busy` for that long and
    /// the card with `held` experts of its own.
    int to_card(int64_t layer, int misses, double busy, int held = 0) const {
        if (!link()) return 0;
        const double cpu = cpu_us_[at(layer)], send = link_us_[at(layer)];
        int best = 0;
        double least = layer_us(layer, misses, held);
        for (int n = 1; n <= misses; ++n) {
            const double us = std::max((misses - n) * cpu, std::max(busy + n * send, held * kHeldUs) + kCardUs);
            if (us < least) least = us, best = n;
        }
        return best;
    }

    /// Whether the layer, with `on_cpu` experts for the CPU and `held` for the card already, ends sooner with one more for the
    /// CPU than with one for the card that lands in `rest`.
    bool sooner_on_cpu(int64_t layer, int on_cpu, int held, double rest) const {
        return layer_us(layer, on_cpu + 1, held) < std::max(rest, held * kHeldUs) + kCardUs;
    }

    /// Whether guesses for the layer save more than they cost.  They end at three quarters of the cost and begin at five, so
    /// that a layer near it does not change from token to token.
    bool guess_pays(int64_t layer) const { return link() && at(layer) < guesses_.size() && guesses_[at(layer)] != 0; }
    /// How many experts the link can bring for the layer after `layer` by the time that one routes: whole ones, for a late one
    /// holds that layer up.  This layer has `on_cpu` experts yet to be computed and waits `holds` for others on their way; the
    /// link is `busy` for that long, with these and with what no layer waits for.  None after the last layer.
    int ahead(int64_t layer, int on_cpu, double holds, double busy) const {
        if (!link() || at(layer + 1) >= link_us_.size() || link_us_[at(layer + 1)] <= 0.0) return 0;
        const double window = std::max(on_cpu * cpu_us_[at(layer)], holds) + stages_us_[at(layer + 1)];
        return std::clamp(static_cast<int>((window - busy) / link_us_[at(layer + 1)]), 0, kMostAhead);
    }

    /// The CPU computed `experts` of the layer's in `us`; its other stages took `us`.
    void cpu_took(int64_t layer, int experts, double us) {
        if (experts > 0) follow(cpu_us_[at(layer)], us / experts);
    }
    void stages_took(int64_t layer, double us) { follow(stages_us_[at(layer)], us); }
    /// Of the layer's `experts` the tier lacked `misses`; of the `sent` guesses for it `used` were among them.
    void missed(int64_t layer, int experts, int misses, int sent, int used) {
        const int held = experts - misses;
        const double save = misses > 0 ? layer_us(layer, misses, held) - layer_us(layer, misses - 1, held + 1) : 0.0;
        saves_us_[at(layer)] += (std::max(save, 0.0) - saves_us_[at(layer)]) / 16.0;
        // without guesses it goes back slowly, so that they are tried again
        right_ += sent > 0 ? (static_cast<double>(used) / sent - right_) / 64.0 : (kRight - right_) / 8192.0;
        guesses_[at(layer)] = saves_us_[at(layer)] * right_ >= (guesses_[at(layer)] != 0 ? 0.75 : 1.25) * kGuessUs;
    }

private:
    /// The CPU's experts beside the card's.
    double layer_us(int64_t layer, int on_cpu, int held) const { return std::max(on_cpu * cpu_us_[at(layer)], held * kHeldUs); }
    static size_t at(int64_t layer) { return static_cast<size_t>(layer); }
    /// One slow run counts as four times the usual at most.
    static void follow(double& usual, double us) { usual += (std::min(us, 4.0 * usual) - usual) / 8.0; }
    bool link_ = false;
    std::vector<double> cpu_us_, link_us_, stages_us_;   // an expert's by layer, and a layer's
    std::vector<double> saves_us_;                       // by layer: one miss less
    std::vector<uint8_t> guesses_;                       // by layer: whether they go on
    double right_ = 0.0;                                 // the part of the guesses that is used
};

}  // namespace basalt::oldgpu
