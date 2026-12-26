// src/oldgpu/host_share.hpp - which of a long feed's experts that are off the card the CPU computes with the card's
// integers (prompt_host) while the link brings the others.  Three work at once on such a layer: the link, the CPU and the
// card, which computes every other expert.  The CPU gets experts, those with the fewest rows first, as long as the last of
// the three ends sooner by the times they took in the layers before: each expert spares the link an upload and the card its
// products.  An expert's output has the same bits on either side.  Free of CUDA, so a CPU test drives it.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

namespace basalt::oldgpu {

class HostShare {
public:
    static constexpr double kExpertUs = 59.0;    ///< all the CPU's threads reading and unpacking 1 MB of an expert, until timed
    static constexpr double kRowUs = 10.0;       ///< a row with 1 MB
    static constexpr double kStepsUs = 300.0;    ///< the card's two steps between the CPU's, until timed
    static constexpr double kMostSlow = 64.0;    ///< against the first guess
    static constexpr double kWorth = 0.01;       ///< the part of a layer's time a share has to save: less is noise
    static constexpr int kAgain = 8, kMostAgain = 256;   ///< layers without a share until the CPU is timed anew
    static constexpr int kFirst = 4;             ///< times that count alike, before the later ones are followed
    static constexpr int kTimed = 7;             ///< one layer in so many has the card timed: not a divisor of the usual numbers of layers
    static constexpr double kLook = 0.005;       ///< the part of those layers' time that may cost

    /// `threads`: the CPU's, each of which computes whole experts, so a share of few leaves some idle. `part`: the CPU's part
    /// of the experts off the card as the user set it, 0 to 1; below 0: by the measured times.
    void open(int threads, double part) { threads_ = std::max(threads, 1), part_ = part; }

    /// What the CPU needs for `experts` of `bytes` each with `rows` rows in all, `most` in the one that has the most.
    double cpu_us(int experts, int64_t rows, int32_t most, uint64_t bytes) const { return slow_ * guess(experts, rows, most, bytes); }
    double steps_us() const { return steps_us_; }
    /// What the card needs for `experts` with `rows` rows in all, 0 until timed.
    double card_us(int64_t experts, int64_t rows) const { return card_part_ * card_.us(static_cast<double>(experts), static_cast<double>(rows)); }

    struct Layer {
        uint64_t bytes = 0;       ///< an expert's
        double link_us = 0.0;     ///< an expert's upload
        double busy_us = 0.0;     ///< what the link brings first; below 0: the time it has had already
        int64_t experts = 0;      ///< all of the layer's that have rows, those on the card included
        int64_t rows = 0;         ///< theirs
        int64_t most_rows = 0;    ///< the CPU takes at a time
        int missing = 0;          ///< all experts off the card, of which the user sets a part; at least `n` (to_link)
    };
    /// Of `n` experts off the card, those with the most rows first, how many the link takes; the CPU computes the others.
    int to_link(const int32_t* rows, int n, const Layer& l) const {
        const int least_k = part_ < 0.0 ? 0 : std::max(0, n - static_cast<int>(std::lround(part_ * std::max(l.missing, n))));
        const double alone = without(n, l);
        int best = n;
        double least = alone;
        int64_t sum = 0;
        for (int k = n - 1; k >= least_k; --k) {   // the experts from k on are the CPU's
            sum += rows[k];
            if (sum > l.most_rows) break;
            const double us = std::max({l.busy_us + k * l.link_us, card_us(l.experts - (n - k), l.rows - sum), steps_us_ + cpu_us(n - k, sum, rows[k], l.bytes)});
            if (part_ >= 0.0 || us < least) least = us, best = k;
        }
        return part_ >= 0.0 || least < (1.0 - kWorth) * alone ? best : n;
    }

    /// to_link() left the CPU nothing, once a layer: whether it is time to look at the CPU anew. Only layers in which a
    /// faster one would have had a share count; the waits grow while it stays too slow, and with what a look costs.
    bool due(const int32_t* rows, int n, const Layer& l) {
        if (part_ >= 0.0) return false;
        const double alone = without(n, l);
        int64_t sum = 0;
        int most = 0;
        for (; most < n && sum + rows[n - 1 - most] <= l.most_rows; ++most) sum += rows[n - 1 - most];
        if (std::max({l.busy_us + (n - most) * l.link_us, card_us(l.experts - most, l.rows - sum), steps_us_}) < (1.0 - kWorth) * alone) ++without_, without_us_ += alone;
        if (without_ < wait_ || n == 0) return due_;
        const auto [some, its] = look(rows, n, l);
        return due_ = some > 0 && steps_us_ + cpu_us(some, its, rows[n - some], l.bytes) - alone <= kLook * without_us_;
    }
    /// When it is: how many of the `n` experts the CPU takes all the same, one for each thread at most. Else none.
    int again(const int32_t* rows, int n, const Layer& l) {
        const int some = due_ ? look(rows, n, l).first : 0;
        if (some == 0) return 0;
        without_ = 0, without_us_ = 0.0, wait_ = std::min(2 * wait_, kMostAgain);
        due_ = false, looks_ = true;
        return some;
    }
    int threads() const { return threads_; }
    /// By the measured times, not by the user's part.
    bool measured() const { return part_ < 0.0; }

    /// The CPU needed `us` for `experts` of `bytes` each with `rows` rows in all, `most` in one, and waited `steps_us` for the card between.
    void took(int experts, int64_t rows, int32_t most, uint64_t bytes, double us, double steps_us) {
        if (experts > 0) {
            const double now = us / guess(experts, rows, most, bytes);
            // what a look finds counts in full, up to four times the time expected: the next one comes late, and sets a
            // layer right that something else held up
            const bool looked = std::exchange(looks_, false);
            if (!looked || now < 0.8 * slow_) wait_ = kAgain;
            slow_ = std::min(kMostSlow, looked ? std::min(now, 4.0 * slow_) : follow(slow_, now, taken_));
        }
        steps_us_ = follow(steps_us_, steps_us, taken_);
        taken_ = std::min(taken_ + 1, kFirst);
    }
    /// Once a layer: whether to time the card's products of this one. Not the very first, in which everything runs for the
    /// first time, then a few in a row.
    bool time_card() {
        const unsigned n = layers_++;
        return part_ < 0.0 && n > 0 && (n <= static_cast<unsigned>(kFirst) || n % kTimed == 0);
    }
    /// A card needed `us` for launches of `experts` with `rows` rows in all, its waits for the link not counted.
    void card_took(int64_t experts, int64_t rows, double us) {
        if (experts > 0) card_.add(static_cast<double>(experts), static_cast<double>(rows), us);
    }
    /// Of the time two cards took for a layer, the part of the one that took longer; 1 with one card.
    void card_part(double part) { card_part_ = follow(card_part_, part, parts_), parts_ = std::min(parts_ + 1, kFirst); }

private:
    /// The layer's time with nothing on the CPU.
    double without(int n, const Layer& l) const { return std::max(l.busy_us + n * l.link_us, card_us(l.experts, l.rows)); }

    /// A time for an expert and one for a row, by least squares over the launches timed, the last ones counting most.
    class PerExpert {
    public:
        void add(double e, double r, double us) {
            if (const double usual = this->us(e, r); usual > 0.0) us = std::min(us, 4.0 * usual);
            constexpr double kKeep = 63.0 / 64.0;
            ee_ = kKeep * ee_ + e * e, er_ = kKeep * er_ + e * r, rr_ = kKeep * rr_ + r * r, et_ = kKeep * et_ + e * us, rt_ = kKeep * rt_ + r * us;
            const double det = ee_ * rr_ - er_ * er_;
            if (det > 1e-6 * ee_ * rr_) expert_ = (et_ * rr_ - rt_ * er_) / det, row_ = (rt_ * ee_ - et_ * er_) / det;
            else expert_ = 0.0, row_ = rt_ / rr_;   // launches of one kind only
            if (expert_ < 0.0) expert_ = 0.0, row_ = rt_ / rr_;
            if (row_ < 0.0) row_ = 0.0, expert_ = et_ / ee_;
        }
        double us(double e, double r) const { return expert_ * e + row_ * r; }

    private:
        double ee_ = 0.0, er_ = 0.0, rr_ = 0.0, et_ = 0.0, rt_ = 0.0, expert_ = 0.0, row_ = 0.0;
    };

    /// One layer held up by something else counts for little: a time above twice the usual one is taken as that.
    /// Of the first ones, `n` before this, nothing is usual yet: their mean.
    static double follow(double usual, double now, int n) {
        return n < kFirst ? usual + (now - usual) / (n + 1) : usual + (std::min(now, 2.0 * usual) - usual) / 4.0;
    }
    /// The experts of a look, and their rows.
    std::pair<int, int64_t> look(const int32_t* rows, int n, const Layer& l) const {
        int some = 0;
        int64_t sum = 0;
        for (; some < std::min(n, threads_) && sum + rows[n - 1 - some] <= l.most_rows; ++some) sum += rows[n - 1 - some];
        return {some, sum};
    }
    double guess(int experts, int64_t rows, int32_t most, uint64_t bytes) const {
        const double all = kExpertUs * experts + kRowUs * static_cast<double>(rows), longest = threads_ * (kExpertUs + kRowUs * most);
        return static_cast<double>(bytes) * 1e-6 * std::max(all, longest);
    }

    int threads_ = 1;
    double part_ = -1.0;
    double slow_ = 1.0;          // the CPU's time against the first guess
    double steps_us_ = kStepsUs;
    PerExpert card_;
    double card_part_ = 1.0;
    int taken_ = 0, parts_ = 0;         // times of the CPU and of the cards' parts, up to kFirst
    unsigned layers_ = 0;               // that time_card() was asked for
    int without_ = 0, wait_ = kAgain;   // layers without a share, and how many of them until the next look
    double without_us_ = 0.0;           // their time
    bool due_ = false, looks_ = false;   // a look is to come, or under way
};

/// One for long chunks and one for short turns: the CPU waits for the card's steps behind the chunk's own kernels, which are
/// as long as the chunk has rows, and an expert has few rows in a short turn.
class HostShares {
public:
    static constexpr int kLongRows = 512;
    void open(int threads, double part) { by_[0].open(threads, part), by_[1].open(threads, part); }
    bool measured() const { return by_[0].measured(); }
    HostShare& of(int chunk_rows) { return by_[chunk_rows < kLongRows ? 0 : 1]; }

private:
    HostShare by_[2];
};

}  // namespace basalt::oldgpu
