// src/oldgpu/work_ahead.hpp - how many drafts a window takes where two cards hold a model's layers one after the other, and how
// many of the drafts after them the first card computes meanwhile.
//
// A block drafter gives more drafts than a window verifies. While the second card has the window, the first one is idle, so
// it goes on with the rows that follow in the block. When the whole window holds and the next token is the block's too, the
// next window has its first half behind it and needs no new block: that saves the first card's part and the drafter's. Else
// the rows are overwritten, like rejected drafts.
//
// Both widths are chosen together, for the most tokens a millisecond expected from the round and the one it prepares: a
// window as wide as its drafts allow would leave the doubtful draft to the rows ahead. Times are the ones each card took for
// each width, chances what the drafter's stated ones turned out to be worth.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

namespace basalt::oldgpu {

class WorkAhead {
public:
    static constexpr int kRows = 16;    ///< of a window
    static constexpr int kAhead = 4;    ///< more gained nothing in simulated rounds
    enum Card { kFirst, kSecond };
    struct Widths { int window = 1, ahead = 0; };

    /// The widths for a block of `n` drafts with these stated chances; the window has `most` rows at most.
    Widths choose(const float* chance, int n, int most) const {
        const Chances c(*this, chance, n);
        Widths best;
        double rate = 0.0;
        for (int t = 1; t <= std::min({most, n + 1, kRows}); ++t)
            for (int k = 0; k <= std::min(kAhead, n + 1 - t); ++k)
                if (const double r = c.tokens(t, k) / ms(t, k, c.held[at(t)], true); r > rate) rate = r, best = {t, k};
        return best;
    }
    /// The rows ahead of a window of `window` rows; `done`: the first card has computed the window already.
    int ahead(const float* chance, int n, int window, bool done) const {
        const Chances c(*this, chance, n);
        int best = 0;
        double rate = 0.0;
        for (int k = 0; k <= std::min(kAhead, n + 1 - window); ++k)
            if (const double r = c.tokens(window, k) / ms(window, k, c.held[at(window)], !done); r > rate) rate = r, best = k;
        return best;
    }

    void took(Card card, int rows, double ms) {
        if (rows < 1 || rows > kRows || ms <= 0.0) return;
        double& t = took_[card][at(rows)];
        t = t > 0.0 ? t + kNew * (ms - t) : ms;
    }
    void drafting_took(double ms) { draft_ = draft_ > 0.0 ? draft_ + kNew * (ms - draft_) : ms; }
    /// The times learned so far, for a file that keeps them, and handed back to a start that does not take them; false: not such a list.
    std::vector<double> times() const {
        std::vector<double> v{draft_};
        for (const auto& card : took_) v.insert(v.end(), card.begin() + 1, card.end());
        return v;
    }
    bool times(const std::vector<double>& v) {
        if (v.size() != 1 + 2 * static_cast<size_t>(kRows)) return false;
        draft_ = v[0];
        for (size_t card = 0; card < 2; ++card) std::copy_n(v.begin() + 1 + static_cast<std::ptrdiff_t>(card * kRows), kRows, took_[card].begin() + 1);
        return true;
    }
    /// A draft stated at `chance`, after drafts that held, was the text's next token or not.
    void judged(float chance, bool held) {
        Bin& b = bins_[bin(chance)];
        b.held = kKept * b.held + (held ? 1.0 : 0.0), b.n = kKept * b.n + 1.0;
    }

    double rate(float chance) const {
        const Bin& b = bins_[bin(chance)];
        return (b.held + kStated * std::clamp(static_cast<double>(chance), 0.0, 1.0)) / (b.n + kStated);
    }
    /// What `rows` rows take on a card: as measured, or from the nearest width that was.
    double card_ms(Card card, int rows) const {
        const auto& t = took_[card];
        for (int d = 0; d < kRows; ++d)
            for (const int r : {rows - d, rows + d})
                if (r >= 1 && r <= kRows && t[at(r)] > 0.0) return t[at(r)] * shape(rows) / shape(r);
        return shape(rows);
    }

private:
    static constexpr double kNew = 0.2, kKept = 0.98;
    static constexpr double kStated = 10.0;   ///< judged drafts the stated chance counts for
    static constexpr int kBins = 9;
    struct Bin { double held = 0.0, n = 0.0; };
    struct Chances {   // held[i]: drafts 0 to i - 1 all hold
        std::array<double, kRows + kAhead + 1> held{};
        Chances(const WorkAhead& w, const float* chance, int n) {
            held[0] = 1.0;
            for (size_t i = 1; i < held.size() && static_cast<int>(i) <= n; ++i) held[i] = held[i - 1] * w.rate(chance[i - 1]);
        }
        /// Expected from the window's rows and the rows ahead: the first row's is certain.
        double tokens(int window, int ahead) const {
            double all = 0.0;
            for (int i = 0; i < window + ahead; ++i) all += held[at(i)];
            return all;
        }
    };
    static size_t at(int rows) { return static_cast<size_t>(rows); }
    static double shape(int rows) { return 1.0 + 0.2 * (rows - 1); }
    static size_t bin(float c) {
        constexpr std::array<float, kBins - 1> edge = {0.3f, 0.5f, 0.7f, 0.8f, 0.9f, 0.95f, 0.98f, 0.995f};
        return static_cast<size_t>(std::upper_bound(edge.begin(), edge.end(), c) - edge.begin());
    }
    /// The round's time and, with the chance `hit`, that of the next one, which the rows ahead prepare.
    double ms(int window, int ahead, double hit, bool first) const {
        const double draft = draft_ > 0.0 ? draft_ : 0.3 * (card_ms(kFirst, 1) + card_ms(kSecond, 1)), second = card_ms(kSecond, window);
        const double round = (first ? card_ms(kFirst, window) : 0.0) + second + draft;
        if (ahead == 0) return round;
        // longer than the second card's window, the rows ahead hold up the next one; a miss has the drafter's time as well
        const double late = std::max(0.0, card_ms(kFirst, ahead) - second);
        return round + hit * (late + card_ms(kSecond, ahead)) + (1.0 - hit) * std::max(0.0, late - draft);
    }

    std::array<double, kRows + 1> took_[2]{};
    double draft_ = 0.0;
    std::array<Bin, kBins> bins_{};
};

}  // namespace basalt::oldgpu
