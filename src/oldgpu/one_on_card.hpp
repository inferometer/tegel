// src/oldgpu/one_on_card.hpp - a place on each card that only one holder in the process has at a time.
#pragma once

#include <atomic>

namespace basalt::oldgpu {

class OneOnCard {
public:
    OneOnCard() = default;
    OneOnCard(const OneOnCard&) = delete;
    OneOnCard& operator=(const OneOnCard&) = delete;
    ~OneOnCard() { leave(); }

    /// Whether this holder has the place of `card` now.
    bool take(int card) {
        if (card == card_) return true;
        leave();
        if (card < 0 || card >= kCards || taken_[card].exchange(true)) return false;
        card_ = card;
        return true;
    }
    void leave() {
        if (card_ >= 0) taken_[card_].store(false);
        card_ = -1;
    }

private:
    static constexpr int kCards = 64;
    inline static std::atomic<bool> taken_[kCards] = {};
    int card_ = -1;
};

}  // namespace basalt::oldgpu
