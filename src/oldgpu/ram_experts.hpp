// src/oldgpu/ram_experts.hpp - routed experts in page-locked RAM, for a machine whose RAM holds only a part of them. The
// others are read from the mapped file. Experts change sides while the model runs: one that went to a card leaves its place
// to one that came back from there or is used more than before.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/core/ram_load.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace basalt::oldgpu {

/// Which expert has which place. A place has the size of the expert it starts with and takes any that is not larger.
class RamPlaces {
public:
    using Expert = std::pair<int32_t, int32_t>;   ///< (layer, expert)

    /// A place for each of the first experts of `order` that `room` bytes hold beside `spares` empty ones for each class of
    /// sizes, all in the order of the file. `bytes`: an expert's, by layer. Returns the bytes of all places.
    uint64_t open(const std::vector<uint64_t>& bytes, int64_t n_expert, const std::vector<Expert>& order, uint64_t room, int spares) {
        *this = {};
        bytes_ = bytes, n_expert_ = n_expert;
        place_.assign(bytes.size() * static_cast<size_t>(n_expert), kNone);
        const std::vector<uint64_t> classes = classes_of(bytes);
        uint64_t at = 0;
        const uint64_t spare = spare_bytes(bytes, spares);
        for (const Expert& e : order) {
            const uint64_t n = bytes[static_cast<size_t>(e.first)];
            if (at + n + spare > room) break;
            at += n;
            held_.push_back(e);
        }
        if (held_.empty()) return 0;
        std::sort(held_.begin(), held_.end());
        at = 0;
        for (const Expert& e : held_) {
            place_[key(e)] = static_cast<int32_t>(at_.size());
            at_.push_back(at), size_.push_back(bytes[static_cast<size_t>(e.first)]);
            at += size_.back();
        }
        for (const uint64_t n : classes)
            for (int i = 0; i < spares; ++i, at += n) {
                empty_.push_back(static_cast<int32_t>(at_.size()));
                at_.push_back(at), size_.push_back(n);
            }
        spares_ = empty();
        return at;
    }

    /// The bytes of open()'s empty places.
    static uint64_t spare_bytes(const std::vector<uint64_t>& bytes, int spares) {
        const std::vector<uint64_t> c = classes_of(bytes);
        return static_cast<uint64_t>(spares) * std::accumulate(c.begin(), c.end(), uint64_t{0});
    }

    static constexpr uint64_t kNowhere = ~uint64_t{0};
    /// The experts open() chose, in the order of the file.
    const std::vector<Expert>& started() const { return held_; }
    /// Where (layer, expert) starts, or kNowhere.
    uint64_t at(int64_t layer, int64_t expert) const {
        const int32_t p = place_of(layer, expert);
        return p == kNone ? kNowhere : at_[static_cast<size_t>(p)];
    }
    int64_t empty() const { return static_cast<int64_t>(empty_.size()); }
    int64_t spares() const { return spares_; }   ///< the empty ones at the start

    void leave(int64_t layer, int64_t expert) {
        const int32_t p = place_of(layer, expert);
        if (p == kNone) return;
        empty_.push_back(p);
        place_[key({static_cast<int32_t>(layer), static_cast<int32_t>(expert)})] = kNone;
    }
    /// The smallest empty place that is large enough, now the expert's, or kNowhere.
    uint64_t enter(int64_t layer, int64_t expert) {
        auto best = empty_.end();
        for (auto p = empty_.begin(); p != empty_.end(); ++p)
            if (size_[static_cast<size_t>(*p)] >= bytes_[static_cast<size_t>(layer)] &&
                (best == empty_.end() || size_[static_cast<size_t>(*p)] < size_[static_cast<size_t>(*best)]))
                best = p;
        if (best == empty_.end()) return kNowhere;
        const int32_t p = *best;
        *best = empty_.back();
        empty_.pop_back();
        place_[key({static_cast<int32_t>(layer), static_cast<int32_t>(expert)})] = p;
        return at_[static_cast<size_t>(p)];
    }
    /// `to` gets the place of `from`, if it is large enough: its start, or kNowhere.
    uint64_t hand_over(const Expert& from, const Expert& to) {
        const int32_t p = place_of(from.first, from.second);
        if (p == kNone || size_[static_cast<size_t>(p)] < bytes_[static_cast<size_t>(to.first)]) return kNowhere;
        place_[key(from)] = kNone;
        place_[key(to)] = p;
        return at_[static_cast<size_t>(p)];
    }
    /// The bytes the place of (layer, expert) has room for, 0 without one.
    uint64_t room_of(int64_t layer, int64_t expert) const {
        const int32_t p = place_of(layer, expert);
        return p == kNone ? 0 : size_[static_cast<size_t>(p)];
    }

private:
    static constexpr int32_t kNone = -1;
    /// The largest of each class of sizes, which has those at most a fifth smaller too.
    static std::vector<uint64_t> classes_of(std::vector<uint64_t> sizes) {
        std::vector<uint64_t> c;
        std::sort(sizes.rbegin(), sizes.rend());
        for (const uint64_t n : sizes)
            if (c.empty() || n * 5 < c.back() * 4) c.push_back(n);
        return c;
    }
    /// Nobody has one before open(), nor after memory that was refused.
    int32_t place_of(int64_t layer, int64_t expert) const {
        return place_.empty() ? kNone : place_[key({static_cast<int32_t>(layer), static_cast<int32_t>(expert)})];
    }
    size_t key(const Expert& e) const { return static_cast<size_t>(e.first) * static_cast<size_t>(n_expert_) + static_cast<size_t>(e.second); }

    std::vector<uint64_t> bytes_;
    int64_t n_expert_ = 0;
    std::vector<Expert> held_;
    std::vector<int32_t> place_;        // by expert
    std::vector<uint64_t> at_, size_;   // by place
    std::vector<int32_t> empty_;
    int64_t spares_ = 0;
};

/// The places' memory and what is read into them at the start.
class RamExperts {
public:
    struct Setup {
        core::FileRange file;              ///< the pack's experts
        std::vector<uint64_t> at, bytes;   ///< by layer: its first expert in `file`, an expert's size
        int64_t n_expert = 0;
        std::vector<RamPlaces::Expert> order;   ///< who is held, the most wanted first
        uint64_t room = 0;
        int spares = 0;                    ///< places kept empty for each class of sizes, for experts on their way
        bool whole = false;                ///< all of `order` or nobody
    };
    RamExperts() = default;
    ~RamExperts() { close(); }
    RamExperts(const RamExperts&) = delete;
    RamExperts& operator=(const RamExperts&) = delete;

    /// Page-locks the places before it reads a byte: a driver that refuses all or a part of them costs no read, and the
    /// experts that do not fit what it gave stay in the file. False with `err` when a read fails.
    bool open(const Setup& s, std::string& err);
    void close();
    uint64_t bytes() const { return bytes_; }
    int64_t started() const { return static_cast<int64_t>(places_.started().size()); }
    /// The driver's answer when it locked less than was asked for, else empty.
    const std::string& refused() const { return pin_.refused; }

    /// The expert's bytes here, or nullptr.
    const uint8_t* find(int64_t layer, int64_t expert) const { return in_ram(places_.at(layer, expert)); }
    /// The expert's place is empty from now on: nothing reads it any more.
    void leave(int64_t layer, int64_t expert) { places_.leave(layer, expert); }
    /// A place for the expert, which the caller fills, or nullptr when no empty one is large enough.
    uint8_t* enter(int64_t layer, int64_t expert) { return in_ram(places_.enter(layer, expert)); }
    uint8_t* hand_over(const RamPlaces::Expert& from, const RamPlaces::Expert& to) { return in_ram(places_.hand_over(from, to)); }
    int64_t empty() const { return places_.empty(); }
    int64_t spares() const { return places_.spares(); }
    uint64_t room_of(int64_t layer, int64_t expert) const { return places_.room_of(layer, expert); }

private:
    uint8_t* in_ram(uint64_t at) const { return at == RamPlaces::kNowhere ? nullptr : ram_.data() + at; }

    RamPlaces places_;
    core::RamAllocation ram_;
    core::RamPin pin_;
    uint64_t bytes_ = 0;
};

}  // namespace basalt::oldgpu
