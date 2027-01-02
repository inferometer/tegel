// src/oldgpu/expert_room.hpp - how a card's free memory is dealt to experts' places, the K/V that grows into them and what a
// long chunk borrows of them.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::oldgpu {

/// Bytes on one card, once everything else of the program is there.
struct RoomAsk {
    int64_t left = 0;         ///< free beside the VRAM reserve
    int64_t reserve = 0;      ///< the reserve
    int64_t experts = 0;      ///< places for every expert
    int64_t place = 0;        ///< the largest one
    int64_t growth = 0;       ///< what a conversation's K/V still takes up to the whole context
    int64_t every = 0;        ///< the same of all conversations, which share one's part of the places
    int64_t lent = 0;         ///< a long chunk's buffers, with `ring` parts of the upload ring; 0: none borrows
    int64_t part = 0;         ///< a part of the ring
    int ring = 0, least_ring = 0;
};

struct Room {
    int64_t places = 0;       ///< for experts' places
    int64_t growth = 0;       ///< that the K/V takes of them later; 0: it is whole from the start
    bool apart = false;       ///< a long chunk's buffers have memory of their own
    int ring = 0;             ///< the upload ring's parts
    int64_t lent = 0;         ///< the buffers with that ring
    int64_t missing = 0;      ///< what the ask was short of
    int64_t reserve = 0;      ///< what is taken of the VRAM reserve
};

constexpr int64_t kPlacesSpare = 8 << 20;   ///< of the places: what the K/V's part and theirs lose to whole pages

/// Bytes of places that hold the K/V's growth and before it a long chunk's buffers.
constexpr int64_t held_in_places(int64_t growth, int64_t lent, int64_t place) { return growth + lent > 0 ? growth + lent + kPlacesSpare + place : 0; }

/// Where the K/V and the buffers have room beside every expert, they lie there. Else they lie in places. A card that is short of
/// those gets a shorter ring first; what still lacks then comes out of the reserve, and the experts keep their places.
/// `allow_whole` false: several conversations whose K/V grows through the places (`every` is their whole backing); the plan
/// counts one conversation's growth, so that growth is kept and the K/V is not backed whole at start even if all of it fits.
constexpr Room deal_room(const RoomAsk& a, bool allow_whole = true) {
    Room r;
    const int64_t left = std::max<int64_t>(a.left, 0), n = std::min(left, a.experts);
    const bool whole = allow_whole && n + a.every <= left;
    r.ring = a.ring, r.lent = a.lent, r.places = n, r.growth = whole ? 0 : a.growth;
    if (allow_whole ? (whole && a.lent > 0 && left - a.every - n >= a.lent)
                    : (!whole && a.lent > 0 && left - a.growth - n >= a.lent)) {
        r.apart = true;
        return r;
    }
    const auto wanted = [&] { return held_in_places(r.growth, r.lent, a.place); };
    r.missing = std::max<int64_t>(wanted() - n, 0);
    for (; n < wanted() && r.lent > 0 && r.ring > a.least_ring; --r.ring) r.lent -= a.part;
    if (n >= wanted()) return r;
    if (a.experts >= wanted() && wanted() - left <= a.reserve) {
        r.places = wanted(), r.reserve = r.places - left;
    } else if (!allow_whole) {   // keep one conversation's growth; the reserve covers only what the places lack
        r.apart = r.lent > 0;
        r.places = std::min(std::max<int64_t>(left - a.growth - r.lent, 0), a.experts);
        r.reserve = std::max<int64_t>(a.growth + r.lent - left, 0);
    } else {   // every expert together takes less than they do, or not even the reserve has room for the spare
        r.growth = 0, r.apart = r.lent > 0;
        r.places = std::min(std::max<int64_t>(left - a.every - r.lent, 0), a.experts), r.reserve = std::max<int64_t>(a.every + r.lent - left, 0);
    }
    return r;
}

}  // namespace basalt::oldgpu
