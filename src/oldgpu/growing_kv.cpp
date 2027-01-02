// src/oldgpu/growing_kv.cpp - see growing_kv.hpp.
#include "oldgpu/growing_kv.hpp"

#include "basalt/log.hpp"

#include <algorithm>

namespace basalt::oldgpu {

int64_t kv_step(int64_t positions, int64_t most) { return std::min((positions + kKvPast + kKvStep - 1) / kKvStep * kKvStep, most); }

bool kv_moves(const core::PooledKv& kv, const core::ExpertCache& tier, int64_t want, bool give_back) {
    return want > kv.backed() || (give_back && tier.segmented() && kv.backed() - want >= 2 * kKvStep);
}

int64_t places_in(const core::ExpertCache& tier, int64_t mapped) {
    return tier.segmented() ? tier.slots_within(mapped - static_cast<int64_t>(core::ExpertCache::kReadPast)) : tier.slots();
}

bool move_kv(core::PooledKv& kv, core::SharedKvPool& pool, core::ExpertCache& tier, KvMove& m, std::string& err) {
    core::KvReservoir& pages = pool.reservoir;
    const bool less = m.want < kv.backed();
    bool ok = true, lacking = false;
    m.refused = false;
    if (less) {
        kv.trim(m.want, pool);
    } else if (const uint64_t growth = kv.growth(m.want); growth == 0) {   // its memory is there: arrays that are whole from the start, or pages it has
        bool refused = false;
        return kv.back(m.want, pool, m.stream, refused, err);
    } else {
        const int64_t keep = tier.mapped_bytes() - static_cast<int64_t>(growth);
        if (keep < m.floor) return m.refused = kv.usable(), err = "the conversations' K/V together would pass one whole context's room on the card", false;
        if (!tier.lends_to(keep, pages)) return m.refused = kv.usable(), err = "the experts' places that the K/V may take do not cover its step", false;
        const uint64_t had = pages.owned_pages() - pages.floor_pages();
        m.lend(places_in(tier, keep));
        ok = tier.shrink(keep, err, &pages);
        if (ok && m.fail) err = "a test made this growth fail", ok = false, lacking = true;
        bool refused = false;
        if (ok) lacking = !(ok = kv.back(m.want, pool, m.stream, refused, err));
        if (const uint64_t now = pages.owned_pages() - pages.floor_pages(); ok && now > had)
            basalt::log::warn(m.log, "the K/V took %.0f MiB of new memory from the card at %lld positions: the experts' places did not cover its step",
                              static_cast<double>((now - had) * pages.granule()) / 1048576.0, static_cast<long long>(m.want));
    }
    if (less || !ok) {   // the pages the K/V does not have go to the experts
        std::string why;
        if (!tier.grow(tier.mapped_bytes() + static_cast<int64_t>(pages.free_bytes()), why, &pages)) {
            lacking = false;
            if (ok) err = why, ok = false;
        }
    }
    m.refused = lacking && kv.usable();
    return ok;
}

}  // namespace basalt::oldgpu
