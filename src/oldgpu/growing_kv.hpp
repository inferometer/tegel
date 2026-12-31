// src/oldgpu/growing_kv.hpp - a conversation's K/V takes VRAM as the conversation grows: its pages come from the last places
// of the card's experts and go back there, never to the driver, so no other program can take them from a running chat and
// nothing is asked of the card after the start.
#pragma once

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/pooled_kv.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <string>

namespace basalt::oldgpu {

constexpr int64_t kKvStep = 2048;   ///< positions it grows by: whole allocation granules of a layer's keys
constexpr int64_t kKvPast = 64;     ///< backed past the last position, for what a launch reads beyond it

/// The positions to back for a conversation of `positions`, of a context of `most`.
int64_t kv_step(int64_t positions, int64_t most);
/// Whether backing `want` positions changes anything. `give_back`: the experts may have back what a far longer conversation
/// before took.
bool kv_moves(const core::PooledKv& kv, const core::ExpertCache& tier, int64_t want, bool give_back);
/// The places in the first `mapped` bytes of the tier, with room for what a kernel reads past the last.
int64_t places_in(const core::ExpertCache& tier, int64_t mapped);

/// One move, with no work on the card that reads the tier's last places or the K/V.
struct KvMove {
    int64_t want = 0;                             ///< kv_step()'s
    /// The tier's bytes that several conversations' K/Vs leave alone, so that together they have one whole context's room; as it is
    /// here for one. The tier's own check is no such limit: past its last lendable page the K/V takes new memory of the card.
    int64_t floor = INT64_MIN;
    std::function<void(int64_t)> lend;            ///< the places from this one on have no expert any more
    cudaStream_t stream = nullptr;
    const char* log = "basalt";
    bool fail = false;                            ///< for a test: the card gives no page
    /// Out, after a failure: only the room was lacking, the pages are the experts' again and the K/V is as it was.
    bool refused = false;
};
/// Backs `m.want` positions of `kv`, or gives those past them back to the tier. The tier's places are then
/// places_in(tier, tier.mapped_bytes()), and those that came back are empty.
bool move_kv(core::PooledKv& kv, core::SharedKvPool& pool, core::ExpertCache& tier, KvMove& m, std::string& err);

}  // namespace basalt::oldgpu
