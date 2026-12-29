// include/basalt/program/conv_cache.hpp - the conversation cache's retention policy: which checkpoint
// leaves when the cache is over its slot budget.
//
// The cache holds conversation checkpoints: snapshots of the running state (the GDN recurrence, the PLE
// history, the QSA indexer tails - `ConvCheckpoint` in src/program/serve/state.hpp) that a request resumes its prompt
// from instead of reading those tokens again.  The request path keeps only the checkpoints whose tokens
// are a prefix of the current prompt - any other checkpoint's positional cells have been overwritten,
// because the KV cache is one arena that holds one branch of history at a time - so at any moment the
// retained checkpoints are a CHAIN: sorted by length, each a prefix of the next.  That is a radix cache's
// tree collapsed onto the one branch of history the session can hold.
//
// The chain's root is therefore the deepest point every request so far has shared - in practice the end
// of the system prompt, which every new chat of the same client mounts through - and it is exactly the
// node a radix cache keeps alive while its leaves rotate.  First-in-first-out kept it only by accident of
// being first: after `prompt_cache` newer checkpoints it was gone, and the next chat read the whole
// prefix again at prefill speed.  So:
//
//   * the root is PINNED: dropping it frees one slot's ~118 MB and costs every future conversation that
//     shares the prefix a full re-read of it;
//   * every other slot rotates by least recent use.  A checkpoint's stamp advances when it is created,
//     when a new checkpoint lands on its length, and when a request mounts through it.
//
// With a budget below two slots there is no room to keep root and leaf apart, so the pin switches off and
// the oldest checkpoint leaves - the previous behaviour, one slot = the newest point only.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::program::conv_cache {

/// The index in `stamps` of the chain item to drop once the chain holds more than `cap` items.  `stamps`
/// are the items' last-use stamps; the caller owns the chain and erases the returned index.  Pure and
/// deterministic so conv_cache_test.cpp can walk the scenarios by hand.
inline size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap) {
    if (cap < 2 || n < 2) return 0;   // no room for root and leaf: the pin is off, the oldest leaves
    size_t v = 1;                     // the root (0) is pinned; least recent use among the rest
    for (size_t i = 2; i < n; ++i)
        if (stamps[i] < stamps[v]) v = i;
    return v;
}

/// The item to drop from a chain that keeps checkpoints all along its conversation: `lengths` are the items', ascending.  The
/// root, the latest ones (the last turns, which are edited and asked again most) and `anchor` (an index, or n) stay; of the
/// others the one whose neighbours are closest together leaves, so that what an edit reads again stays evenly small.  A chain
/// too short for that rotates by `stamps`, the last use of each: the newest and the anchor stay, the root too while another can go.
inline size_t spaced_victim(const std::vector<int64_t>& lengths, const std::vector<uint64_t>& stamps, size_t anchor) {
    constexpr size_t kLatest = 4;
    size_t v = 0;
    for (size_t i = 1; i + kLatest < lengths.size(); ++i)
        if (i != anchor && (v == 0 || lengths[i + 1] - lengths[i - 1] < lengths[v + 1] - lengths[v - 1])) v = i;
    if (v != 0) return v;
    for (size_t i = 1; i + 1 < lengths.size(); ++i)
        if (i != anchor && (v == 0 || stamps[i] < stamps[v])) v = i;
    return v;
}

/// Which checkpoints a conversation that leaves the card for RAM gives up, as indices into `lengths` (ascending), the last
/// first: while they take more than its K/V of `cells` bytes, `state` bytes each, the one whose neighbours are closest
/// together. The first one, the last two and `anchor` (an index, or the size) stay, and those up to `kept`, which the next
/// conversation goes on from. Where a state is large a parked conversation is otherwise mostly checkpoints.
inline std::vector<size_t> parked_victims(const std::vector<int64_t>& lengths, size_t anchor, int64_t kept, uint64_t state, uint64_t cells) {
    constexpr size_t kLatest = 2;
    std::vector<size_t> stay(lengths.size()), gone;
    for (size_t i = 0; i < stay.size(); ++i) stay[i] = i;
    while (stay.size() * state > cells) {
        size_t v = 0;
        const auto gap = [&](size_t i) { return lengths[stay[i + 1]] - lengths[stay[i - 1]]; };
        for (size_t i = 1; i + kLatest < stay.size(); ++i)
            if (stay[i] != anchor && lengths[stay[i]] > kept && (v == 0 || gap(i) < gap(v))) v = i;
        if (v == 0) break;
        gone.push_back(stay[v]);
        stay.erase(stay.begin() + (std::ptrdiff_t) v);
    }
    std::sort(gone.rbegin(), gone.rend());
    return gone;
}

/// The checkpoints a batch slot keeps between its requests: its shortest (the system prompt, which other chats share)
/// and its latest turn ends.  At least kSlotCheckpoints, so a client's side request between two turns leaves the turn
/// before it, and up to `prompt_cache` when `--prompt-cache` is larger so a client that shortens older messages keeps
/// earlier turn ends to resume from.
constexpr size_t kSlotCheckpoints = 3;

inline size_t slot_checkpoints(int64_t prompt_cache) {
    return prompt_cache > (int64_t) kSlotCheckpoints ? (size_t) prompt_cache : kSlotCheckpoints;
}

/// The most checkpoints the pool reserves for the chains together.  `slots` 0: the solo chain alone, `prompt_cache`.
/// One slot: the solo chain and slot 0's kSlotCheckpoints (slot 0 is the solo session: no request sets the solo chain
/// aside).  More slots: `prompt_cache` in the solo chain and in the chain of a request working in another slot, and
/// kSlotCheckpoints in every slot.  Individual slots may still retain up to slot_checkpoints(prompt_cache) when the
/// pool has spare capacity.
inline size_t pool_most(int64_t prompt_cache, int64_t slots) {
    if (prompt_cache <= 0) return 0;
    if (slots <= 0) return (size_t) prompt_cache;
    if (slots == 1) return (size_t) prompt_cache + kSlotCheckpoints;
    return (size_t) (2 * (uint64_t) prompt_cache + kSlotCheckpoints * (uint64_t) slots);
}
/// Of the RAM that is free, the page cache for `in_file` bytes of weights that every token may read from their file, which
/// conversations leave alone: half at most, since a file larger than the RAM is read from the drive either way.
inline uint64_t file_cache(uint64_t available, uint64_t in_file) { return std::min(in_file, available / 2); }

/// The host RAM conversations take where no flag says it.
struct RamShare {
    int checkpoints = 0;     ///< the live conversation's checkpoints
    int64_t every = 0;       ///< the most tokens a prompt read leaves between them
    uint64_t parked = 0;     ///< bytes for the conversations that left the cards, their checkpoints included
};

/// The checkpoints' bound: a quarter of the RAM the load left `usable`, and no more than an eighth of the machine's, which
/// other programs and the page cache need too. Those of `state` bytes take half of it at most: a context of them kEvery
/// tokens apart and as many as half of that again for its last turns; with less room they are spaced wider. `given`: the
/// user's number of them, -1 for none; `locked`: those the load locked already, which count however little it left; `slots`: the
/// batch slots, which have some of their own. The parked ones get what is left of half the usable RAM: agents take turns with
/// several long chats, and one that finds no room is read again whole, while a parked one leaves as soon as the RAM runs short.
/// They get at least the room for one conversation of a full context, `cells` bytes, its tokens and its checkpoints with theirs,
/// so that a long one is not refused outright; each park still leaves the free-RAM floor alone.
inline RamShare share_ram(uint64_t usable, uint64_t machine, uint64_t state, int64_t context, uint64_t cells, int64_t given = -1,
                          int64_t locked = 0, int64_t slots = 1) {
    constexpr int64_t kEvery = 8192, kLeast = 4;
    const uint64_t all = std::min(usable / 4, machine / 8);
    const int64_t fit = std::max(locked, state == 0 ? 0 : (int64_t) (all / 2 / state)), wanted = context * 3 / 2 / kEvery;
    RamShare s;
    s.checkpoints = (int) (given >= 0 ? given : std::max(kLeast, std::min(std::max<int64_t>(wanted, 6), fit)));
    s.every = std::max(kEvery, context * 3 / 2 / std::max(s.checkpoints, 1));
    const uint64_t held = (pool_most(s.checkpoints, slots) + 1) * state;   // the page-locked pool, a save's block included
    const uint64_t whole = cells + (uint64_t) (s.checkpoints + 1) * (state + (uint64_t) context * sizeof(int32_t));
    s.parked = std::max(usable / 2 > held ? usable / 2 - held : 0, std::min(usable, whole));
    return s;
}

/// The checkpoints every chain of a server holds together (the solo session's and every batch slot's) under a pool of
/// `pool_bytes`: as many as it fits past the one a save fills before the least recently used leaves, and no more than
/// the chains can hold (pool_most).  A checkpoint with no bytes takes nothing from the pool.  0: the pool fits fewer
/// than two.
inline size_t pool_checkpoints(uint64_t pool_bytes, uint64_t checkpoint_bytes, int64_t prompt_cache, int64_t slots) {
    if (prompt_cache <= 0) return 0;
    const uint64_t most = pool_most(prompt_cache, slots);
    if (checkpoint_bytes == 0) return (size_t) most;
    const uint64_t fit = pool_bytes / checkpoint_bytes;
    return fit < 2 ? 0 : (size_t) std::min(fit - 1, most);
}

/// The checkpoints a start sets aside page-locked before its model sizes the RAM it takes: those the pool will hold for
/// every chain (pool_checkpoints), so that none of them is locked after that RAM is given out. `usable`, `machine`,
/// `context` and `given` as share_ram() takes them.
inline size_t held_before_load(uint64_t pool_bytes, uint64_t state, uint64_t usable, uint64_t machine, int64_t context, int64_t given, int64_t slots) {
    return pool_checkpoints(pool_bytes, state, share_ram(usable, machine, state, context, 0, given).checkpoints, slots);
}

/// One root per slot can fill the reserved pool, leaving no room for a later turn.
inline bool pool_only_fits_roots(size_t pool, int64_t slots) {
    return pool >= 2 && slots > 1 && pool <= (size_t) slots;
}

/// The checkpoint to drop once the chains hold more than the pool: `chains[c]` are chain c's stamps, its root first.
/// The least recently used one that is no chain's root; a root (a head other chats share) only when nothing else is
/// left.  {chains.size(), 0} when every chain is empty.
inline std::pair<size_t, size_t> pool_victim(const std::vector<std::vector<uint64_t>>& chains) {
    size_t vc = chains.size(), vi = 0;
    bool v_root = true;
    for (size_t c = 0; c < chains.size(); ++c)
        for (size_t i = 0; i < chains[c].size(); ++i) {
            const bool root = i == 0;
            if (vc == chains.size() || (v_root && !root) || (v_root == root && chains[c][i] < chains[vc][vi])) {
                vc = c;
                vi = i;
                v_root = root;
            }
        }
    return {vc, vi};
}

}  // namespace basalt::program::conv_cache
