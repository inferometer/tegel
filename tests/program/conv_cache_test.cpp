// tests/program/conv_cache_test.cpp - the conversation cache's retention policy: the shared root survives,
// the leaves rotate by least recent use.
//
// The scenarios, in the serve loop's terms (src/program/serve): checkpoints are a prefix chain - stamps[0] is
// the root, the deepest point every request so far has shared (the end of the system prompt, in practice).
// A stamp advances on creation, when a new checkpoint lands on an existing length, and when a request
// mounts through the checkpoint.
//
//   1. one conversation over its budget: the oldest leaf leaves - with fresh stamps in creation order this
//      is exactly the previous first-in-first-out behaviour;
//   2. the root survives arbitrarily many newer checkpoints however old its stamp is;
//   3. a mount advances a checkpoint's stamp and the rotation then takes a different leaf;
//   4. a one-slot budget has no room for root and leaf, so the pin is off and the oldest leaves (the
//      newest point stays, as before);
//   5. the policy is pure: the same stamps, the same victim;
//   7. a chain spread along its conversation: the checkpoint whose neighbours are closest leaves, never the root, the
//      anchor or the latest four; however many are added, no gap grows past twice the average.
//   6. a pool shared by every chain: sized by its bytes, never past what the chains can hold, and its victim the least
//      recently used checkpoint across the chains, a chain's root only when nothing else is left.
#include "basalt/core/conversation_memory.hpp"
#include "basalt/program/conv_cache.hpp"
#include "program/serve/park_checkpoints.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

using basalt::program::conv_cache::eviction_victim;
using basalt::program::conv_cache::pool_checkpoints;
using basalt::program::conv_cache::pool_most;
using basalt::program::conv_cache::pool_victim;
using basalt::program::conv_cache::pool_only_fits_roots;
using basalt::program::conv_cache::share_ram;
using basalt::program::conv_cache::slot_checkpoints;
using basalt::program::conv_cache::spaced_victim;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int run_conv_cache_test() {
    std::printf("conv_cache_test\n");
    {
        using namespace basalt::core;
        using basalt::program::serve::can_handoff_checkpoints;
        using basalt::program::serve::handoff_checkpoints;
        using basalt::program::serve::park_checkpoint_bytes;
        using basalt::program::serve::put_ram_image;
        std::vector<ConversationCheckpoint> checks(2);
        checks.reserve(8);
        checks[0].source = ConversationCheckpoint::kRoot;
        checks[0].ids = {7};
        checks[0].state_a.assign(1024, 1);
        checks[1].ids = {7, 8};
        checks[1].state_a.assign(1024, 2);
        checks[1].used = 42;
        checks[1].anchor = true;
        check(can_handoff_checkpoints(checks, 0) && !can_handoff_checkpoints(checks, 1),
              "only a full switch may hand off the chain");
        const auto* root = checks[0].state_a.data();
        const auto* turn = checks[1].state_a.data();
        SavedConversation copied;
        copied.checkpoints = checks;
        const auto moved = park_checkpoint_bytes(checks, true);
        const auto copy = park_checkpoint_bytes(checks, false);
        const size_t entries = checks.size() * sizeof(ConversationCheckpoint);
        const size_t payload = checks[0].bytes() + checks[1].bytes();
        check(moved.image == copied.bytes() && moved.allocation == entries,
              "handoff charges the full image but allocates only the checkpoint entries");
        check(copy.image == payload && copy.allocation == payload, "copy keeps its payload estimate");
        constexpr size_t floor = 4096, capture = 1024;
        const size_t free_ram = floor + capture + entries;
        check(conversation_memory_admit(free_ram, capture + moved.allocation, floor) &&
              !conversation_memory_admit(free_ram - 1, capture + moved.allocation, floor) &&
              !conversation_memory_admit(free_ram, capture + copy.allocation, floor),
              "an exact RAM fit admits a handoff without another copy of the payload");
        ConversationCache cache(copied.bytes(), 1);
        size_t bytes = 0;
        check(!put_ram_image(cache, {}, 1, &checks, bytes) && cache.size() == 0 && checks.size() == 2 &&
              checks[0].state_a.data() == root && checks[1].state_a.data() == turn,
              "a held byte over budget returns both buffers to the live chain");
        check(put_ram_image(cache, {}, 0, &checks, bytes) && checks.empty() &&
              bytes == copied.bytes() && bytes == cache.bytes(),
              "the park fits the copy budget despite spare live chain capacity");
        const auto match = cache.best(std::vector<int32_t>{7, 8, 9}, {}, true);
        check(!match.live && match.tokens == 2, "a parked turn still matches its continuation");
        if (cache.size()) {
            auto image = cache.take(0);
            checks = std::move(image.checkpoints);
            check(checks.size() == 2 && checks[0].source == ConversationCheckpoint::kRoot &&
                  checks[0].state_a.data() == root && checks[1].state_a.data() == turn &&
                  checks[1].state_a == copied.checkpoints[1].state_a && checks[1].used == 42 && checks[1].anchor,
                  "restore keeps both allocations in order with their stamps and anchor");
            ConversationCache untiered(0, 0);
            SavedConversation slot;
            handoff_checkpoints(checks, slot.checkpoints);
            untiered.put_slot(std::move(slot), 1);
            const auto saved = untiered.take(0);
            check(checks.empty() && saved.checkpoints.size() == 2 && saved.checkpoints[1].state_a.data() == turn,
                  "the single untiered park takes the same buffers");
        }
        auto& chain = copied.checkpoints;
        chain[1].stage_parts.emplace_back();
        check(!can_handoff_checkpoints(chain, 0), "a split state stays on the copy path");
        chain.resize(1);
        chain[0].ids.reserve(32);
        check(!can_handoff_checkpoints(chain, 0), "a buffer with spare capacity stays on the copy path");
    }
    {
        const std::vector<uint64_t> stamps = {1, 2, 3, 4, 5, 6, 7};   // chat A: root + six turns, one over
        check(eviction_victim(stamps.data(), stamps.size(), 6) == 1,
              "over budget with fresh stamps: the oldest leaf leaves (the FIFO it was)");
    }
    {
        // chat B mounts through the root long after it was created; its stamp stays ancient
        const std::vector<uint64_t> stamps = {1, 100, 101, 102, 103, 104, 105};
        const size_t v = eviction_victim(stamps.data(), stamps.size(), 6);
        check(v == 1, "the root's stale stamp never makes it the victim");
        check(v != 0, "the root - the shared prefix - is never the victim");
    }
    {
        // the same chain after mounting checkpoint 1: its stamp jumps, the rotation moves to the next leaf
        const std::vector<uint64_t> stamped = {1, 8, 3, 4, 5, 6, 7};
        check(eviction_victim(stamped.data(), stamped.size(), 6) == 2,
              "after a mount, the rotation takes the next least recently used leaf");
    }
    {
        const std::vector<uint64_t> stamps = {1, 90, 91, 92};
        check(eviction_victim(stamps.data(), stamps.size(), 2) == 1,
              "a two-slot budget keeps root + newest and drops the leaf in between");
        check(eviction_victim(stamps.data(), stamps.size(), 1) == 0,
              "a one-slot budget has no pin: the oldest leaves, the newest point stays");
    }
    {
        const std::vector<uint64_t> stamps = {7, 3, 3, 5};
        const size_t a = eviction_victim(stamps.data(), stamps.size(), 4);
        const size_t b = eviction_victim(stamps.data(), stamps.size(), 4);
        check(a == 1 && b == 1, "ties among equally stale leaves: the earlier index, deterministically");
    }
    {
        const std::vector<int64_t> at = {100, 8000, 9000, 16000, 24000, 24100, 24200, 24300};
        const std::vector<uint64_t> used = {1, 2, 3, 4, 5, 6, 7, 8};
        check(spaced_victim(at, used, at.size()) == 2, "spread along the conversation: the one whose neighbours are closest leaves");
        check(spaced_victim(at, used, 2) == 1, "the anchor stays");
        check(spaced_victim({5, 6, 7, 8, 9}, {9, 4, 3, 5, 6}, 5) == 2 && spaced_victim({5, 6, 7}, {1, 2, 3}, 3) == 1, "a short chain: the least recently used after the root");
        check(spaced_victim({5, 6, 7, 8}, {9, 1, 2, 3}, 1) == 2 && spaced_victim({5, 6}, {1, 2}, 2) == 0 && spaced_victim({5, 6, 7}, {1, 2, 3}, 1) == 0,
              "neither its anchor nor its newest leaves, the root before them");
        for (size_t cap = 1; cap <= 5; ++cap) {
            std::vector<int64_t> chain = {100};
            std::vector<uint64_t> stamps = {1};
            for (int64_t to = 1000; to <= 9000; to += 1000) {
                chain.push_back(to);
                stamps.push_back((uint64_t) to);
                if (chain.size() <= cap) continue;
                const auto v = (std::ptrdiff_t) spaced_victim(chain, stamps, chain.size());
                chain.erase(chain.begin() + v);
                stamps.erase(stamps.begin() + v);
            }
            check(chain.size() == cap && chain.back() == 9000 && (cap == 1 || chain.front() == 100), "a few checkpoints follow the chat");
        }
        std::vector<int64_t> chain = {0};
        for (int64_t to = 500; to <= 120000; to += 500) {
            chain.push_back(to);
            if (chain.size() > 24) chain.erase(chain.begin() + (std::ptrdiff_t) spaced_victim(chain, std::vector<uint64_t>(chain.size()), chain.size()));
        }
        const uint64_t gib = 1ull << 30, state = 64ull << 20, ids = 262144 * 4;   // a checkpoint's bytes, a context's tokens
        const auto big = share_ram(48 * gib, 64 * gib, state, 65536, gib), tight = share_ram(4 * gib, 32 * gib, state, 262144, 0);
        check(big.checkpoints == 12 && big.every == 8192 && big.parked == 24 * gib - 16 * state, "RAM to spare: a checkpoint every 8K tokens, half of it for the conversations");
        check(tight.checkpoints == 8 && tight.every == 49152 && tight.parked == 2 * gib - 12 * state, "little left: the checkpoints wider apart");
        check(share_ram(4 * gib, 32 * gib, state, 262144, 2 * gib).parked == 2 * gib + 9 * (state + ids) && share_ram(gib, 32 * gib, state, 262144, 2 * gib).parked == gib,
              "one conversation of a whole context fits where the RAM is there");
        check(share_ram(48 * gib, 64 * gib, state, 65536, gib, -1, 0, 0).parked == big.parked + basalt::program::conv_cache::kSlotCheckpoints * state, "without batch slots theirs are not set aside");
        check(share_ram(0, 32 * gib, state, 65536, gib).parked == 0, "none left: nothing is parked");
        check(share_ram(0, 32 * gib, state, 65536, gib).checkpoints == 4 && share_ram(0, 32 * gib, state, 65536, gib, -1, 9).checkpoints == 9 &&
              share_ram(48 * gib, 64 * gib, state, 65536, gib, -1, 9).checkpoints == big.checkpoints, "those the load locked count when none is left");
        const auto many = share_ram(8 * gib, 32 * gib, state, 262144, gib, 40), one = share_ram(8 * gib, 32 * gib, state, 262144, gib, 1);
        check(many.checkpoints == 40 && many.parked == gib + 41 * (state + ids), "the user's number of checkpoints fits with a whole conversation");
        check(one.checkpoints == 1 && one.every == 393216 && share_ram(8 * gib, 32 * gib, state, 262144, gib, 0).checkpoints == 0, "one: at the turn's end");
        using basalt::program::conv_cache::file_cache;
        check(file_cache(40 * gib, 6 * gib) == 6 * gib && file_cache(12 * gib, 17 * gib) == 6 * gib, "weights read from their file keep half the free RAM at most");
        using basalt::program::conv_cache::parked_victims;
        const std::vector<int64_t> marks = {2000, 8000, 16000, 20000, 28000, 30000, 30500};
        const auto left = [&](const std::vector<size_t>& gone) { return marks.size() - gone.size(); };
        check(parked_victims(marks, 7, 0, state, 7 * state).empty(), "a chat whose K/V is larger than its checkpoints parks them all");
        check(parked_victims(marks, 7, 0, state, 7 * state - 1) == std::vector<size_t>{4}, "else the one closest to its neighbours stays behind");
        check(parked_victims(marks, 7, 0, state, 0) == std::vector<size_t>{4, 3, 2, 1}, "at the least the first and the last two are parked, listed last first");
        check(left(parked_victims(marks, 3, 0, state, 0)) == 4 && parked_victims(marks, 3, 0, state, 0) == std::vector<size_t>{4, 2, 1}, "and the anchor");
        check(parked_victims(marks, 7, 16000, state, 0) == std::vector<size_t>{4, 3}, "what the next chat goes on from is not touched");
        check(parked_victims({}, 0, 0, state, 0).empty() && parked_victims({5}, 1, 0, state, 0).empty() && parked_victims({5, 6, 7}, 3, 0, state, 0).empty(), "short chains stay");
        int64_t gap = 0;
        for (size_t i = 1; i < chain.size(); ++i) gap = std::max(gap, chain[i] - chain[i - 1]);
        check(chain.size() == 24 && chain.front() == 0 && chain[20] == 118500 && gap <= 2 * 120000 / 19, "a long chat's checkpoints stay spread");
    }
    {
        const uint64_t mib = 1ull << 20;
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 64) == 31, "a 4 GiB pool of 128 MiB checkpoints: 32 fit, one for the save");
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 0) == 6, "one chain: never past --prompt-cache");
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 1) == 9, "one slot: the solo chain and slot 0's three, no chain set aside");
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 2) == 18, "two slots: two chains of --prompt-cache, three per slot");
        // what a start sets aside before its model takes RAM is the pool it reserves afterwards, whatever the slots
        using basalt::program::conv_cache::held_before_load;
        using basalt::program::conv_cache::share_ram;
        for (const int slots : {0, 1, 2, 3}) {
            const int share = share_ram(2048 * mib, 65536 * mib, 30 * mib, 32768, 0, -1).checkpoints;
            check(held_before_load(4096 * mib, 30 * mib, 2048 * mib, 65536 * mib, 32768, -1, slots) == pool_checkpoints(4096 * mib, 30 * mib, share, slots),
                  "set aside before the load: every chain's checkpoints");
        }
        check(held_before_load(4096 * mib, 30 * mib, 2048 * mib, 65536 * mib, 32768, 6, 0) == 6, "one chat without slots: as many as before");
        check(held_before_load(4096 * mib, 30 * mib, 2048 * mib, 65536 * mib, 32768, 6, 2) == 18, "two chats: the 18 the pool holds, not 6");
        check(slot_checkpoints(1) == 3 && slot_checkpoints(6) == 6 && slot_checkpoints(12) == 12,
              "a slot keeps at least three checkpoints, and up to --prompt-cache");
        check(pool_most(6, 0) == 6 && pool_most(6, 1) == 9 && pool_most(6, 2) == 18 && pool_most(0, 1) == 0,
              "the chains' pool bound stays unchanged for default two-slot startup");
        check(pool_checkpoints(200 * mib, 128 * mib, 6, 8) == 0, "a pool of fewer than two checkpoints: 0");
        check(pool_checkpoints(0, 0, 6, 4) == 24, "checkpoints of no bytes: the chains' own limit");
        check(pool_checkpoints(4096 * mib, 128 * mib, 0, 4) == 0, "--prompt-cache 0: none");
    }
    {
        const std::vector<std::vector<uint64_t>> chains = {{1, 9, 12}, {}, {2, 5}, {3}};
        const auto v = pool_victim(chains);
        check(v.first == 2 && v.second == 1, "across chains: the least recently used checkpoint that is no root");
        const std::vector<std::vector<uint64_t>> roots = {{4}, {}, {2}, {3}};
        const auto r = pool_victim(roots);
        check(r.first == 2 && r.second == 0, "only roots left: the least recently used root");
        const auto e = pool_victim({{}, {}});
        check(e.first == 2, "every chain empty: none");
    }
    {
        const uint64_t mib = 1ull << 20;
        const size_t pool = pool_checkpoints(4096 * mib, 800 * mib, 6, 4);
        check(pool == 4 && pool_only_fits_roots(pool, 4), "one root per slot can fill the reserved pool");
        const auto v = pool_victim({{1}, {2}, {3}, {4, 5}});
        check(v.first == 3 && v.second == 1, "four roots leave the newest turn as the only victim");
        const size_t room = pool_checkpoints(4800 * mib, 800 * mib, 6, 4);
        check(room == 5 && !pool_only_fits_roots(room, 4), "one turn fits past the roots and the save block");
        check(pool_only_fits_roots(3, 4) && !pool_only_fits_roots(2, 1) && !pool_only_fits_roots(0, 4),
              "a smaller active pool can fill with roots; solo and disabled pools stay quiet");
    }
    {
        // Default two-slot pool bound (18 checkpoints for prompt-cache 6) stays unchanged, while a slot uses spare
        // capacity up to slot_checkpoints(6) so shortening an older message still finds an earlier turn checkpoint.
        const uint64_t mib = 1ull << 20;
        const size_t pool_cap = pool_checkpoints(4096 * mib, 41 * mib, 6, 2);
        const size_t per_slot = slot_checkpoints(6);
        check(pool_cap == 18 && per_slot == 6, "default two-slot pool stays 18 while a slot may keep up to 6");
        std::vector<std::vector<uint64_t>> chains = {{1}, {2}};   // two roots, plenty of spare room inside pool_cap
        uint64_t stamp = 3;
        const auto total = [&] {
            size_t n = 0;
            for (const auto& c : chains) n += c.size();
            return n;
        };
        for (int turn = 0; turn < 5; ++turn) {
            while (chains[1].size() >= per_slot)
                chains[1].erase(chains[1].begin() + (std::ptrdiff_t) eviction_victim(chains[1].data(), chains[1].size(), (int64_t) per_slot));
            chains[1].push_back(stamp++);
            while (total() > pool_cap) {
                const auto [vc, vi] = pool_victim(chains);
                chains[vc].erase(chains[vc].begin() + (std::ptrdiff_t) vi);
            }
        }
        // Shorten history three turns back (dropping the 3 newest turn ends): an earlier turn end remains past root.
        check(chains[1].size() == 6 && chains[1].size() - 3 > 1, "slot keeps earlier turns inside spare pool capacity");
        // Under a tight cap (e.g. 5 checkpoints total), pool_victim still holds the total at or below the cap.
        std::vector<std::vector<uint64_t>> tight = {{1}, {2}};
        const size_t tight_cap = 5;
        for (int turn = 0; turn < 5; ++turn) {
            while (tight[1].size() >= per_slot)
                tight[1].erase(tight[1].begin() + (std::ptrdiff_t) eviction_victim(tight[1].data(), tight[1].size(), (int64_t) per_slot));
            tight[1].push_back(stamp++);
            size_t tn = tight[0].size() + tight[1].size();
            while (tn > tight_cap) {
                const auto [vc, vi] = pool_victim(tight);
                tight[vc].erase(tight[vc].begin() + (std::ptrdiff_t) vi);
                --tn;
            }
        }
        check(tight[0].size() + tight[1].size() == tight_cap && tight[1].size() == 4,
              "under a capped pool the slot uses spare room without exceeding the cap");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
