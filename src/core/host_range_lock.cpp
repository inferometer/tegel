// src/core/host_range_lock.cpp - the OS page lock as a HostRangeLock, for host bytes a parked conversation owns.
#include "basalt/core/conversation_cache.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>

namespace basalt::core {
namespace {

std::atomic<bool> limit_said{false};   // the start named the locked-memory limit

/// A short lock is not an error - the bytes stay ordinary memory - but it is the one thing that makes a parked
/// conversation refault, so the reason the OS said no is worth reading in the log. At most one line per ten
/// seconds: a tier that cannot be locked would otherwise say so for every range of every park.
void note_short_lock(size_t asked, const basalt::platform::LockResult& r) {
    if (r.at_limit && limit_said.load()) return;
    static std::atomic<int64_t> last{0};
    const int64_t now = std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
    int64_t prev = last.load();
    if (now - prev < 10 || !last.compare_exchange_strong(prev, now)) return;
    basalt::log::warn("basalt serve", "conversation cache: page lock took %zu of %zu MiB (%s)",
                      (size_t) (r.locked_bytes >> 20), asked >> 20, r.note.c_str());
}

size_t lock_range(const void* p, size_t bytes) {
    if (p == nullptr || bytes == 0) return 0;
    const basalt::platform::LockResult r = basalt::platform::lock_resident(const_cast<void*>(p), bytes);
    if (r.locked_bytes < bytes) note_short_lock(bytes, r);
    return r.locked_bytes;   // a refused range locks nothing and is ordinary memory; a partial one locks its prefix
}

void unlock_range(const void* p, size_t bytes) {
    if (p == nullptr || bytes == 0) return;
    basalt::platform::unlock_resident(const_cast<void*>(p), bytes);
}

}  // namespace

const HostRangeLock kMlockRange = {lock_range, unlock_range};

void ConversationCache::enable_default_lock() {
    if (!enabled()) return;   // no tier, nothing to hold
    if (const std::string limit = basalt::platform::lock_refusal(budget_); !limit.empty() && !limit_said.exchange(true))
        basalt::log::info("basalt serve", "conversation cache: the locked-memory limit (%s) leaves no room for the %llu MiB of parked "
                          "conversations beside the engine's other locks: when RAM runs short, the system may swap them out, and they "
                          "return more slowly (memlock in /etc/security/limits.conf or systemd's LimitMEMLOCK raises the limit)",
                          limit.c_str(), (unsigned long long) (budget_ >> 20));
    // Read what the machine will spare for every park rather than once here. A cache built while the box is at its
    // most crowded - an engine starting beside the one it replaces - would otherwise keep the tier pageable for the
    // rest of the run, which is the exact failure this lock exists to stop. An unknown reading asks for the tier in
    // full and lets the OS refuse what it cannot give.
    set_lock(&kMlockRange, [this] {
        bool known = false;
        const uint64_t spare = basalt::platform::ram_budget(&known);
        // half of it at most: the other programs get RAM back from the unlocked half before the RAM guard has to act
        return known ? static_cast<size_t>(std::min<uint64_t>(spare / 2, budget_)) : static_cast<size_t>(budget_);
    });
}

}  // namespace basalt::core
