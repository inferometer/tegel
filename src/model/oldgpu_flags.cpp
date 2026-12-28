// src/model/oldgpu_flags.cpp - the flags that a model takes and its runtime for cards before RTX 40 does not read.
#include "basalt/model/adapter.hpp"
#include "basalt/model/flag_table.hpp"

#include <algorithm>
#include <iterator>
#include <vector>

namespace basalt::model {

#if defined(BASALT_TEGEL_OLDGPU)
bool no_effect_here(Flag id, const char* arch) {
    const ModelAdapter* a = arch != nullptr ? find_adapter(arch) : nullptr;
    if (a == nullptr || !a->before_sm80()) return false;
    // upstream's expert tier, its pool for K/V and its workers: no runtime for these cards has them
    constexpr Flag kNowhere[] = {Flag::expert_cache, Flag::peer_reserve_mib, Flag::pool_affinity, Flag::kv_pool};
    if (std::find(std::begin(kNowhere), std::end(kNowhere), id) != std::end(kNowhere)) return true;
    const std::vector<Flag> own = a->unread_flags();
    return std::find(own.begin(), own.end(), id) != own.end();
}
#else
bool no_effect_here(Flag, const char*) { return false; }
#endif

}  // namespace basalt::model
