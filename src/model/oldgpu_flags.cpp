// src/model/oldgpu_flags.cpp - the flags that a model takes and its runtime for cards before RTX 40 does not read.
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/flags.hpp"

#include <algorithm>
#include <iterator>
#include <string>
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

bool read_prompt_chunk(const FlagRow& row, FlagArgs& args, int& chunk, int& code) {
    constexpr int kUnit = 512, kMost = 1 << 20;
    const std::string text = args.next(row.name);
#if !defined(BASALT_TEGEL_OLDGPU)
    basalt::log::error("basalt", "%s: this model's runtime for these cards chooses its prompt chunks itself", row.name);
    return chunk = 0, code = 2, true;
#endif
    if (text == "auto") return chunk = 0, true;
    FlagValue n;
    if (!read_number(row.name, text.c_str(), FlagKind::I64, n, code)) return true;
    if (n.number < kUnit || n.number > kMost) {
        basalt::log::error("basalt", "%s: auto, or a prompt chunk of %d to %d tokens", row.name, kUnit, kMost);
        return code = 2, true;
    }
    chunk = static_cast<int>(n.number) / kUnit * kUnit;
    return true;
}

}  // namespace basalt::model
