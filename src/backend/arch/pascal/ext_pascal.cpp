// src/backend/arch/pascal/ext_pascal.cpp - thread-safe plan-time extension registry for the Pascal backend.
// Same plan-time registration contract as the Ampere/Turing backend ext_*.cpp; errors name "pascal".
#include "ext_pascal.hpp"

#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::backend::arch::pascal {
namespace {

struct Registry {
    std::mutex mutex;
    std::vector<ExtensionEntry> entries;
    std::deque<std::string> owned_names;
};

constexpr std::size_t kMaxExtensionEntries = 256;

Registry& registry() {
    static Registry r;
    return r;
}

}  // namespace

Result register_extension(const char* model_arch, uint32_t version, const void* abi) {
    if (model_arch == nullptr || model_arch[0] == '\0') {
        return error("pascal extension registration: model_arch is null/empty");
    }
    if (abi == nullptr) return error("pascal extension registration: abi pointer is null");
    ExtensionEntry e{model_arch, version, abi};
    return register_extension_table(&e, 1);
}

Result register_extension_table(const ExtensionEntry* entries, std::size_t count) {
    if (entries == nullptr) {
        if (count == 0) return {};
        return error("pascal extension registration: null entries with count > 0");
    }
    Registry& r = registry();
    std::lock_guard<std::mutex> lock(r.mutex);
    std::vector<ExtensionEntry> incoming;
    incoming.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const ExtensionEntry& e = entries[i];
        if (e.model_arch == nullptr || e.model_arch[0] == '\0' || e.abi == nullptr) continue;  // skip empty slots
        // Check conflicts against already registered entries and within this batch.
        auto find_conflict = [&](const std::vector<ExtensionEntry>& list, const void*& existing_abi) -> bool {
            for (const ExtensionEntry& x : list) {
                if (x.version == e.version && std::strcmp(x.model_arch, e.model_arch) == 0) {
                    existing_abi = x.abi;
                    return true;
                }
            }
            return false;
        };
        const void* existing = nullptr;
        if (find_conflict(r.entries, existing) || find_conflict(incoming, existing)) {
            if (existing == e.abi) continue;  // idempotent re-registration
            return refused(std::string("pascal extension registration: conflicting abi for '") + e.model_arch +
                           "' version " + std::to_string(e.version));
        }
        incoming.push_back(e);
    }
    if (r.entries.size() + incoming.size() > kMaxExtensionEntries) {
        return error("pascal extension registration: registry capacity exceeded (max " +
                     std::to_string(kMaxExtensionEntries) + ")");
    }
    for (ExtensionEntry& e : incoming) {
        r.owned_names.emplace_back(e.model_arch);
        e.model_arch = r.owned_names.back().c_str();
        r.entries.push_back(e);
    }
    return {};
}

void clear_extension_registry() {
    Registry& r = registry();
    std::lock_guard<std::mutex> lock(r.mutex);
    r.entries.clear();
    r.owned_names.clear();
}

const void* extension_lookup(const char* model_arch, uint32_t version) {
    if (model_arch == nullptr) return nullptr;
    Registry& r = registry();
    std::lock_guard<std::mutex> lock(r.mutex);
    const void* found = nullptr;
    for (const ExtensionEntry& e : r.entries) {
        if (e.version == version && e.model_arch != nullptr && std::strcmp(e.model_arch, model_arch) == 0) {
            found = e.abi;
            break;
        }
    }
    return found;
}

}  // namespace basalt::backend::arch::pascal
