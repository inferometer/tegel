// include/basalt/backend/ext.hpp - versioned model extension lookup.
//
// The generic stage table covers common blocks; hot model-specific paths (e.g. Qwen4 QSA/GDN/hyper-connections or
// DeepSeek MLA/Engram) stay expressible as model-owned POD extension structs. A model defines its struct (pure function
// pointers, no CUDA types) in include/basalt/models/<model>/backend_ext.hpp and asks for it once at plan time:
//
//     const auto* ops = backend::extension_for<models::qwen4exp::backend_ext::Ops>(device, "qwen4exp", 1);
//
// Each backend registers its per-arch extensions in a static table passed to lookup_extension(); version matching is
// exact, so an ABI change bumps the model's version constant and old backends return null (the model falls back to its
// generic composite path).
#pragma once

#include "basalt/backend/device.hpp"
#include "basalt/backend/ops.hpp"

#include <cstddef>
#include <cstring>

namespace basalt::backend {

/// One registered model extension entry in a backend's static table.
struct ExtensionEntry {
    const char* model_arch = nullptr; ///< pack architecture string, e.g. "qwen4exp"
    uint32_t version = 0;             ///< exact ABI version the implementation speaks
    const void* abi = nullptr;        ///< pointer to the model-owned POD ops struct (null: no implementation)
};

/// Finds an extension in an explicit entry table. Returns null for null table, null/mismatched arch, mismatched
/// version, or null abi. `model_arch` may be null (treated as no match).
inline const void* lookup_extension(const ExtensionEntry* entries, std::size_t count, const char* model_arch,
                                    uint32_t version) {
    if (entries == nullptr || model_arch == nullptr) return nullptr;
    for (std::size_t i = 0; i < count; ++i) {
        const ExtensionEntry& e = entries[i];
        if (e.model_arch == nullptr || e.abi == nullptr) continue;
        if (e.version == version && std::strcmp(e.model_arch, model_arch) == 0) return e.abi;
    }
    return nullptr;
}

/// Array overload for a backend's static ExtensionEntry table.
template <std::size_t N>
inline const void* lookup_extension(const ExtensionEntry (&entries)[N], const char* model_arch, uint32_t version) {
    return lookup_extension(entries, N, model_arch, version);
}

/// Calls the backend op table's extension hook (null when the backend provides no extensions).
inline const void* find_extension(const OpTable& ops, const char* model_arch, uint32_t version) {
    if (ops.extension == nullptr || model_arch == nullptr) return nullptr;
    return ops.extension(model_arch, version);
}

inline const void* find_extension(const Device& device, const char* model_arch, uint32_t version) {
    return find_extension(device.ops(), model_arch, version);
}

/// Typed view of a model extension ABI struct; `Extension` is the model-owned POD struct.
template <class Extension>
inline const Extension* extension_for(const Device& device, const char* model_arch, uint32_t version) {
    return static_cast<const Extension*>(find_extension(device, model_arch, version));
}

inline bool has_extension(const Device& device, const char* model_arch, uint32_t version) {
    return find_extension(device, model_arch, version) != nullptr;
}

}  // namespace basalt::backend
