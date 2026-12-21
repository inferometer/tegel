// src/backend/registry.cpp - explicit builtin backend table and per-device backend selection.
//
// The generated include (cmake/backend_targets.cmake, T1) lists one `BASALT_BUILT_BACKEND(<name>)` line per compiled
// per-arch backend library, e.g. pascal/volta/turing/ampere. Each entry names
// `basalt::backend::arch::<name>::make_backend()`. registry.cpp expands the include directly in the table builder, so
// the linker resolves every backend symbol (pulling its static archive in without --whole-archive, independent of link
// order). No static initializers run: the table is a function-local static built once on first use.
//
// Standalone host builds/tests without the generated include see an empty builtin table; tests exercise selection with
// select_backend_from() over fake backends.
#include "basalt/backend/backend.hpp"

#include "basalt/backend/device.hpp"
#include "basalt/backend/ops.hpp"

#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace basalt::backend {

const char* backend_kind_name(BackendKind kind) {
    switch (kind) {
        case BackendKind::Cuda: return "cuda";
    }
    return "?";
}

namespace arch {
#define BASALT_BUILT_BACKEND(name) \
    namespace name { const Backend& make_backend(); }
#if defined(BASALT_BACKEND_BUILTIN_INCLUDE)
#include BASALT_BACKEND_BUILTIN_INCLUDE
#elif defined(__has_include)
#if __has_include("builtin_backends.inc")
#include "builtin_backends.inc"
#endif
#endif
#undef BASALT_BUILT_BACKEND
}  // namespace arch

namespace {

const std::vector<const Backend*>& builtin_table() {
    static const std::vector<const Backend*> table = [] {
        std::vector<const Backend*> v;
#define BASALT_BUILT_BACKEND(name) v.push_back(&arch::name::make_backend());
#if defined(BASALT_BACKEND_BUILTIN_INCLUDE)
#include BASALT_BACKEND_BUILTIN_INCLUDE
#elif defined(__has_include)
#if __has_include("builtin_backends.inc")
#include "builtin_backends.inc"
#endif
#endif
#undef BASALT_BUILT_BACKEND
        return v;
    }();
    return table;
}

std::string describe(const Backend* backend) {
    if (backend == nullptr) return "<null>";
    if (backend->name == nullptr || backend->name[0] == '\0') return "<unnamed>";
    return backend->name;
}

}  // namespace

std::span<const Backend* const> builtin_backends() {
    const std::vector<const Backend*>& table = builtin_table();
    return std::span<const Backend* const>(table.data(), table.size());
}

std::vector<BackendKind> compiled_backends() {
    std::vector<BackendKind> kinds;
    for (const Backend* backend : builtin_table()) {
        if (backend == nullptr) continue;
        bool seen = false;
        for (BackendKind k : kinds) {
            if (k == backend->kind) {
                seen = true;
                break;
            }
        }
        if (!seen) kinds.push_back(backend->kind);
    }
    return kinds;
}

const Backend* backend_for_kind(BackendKind kind) {
    for (const Backend* backend : builtin_table())
        if (backend != nullptr && backend->kind == kind) return backend;
    return nullptr;
}

const Backend* find_backend_by_name(std::string_view name) {
    if (name.empty()) return nullptr;
    for (const Backend* backend : builtin_table()) {
        if (backend == nullptr || backend->name == nullptr) continue;
        if (name == backend->name) return backend;
    }
    return nullptr;
}

bool valid_backend(const Backend& backend, std::string* why) {
    auto fail = [&](std::string msg) {
        if (why != nullptr) *why = std::move(msg);
        return false;
    };
    if (backend.name == nullptr || backend.name[0] == '\0') return fail("backend has no name");
    if (backend.api_version != kBackendApiVersion) {
        return fail("backend '" + describe(&backend) + "' api_version " + std::to_string(backend.api_version) +
                    " != " + std::to_string(kBackendApiVersion));
    }
    if (backend.ops == nullptr) return fail("backend '" + describe(&backend) + "' has a null op table");
    if (backend.ops->api_version != kStageApiVersion) {
        return fail("backend '" + describe(&backend) + "' op table api_version " +
                    std::to_string(backend.ops->api_version) + " != " + std::to_string(kStageApiVersion));
    }
    if (why != nullptr) why->clear();
    return true;
}

Result select_backend_from(std::span<const Backend* const> candidates, const DeviceCaps& caps, const Backend*& out,
                           std::string& err) {
    err.clear();
    auto reject = [&](const std::string& reason) {
        if (!err.empty()) err += "; ";
        err += reason;
    };
    if (candidates.empty()) {
        err = "no backend is compiled into this binary (builtin backend table is empty)";
        return refused(err);
    }
    for (const Backend* backend : candidates) {
        if (backend == nullptr) {
            reject("<null> candidate");
            continue;
        }
        std::string why;
        if (!valid_backend(*backend, &why)) {
            reject(why);
            continue;
        }
        if (backend->kind != caps.kind) {
            reject("'" + describe(backend) + "' is kind " + backend_kind_name(backend->kind) + ", device is " +
                   backend_kind_name(caps.kind));
            continue;
        }
        if (backend->supports_device != nullptr && !backend->supports_device(caps)) {
            reject("'" + describe(backend) + "' does not support " + caps_summary(caps));
            continue;
        }
        out = backend;
        return {};
    }
    std::string detail = err;
    err = "no compiled backend matches " + caps_summary(caps) + ": " + detail;
    return refused(err);
}

Result select_backend(const DeviceCaps& caps, const Backend*& out, std::string& err) {
    return select_backend_from(builtin_backends(), caps, out, err);
}

}  // namespace basalt::backend
