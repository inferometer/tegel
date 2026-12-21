// include/basalt/backend/compat.hpp - transitional helpers while upstream call sites migrate to backend ops.
//
// Kept deliberately tiny. New code uses backend::Result/OpTable directly; these helpers exist so host code being
// migrated (T2/T5) can report "not migrated yet" and wrap legacy boolean returns consistently, and so the migration is
// easy to grep/remove once no callers remain. No CUDA types are used here.
#pragma once

#include "basalt/backend/device.hpp"
#include "basalt/backend/plan.hpp"
#include "basalt/backend/result.hpp"

#include <string>
#include <utility>

namespace basalt::backend::compat {

/// Converts a legacy boolean success flag (true = ok) into a backend Result with a context prefix.
inline Result from_legacy(bool ok, const char* what, std::string detail = {}) {
    if (ok) return {};
    std::string msg = what != nullptr ? what : "legacy call";
    if (!detail.empty()) {
        msg += ": ";
        msg += detail;
    }
    return error(std::move(msg));
}

/// Reports a direct upstream kernel call that has not been migrated to a backend op yet.
inline Result unmigrated_kernel(const char* kernel_name) {
    std::string msg = "legacy kernel path is not migrated to backend ops";
    if (kernel_name != nullptr && kernel_name[0] != '\0') {
        msg += ": ";
        msg += kernel_name;
    }
    return not_implemented(std::move(msg));
}

/// A device is usable for migrated plans when it is open, has an op table, and reports the API version we compiled
/// against.
inline bool device_ready(const Device* device) {
    return device != nullptr && device->ops().api_version == kStageApiVersion;
}

}  // namespace basalt::backend::compat
