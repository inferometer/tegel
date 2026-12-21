// src/backend/common/launch.hpp - small host-side message helpers shared by backend core translation units.
#pragma once

#include "basalt/backend/result.hpp"

#include <string>
#include <utility>

namespace basalt::backend::detail {

inline Result missing_op(const char* backend_name, const char* what) {
    std::string msg = "backend '";
    msg += backend_name != nullptr ? backend_name : "?";
    msg += "' does not provide ";
    msg += what != nullptr ? what : "op";
    return not_implemented(std::move(msg));
}

}  // namespace basalt::backend::detail
