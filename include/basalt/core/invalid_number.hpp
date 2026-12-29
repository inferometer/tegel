// include/basalt/core/invalid_number.hpp - what a run says where its calculation gave infinity or NaN.
#pragma once

#include <string>

namespace basalt::core {

/// `where`: what was invalid, such as "the logits".
inline std::string invalid_number(const std::string& where) {
    return "a calculation gave an invalid number in " + where +
           ", so the text cannot go on. The model file may be damaged or was read wrongly: compare its checksum with the publisher's. "
           "If the file is right, please report this with the model's name and the flags";
}

}  // namespace basalt::core
