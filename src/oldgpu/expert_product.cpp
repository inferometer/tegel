// src/oldgpu/expert_product.cpp - see expert_product.hpp.
#include "oldgpu/expert_product.hpp"

#include <algorithm>

namespace basalt::oldgpu {

size_t ExpertShape::largest(bool with_tail) const {
    size_t most = 0;
    for (const ExpertLayer& l : layers) most = std::max(most, l.bytes + (with_tail ? l.tail : 0));
    return most;
}

}  // namespace basalt::oldgpu
