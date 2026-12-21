// include/basalt/backend/op_info.hpp - availability and capture metadata carried by every stage op table.
//
// A null callback or `available == false` means the backend does not implement that op; the plan/prepare step can then
// choose a fallback path or refuse with an actionable message naming the op. `capturable` promises the call only
// enqueues work on the given stream (no allocation, sync, host readback, module load, attribute query or lock), so it
// is legal inside stream capture.
#pragma once

#include "basalt/backend/backend.hpp"

#include <cstdint>

namespace basalt::backend {

struct OpInfo {
    uint16_t version = static_cast<uint16_t>(kStageApiVersion);
    bool available = false;
    bool capturable = false;
    bool deterministic = false;      ///< same inputs and stream order give bit-identical outputs on this backend
};

}  // namespace basalt::backend
