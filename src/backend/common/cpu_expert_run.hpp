// src/backend/common/cpu_expert_run.hpp - shared implementation entry point for OpTable::cpu expert execution.
#pragma once

#include "basalt/backend/stages/cpu.hpp"

namespace basalt::backend::common {

/// Runs one CpuExpertArgs call over host-resident expert blobs. `backend_tag` only prefixes error messages so each
/// arch wrapper keeps its historical error text while sharing the engine and kernels.
Result run_cpu_expert(const CpuExpertArgs& args, const char* backend_tag);

}  // namespace basalt::backend::common
