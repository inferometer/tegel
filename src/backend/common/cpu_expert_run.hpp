// src/backend/common/cpu_expert_run.hpp - shared implementation entry point for OpTable::cpu expert execution.
#pragma once

#include "basalt/backend/stages/cpu.hpp"

namespace basalt::backend::common {

/// Runs one CpuExpertArgs call over host-resident expert blobs. `backend_tag` only prefixes error messages so each
/// arch wrapper keeps its historical error text while sharing the engine and kernels.
Result run_cpu_expert(const CpuExpertArgs& args, const char* backend_tag);

/// A packed matrix in host memory.
struct CpuMatrix {
    QuantFormat fmt = QuantFormat::Unknown;
    const uint8_t* w = nullptr;
    int n_out = 0, n_in = 0;
};
/// y [rows][] = down (silu(gate x) * up x) with the bits of an expert's rows, each matrix in a format of its own.
Result run_cpu_swiglu(const CpuMatrix& gate, const CpuMatrix& up, const CpuMatrix& down, const float* x, float* y, int rows, int n_threads);

}  // namespace basalt::backend::common
