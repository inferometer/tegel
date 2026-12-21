// include/basalt/backend/stages/cpu.hpp - shared CPU expert path exposed through the backend op table.
//
// The host AVX2/AVX-512 expert kernels are shared across architectures (one implementation in the build's CPU kernel
// library); a backend exposes them through OpTable::cpu so MoE stage ops and model sessions reach the same path via
// the per-device Device. CpuBridge (src/backend/common/cpu_bridge.hpp) validates and dispatches these pointers.
#pragma once

#include "basalt/backend/op_info.hpp"
#include "basalt/backend/result.hpp"
#include "basalt/backend/types.hpp"

#include <cstdint>

namespace basalt::backend {

class Device;

/// One layer's expert plan for the CPU path. Weights are host-accessible pack blobs (mmap/RAM tier), not device memory.
struct CpuExpertPlan {
    int n_embd = 0;
    int n_ff = 0;
    int n_expert = 0;
    QuantFormat gate_up_fmt = QuantFormat::Unknown;
    QuantFormat down_fmt = QuantFormat::Unknown;
    const void* gate_up_weights = nullptr;
    const void* down_weights = nullptr;
    int64_t gate_up_expert_stride = 0;
    int64_t down_expert_stride = 0;
    uint32_t flags = 0;
};

struct CpuExpertArgs {
    const CpuExpertPlan* plan = nullptr;
    const float* x = nullptr;         ///< host or device [rows][n_embd] (host path reads host/page-locked rows)
    float* out = nullptr;             ///< [rows][n_embd] (device or host per backend contract)
    int rows = 0;
    const int32_t* ids = nullptr;     ///< [rows][top_k] selected expert ids (host or device per backend contract)
    const float* weights = nullptr;   ///< [rows][top_k] routing weights
    int top_k = 0;
    int n_threads = 0;                ///< 0: backend default worker count
    int expert_start = 0;             ///< optional expert range subset computed by this call
    int expert_count = 0;
    Stream stream;
};

struct CpuExpertOps {
    OpInfo info;
    Result (*decode)(Device& device, const CpuExpertArgs& args) = nullptr;
    Result (*prompt)(Device& device, const CpuExpertArgs& args) = nullptr;
};

}  // namespace basalt::backend
