// src/backend/common/cpu_bridge.hpp - host-side driver for the shared CPU expert path (OpTable::cpu).
//
// MoE stage ops and model sessions use this helper instead of testing function pointers themselves. The bridge binds
// one Device's CpuExpertOps and reports NotImplemented when the backend leaves the CPU path unavailable (e.g. a build
// without CPU expert kernels).
#pragma once

#include "basalt/backend/device.hpp"
#include "basalt/backend/result.hpp"
#include "basalt/backend/stages/cpu.hpp"

namespace basalt::backend {

class CpuBridge {
public:
    CpuBridge() = default;

    /// Binds to `device`'s CpuExpertOps when the backend provides available decode/prompt callbacks.
    /// Returns NotImplemented when the backend has no CPU expert path; `out` is reset in that case.
    static Result open(Device& device, CpuBridge& out);

    bool available() const { return device_ != nullptr && ops_ != nullptr; }
    const CpuExpertOps* ops() const { return ops_; }

    Result decode(const CpuExpertArgs& args) const;
    Result prompt(const CpuExpertArgs& args) const;

private:
    Device* device_ = nullptr;
    const CpuExpertOps* ops_ = nullptr;
};

}  // namespace basalt::backend
