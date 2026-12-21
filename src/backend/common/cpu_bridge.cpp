// src/backend/common/cpu_bridge.cpp - CpuBridge implementation.
#include "cpu_bridge.hpp"

#include "launch.hpp"

namespace basalt::backend {

Result CpuBridge::open(Device& device, CpuBridge& out) {
    out.device_ = nullptr;
    out.ops_ = nullptr;
    const CpuExpertOps& cpu = device.ops().cpu;
    if (!cpu.info.available || cpu.decode == nullptr || cpu.prompt == nullptr) {
        return detail::missing_op(device.backend().name, "CPU expert ops (decode/prompt)");
    }
    out.device_ = &device;
    out.ops_ = &cpu;
    return {};
}

Result CpuBridge::decode(const CpuExpertArgs& args) const {
    if (!available()) return not_implemented("CPU expert bridge is not open");
    return ops_->decode(*device_, args);
}

Result CpuBridge::prompt(const CpuExpertArgs& args) const {
    if (!available()) return not_implemented("CPU expert bridge is not open");
    return ops_->prompt(*device_, args);
}

}  // namespace basalt::backend
