// src/backend/device.cpp - Device lifetime, device creation and DeviceCaps helpers.
#include "basalt/backend/device.hpp"

#include "basalt/backend/backend.hpp"
#include "basalt/backend/ops.hpp"

#include <sstream>
#include <string>
#include <utility>

namespace basalt::backend {

std::string caps_summary(const DeviceCaps& caps) {
    std::ostringstream out;
    out << (caps.name.empty() ? std::string("<unnamed device>") : caps.name);
    out << " (" << backend_kind_name(caps.kind) << " cc " << caps.cc_major << "." << caps.cc_minor;
    if (caps.sms > 0) out << ", " << caps.sms << " SMs";
    if (caps.mem_bytes > 0) out << ", " << (caps.mem_bytes / (1024ull * 1024ull)) << " MiB";
    if (!caps.graph_capture) out << ", no graph capture";
    out << ")";
    return out.str();
}

Device::Device(const DeviceCaps& caps, const Backend* backend) : caps_(caps), backend_(backend) {}

Device::~Device() {
    if (backend_ != nullptr && opened_ && backend_->close_device != nullptr) {
        backend_->close_device(*this);
    }
}

Result create_device(const Backend& backend, const DeviceCaps& caps, std::unique_ptr<Device>& out,
                     std::string* err) {
    out.reset();
    std::string why;
    if (!valid_backend(backend, &why)) {
        if (err != nullptr) *err = why;
        return error(why);
    }
    if (backend.kind != caps.kind) {
        std::string msg = "backend '" + std::string(backend.name) + "' is kind " +
                          backend_kind_name(backend.kind) + " but device is kind " + backend_kind_name(caps.kind);
        if (err != nullptr) *err = msg;
        return error(msg);
    }
    std::unique_ptr<Device> device(new Device(caps, &backend));
    if (backend.open_device != nullptr) {
        Result r = backend.open_device(*device);
        if (!r.ok()) {
            if (err != nullptr) *err = r.message;
            return r;
        }
    }
    device->opened_ = true;
    out = std::move(device);
    if (err != nullptr) err->clear();
    return {};
}

Result open_device(const DeviceCaps& caps, std::unique_ptr<Device>& out, std::string* err) {
    out.reset();
    const Backend* backend = nullptr;
    std::string why;
    Result selected = select_backend(caps, backend, why);
    if (!selected.ok()) {
        if (err != nullptr) *err = why;
        return selected;
    }
    return create_device(*backend, caps, out, err);
}

}  // namespace basalt::backend
