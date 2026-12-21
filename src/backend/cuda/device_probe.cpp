// src/backend/cuda/device_probe.cpp - CUDA runtime device capability probe and per-device backend open (T2).
//
// Queries cudaDeviceProp + cudaDeviceGetAttribute (no context creation, no allocations), maps the compute capability
// through cuda::cuda_caps_from_props() and hands DeviceCaps to backend::open_device(). Mixed devices (e.g. sm_86 main
// + sm_75 peer) are probed and opened independently; each Device binds its own backend family.
#include "basalt/backend/cuda/probe.hpp"

#include "basalt/backend/device.hpp"

#include <cuda_runtime.h>

#include <string>
#include <utility>
#include <vector>

namespace basalt::backend::cuda {

namespace {

Result cuda_call_error(const char* call, cudaError_t e, int ordinal) {
    const std::string msg = std::string(call) + " failed for CUDA device " + std::to_string(ordinal) + ": " +
                            cudaGetErrorString(e) + " (code " + std::to_string(static_cast<int>(e)) + ")";
    (void) cudaGetLastError();
    return error(msg);
}

int device_attr(int ordinal, cudaDeviceAttr attr, int fallback) {
    int value = 0;
    if (cudaDeviceGetAttribute(&value, attr, ordinal) == cudaSuccess) return value;
    (void) cudaGetLastError();
    return fallback;
}

}  // namespace

Result query_cuda_device_props(int ordinal, CudaDeviceProps& out, std::string* err) {
    out = CudaDeviceProps{};
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess) {
        Result r = cuda_call_error("cudaGetDeviceCount", e, ordinal);
        if (err != nullptr) *err = r.message;
        return r;
    }
    if (ordinal < 0 || ordinal >= count) {
        std::string msg = "CUDA device ordinal " + std::to_string(ordinal) + " is out of range (" +
                          std::to_string(count) + (count == 1 ? " visible device)" : " visible devices)");
        if (err != nullptr) *err = msg;
        return error(std::move(msg));
    }
    cudaDeviceProp prop{};
    e = cudaGetDeviceProperties(&prop, ordinal);
    if (e != cudaSuccess) {
        Result r = cuda_call_error("cudaGetDeviceProperties", e, ordinal);
        if (err != nullptr) *err = r.message;
        return r;
    }
    CudaDeviceProps p;
    p.ordinal = ordinal;
    p.name = std::string(prop.name);
    p.cc_major = device_attr(ordinal, cudaDevAttrComputeCapabilityMajor, prop.major);
    p.cc_minor = device_attr(ordinal, cudaDevAttrComputeCapabilityMinor, prop.minor);
    p.sms = device_attr(ordinal, cudaDevAttrMultiProcessorCount, prop.multiProcessorCount);
    p.max_threads_per_block = device_attr(ordinal, cudaDevAttrMaxThreadsPerBlock, prop.maxThreadsPerBlock);
    p.max_smem_per_block =
        device_attr(ordinal, cudaDevAttrMaxSharedMemoryPerBlock, static_cast<int>(prop.sharedMemPerBlock));
    p.max_smem_optin =
        device_attr(ordinal, cudaDevAttrMaxSharedMemoryPerBlockOptin, static_cast<int>(prop.sharedMemPerBlockOptin));
    p.l2_bytes = device_attr(ordinal, cudaDevAttrL2CacheSize, static_cast<int>(prop.l2CacheSize));
    p.mem_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
    p.integrated = device_attr(ordinal, cudaDevAttrIntegrated, prop.integrated ? 1 : 0) != 0;
    out = std::move(p);
    if (err != nullptr) err->clear();
    return {};
}

Result probe_cuda_device(int ordinal, DeviceCaps& out, std::string* err) {
    CudaDeviceProps props;
    Result r = query_cuda_device_props(ordinal, props, err);
    if (!r.ok()) return r;
    return cuda_caps_from_props(props, out, err);
}

Result open_cuda_device(int ordinal, std::unique_ptr<Device>& out, std::string* err) {
    out.reset();
    DeviceCaps caps;
    Result r = probe_cuda_device(ordinal, caps, err);
    if (!r.ok()) return r;
    std::string why;
    Result opened = open_device(caps, out, &why);
    if (!opened.ok()) {
        std::string msg = "CUDA" + std::to_string(ordinal) + ": " + why;
        if (err != nullptr) *err = msg;
        return Result{opened.status, std::move(msg)};
    }
    if (err != nullptr) err->clear();
    return {};
}

Result open_cuda_devices(std::vector<std::unique_ptr<Device>>& out, std::string* err) {
    out.clear();
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess) {
        Result r = cuda_call_error("cudaGetDeviceCount", e, 0);
        if (err != nullptr) *err = r.message;
        return r;
    }
    std::vector<std::unique_ptr<Device>> devices;
    devices.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        std::unique_ptr<Device> device;
        std::string why;
        Result r = open_cuda_device(i, device, &why);
        if (!r.ok()) {
            if (err != nullptr) *err = why;
            return r;
        }
        devices.push_back(std::move(device));
    }
    out = std::move(devices);
    if (err != nullptr) err->clear();
    return {};
}

}  // namespace basalt::backend::cuda
