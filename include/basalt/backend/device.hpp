// include/basalt/backend/device.hpp - runtime device capabilities and the per-device backend handle.
//
// A Device binds one probed device (BackendKind, compute capability, memory, feature flags) to the Backend family
// selected for it. It owns backend-private per-device state (kernel handles, warm flags) so no global/static arrays or
// mutex+map lookups sit on the per-token path. Mixed-arch runs (e.g. sm_86 main + sm_75 peer) hold one Device per card;
// plans are resolved per Device and always carry the ops of their own device.
#pragma once

#include "basalt/backend/backend.hpp"
#include "basalt/backend/ops.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace basalt::backend {

/// Generic hardware capability flags (backend-neutral spelling). Backend-specific traits live in backend/<kind>/.
enum class Feature : uint32_t {
    None = 0,
    TensorCoreF16 = 1u << 0,
    TensorCoreI8 = 1u << 1,
    TensorCoreFp8 = 1u << 2,
    TensorCoreFp4 = 1u << 3,
    AsyncCopy = 1u << 4,                 ///< CUDA cp.async or equivalent
    Tma = 1u << 5,                       ///< tensor-memory accelerator / mbarrier bulk copy
    ProgrammaticDependentLaunch = 1u << 6,
    GraphCapture = 1u << 7,              ///< stream capture/replay supported
    Int8Dot = 1u << 8,                   ///< 4x int8 dot instruction (CUDA __dp4a / HIP v_dot4)
};

constexpr uint32_t feature_bit(Feature f) { return static_cast<uint32_t>(f); }

/// Capabilities of one device, read once at startup. Compute capability numbers stay backend-specific (`cc_major`/
/// `cc_minor` are CUDA sm numbers for BackendKind::Cuda); model code should test capability flags/ops instead of CC.
struct DeviceCaps {
    BackendKind kind = BackendKind::Cuda;
    int device_index = -1;               ///< backend ordinal visible to this process
    std::string name;                    ///< e.g. "NVIDIA GeForce RTX 3070"
    int cc_major = 0, cc_minor = 0;      ///< compute capability / backend-specific arch numbers (CUDA: 8, 6)
    int sms = 0;                         ///< streaming multiprocessors / compute units
    int max_threads_per_block = 0;
    int max_smem_per_block = 0;          ///< default shared memory per block (bytes)
    int max_smem_optin = 0;              ///< opt-in dynamic shared memory limit (runtime attr)
    int l2_bytes = 0;
    uint64_t mem_bytes = 0;
    bool integrated = false;

    bool tensor_core_f16 = false;
    bool tensor_core_i8 = false;
    bool tensor_core_fp8 = false;
    bool tensor_core_fp4 = false;
    bool async_copy = false;
    bool tma = false;
    bool programmatic_dependent_launch = false;
    bool dp4a = false;
    bool graph_capture = true;           ///< stream capture/replay works on this backend/device

    /// Additional backend-private capability bits; named flags above are authoritative for the generic Feature set.
    uint32_t feature_mask = 0;
};

/// Tests a generic capability flag against the named fields of DeviceCaps.
inline bool has_feature(const DeviceCaps& caps, Feature feature) {
    switch (feature) {
        case Feature::None: return false;
        case Feature::TensorCoreF16: return caps.tensor_core_f16;
        case Feature::TensorCoreI8: return caps.tensor_core_i8;
        case Feature::TensorCoreFp8: return caps.tensor_core_fp8;
        case Feature::TensorCoreFp4: return caps.tensor_core_fp4;
        case Feature::AsyncCopy: return caps.async_copy;
        case Feature::Tma: return caps.tma;
        case Feature::ProgrammaticDependentLaunch: return caps.programmatic_dependent_launch;
        case Feature::GraphCapture: return caps.graph_capture;
        case Feature::Int8Dot: return caps.dp4a;
    }
    return (caps.feature_mask & feature_bit(feature)) != 0;
}

/// Sets the named capability field and the feature_mask bit together.
inline void add_feature(DeviceCaps& caps, Feature feature) {
    caps.feature_mask |= feature_bit(feature);
    switch (feature) {
        case Feature::TensorCoreF16: caps.tensor_core_f16 = true; break;
        case Feature::TensorCoreI8: caps.tensor_core_i8 = true; break;
        case Feature::TensorCoreFp8: caps.tensor_core_fp8 = true; break;
        case Feature::TensorCoreFp4: caps.tensor_core_fp4 = true; break;
        case Feature::AsyncCopy: caps.async_copy = true; break;
        case Feature::Tma: caps.tma = true; break;
        case Feature::ProgrammaticDependentLaunch: caps.programmatic_dependent_launch = true; break;
        case Feature::GraphCapture: caps.graph_capture = true; break;
        case Feature::Int8Dot: caps.dp4a = true; break;
        case Feature::None: break;
    }
}

/// True when the device can run plans that use stream capture/replay.
inline bool caps_support_capture(const DeviceCaps& caps) { return caps.graph_capture; }

/// One-line human-readable summary for diagnostics/refusals, e.g.
/// "NVIDIA GeForce RTX 3070 (cuda cc 8.6, 46 SMs, 8192 MiB, capture)".
std::string caps_summary(const DeviceCaps& caps);

/// A device handle bound to one Backend family. Non-copyable/non-movable so pointers stored in plans stay valid.
class Device {
public:
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&&) = delete;
    Device& operator=(Device&&) = delete;
    ~Device();

    BackendKind kind() const { return caps_.kind; }
    const DeviceCaps& caps() const { return caps_; }
    const Backend& backend() const { return *backend_; }
    const char* backend_name() const { return backend_->name; }
    /// The selected backend's op table (never null for a created Device).
    const OpTable& ops() const { return *backend_->ops; }

    /// Backend-private per-device state (nullable). Owned by the backend; Device only stores the pointer and passes
    /// *this to close_device so the backend can free it.
    void* state() const { return state_; }
    void set_state(void* state) { state_ = state; }
    template <class T>
    T* state_as() const { return static_cast<T*>(state_); }

private:
    friend Result create_device(const Backend&, const DeviceCaps&, std::unique_ptr<Device>&, std::string*);
    Device(const DeviceCaps& caps, const Backend* backend);

    DeviceCaps caps_;
    const Backend* backend_ = nullptr;
    void* state_ = nullptr;
    bool opened_ = false;
};

/// Creates a Device bound to an explicit backend (skips the registry lookup). Used by open_device() after selection
/// and by tests/runtime code that already holds a Backend. Calls backend.open_device when set; if it fails the device
/// is destroyed and the error returned. `err` (optional) receives the failure text.
Result create_device(const Backend& backend, const DeviceCaps& caps, std::unique_ptr<Device>& out,
                     std::string* err = nullptr);

/// Selects a backend from builtin_backends() for `caps` and creates its Device.
Result open_device(const DeviceCaps& caps, std::unique_ptr<Device>& out, std::string* err = nullptr);

}  // namespace basalt::backend
