// include/basalt/backend/cuda/probe.hpp - CUDA device capability probe and old-GPU profile gating (Inferrum, T2).
//
// Fork-owned, additive to T0's backend/cuda/arch.hpp. Header-only pure pieces (no CUDA headers) are used by host
// seams (cuda_cc.hpp, gpu_select, device.cu) and unit tests; the CUDA-runtime queries and Device creation live in
// src/backend/cuda/device_probe.cpp.
//
// Behaviour:
//   * old-GPU profiles (legacy: sm_60/61/70/72/75/80/86; modern: sm_75/80/86) accept exactly their compiled target
//     architectures. Ada (sm_89), Blackwell (sm_100/120/121) and every non-target CC are refused with a clear message.
//   * Upstream profile (INFERRUM_PROFILE=upstream) builds no Inferrum CUDA backends; the probe refuses with an
//     explicit message so upstream single-CC host code paths stay in charge.
//   * DeviceCaps are filled from T0's CudaArchTraits via cuda_arch_of()/apply_cuda_arch_caps() and the runtime
//     attributes supplied by the caller.
#pragma once

#include "basalt/backend/cuda/arch.hpp"
#include "basalt/backend/device.hpp"
#include "basalt/backend/result.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::backend::cuda {

/// Build profile resolved by cmake/oldgpu.cmake (compile definitions are global in this tree).
enum class Profile : uint8_t { Upstream = 0, Legacy, Modern, Unknown };

inline constexpr Profile compiled_profile() {
#if defined(BASALT_INFERRUM_PROFILE_LEGACY)
    return Profile::Legacy;
#elif defined(BASALT_INFERRUM_PROFILE_MODERN)
    return Profile::Modern;
#elif defined(BASALT_INFERRUM_OLDGPU)
    return Profile::Unknown;  // old-GPU build without a resolved legacy/modern profile: fail closed
#else
    return Profile::Upstream;
#endif
}

inline constexpr const char* profile_name(Profile p) {
    switch (p) {
        case Profile::Upstream: return "upstream";
        case Profile::Legacy: return "legacy";
        case Profile::Modern: return "modern";
        case Profile::Unknown: return "unknown";
    }
    return "unknown";
}

inline constexpr const char* profile_name() { return profile_name(compiled_profile()); }

/// The compute capabilities an old-GPU profile compiles for, e.g. "sm_60/61/70/72/75/80/86".
inline constexpr const char* profile_arch_names(Profile p) {
    switch (p) {
        case Profile::Legacy: return "sm_60/61/70/72/75/80/86";
        case Profile::Modern: return "sm_75/80/86";
        case Profile::Upstream: return "sm_120/121";
        case Profile::Unknown: return "sm_?";
    }
    return "sm_?";
}

inline constexpr const char* profile_arch_names() { return profile_arch_names(compiled_profile()); }

/// Whether `arch` belongs to the profile's target set.
inline constexpr bool arch_in_profile(Profile p, CudaArch arch) {
    switch (p) {
        case Profile::Legacy: return true;  // CudaArch only enumerates sm_60/61/70/72/75/80/86
        case Profile::Modern:
            return arch == CudaArch::Sm75 || arch == CudaArch::Sm80 || arch == CudaArch::Sm86;
        default: return false;
    }
}

inline constexpr bool arch_in_profile(CudaArch arch) { return arch_in_profile(compiled_profile(), arch); }

/// Profile check by compute capability numbers (Ada/Blackwell and unknown CCs are never members of an old-GPU profile).
inline bool profile_supports_cc(Profile p, int major, int minor) {
    if (p != Profile::Legacy && p != Profile::Modern) return false;
    const auto arch = cuda_arch_of(major, minor);
    return arch.has_value() && arch_in_profile(p, *arch);
}

inline bool profile_supports_cc(int major, int minor) { return profile_supports_cc(compiled_profile(), major, minor); }

/// Raw runtime facts for one CUDA device, as read by query_cuda_device_props() or supplied by tests.
struct CudaDeviceProps {
    int ordinal = -1;
    std::string name;
    int cc_major = 0, cc_minor = 0;
    int sms = 0;
    int max_threads_per_block = 0;
    int max_smem_per_block = 0;
    int max_smem_optin = 0;
    int l2_bytes = 0;
    uint64_t mem_bytes = 0;
    bool integrated = false;
};

/// Human-readable description of an unsupported CC for diagnostics ("sm_89 (Ada) is not an Inferrum target").
inline std::string unsupported_cc_class(int major, int minor) {
    const int cc = major * 10 + minor;
    const std::string sm = "sm_" + std::to_string(cc);
    switch (cc) {
        case 89: return sm + " (Ada) is not an Inferrum target";
        case 90: return sm + " (Hopper) is not an Inferrum target";
        case 100: return sm + " (Blackwell datacenter) is not an Inferrum target";
        case 120:
        case 121: return sm + " (Blackwell) is not supported by Inferrum old-GPU builds";
        default: return sm + " is not a supported Inferrum CUDA target";
    }
}

/// Maps explicit runtime props onto DeviceCaps: validates the CC against the compiled profile, maps it through
/// cuda_arch_of()/apply_cuda_arch_caps() and copies the runtime attributes (name, SM count, shared memory, L2, VRAM,
/// integrated flag). On refusal/error `out` is left cleared and `err` (when non-null) receives the full message.
inline Result cuda_caps_from_props(const CudaDeviceProps& p, DeviceCaps& out, std::string* err = nullptr) {
    out = DeviceCaps{};
    auto fail = [&](Status status, std::string msg) {
        if (err != nullptr) *err = msg;
        return Result{status, std::move(msg)};
    };
    const Profile prof = compiled_profile();
    const std::string label = "CUDA" + std::to_string(p.ordinal) +
                              (p.name.empty() ? std::string() : " (" + p.name + ")");

    if (prof == Profile::Upstream) {
        return fail(Status::Refused,
                    label + ": Inferrum CUDA backend probing/selection is disabled in the upstream single-CC profile "
                            "(INFERRUM_PROFILE=upstream, sm_120/121); configure INFERRUM_PROFILE=legacy or modern");
    }
    if (prof == Profile::Unknown) {
        return fail(Status::Error, label + ": BASALT_INFERRUM_OLDGPU is set without a resolved legacy/modern profile");
    }
    if (p.cc_major <= 0) {
        return fail(Status::Refused, label + " reports an unknown compute capability (" + std::to_string(p.cc_major) +
                                         "." + std::to_string(p.cc_minor) + "); cannot select an Inferrum CUDA backend");
    }
    const auto arch = cuda_arch_of(p.cc_major, p.cc_minor);
    if (!arch.has_value()) {
        return fail(Status::Refused,
                    label + " reports compute capability " + std::to_string(p.cc_major) + "." +
                        std::to_string(p.cc_minor) + " (" + unsupported_cc_class(p.cc_major, p.cc_minor) + "); this " +
                        profile_name(prof) + " build supports " + profile_arch_names(prof) +
                        " (Pascal through Ampere only)");
    }
    if (!arch_in_profile(prof, *arch)) {
        return fail(Status::Refused,
                    label + " reports compute capability " + std::to_string(p.cc_major) + "." +
                        std::to_string(p.cc_minor) + " (" + cuda_arch_name(*arch) + "): not available in the " +
                        profile_name(prof) + " profile (supported: " + profile_arch_names(prof) +
                        "); use the legacy CUDA 12.9 build for Pascal/Volta");
    }

    apply_cuda_arch_caps(*arch, out);
    out.kind = BackendKind::Cuda;
    out.device_index = p.ordinal;
    out.name = p.name.empty() ? std::string(cuda_arch_name(*arch)) : p.name;
    out.sms = p.sms;
    out.max_threads_per_block = p.max_threads_per_block;
    out.max_smem_per_block = p.max_smem_per_block;
    out.max_smem_optin = p.max_smem_optin;
    out.l2_bytes = p.l2_bytes;
    out.mem_bytes = p.mem_bytes;
    out.integrated = p.integrated;
    if (err != nullptr) err->clear();
    return {};
}

// ---- CUDA runtime side (src/backend/cuda/device_probe.cpp) ------------------------------------------------

/// Queries one visible CUDA device's raw properties/attributes (CPU-side metadata; creates no context).
Result query_cuda_device_props(int ordinal, CudaDeviceProps& out, std::string* err = nullptr);

/// Queries one device and maps it to DeviceCaps (see cuda_caps_from_props).
Result probe_cuda_device(int ordinal, DeviceCaps& out, std::string* err = nullptr);

/// Probes one device and selects/opens its compiled backend through open_device(caps, out).
Result open_cuda_device(int ordinal, std::unique_ptr<Device>& out, std::string* err = nullptr);

/// Opens every visible CUDA device (mixed architectures such as sm_86 + sm_75 are supported: each device gets its
/// own Backend/Device). Fails without partial output when any visible device is unsupported or has no compiled
/// backend; the error names the offending ordinal/device.
Result open_cuda_devices(std::vector<std::unique_ptr<Device>>& out, std::string* err = nullptr);

}  // namespace basalt::backend::cuda
