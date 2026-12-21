// include/basalt/core/cuda_cc.hpp - the compute capability this build's kernels are compiled for.
//
// Upstream (INFERRUM_PROFILE=upstream): one compute capability, 12.0 (discrete Blackwell) or 12.1 (the integrated
// Blackwell GPU of a system-on-chip). The build sets BASALT_CUDA_CC (cmake/target_arch.cmake) from
// CMAKE_CUDA_ARCHITECTURES; every "is this card ours" check reads these names, so no file spells the number.
//
// Inferrum old-GPU profiles (BASALT_INFERRUM_OLDGPU, legacy = sm_60/61/70/72/75/80/86, modern = sm_75/80/86): there is
// no single compute capability. kCudaCC is 0 (never falls back to 120) and cuda_cc_is_ours() is a per-device check
// against the profile's compiled target set. The authoritative capability mapping (cuda_arch_of/apply_cuda_arch_caps
// and runtime device probing) lives in basalt/backend/cuda/{arch,probe}.hpp.
#pragma once

#include <string>

namespace basalt::core {

// INFERRUM-BEGIN: old-GPU multi-arch profiles and per-device capability checks (T2)
#if defined(BASALT_INFERRUM_OLDGPU)

#if defined(BASALT_INFERRUM_PROFILE_LEGACY)
inline constexpr const char* kCudaCCProfileName = "legacy";
inline constexpr const char* kCudaCCArchNames = "sm_60/61/70/72/75/80/86";
inline constexpr const char* kCudaCCArchDotted = "6.0/6.1/7.0/7.2/7.5/8.0/8.6";
#elif defined(BASALT_INFERRUM_PROFILE_MODERN)
inline constexpr const char* kCudaCCProfileName = "modern";
inline constexpr const char* kCudaCCArchNames = "sm_75/80/86";
inline constexpr const char* kCudaCCArchDotted = "7.5/8.0/8.6";
#else
inline constexpr const char* kCudaCCProfileName = "unknown";
inline constexpr const char* kCudaCCArchNames = "sm_?";
inline constexpr const char* kCudaCCArchDotted = "?";
#endif

/// No single compute capability in a multi-arch old-GPU build; tests/callers must use cuda_cc_is_ours(major, minor).
inline constexpr int kCudaCC = 0;
inline constexpr int kCudaCCMajor = 0;
inline constexpr int kCudaCCMinor = 0;

/// Whether this old-GPU profile compiles kernels for a card of compute capability major.minor.
inline constexpr bool cuda_cc_is_ours(int major, int minor) {
    const int cc = major * 10 + minor;
#if defined(BASALT_INFERRUM_PROFILE_LEGACY)
    switch (cc) {
        case 60: case 61: case 70: case 72: case 75: case 80: case 86: return true;
        default: return false;
    }
#elif defined(BASALT_INFERRUM_PROFILE_MODERN)
    switch (cc) {
        case 75: case 80: case 86: return true;
        default: return false;
    }
#else
    (void) cc;
    return false;
#endif
}

/// Old-GPU builds compile the peer/backend sources for every profile target, so a peer card of any supported
/// profile capability has kernels (the backend's op table decides whether it can run a given stage).
inline constexpr bool cuda_cc_peer_compiled(int major, int minor) { return cuda_cc_is_ours(major, minor); }

/// "legacy" / "modern".
inline std::string cuda_cc_profile_name() { return kCudaCCProfileName; }
/// "sm_60/61/70/72/75/80/86" / "sm_75/80/86", for messages.
inline std::string cuda_cc_name() { return kCudaCCArchNames; }
/// "6.0/6.1/7.0/7.2/7.5/8.0/8.6" / "7.5/8.0/8.6", for messages.
inline std::string cuda_cc_dotted() { return kCudaCCArchDotted; }

/// Backend family of a compute capability ("pascal", "volta", "turing", "ampere"); null for non-targets.
inline const char* cuda_cc_backend_family(int major, int minor) {
    switch (major * 10 + minor) {
        case 60: case 61: return "pascal";
        case 70: case 72: return "volta";
        case 75: return "turing";
        case 80: case 86: return "ampere";
        default: return nullptr;
    }
}

/// Tensor mode needs homogeneous backend capability (same backend family); mixed-arch split/peer are allowed.
inline bool cuda_cc_tensor_compatible(int ma, int na, int mb, int nb) {
    const char* fa = cuda_cc_backend_family(ma, na);
    const char* fb = cuda_cc_backend_family(mb, nb);
    if (fa == nullptr || fb == nullptr) return false;
    return std::string(fa) == fb;
}

/// Why a card is not usable as a main card in this old-GPU build; empty when it is.
inline std::string cuda_cc_unsupported_reason(int major, int minor) {
    if (cuda_cc_is_ours(major, minor)) return {};
    const int cc = major * 10 + minor;
    const std::string sm = "sm_" + std::to_string(cc);
    const std::string tail = "; this " + cuda_cc_profile_name() + " build supports " + cuda_cc_name() +
                             " (Pascal through Ampere only)";
    switch (cc) {
        case 89: return sm + " (Ada) is not an Inferrum target" + tail;
        case 90: return sm + " (Hopper) is not an Inferrum target" + tail;
        case 100: return sm + " (Blackwell datacenter) is not an Inferrum target" + tail;
        case 120:
        case 121: return sm + " (Blackwell) is not supported by Inferrum old-GPU builds" + tail;
        case 60:
        case 61:
        case 70:
        case 72: return sm + " is a legacy-profile target, not available in the " + cuda_cc_profile_name() +
                         " build (supports " + cuda_cc_name() + "); use the legacy CUDA 12.9 build";
        default: return sm + " is not a target of this " + cuda_cc_profile_name() + " build (supports " +
                         cuda_cc_name() + ")";
    }
}

/// Package/build hint mirroring the upstream Blackwell wording when called with an explicit single-CC build
/// (build_cc 120/121, e.g. by upstream tests); for old-GPU profile calls (build_cc 0/unspecified) returns the
/// unsupported-card reason above. Empty when the card matches this build.
inline std::string cuda_cc_package_hint(int major, int minor, int build_cc) {
    const int cc = major * 10 + minor;
    if (build_cc == 120 && cc == 121)
        return "sm_121, an integrated Blackwell: this build is for sm_120 (discrete cards); use the arm64 package "
               "(basalt-vX.Y.Z-linux-arm64 or -windows-arm64)";
    if (build_cc == 121 && cc == 120)
        return "sm_120, a discrete Blackwell: this build is for sm_121 (integrated Blackwell); use the x64 package "
               "(basalt-vX.Y.Z-linux-x64 or -windows-x64)";
    if (build_cc >= 100) return {};
    return cuda_cc_unsupported_reason(major, minor);
}

#else  // upstream single-CC build

#ifndef BASALT_CUDA_CC
#define BASALT_CUDA_CC 120
#endif

inline constexpr int kCudaCC = BASALT_CUDA_CC;          ///< 120 or 121
inline constexpr int kCudaCCMajor = kCudaCC / 10;
inline constexpr int kCudaCCMinor = kCudaCC % 10;

/// Whether a card of compute capability major.minor runs this build's main kernels.
inline constexpr bool cuda_cc_is_ours(int major, int minor) { return major == kCudaCCMajor && minor == kCudaCCMinor; }

/// Whether this build carries peer cubins for a card of compute capability major.minor.
inline constexpr bool cuda_cc_peer_compiled(int major, int minor) {
    if (cuda_cc_is_ours(major, minor)) return true;
#if defined(BASALT_PEER_ADA)
    if (major == 8 && minor == 9) return true;
#endif
#if defined(BASALT_PEER_AMPERE)
    if (major == 8 && (minor == 6 || minor == 0)) return true;
#endif
    return false;
}

/// "sm_120" / "sm_121", for messages.
inline std::string cuda_cc_name() { return "sm_" + std::to_string(kCudaCC); }
/// "12.0" / "12.1", for messages.
inline std::string cuda_cc_dotted() { return std::to_string(kCudaCCMajor) + "." + std::to_string(kCudaCCMinor); }

/// "upstream".
inline std::string cuda_cc_profile_name() { return "upstream"; }

/// For a card of the project's other Blackwell (12.1 under a 12.0 build, 12.0 under a 12.1 build): what the card is, what the
/// build is for and which release package runs the card, as the rest of "<card> is ...". Empty for any other card.
/// build_cc is kCudaCC; the tests pass both.
inline std::string cuda_cc_package_hint(int major, int minor, int build_cc) {
    const int cc = major * 10 + minor;
    if (build_cc == 120 && cc == 121)
        return "sm_121, an integrated Blackwell: this build is for sm_120 (discrete cards); use the arm64 package "
               "(basalt-vX.Y.Z-linux-arm64 or -windows-arm64)";
    if (build_cc == 121 && cc == 120)
        return "sm_120, a discrete Blackwell: this build is for sm_121 (integrated Blackwell); use the x64 package "
               "(basalt-vX.Y.Z-linux-x64 or -windows-x64)";
    return {};
}

/// Backend family of a compute capability ("pascal", "volta", "turing", "ampere"); null for non-targets.
inline const char* cuda_cc_backend_family(int major, int minor) {
    switch (major * 10 + minor) {
        case 60: case 61: return "pascal";
        case 70: case 72: return "volta";
        case 75: return "turing";
        case 80: case 86: return "ampere";
        default: return nullptr;
    }
}

/// Upstream builds carry one compute capability; tensor requires both cards of it.
inline bool cuda_cc_tensor_compatible(int ma, int na, int mb, int nb) {
    return cuda_cc_is_ours(ma, na) && cuda_cc_is_ours(mb, nb) && ma == mb && na == nb;
}

/// Why a card is not usable as a main card in this upstream single-CC build; empty when it is.
inline std::string cuda_cc_unsupported_reason(int major, int minor) {
    if (cuda_cc_is_ours(major, minor)) return {};
    return "sm_" + std::to_string(major * 10 + minor) + " is not this build's compute capability (" + cuda_cc_name() + ")";
}

#endif
// INFERRUM-END

}  // namespace basalt::core
