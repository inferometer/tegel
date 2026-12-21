// include/basalt/backend/cuda/arch.hpp - CUDA compute-capability tags and compile-time traits for Pascal..Ampere.
//
// CUDA-specific policy (compute capability numbers, instruction availability) stays in this header and the CUDA
// backend implementations; model code uses DeviceCaps/Feature instead of CC numbers. Header-only, no CUDA headers, so
// host unit tests can verify the mapping on any machine.
#pragma once

#include "basalt/backend/device.hpp"

#include <cstdint>
#include <optional>

namespace basalt::backend::cuda {

/// Supported target compute capabilities (D1/D3, Pascal through Ampere). Ada (89) and Blackwell (120/121) are
/// deliberately not targets; their source is donor reference only.
enum class CudaArch : uint8_t { Sm60 = 60, Sm61 = 61, Sm70 = 70, Sm72 = 72, Sm75 = 75, Sm80 = 80, Sm86 = 86 };

template <CudaArch A>
struct CudaArchTraits;

template <>
struct CudaArchTraits<CudaArch::Sm60> {
    static constexpr bool kDp4a = false;
    static constexpr bool kTensorF16 = false;
    static constexpr bool kTensorI8 = false;
    static constexpr bool kTensorFp8 = false;
    static constexpr bool kTensorFp4 = false;
    static constexpr bool kCpAsync = false;
    static constexpr bool kLdmatrix = false;
    static constexpr bool kTma = false;
    static constexpr bool kPdl = false;
    static constexpr bool kNanosleep = false;
};

template <>
struct CudaArchTraits<CudaArch::Sm61> {
    static constexpr bool kDp4a = true;
    static constexpr bool kTensorF16 = false;
    static constexpr bool kTensorI8 = false;
    static constexpr bool kTensorFp8 = false;
    static constexpr bool kTensorFp4 = false;
    static constexpr bool kCpAsync = false;
    static constexpr bool kLdmatrix = false;
    static constexpr bool kTma = false;
    static constexpr bool kPdl = false;
    static constexpr bool kNanosleep = false;
};

template <>
struct CudaArchTraits<CudaArch::Sm70> {
    static constexpr bool kDp4a = true;
    static constexpr bool kTensorF16 = true;  // m8n8k4 donor path; generic fallback first
    static constexpr bool kTensorI8 = false;
    static constexpr bool kTensorFp8 = false;
    static constexpr bool kTensorFp4 = false;
    static constexpr bool kCpAsync = false;
    static constexpr bool kLdmatrix = false;
    static constexpr bool kTma = false;
    static constexpr bool kPdl = false;
    static constexpr bool kNanosleep = true;
};

template <>
struct CudaArchTraits<CudaArch::Sm72> : CudaArchTraits<CudaArch::Sm70> {};

template <>
struct CudaArchTraits<CudaArch::Sm75> {
    static constexpr bool kDp4a = true;
    static constexpr bool kTensorF16 = true;  // m16n8k8 HMMA
    static constexpr bool kTensorI8 = true;   // m8n8k16 IMMA
    static constexpr bool kTensorFp8 = false;
    static constexpr bool kTensorFp4 = false;
    static constexpr bool kCpAsync = false;   // Turing has no cp.async
    static constexpr bool kLdmatrix = true;
    static constexpr bool kTma = false;
    static constexpr bool kPdl = false;
    static constexpr bool kNanosleep = true;
};

template <>
struct CudaArchTraits<CudaArch::Sm80> {
    static constexpr bool kDp4a = true;
    static constexpr bool kTensorF16 = true;  // m16n8k16 HMMA
    static constexpr bool kTensorI8 = true;   // m16n8k32 IMMA
    static constexpr bool kTensorFp8 = false; // no FP8 tensor-core instruction on Ampere
    static constexpr bool kTensorFp4 = false;
    static constexpr bool kCpAsync = true;
    static constexpr bool kLdmatrix = true;
    static constexpr bool kTma = false;
    static constexpr bool kPdl = false;
    static constexpr bool kNanosleep = true;
};

template <>
struct CudaArchTraits<CudaArch::Sm86> : CudaArchTraits<CudaArch::Sm80> {};

/// Maps compute capability numbers to a supported target arch; nullopt for non-targets (e.g. 8.9, 12.0, 12.1) and
/// unknown values.
inline std::optional<CudaArch> cuda_arch_of(int major, int minor) {
    const unsigned cc = static_cast<unsigned>(major) * 10u + static_cast<unsigned>(minor);
    switch (cc) {
        case 60: return CudaArch::Sm60;
        case 61: return CudaArch::Sm61;
        case 70: return CudaArch::Sm70;
        case 72: return CudaArch::Sm72;
        case 75: return CudaArch::Sm75;
        case 80: return CudaArch::Sm80;
        case 86: return CudaArch::Sm86;
        default: return std::nullopt;
    }
}

inline constexpr const char* cuda_arch_name(CudaArch arch) {
    switch (arch) {
        case CudaArch::Sm60: return "sm_60";
        case CudaArch::Sm61: return "sm_61";
        case CudaArch::Sm70: return "sm_70";
        case CudaArch::Sm72: return "sm_72";
        case CudaArch::Sm75: return "sm_75";
        case CudaArch::Sm80: return "sm_80";
        case CudaArch::Sm86: return "sm_86";
    }
    return "sm_?";
}

/// Applies compile-time instruction traits to generic DeviceCaps feature flags (does not overwrite cc/name/sizes).
template <CudaArch A>
inline void apply_cuda_arch_caps(DeviceCaps& caps) {
    using T = CudaArchTraits<A>;
    constexpr int cc = static_cast<int>(A);
    caps.cc_major = cc / 10;
    caps.cc_minor = cc % 10;
    caps.kind = BackendKind::Cuda;
    caps.tensor_core_f16 = T::kTensorF16;
    caps.tensor_core_i8 = T::kTensorI8;
    caps.tensor_core_fp8 = T::kTensorFp8;
    caps.tensor_core_fp4 = T::kTensorFp4;
    caps.async_copy = T::kCpAsync;
    caps.tma = T::kTma;
    caps.programmatic_dependent_launch = T::kPdl;
    caps.dp4a = T::kDp4a;
    caps.graph_capture = true;
}

inline void apply_cuda_arch_caps(CudaArch arch, DeviceCaps& caps) {
    switch (arch) {
        case CudaArch::Sm60: apply_cuda_arch_caps<CudaArch::Sm60>(caps); break;
        case CudaArch::Sm61: apply_cuda_arch_caps<CudaArch::Sm61>(caps); break;
        case CudaArch::Sm70: apply_cuda_arch_caps<CudaArch::Sm70>(caps); break;
        case CudaArch::Sm72: apply_cuda_arch_caps<CudaArch::Sm72>(caps); break;
        case CudaArch::Sm75: apply_cuda_arch_caps<CudaArch::Sm75>(caps); break;
        case CudaArch::Sm80: apply_cuda_arch_caps<CudaArch::Sm80>(caps); break;
        case CudaArch::Sm86: apply_cuda_arch_caps<CudaArch::Sm86>(caps); break;
    }
}

/// Convenience: DeviceCaps pre-filled with the arch's cc and feature flags.
inline DeviceCaps cuda_caps_for(CudaArch arch) {
    DeviceCaps caps;
    caps.name = cuda_arch_name(arch);
    apply_cuda_arch_caps(arch, caps);
    return caps;
}

}  // namespace basalt::backend::cuda
