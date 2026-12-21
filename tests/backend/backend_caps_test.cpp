// tests/backend/backend_caps_test.cpp - capability flags, CUDA arch traits/caps mapping and format metadata (host only).
#include "basalt/backend/cuda/arch.hpp"
#include "basalt/backend/device.hpp"
#include "basalt/backend/types.hpp"

#include <cstdio>
#include <cstring>
#include <string>

using namespace basalt::backend;

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++fails;
    }
}
bool contains(const std::string& s, const char* needle) { return s.find(needle) != std::string::npos; }
}  // namespace

int run_backend_caps_test() {
    fails = 0;

    // ---- generic Feature flags ----
    {
        DeviceCaps caps;
        check(!has_feature(caps, Feature::TensorCoreF16) && !has_feature(caps, Feature::Int8Dot),
              "default caps have no optional features");
        check(caps_support_capture(caps), "default caps support capture");
        add_feature(caps, Feature::TensorCoreF16);
        add_feature(caps, Feature::TensorCoreI8);
        add_feature(caps, Feature::TensorCoreFp8);
        add_feature(caps, Feature::TensorCoreFp4);
        add_feature(caps, Feature::AsyncCopy);
        add_feature(caps, Feature::Tma);
        add_feature(caps, Feature::ProgrammaticDependentLaunch);
        add_feature(caps, Feature::Int8Dot);
        check(has_feature(caps, Feature::TensorCoreF16) && caps.tensor_core_f16, "add_feature f16 sets field+mask");
        check(has_feature(caps, Feature::TensorCoreI8) && caps.tensor_core_i8, "add_feature i8");
        check(has_feature(caps, Feature::TensorCoreFp8) && caps.tensor_core_fp8, "add_feature fp8");
        check(has_feature(caps, Feature::TensorCoreFp4) && caps.tensor_core_fp4, "add_feature fp4");
        check(has_feature(caps, Feature::AsyncCopy) && caps.async_copy, "add_feature async copy");
        check(has_feature(caps, Feature::Tma) && caps.tma, "add_feature tma");
        check(has_feature(caps, Feature::ProgrammaticDependentLaunch) && caps.programmatic_dependent_launch,
              "add_feature pdl");
        check(has_feature(caps, Feature::Int8Dot) && caps.dp4a, "add_feature int8 dot");
        check(!has_feature(caps, Feature::None), "Feature::None is not set");
        caps.feature_mask = 0;
        check(has_feature(caps, Feature::Int8Dot), "named field is authoritative over mask");

        caps.graph_capture = false;
        check(!caps_support_capture(caps), "graph_capture flag controls capture support");
        add_feature(caps, Feature::GraphCapture);
        check(caps_support_capture(caps) && has_feature(caps, Feature::GraphCapture), "add_feature graph capture");
    }

    // ---- CUDA arch mapping / traits ----
    using namespace basalt::backend::cuda;
    {
        check(cuda_arch_of(6, 0) == CudaArch::Sm60, "cc 6.0 -> sm60");
        check(cuda_arch_of(6, 1) == CudaArch::Sm61, "cc 6.1 -> sm61");
        check(cuda_arch_of(7, 0) == CudaArch::Sm70, "cc 7.0 -> sm70");
        check(cuda_arch_of(7, 2) == CudaArch::Sm72, "cc 7.2 -> sm72");
        check(cuda_arch_of(7, 5) == CudaArch::Sm75, "cc 7.5 -> sm75");
        check(cuda_arch_of(8, 0) == CudaArch::Sm80, "cc 8.0 -> sm80");
        check(cuda_arch_of(8, 6) == CudaArch::Sm86, "cc 8.6 -> sm86");
        check(!cuda_arch_of(8, 9), "cc 8.9 is not a target");
        check(!cuda_arch_of(9, 0), "cc 9.0 is not a target");
        check(!cuda_arch_of(12, 0) && !cuda_arch_of(12, 1), "Blackwell compute capabilities are not targets");
        check(std::strcmp(cuda_arch_name(CudaArch::Sm61), "sm_61") == 0 &&
                  std::strcmp(cuda_arch_name(CudaArch::Sm75), "sm_75") == 0 &&
                  std::strcmp(cuda_arch_name(CudaArch::Sm86), "sm_86") == 0,
              "cuda_arch_name strings");

        using T60 = CudaArchTraits<CudaArch::Sm60>;
        using T61 = CudaArchTraits<CudaArch::Sm61>;
        using T70 = CudaArchTraits<CudaArch::Sm70>;
        using T72 = CudaArchTraits<CudaArch::Sm72>;
        using T75 = CudaArchTraits<CudaArch::Sm75>;
        using T80 = CudaArchTraits<CudaArch::Sm80>;
        using T86 = CudaArchTraits<CudaArch::Sm86>;

        check(!T60::kDp4a && !T60::kTensorF16 && !T60::kCpAsync && !T60::kNanosleep, "sm60 scalar fallback traits");
        check(T61::kDp4a && !T61::kTensorF16 && !T61::kTensorI8 && !T61::kCpAsync && !T61::kLdmatrix &&
                  !T61::kNanosleep,
              "sm61 dp4a only, no tensor/cp.async/ldmatrix/nanosleep");
        check(T70::kDp4a && T70::kNanosleep && !T70::kCpAsync && !T70::kLdmatrix, "sm70 traits");
        check(T72::kDp4a && T72::kNanosleep && !T72::kCpAsync && !T72::kTensorI8,
              "sm72 matches sm70 family traits");
        check(T75::kDp4a && T75::kTensorF16 && T75::kTensorI8 && !T75::kTensorFp8 && !T75::kCpAsync &&
                  T75::kLdmatrix && T75::kNanosleep,
              "sm75 HMMA/IMMA, ldmatrix, no cp.async/fp8");
        check(T80::kDp4a && T80::kTensorF16 && T80::kTensorI8 && !T80::kTensorFp8 && !T80::kTensorFp4 &&
                  T80::kCpAsync && T80::kLdmatrix && !T80::kTma && !T80::kPdl,
              "sm80 tensor f16/i8, cp.async, no fp8/tma/pdl");
        check(T86::kDp4a && T86::kTensorF16 && T86::kTensorI8 && T86::kCpAsync && T86::kLdmatrix &&
                  !T86::kTensorFp8 && !T86::kTensorFp4 && !T86::kTma,
              "sm86 matches sm80 instruction set");
    }

    // ---- arch -> DeviceCaps ----
    {
        DeviceCaps caps;
        apply_cuda_arch_caps(CudaArch::Sm61, caps);
        check(caps.cc_major == 6 && caps.cc_minor == 1 && caps.dp4a && !caps.tensor_core_f16 &&
                  !caps.async_copy && !caps.tma && !caps.programmatic_dependent_launch,
              "sm61 caps");
        apply_cuda_arch_caps(CudaArch::Sm75, caps);
        check(caps.cc_major == 7 && caps.cc_minor == 5 && caps.tensor_core_f16 && caps.tensor_core_i8 &&
                  !caps.tensor_core_fp8 && !caps.async_copy && caps.graph_capture,
              "sm75 caps");
        apply_cuda_arch_caps(CudaArch::Sm80, caps);
        check(caps.cc_major == 8 && caps.cc_minor == 0 && caps.tensor_core_f16 && caps.tensor_core_i8 &&
                  !caps.tensor_core_fp8 && caps.async_copy && !caps.tma,
              "sm80 caps");
        apply_cuda_arch_caps(CudaArch::Sm86, caps);
        check(caps.cc_major == 8 && caps.cc_minor == 6 && caps.dp4a && caps.async_copy && !caps.tensor_core_fp4,
              "sm86 caps");
        const DeviceCaps named = cuda_caps_for(CudaArch::Sm75);
        check(named.kind == BackendKind::Cuda && named.name == "sm_75" && named.cc_major == 7 && named.cc_minor == 5,
              "cuda_caps_for fills name/kind/cc");
    }

    // ---- caps_summary ----
    {
        DeviceCaps caps;
        caps.name = "NVIDIA GeForce RTX 3070";
        caps.cc_major = 8;
        caps.cc_minor = 6;
        caps.sms = 46;
        caps.mem_bytes = 8ull * 1024ull * 1024ull * 1024ull;
        const std::string s = caps_summary(caps);
        check(contains(s, "RTX 3070") && contains(s, "cuda cc 8.6") && contains(s, "46 SMs") &&
                  contains(s, "8192 MiB") && !contains(s, "no graph capture"),
              "caps_summary includes name/cc/sms/memory");
        caps.graph_capture = false;
        check(contains(caps_summary(caps), "no graph capture"), "caps_summary notes capture unavailable");
    }

    // ---- quant format metadata ----
    {
        const QuantFormat samples[] = {
            QuantFormat::F32,       QuantFormat::F16,       QuantFormat::Q4_0,      QuantFormat::Q4_K,
            QuantFormat::Q6_K,      QuantFormat::Q8_0,      QuantFormat::IQ1_S,     QuantFormat::IQ4_XS,
            QuantFormat::BF16,      QuantFormat::MXFP4,     QuantFormat::NVFP4,     QuantFormat::Q2_0,
            QuantFormat::F8_E4M3,   QuantFormat::NVFP4_PLANES, QuantFormat::MXFP8,  QuantFormat::Q8P,
            QuantFormat::EXL3_3_5,  QuantFormat::EXL3R_8,   QuantFormat::STQ_P1_N64,
        };
        for (QuantFormat fmt : samples) {
            const uint16_t type = quant_format_type(fmt);
            check(quant_format_known(fmt), "sample format known");
            check(quant_format_from_type(type) == fmt, "format <-> pack type roundtrip");
            check(std::strcmp(quant_format_name(fmt), "Unknown") != 0, "format has a name");
        }
        check(!quant_format_known(QuantFormat::Unknown), "Unknown not known");
        check(quant_format_from_type(43) == QuantFormat::Unknown, "unmapped pack type -> Unknown");
        check(std::strcmp(quant_format_name(QuantFormat::Unknown), "Unknown") == 0, "Unknown format name");
        check(std::strcmp(quant_format_name(QuantFormat::Q2_0), "Q2_0") == 0 &&
                  std::strcmp(quant_format_name(QuantFormat::NVFP4_PLANES), "NVFP4_PLANES") == 0 &&
                  std::strcmp(quant_format_name(QuantFormat::STQ_P1_N24), "STQ_P1_N24") == 0,
              "format names match pack spelling");

        check(!quant_format_is_quantized(QuantFormat::F32) && !quant_format_is_quantized(QuantFormat::F16) &&
                  !quant_format_is_quantized(QuantFormat::BF16) && !quant_format_is_quantized(QuantFormat::I8) &&
                  !quant_format_is_quantized(QuantFormat::F8_E4M3) && !quant_format_is_quantized(QuantFormat::Unknown),
              "raw formats are not quantized");
        check(quant_format_is_quantized(QuantFormat::Q4_0) && quant_format_is_quantized(QuantFormat::Q2_0) &&
                  quant_format_is_quantized(QuantFormat::IQ1_S) && quant_format_is_quantized(QuantFormat::NVFP4),
              "quantized formats flagged");

        check(quant_format_is_k_quant(QuantFormat::Q2_K) && quant_format_is_k_quant(QuantFormat::Q4_K) &&
                  quant_format_is_k_quant(QuantFormat::Q6_K) && quant_format_is_k_quant(QuantFormat::Q8_K) &&
                  !quant_format_is_k_quant(QuantFormat::Q4_0) && !quant_format_is_k_quant(QuantFormat::IQ2_S),
              "k-quant classification");

        check(quant_format_is_exl3_family(QuantFormat::EXL3_1) && quant_format_is_exl3_family(QuantFormat::EXL3_8) &&
                  quant_format_is_exl3_family(QuantFormat::EXL3R_1) &&
                  quant_format_is_exl3_family(QuantFormat::EXL3R_8) &&
                  !quant_format_is_exl3_family(QuantFormat::STQ_P1_N24) &&
                  !quant_format_is_exl3_family(QuantFormat::Q4_0),
              "EXL3 family classification");
        check(quant_format_is_stq_family(QuantFormat::STQ_P1_N24) &&
                  quant_format_is_stq_family(QuantFormat::STQ_P1_N64) &&
                  !quant_format_is_stq_family(QuantFormat::EXL3_1),
              "STQ family classification");

        int elems = 0, bytes = 0;
        check(quant_block_geometry(QuantFormat::F32, elems, bytes) && elems == 1 && bytes == 4, "F32 geometry");
        check(quant_block_geometry(QuantFormat::BF16, elems, bytes) && elems == 1 && bytes == 2, "BF16 geometry");
        check(quant_block_geometry(QuantFormat::Q8_0, elems, bytes) && elems == 32 && bytes == 34,
              "Q8_0 geometry");
        check(quant_block_geometry(QuantFormat::Q4_K, elems, bytes) && elems == 256 && bytes == 144,
              "Q4_K geometry");
        check(quant_block_geometry(QuantFormat::Q2_0, elems, bytes) && elems == 64 && bytes == 18,
              "Q2_0 geometry");
        check(quant_block_geometry(QuantFormat::NVFP4, elems, bytes) && elems == 64 && bytes == 36,
              "NVFP4 geometry");
        check(quant_block_geometry(QuantFormat::NVFP4_PLANES, elems, bytes) && elems == 64 && bytes == 36,
              "NVFP4_PLANES geometry");
        check(quant_block_geometry(QuantFormat::MXFP8, elems, bytes) && elems == 128 && bytes == 132,
              "MXFP8 geometry");
        check(quant_block_geometry(QuantFormat::IQ1_S, elems, bytes) && elems == 256 && bytes == 50,
              "IQ1_S geometry");
        check(quant_block_geometry(QuantFormat::EXL3R_1, elems, bytes) && elems == 160 && bytes == 22,
              "EXL3R_1 geometry");
        check(quant_block_geometry(QuantFormat::EXL3R_8, elems, bytes) && elems == 160 && bytes == 162,
              "EXL3R_8 geometry");
        elems = 123;
        bytes = 456;
        check(!quant_block_geometry(QuantFormat::Unknown, elems, bytes) && elems == 123 && bytes == 456,
              "Unknown geometry false and untouched");
        check(!quant_block_geometry(QuantFormat::Q8P, elems, bytes) &&
                  !quant_block_geometry(QuantFormat::EXL3_3_5, elems, bytes) &&
                  !quant_block_geometry(QuantFormat::STQ_P1_N24, elems, bytes),
              "engine-only/variable-geometry formats return false");
    }

    // ---- KV format names / capabilities ----
    {
        check(std::strcmp(kv_format_name(KvFormat::F16), "fp16") == 0 &&
                  std::strcmp(kv_format_name(KvFormat::INT8), "int8") == 0 &&
                  std::strcmp(kv_format_name(KvFormat::FP8), "fp8") == 0 &&
                  std::strcmp(kv_format_name(KvFormat::NVFP4), "nvfp4") == 0 &&
                  std::strcmp(kv_format_name(KvFormat::K8V5), "k8v5") == 0 &&
                  std::strcmp(kv_format_name(KvFormat::K8V4), "k8v4") == 0 &&
                  std::strcmp(kv_format_name(KvFormat::F32), "f32") == 0 &&
                  std::strcmp(kv_format_name(KvFormat::Zha), "zha") == 0,
              "kv_format_name strings");
        check(kv_format_from_name("fp16") == KvFormat::F16 && kv_format_from_name("int8") == KvFormat::INT8 &&
                  kv_format_from_name("fp8") == KvFormat::FP8 && kv_format_from_name("nvfp4") == KvFormat::NVFP4 &&
                  kv_format_from_name("k8v4") == KvFormat::K8V4 && kv_format_from_name("k8v5") == KvFormat::K8V5 &&
                  kv_format_from_name("f32") == KvFormat::F32 && kv_format_from_name("zha") == KvFormat::Zha,
              "kv_format_from_name roundtrip");
        check(!kv_format_from_name("FP16") && !kv_format_from_name("q4_0") && !kv_format_from_name("") &&
                  !kv_format_from_name("ZHA") && !kv_format_from_name("zha "),
              "kv_format_from_name rejects unknown/case-mismatched names");
        check(static_cast<uint8_t>(KvFormat::Zha) == 7 && static_cast<uint8_t>(KvFormat::K8V5) == 6,
              "KvFormat appended values preserved (Zha after K8V5)");
        check(kv_format_is_opt_in(KvFormat::Zha) && !kv_format_is_opt_in(KvFormat::F16) &&
                  !kv_format_is_opt_in(KvFormat::INT8) && !kv_format_is_opt_in(KvFormat::K8V5),
              "only Zha is opt-in");

        // Default-constructed capability set refuses every format (including Zha); parsing a name never enables it.
        const KvFormatCaps none;
        check(!none.any() && !none.supports(KvFormat::F16) && !none.supports(KvFormat::Zha),
              "default KvFormatCaps refuses all formats");
        check(!kv_format_from_name_advertised("fp16", none) && !kv_format_from_name_advertised("zha", none),
              "advertised parse refuses with empty caps");
        const KvFormatCaps legacy = KvFormatCaps::legacy();
        check(legacy.any() && legacy.supports(KvFormat::F32) && legacy.supports(KvFormat::F16) &&
                  legacy.supports(KvFormat::INT8),
              "legacy caps advertise f32/fp16/int8");
        check(!legacy.supports(KvFormat::Zha) && !legacy.supports(KvFormat::FP8) &&
                  !legacy.supports(KvFormat::NVFP4) && !legacy.supports(KvFormat::K8V4) &&
                  !legacy.supports(KvFormat::K8V5),
              "legacy caps refuse Zha and other opt-in formats");
        check(kv_format_from_name_advertised("fp16", legacy) == KvFormat::F16 &&
                  !kv_format_from_name_advertised("zha", legacy) &&
                  !kv_format_from_name_advertised("unknown", legacy),
              "advertised parse requires caps bit (Zha refused by legacy default)");
        KvFormatCaps zha = KvFormatCaps::legacy();
        zha.advertise(KvFormat::Zha);
        check(zha.supports(KvFormat::Zha) && kv_format_from_name_advertised("zha", zha) == KvFormat::Zha,
              "explicit advertisement enables Zha parsing");
        zha.withdraw(KvFormat::Zha);
        check(!zha.supports(KvFormat::Zha) && !kv_format_from_name_advertised("zha", zha),
              "withdraw restores Zha refusal");
        check(KvFormatCaps::all().supports(KvFormat::Zha) && KvFormatCaps::all().supports(KvFormat::F32),
              "all() covers every format including Zha");
        check(kv_format_bit(KvFormat::Zha) == (1u << 7) && kv_format_bit(KvFormat::F32) == 1u,
              "kv_format_bit one-hot values");
    }

    // ---- status/result helpers ----
    {
        check(std::strcmp(status_name(Status::Refused), "refused") == 0, "status_name");
        check(result_text(Result{}).data() != nullptr && result_text(Result{}) == "ok", "result_text ok");
        Result bad = not_implemented("missing");
        check(!bad.ok() && bad.status == Status::NotImplemented && result_text(bad) == "missing",
              "result_text keeps message");
        check(error("e").status == Status::Error && refused("r").status == Status::Refused, "result constructors");
    }

    return fails ? 1 : 0;
}

int main() { return run_backend_caps_test(); }
