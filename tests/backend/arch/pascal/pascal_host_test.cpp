// tests/backend/arch/pascal/pascal_host_test.cpp - host-only tests for the Pascal (sm_60/sm_61) backend.
//
// Covers: registration/support check (cc 6.0/6.1 only), OpTable OpInfo availability/capturability matrix, codec
// support queries and refusal paths (sm_61 dp4a Native Q8_0/I8 vs sm_60 Decode, NVFP4/MXFP8/NVFP4_PLANES and
// scalar-only IQ1/IQ2/IQ3 Repack), load-time repack through the shared T3 scalar codec (host destination, no CUDA),
// prepare-stage validation with device-resident dummy weights, scratch sizing, scalar codec parity (E4M3/E2M1/BF16
// + block decoders), routing/rope helpers, and the CPU expert path. No GPU execution: run via
// tests/backend/arch/pascal/run_host_tests.sh (builds basalt_backend_pascal first).
#include "basalt/backend/backend.hpp"
#include "backend/common/cpu_bridge.hpp"
#include "basalt/backend/cuda/arch.hpp"
#include "basalt/backend/device.hpp"
#include "basalt/backend/plan.hpp"

#include "backend/arch/pascal/pascal.hpp"
#include "backend/arch/pascal/ext_pascal.hpp"
#include "backend/common/codec/codec.hpp"

#include "../../../../tools/backend/codec_parity/iq_vectors.hpp"

#include "../mamba_test_common.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <memory>

using namespace basalt::backend;
namespace mamba_test = basalt::backend::arch::mamba_test;
using namespace basalt::backend::arch::pascal;
namespace iqv = basalt::backend::codec::iq_parity_vectors;

namespace {

int fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++fails;
    }
}

bool near(float a, float b, float tol = 1e-5f) { return std::fabs(a - b) <= tol; }

DeviceCaps caps_for(cuda::CudaArch a, int dev_index = -1) {
    DeviceCaps c = cuda::cuda_caps_for(a);
    c.device_index = dev_index;
    return c;
}

WeightPlan fake_weight(int64_t rows, int64_t cols, QuantFormat fmt = QuantFormat::F32) {
    WeightPlan w;
    w.source_fmt = fmt;
    w.device_fmt = fmt;
    w.data = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x1000));  // dummy device pointer (never read)
    w.rows = rows;
    w.cols = cols;
    w.row_bytes = pas_format_row_bytes(fmt, cols);
    w.backend_tag = kWeightFlagDeviceResident;
    return w;
}

}  // namespace

// A tiny dummy WeightView helper for expert-layer tests.
namespace {
struct DummyView {
    static WeightView make(int64_t rows, int64_t cols, QuantFormat fmt) {
        WeightView v;
        v.data = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x2000));
        v.fmt = fmt;
        v.rows = rows;
        v.cols = cols;
        v.row_bytes = pas_format_row_bytes(fmt, cols);
        v.flags = kWeightFlagDeviceResident;
        return v;
    }
};

uint16_t f16_bits(float v) {
    // Only used for 0.5/1.0/2.0 in test fixtures.
    if (v == 0.0f) return 0x0000;
    if (v == 0.5f) return 0x3800;
    if (v == 1.0f) return 0x3C00;
    if (v == 2.0f) return 0x4000;
    if (v == -1.0f) return 0xBC00;
    return 0x3C00;
}

void put16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFF);
    p[1] = static_cast<uint8_t>(v >> 8);
}
void put32(uint8_t* p, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFF);
}

void test_backend_registration() {
    const Backend& b = make_backend();
    check(valid_backend(b), "make_backend() is a valid backend");
    check(b.kind == BackendKind::Cuda, "backend kind is Cuda");
    check(std::string(b.name) == "cuda-pascal", "backend name is cuda-pascal");
    check(b.api_version == kBackendApiVersion, "backend api version");
    check(b.ops != nullptr && b.ops->api_version == kStageApiVersion, "op table api version");
    check(b.supports_device != nullptr && b.open_device != nullptr && b.close_device != nullptr && b.prepare != nullptr,
          "backend hooks populated");

    // supports_device matrix: Pascal sm_60/sm_61 only.
    for (int min : {0, 1}) {
        DeviceCaps c;
        c.kind = BackendKind::Cuda;
        c.cc_major = 6;
        c.cc_minor = min;
        check(b.supports_device(c), "pascal supports cc 6.0/6.1");
    }
    {
        DeviceCaps c;
        c.kind = BackendKind::Cuda;
        c.cc_major = 6;
        c.cc_minor = 2;
        check(!b.supports_device(c), "pascal refuses sm_62");
        c.cc_major = 7;
        c.cc_minor = 0;
        check(!b.supports_device(c), "pascal refuses Volta sm_70");
        c.cc_minor = 2;
        check(!b.supports_device(c), "pascal refuses Volta sm_72");
        c.cc_minor = 5;
        check(!b.supports_device(c), "pascal refuses Turing sm_75");
        c.cc_major = 8;
        c.cc_minor = 0;
        check(!b.supports_device(c), "pascal refuses Ampere sm_80");
        c.cc_minor = 6;
        check(!b.supports_device(c), "pascal refuses Ampere sm_86");
        c.cc_minor = 9;
        check(!b.supports_device(c), "pascal refuses Ada sm_89");
        c.cc_major = 12;
        c.cc_minor = 0;
        check(!b.supports_device(c), "pascal refuses Blackwell sm_120");
        c.cc_major = 6;
        c.cc_minor = 1;
        c.kind = static_cast<BackendKind>(7);
        check(!b.supports_device(c), "pascal refuses non-CUDA backend kind");
    }

    // select_backend_from explicit candidate selection
    {
        const Backend* candidates[] = {&b};
        DeviceCaps c61 = caps_for(cuda::CudaArch::Sm61);
        const Backend* out = nullptr;
        std::string err;
        check(select_backend_from(candidates, c61, out, err).ok() && out == &b, "select_backend_from accepts sm61");
        DeviceCaps c60 = caps_for(cuda::CudaArch::Sm60);
        out = nullptr;
        check(select_backend_from(candidates, c60, out, err).ok() && out == &b, "select_backend_from accepts sm60");
        DeviceCaps c75 = caps_for(cuda::CudaArch::Sm75);
        out = nullptr;
        Result r = select_backend_from(candidates, c75, out, err);
        check(r.status == Status::Refused && out == nullptr, "select_backend_from refuses sm75");
        check(err.find("does not support") != std::string::npos, "refusal names unsupported device");
    }

    // create_device + close_device (host-only caps device_index = -1 so no CUDA runtime calls)
    {
        DeviceCaps caps = caps_for(cuda::CudaArch::Sm61);
        std::unique_ptr<Device> dev;
        Result r = create_device(b, caps, dev);
        check(r.ok() && dev != nullptr, "create_device succeeds for sm61");
        if (dev != nullptr) {
            check(std::string(dev->backend_name()) == "cuda-pascal", "device backend name");
            check(dev->caps().cc_major == 6 && dev->caps().cc_minor == 1, "device caps preserved");
            check(dev->state() != nullptr, "open_device allocated Pascal state");
        }
        DeviceCaps caps60 = caps_for(cuda::CudaArch::Sm60);
        std::unique_ptr<Device> dev60;
        check(create_device(b, caps60, dev60).ok() && dev60 != nullptr, "create_device succeeds for sm60");
        DeviceCaps bad = caps_for(cuda::CudaArch::Sm75);
        std::unique_ptr<Device> dev_bad;
        Result rb = create_device(b, bad, dev_bad);
        check(rb.status == Status::Refused && dev_bad == nullptr, "create_device refused for sm75 caps");
    }

    // builtin registry (generated builtin_backends.inc lists pascal once sources exist)
    {
        bool found = false;
        for (const Backend* p : builtin_backends())
            if (p != nullptr && std::string(p->name) == "cuda-pascal") found = true;
        check(found, "builtin_backends contains cuda-pascal when generated inc is linked");
        DeviceCaps c61 = caps_for(cuda::CudaArch::Sm61);
        std::unique_ptr<Device> dev;
        Result r = open_device(c61, dev);
        check(r.ok() && dev != nullptr && std::string(dev->backend_name()) == "cuda-pascal",
              "open_device via registry selects pascal on sm61");
        DeviceCaps c62;
        c62.kind = BackendKind::Cuda;
        c62.cc_major = 6;
        c62.cc_minor = 2;
        std::unique_ptr<Device> dev_bad;
        Result rb = open_device(c62, dev_bad);
        check(rb.status == Status::Refused && dev_bad == nullptr, "open_device refuses sm62 (no backend)");
    }
}

void test_runtime_gating() {
    DeviceCaps c60 = caps_for(cuda::CudaArch::Sm60);
    DeviceCaps c61 = caps_for(cuda::CudaArch::Sm61);
    DeviceCaps c70 = caps_for(cuda::CudaArch::Sm70);
    for (const DeviceCaps* c : {&c60, &c61}) {
        check(!fp4_dense_supported(*c) && !moe_fp4_supported(*c) && !mxfp8_prompt_supported(*c) &&
                  !hc_fp8_mix_supported(*c) && !dense_tc_supported(*c) && !hc_fused_supported(*c) &&
                  !qsa_block_scores_bf16_ready(*c) && !cluster_kernels_supported(*c),
              "sm120a/Ada/Blackwell-only fast paths disabled on Pascal");
        check(!warp_reduce_intrinsics_supported(*c) && !q8_i8_mma_supported(*c) && !nanosleep_supported(*c) &&
                  !cp_async_supported(*c) && !tensor_core_f16_supported(*c) && !tensor_core_i8_supported(*c) &&
                  !tensor_core_f16_kernels_used(*c),
              "Pascal has no sm80+ warp reduce/tensor core/nanosleep/cp.async");
    }
    check(!dp4a_supported(c60), "sm60 has no dp4a");
    check(dp4a_supported(c61), "sm61 has dp4a");
    check(!dp4a_supported(c70), "dp4a predicate is Pascal-only");
    // Shared memory ceiling: default 48 KiB; runtime default clamps it; never exceeds 48 KiB.
    {
        DeviceCaps limited = c61;
        limited.max_smem_per_block = 32 * 1024;
        check(shared_memory_limit_bytes(c61) == 48 * 1024, "pascal smem limit default 48 KiB");
        check(shared_memory_limit_bytes(limited) == 32 * 1024, "pascal smem limit clamps to runtime default");
        limited.max_smem_per_block = 96 * 1024;
        check(shared_memory_limit_bytes(limited) == 48 * 1024, "pascal smem limit caps at 48 KiB");
    }
}

void test_extension_registry() {
    struct TestExt {
        int magic;
    };
    static const TestExt kExt1{11};
    static const TestExt kExt2{22};
    clear_extension_registry();
    DeviceCaps caps = caps_for(cuda::CudaArch::Sm61);
    std::unique_ptr<Device> dev;
    check(create_device(make_backend(), caps, dev).ok() && dev != nullptr,
          "device for extension registry test");
    if (dev == nullptr) return;
    check(dev->ops().extension == &extension_lookup, "pascal OpTable has extension hook");
    check(find_extension(*dev, "test_ext", 1) == nullptr, "empty extension registry returns null");
    check(extension_lookup(nullptr, 1) == nullptr, "null arch lookup returns null");

    const ExtensionEntry table[] = {
        {"test_ext", 1, &kExt1},
        {"test_ext", 2, &kExt2},
        {"null_abi", 1, nullptr},
    };
    check(register_extension_table(table, 3).ok(), "register extension table");
    check(find_extension(*dev, "test_ext", 1) == &kExt1, "extension v1 found through Device");
    check(find_extension(*dev, "test_ext", 2) == &kExt2, "extension v2 found through Device");
    const TestExt* typed = extension_for<TestExt>(*dev, "test_ext", 1);
    check(typed == &kExt1 && typed->magic == 11, "typed extension_for v1");
    check(has_extension(*dev, "test_ext", 2) && !has_extension(*dev, "test_ext", 3),
          "has_extension exact version");
    check(find_extension(*dev, "null_abi", 1) == nullptr, "null abi table slot skipped");
    check(register_extension_table(table, 1).ok(), "duplicate identical extension registration is idempotent");
    check(register_extension("test_ext", 1, &kExt2).status == Status::Refused,
          "conflicting extension registration refused");
    check(register_extension(nullptr, 1, &kExt1).status == Status::Error, "null arch registration error");
    check(register_extension("test_ext", 3, nullptr).status == Status::Error, "null abi registration error");
    check(register_extension_table(nullptr, 1).status == Status::Error, "null table registration error");
    check(register_extension("test_ext3", 7, &kExt1).ok() && extension_lookup("test_ext3", 7) == &kExt1,
          "register_extension single entry");
    check(has_stage(available_stages(dev->ops()), StageId::Extension),
          "extension stage available with installed hook");
    std::string err;
    check(check_stage_support(dev->ops(), StageId::Extension, CapturePolicy{RunMode::Captured, true}, err).ok(),
          "extension stage support check passes");
    clear_extension_registry();
    check(find_extension(*dev, "test_ext", 1) == nullptr && find_extension(*dev, "test_ext3", 7) == nullptr,
          "clear_extension_registry empties registry");
}

void test_op_table_metadata() {
    const Backend& b = make_backend();
    const OpTable& ops = *b.ops;
    const StageMask avail = available_stages(ops);
    const StageMask cap = capturable_stages(ops);

    check(has_stage(avail, StageId::Codec), "codec available");
    check(has_stage(avail, StageId::Attention), "attention available");
    check(has_stage(avail, StageId::Router), "router available");
    check(has_stage(avail, StageId::Moe), "moe available");
    check(has_stage(avail, StageId::Ffn), "ffn available");
    check(has_stage(avail, StageId::Mixer), "mixer available");
    check(has_stage(avail, StageId::Head), "head available");
    check(has_stage(avail, StageId::Sample), "sample available");
    check(has_stage(avail, StageId::CpuExpert), "cpu expert available");

    check(!has_stage(avail, StageId::Prompt), "prompt whole-loop stage unavailable");
    check(!has_stage(avail, StageId::Verify), "verify stage unavailable (model extension)");
    check(!has_stage(avail, StageId::Drafter), "drafter stage unavailable (model extension)");
    check(!has_stage(avail, StageId::Vision), "vision stage unavailable (CPU vision)");
    check(has_stage(avail, StageId::Extension), "extension hook installed (empty registry still counts available)");

    check(!has_stage(cap, StageId::Codec), "codec not capturable (load-time resolve allocates)");
    check(!has_stage(cap, StageId::CpuExpert), "cpu expert not capturable");
    check(has_stage(cap, StageId::Attention) && has_stage(cap, StageId::Ffn) && has_stage(cap, StageId::Moe) &&
              has_stage(cap, StageId::Router) && has_stage(cap, StageId::Mixer) && has_stage(cap, StageId::Head) &&
              has_stage(cap, StageId::Sample),
          "kernel-only stages capturable");

    check(ops.codec.info.available && ops.codec.supports_format != nullptr && ops.codec.supports_kv != nullptr &&
              ops.codec.resolve_weight != nullptr && ops.codec.quantize_act != nullptr &&
              ops.codec.dequantize_rows != nullptr && ops.codec.kv_encode != nullptr &&
              ops.codec.kv_decode != nullptr && ops.codec.release_weight != nullptr && ops.codec.repack_weight != nullptr,
          "codec callbacks wired (Pascal implements host load-time repack)");
    check(ops.attention.info.available && ops.attention.decode && ops.attention.prompt && ops.attention.batch,
          "attention callbacks wired");
    check(ops.router.info.available && ops.router.topk != nullptr, "router callback wired");
    check(ops.moe.info.available && ops.moe.decode && ops.moe.prompt, "moe callbacks wired");
    check(ops.ffn.info.available && ops.ffn.decode && ops.ffn.prompt, "ffn callbacks wired");
    check(ops.mixer.info.available && ops.mixer.step && ops.mixer.chunk, "mixer callbacks wired");
    check(ops.head.info.available && ops.head.logits && ops.head.logits_and_sample == nullptr, "head callback wired");
    check(ops.sample.info.available && ops.sample.draw != nullptr, "sample callback wired");
    check(ops.cpu.info.available && ops.cpu.decode && ops.cpu.prompt, "cpu expert callbacks wired");
    check(!ops.prompt.info.available && ops.prompt.plan_chunk == nullptr && ops.prompt.run_chunk == nullptr,
          "unavailable prompt callbacks null");
    check(!ops.verify.info.available && ops.verify.prepare == nullptr && ops.verify.run == nullptr,
          "unavailable verify callbacks null");
    check(!ops.drafter.info.available && ops.drafter.step == nullptr && ops.drafter.commit == nullptr,
          "unavailable drafter callbacks null");
    check(!ops.vision.info.available && ops.vision.encode == nullptr, "unavailable vision callbacks null");
    check(ops.extension == &extension_lookup, "extension hook installed");

    std::string err;
    CapturePolicy cap_pol{RunMode::Captured, true};
    check(check_stage_support(ops, StageId::Ffn, cap_pol, err).ok(), "ffn capturable support check passes");
    check(check_stage_support(ops, StageId::Codec, cap_pol, err).status == Status::Refused,
          "codec captured support check refused");
    check(check_stage_support(ops, StageId::Verify, CapturePolicy{}, err).status == Status::Refused,
          "verify support check refused");
    check(check_stage_support(ops, StageId::Extension, cap_pol, err).ok(),
          "extension hook satisfies extension stage support");
}

void test_codec_queries_and_refusals() {
    DeviceCaps caps = caps_for(cuda::CudaArch::Sm61);
    std::unique_ptr<Device> dev;
    Result r = create_device(make_backend(), caps, dev);
    check(r.ok() && dev != nullptr, "device for codec tests");
    if (dev == nullptr) return;
    DeviceCaps caps60 = caps_for(cuda::CudaArch::Sm60);
    std::unique_ptr<Device> dev60;
    check(create_device(make_backend(), caps60, dev60).ok() && dev60 != nullptr, "sm60 device for codec tests");
    if (dev60 == nullptr) return;

    // Native on sm61: element types + Q8_0/I8 (dedicated dp4a int8 warp GEMV/GEMM fallback).
    const QuantFormat native_fmts[] = {QuantFormat::F32, QuantFormat::F16, QuantFormat::BF16, QuantFormat::Q8_0,
                                       QuantFormat::I8};
    for (QuantFormat f : native_fmts) {
        check(device_support_level(*dev, f, TensorRole::Dense) == SupportLevel::Native, "sm61 dense format Native");
        check(device_support_level(*dev, f, TensorRole::ExpertGateUp) == SupportLevel::Native,
              "sm61 expert gate_up format Native");
        check(device_support_level(*dev, f, TensorRole::ExpertDown) == SupportLevel::Native,
              "sm61 expert down format Native");
    }
    // sm60 has no `__dp4a`: Q8_0/I8 are software-decoded (scalar byte products), not Native.
    for (QuantFormat f : {QuantFormat::F32, QuantFormat::F16, QuantFormat::BF16}) {
        check(device_support_level(*dev60, f, TensorRole::Dense) == SupportLevel::Native, "sm60 float format Native");
    }
    check(device_support_level(*dev60, QuantFormat::Q8_0, TensorRole::Dense) == SupportLevel::Decode,
          "sm60 Q8_0 is Decode (no dp4a)");
    check(device_support_level(*dev60, QuantFormat::I8, TensorRole::ExpertDown) == SupportLevel::Decode,
          "sm60 I8 is Decode (no dp4a)");
    // Decode (software on-the-fly decode fallback; no hardware FP4/FP8/INT8 tensor cores on Pascal).
    const QuantFormat decode_fmts[] = {
        QuantFormat::F8_E4M3, QuantFormat::Q4_0, QuantFormat::Q4_1,   QuantFormat::Q5_0,   QuantFormat::Q5_1,
        QuantFormat::Q2_0,    QuantFormat::Q2_K, QuantFormat::Q3_K,   QuantFormat::Q4_K,   QuantFormat::Q5_K,
        QuantFormat::Q6_K,    QuantFormat::IQ4_NL, QuantFormat::IQ4_XS, QuantFormat::MXFP4};
    for (QuantFormat f : decode_fmts) {
        check(device_support_level(*dev, f, TensorRole::Dense) == SupportLevel::Decode,
              "sm61 software-decoded format Decode");
        check(device_support_level(*dev, f, TensorRole::ExpertGateUp) == SupportLevel::Decode,
              "sm61 expert gate_up Decode");
        check(device_support_level(*dev, f, TensorRole::ExpertDown) == SupportLevel::Decode,
              "sm61 expert down Decode");
        check(device_support_level(*dev60, f, TensorRole::Dense) == SupportLevel::Decode,
              "sm60 software-decoded format Decode");
    }
    // Pascal Repack tier (shared T3 Pascal profile): NVFP4 / MXFP8 / NVFP4_PLANES and scalar-only IQ1/IQ2/IQ3 require
    // explicit allow_repack.
    for (QuantFormat f : {QuantFormat::NVFP4, QuantFormat::MXFP8, QuantFormat::NVFP4_PLANES}) {
        check(device_support_level(*dev, f, TensorRole::Dense) == SupportLevel::Repack,
              "sm61 NVFP4/MXFP8/NVFP4_PLANES Repack");
        check(device_support_level(*dev, f, TensorRole::ExpertGateUp) == SupportLevel::Repack,
              "sm61 expert gate_up Repack");
        check(device_support_level(*dev60, f, TensorRole::Dense) == SupportLevel::Repack,
              "sm60 NVFP4/MXFP8/NVFP4_PLANES Repack");
    }
    for (QuantFormat f : {QuantFormat::IQ1_S, QuantFormat::IQ1_M}) {
        check(device_support_level(*dev, f, TensorRole::Dense) == SupportLevel::Repack,
              "sm61 IQ1 format Repack");
        check(device_support_level(*dev, f, TensorRole::ExpertGateUp) == SupportLevel::Repack,
              "sm61 IQ1 expert gate_up Repack");
        check(device_support_level(*dev60, f, TensorRole::Dense) == SupportLevel::Repack,
              "sm60 IQ1 format Repack");
        check(device_support_level(*dev, f, TensorRole::Norm) == SupportLevel::None, "IQ1 norm none");
        check(device_support_level(*dev, f, TensorRole::Vision) == SupportLevel::None, "IQ1 vision none");
    }
    for (QuantFormat f : {QuantFormat::IQ2_XXS, QuantFormat::IQ2_XS, QuantFormat::IQ2_S, QuantFormat::IQ3_XXS,
                          QuantFormat::IQ3_S}) {
        check(device_support_level(*dev, f, TensorRole::Dense) == SupportLevel::Decode,
              "sm61 IQ2/IQ3 format Decode");
        check(device_support_level(*dev60, f, TensorRole::Dense) == SupportLevel::Decode,
              "sm60 IQ2/IQ3 format Decode");
        check(device_support_level(*dev, f, TensorRole::Norm) == SupportLevel::None, "IQ2/IQ3 norm none");
        check(device_support_level(*dev, f, TensorRole::Vision) == SupportLevel::None, "IQ2/IQ3 vision none");
    }
    const QuantFormat unsupported[] = {QuantFormat::EXL3_1, QuantFormat::EXL3R_1,
                                       QuantFormat::STQ_P1_N32, QuantFormat::Q8P, QuantFormat::TQ1_0,
                                       QuantFormat::Q8_1, QuantFormat::Q8_K, QuantFormat::Unknown};
    for (QuantFormat f : unsupported) {
        check(device_support_level(*dev, f, TensorRole::Dense) == SupportLevel::None, "unsupported format None");
    }
    check(device_support_level(*dev, QuantFormat::NVFP4, TensorRole::Norm) == SupportLevel::None,
          "NVFP4 norm none (never silently dequantized)");
    check(device_support_level(*dev, QuantFormat::F32, TensorRole::Norm) == SupportLevel::Native, "norm F32");
    check(device_support_level(*dev, QuantFormat::BF16, TensorRole::Norm) == SupportLevel::Native, "norm BF16");
    check(device_support_level(*dev, QuantFormat::Q8_0, TensorRole::Norm) == SupportLevel::None, "norm Q8_0 none");
    check(device_support_level(*dev, QuantFormat::F32, TensorRole::Vision) == SupportLevel::None, "vision none");
    check(device_support_level(*dev, QuantFormat::F32, TensorRole::Embedding) == SupportLevel::Native,
          "embedding F32 native");

    check(device_supports_kv(*dev, KvFormat::F32) && device_supports_kv(*dev, KvFormat::F16) &&
              device_supports_kv(*dev, KvFormat::INT8),
          "KV F32/F16/INT8 supported");
    check(!device_supports_kv(*dev, KvFormat::FP8) && !device_supports_kv(*dev, KvFormat::NVFP4) &&
              !device_supports_kv(*dev, KvFormat::K8V4) && !device_supports_kv(*dev, KvFormat::K8V5),
          "KV FP8/NVFP4/K8V4/K8V5 refused (matcher shared old-GPU policy)");

    // Unsupported format refused by resolver before any allocation (host-safe).
    {
        uint8_t dummy[64] = {};
        FormRequest req;
        req.source.data = dummy;
        req.source.fmt = QuantFormat::EXL3_2;
        req.source.rows = 1;
        req.source.cols = 64;
        req.role = TensorRole::Dense;
        FormChoice ch;
        Result rr = resolve_weight(*dev, req, ch);
        check(rr.status == Status::Refused && ch.action == FormAction::Refuse, "EXL3_2 resolve refused");
    }
    // Pascal NVFP4 policy: default policy (allow_decode=true, allow_repack=false) refuses; explicit allow_repack
    // selects Repack (which on this host-only device stops at the "needs a CUDA device" error before any CUDA call).
    {
        uint8_t dummy[36] = {};
        FormRequest req;
        req.source.data = dummy;
        req.source.fmt = QuantFormat::NVFP4;
        req.source.rows = 1;
        req.source.cols = 64;
        req.role = TensorRole::Dense;
        FormChoice ch;
        Result rr = resolve_weight(*dev, req, ch);
        check(rr.status == Status::Refused && ch.action == FormAction::Refuse,
              "NVFP4 default policy refuses on Pascal (needs repack)");
        check(ch.reason.find("repack") != std::string::npos, "NVFP4 refusal explains repack requirement");
        req.policy.allow_repack = true;
        FormChoice ch2;
        Result rr2 = resolve_weight(*dev, req, ch2);
        check(rr2.status == Status::Error && rr2.message.find("CUDA device") != std::string::npos,
              "NVFP4 allow_repack resolves Repack then demands a CUDA device for upload (host-only)");
    }
    // Host load-time repack callback (no CUDA): repack_weight -> shared T3 scalar reference -> Q8_0 host buffer.
    {
        uint8_t src[36] = {};
        src[0] = 0x38;  // UE4M3 scale 0.5
        src[4] = 0x21;  // low code 1 (0.5*2*1=1? doubled table: 1 * 0.5), high code 2 -> 2 * 0.5 = 1
        uint8_t dst[2 * 34] = {};
        RepackArgs args;
        args.source.data = src;
        args.source.fmt = QuantFormat::NVFP4;
        args.source.rows = 1;
        args.source.cols = 64;
        args.dst_fmt = QuantFormat::Q8_0;
        args.dst = dst;
        args.dst_bytes = sizeof(dst);
        WeightPlan out;
        args.out = &out;
        Result rr = dev->ops().codec.repack_weight(*dev, args);
        check(rr.ok(), "repack_weight host NVFP4->Q8_0 ok");
        check(out.device_fmt == QuantFormat::Q8_0 && out.rows == 1 && out.cols == 64 && out.row_bytes == 68 &&
                  out.source_fmt == QuantFormat::NVFP4,
              "repack_weight plan fields Q8_0 68-row-bytes");
        // Decode the repacked first block back: NVFP4 elements 0..31 are mostly zeros/scale; check block header scale.
        const float d0 = pas_fp16_to_f32(pas_rd16(dst));
        check(d0 > 0.0f, "repacked Q8_0 block has a positive fp16 scale");
    }
    // repack_weight with dst == null allocates a host buffer through the shared codec and release_weight frees it
    // (backend_tag == T3 kWeightTagRepack; no CUDA involved).
    {
        uint8_t src[36] = {};
        src[0] = 0x38;
        src[4] = 0x21;
        RepackArgs args;
        args.source.data = src;
        args.source.fmt = QuantFormat::NVFP4;
        args.source.rows = 1;
        args.source.cols = 64;
        args.dst_fmt = QuantFormat::Q8_0;
        args.dst = nullptr;
        WeightPlan out;
        args.out = &out;
        Result rr = dev->ops().codec.repack_weight(*dev, args);
        check(rr.ok() && out.repacked != nullptr && out.data == out.repacked && out.repacked_bytes == 68,
              "repack_weight allocates host buffer when dst is null");
        dev->ops().codec.release_weight(*dev, out);
        check(out.repacked == nullptr && out.data == nullptr, "release_weight frees T3 repack host buffer");
    }
    // Device-resident source cannot be repacked from host bytes.
    {
        uint8_t dummy[64] = {};
        FormRequest req;
        req.source.data = dummy;
        req.source.flags = kWeightFlagDeviceResident;
        req.source.fmt = QuantFormat::NVFP4;
        req.source.rows = 1;
        req.source.cols = 64;
        WeightPlan plan;
        Result rr = dev->ops().codec.resolve_weight(*dev, req, FormAction::Repack, plan);
        check(rr.status == Status::Refused, "device-resident source refused for Repack");
    }
    // Null data error without touching CUDA.
    {
        FormRequest req;
        req.source.fmt = QuantFormat::Q8_0;
        req.source.rows = 1;
        req.source.cols = 32;
        WeightPlan plan;
        Result rr = dev->ops().codec.resolve_weight(*dev, req, FormAction::Native, plan);
        check(rr.status == Status::Error, "resolve_weight null data error");
    }
}

void test_codec_profile_alignment() {
    const TensorRole roles[] = {TensorRole::Dense,    TensorRole::ExpertGateUp, TensorRole::ExpertDown,
                                TensorRole::Router,   TensorRole::Head,         TensorRole::Embedding,
                                TensorRole::Norm,     TensorRole::SideTable,    TensorRole::Vision};
    const KvFormat kvs[] = {KvFormat::F32,   KvFormat::F16,   KvFormat::INT8, KvFormat::FP8,
                            KvFormat::NVFP4, KvFormat::K8V4,  KvFormat::K8V5};
    for (cuda::CudaArch arch : {cuda::CudaArch::Sm60, cuda::CudaArch::Sm61}) {
        DeviceCaps caps = caps_for(arch);
        std::unique_ptr<Device> dev;
        check(create_device(make_backend(), caps, dev).ok() && dev != nullptr, "device for codec alignment");
        if (dev == nullptr) continue;
        const codec::CodecProfile profile = codec::profile_from_caps(caps);
        for (QuantFormat fmt : codec::all_formats()) {
            for (TensorRole role : roles) {
                const SupportLevel shared = codec::support_level(profile, fmt, role);
                const SupportLevel backend = device_support_level(*dev, fmt, role);
                if (shared != backend) {
                    std::printf("FORMAT/ROLE MISMATCH %s/%d: shared=%s backend=%s\n", quant_format_name(fmt),
                                static_cast<int>(role), support_level_name(shared), support_level_name(backend));
                    check(false, "T3 profile and Pascal codec support levels agree");
                }
            }
        }
        for (KvFormat kv : kvs) {
            if (codec::supports_kv(profile, kv) != device_supports_kv(*dev, kv)) {
                std::printf("KV MISMATCH %s: shared=%d backend=%d\n", kv_format_name(kv),
                            codec::supports_kv(profile, kv) ? 1 : 0, device_supports_kv(*dev, kv) ? 1 : 0);
                check(false, "T3 profile and Pascal codec KV support agree");
            }
        }
    }
}

void test_iq_scalar_repack_policy() {
    struct IqCase {
        const char* name;
        QuantFormat fmt;
        const uint8_t* block;
        const uint32_t* bits;
    };
    const IqCase cases[] = {
        {"IQ1_S", QuantFormat::IQ1_S, iqv::kIQ1SBlock, iqv::kIQ1SExpectedBits},
        {"IQ1_M", QuantFormat::IQ1_M, iqv::kIQ1MBlock, iqv::kIQ1MExpectedBits},
        {"IQ2_XXS", QuantFormat::IQ2_XXS, iqv::kIQ2XXSBlock, iqv::kIQ2XXSExpectedBits},
        {"IQ2_XS", QuantFormat::IQ2_XS, iqv::kIQ2XSBlock, iqv::kIQ2XSExpectedBits},
        {"IQ2_S", QuantFormat::IQ2_S, iqv::kIQ2SBlock, iqv::kIQ2SExpectedBits},
        {"IQ3_XXS", QuantFormat::IQ3_XXS, iqv::kIQ3XXSBlock, iqv::kIQ3XXSExpectedBits},
        {"IQ3_S", QuantFormat::IQ3_S, iqv::kIQ3SBlock, iqv::kIQ3SExpectedBits},
    };

    DeviceCaps caps = caps_for(cuda::CudaArch::Sm61);
    std::unique_ptr<Device> dev;
    Result r = create_device(make_backend(), caps, dev);
    check(r.ok() && dev != nullptr, "device for Pascal IQ repack policy test");
    if (dev == nullptr) return;
    const codec::CodecProfile profile = codec::profile_from_caps(caps);

    for (const IqCase& c : cases) {
        const bool repack_only = c.fmt == QuantFormat::IQ1_S || c.fmt == QuantFormat::IQ1_M;
        const SupportLevel want = repack_only ? SupportLevel::Repack : SupportLevel::Decode;
        for (TensorRole role : {TensorRole::Dense, TensorRole::ExpertGateUp, TensorRole::ExpertDown,
                                TensorRole::Router, TensorRole::Head, TensorRole::Embedding,
                                TensorRole::SideTable}) {
            check(device_support_level(*dev, c.fmt, role) == want &&
                      codec::support_level(profile, c.fmt, role) == want,
                  "Pascal IQ format truthful support level");
            const codec::FormCapabilities fc = codec::form_capabilities(profile, c.fmt, role);
            check(fc.level == want && !fc.native && fc.decode == !repack_only && fc.repack &&
                      fc.repack_target == QuantFormat::Q8_0,
                  "Pascal IQ FormCapabilities truthful level");
            if (repack_only) {
                WeightView src;
                src.data = c.block;
                src.fmt = c.fmt;
                src.rows = 1;
                src.cols = 256;
                FormRequest req;
                req.source = src;
                req.role = role;
                FormChoice ch;
                Result rr = resolve_weight(*dev, req, ch);
                check(rr.status == Status::Refused && ch.action == FormAction::Refuse,
                      "Pascal IQ1 default policy refuses without allow_repack");
                req.policy.allow_repack = true;
                rr = resolve_weight(*dev, req, ch);
                check(rr.status == Status::Error && rr.message.find("CUDA device") != std::string::npos,
                      "Pascal IQ1 allow_repack selects Repack then demands CUDA device (host-only)");
            }
        }
        for (TensorRole role : {TensorRole::Norm, TensorRole::Vision}) {
            check(device_support_level(*dev, c.fmt, role) == SupportLevel::None &&
                      !codec::can_repack_to(profile, c.fmt, role, QuantFormat::Q8_0),
                  "Pascal IQ Norm/Vision refused");
        }

        // Host repack_weight callback (no CUDA): IQ -> Q8_0 through the shared scalar reference decoder.
        WeightView src;
        src.data = c.block;
        src.fmt = c.fmt;
        src.rows = 1;
        src.cols = 256;
        float ref[256];
        check(codec::dequantize_weight_rows(src, ref).ok(), "Pascal IQ source decode");
        float max_abs = 0.0f;
        for (int i = 0; i < 256; ++i) max_abs = std::fmax(max_abs, std::fabs(ref[i]));
        RepackArgs args;
        args.source = src;
        args.dst_fmt = QuantFormat::Q8_0;
        args.dst = nullptr;
        WeightPlan out;
        args.out = &out;
        Result rr = dev->ops().codec.repack_weight(*dev, args);
        bool fields_ok = rr.ok() && out.device_fmt == QuantFormat::Q8_0 && out.source_fmt == c.fmt &&
                         out.rows == 1 && out.cols == 256 && out.row_bytes == 272 &&
                         out.repacked != nullptr && out.repacked_bytes == 272 &&
                         out.backend_tag == codec::kWeightTagRepack &&
                         (out.flags & codec::kWeightFlagRepacked);
        check(fields_ok, "Pascal repack_weight IQ->Q8_0 plan fields");
        if (fields_ok) {
            float got[256];
            WeightView rv;
            rv.data = out.data;
            rv.fmt = out.device_fmt;
            rv.rows = out.rows;
            rv.cols = out.cols;
            rv.row_bytes = out.row_bytes;
            check(codec::dequantize_weight_rows(rv, got).ok(), "Pascal IQ repacked Q8_0 decodes");
            bool ok = true;
            for (int i = 0; i < 256; ++i) ok = ok && std::fabs(got[i] - ref[i]) <= 0.02f * max_abs + 2e-3f;
            check(ok, "Pascal IQ->Q8_0 repack values within quantization error");
        }
        dev->ops().codec.release_weight(*dev, out);
        check(out.repacked == nullptr && out.data == nullptr, "Pascal repack_weight host buffer freed");
    }

    // Direct Repack checks: role guard, device-resident refusal, host-only device guard.
    {
        WeightView src;
        src.data = iqv::kIQ3SBlock;
        src.fmt = QuantFormat::IQ3_S;
        src.rows = 1;
        src.cols = 256;
        FormRequest req;
        req.source = src;
        req.role = TensorRole::ExpertGateUp;
        WeightPlan plan;
        Result rr = dev->ops().codec.resolve_weight(*dev, req, FormAction::Repack, plan);
        check(rr.status == Status::Error && rr.message.find("CUDA device") != std::string::npos,
              "Pascal resolve_weight Repack upload needs CUDA device (host-only)");
        req.source.flags = kWeightFlagDeviceResident;
        rr = dev->ops().codec.resolve_weight(*dev, req, FormAction::Repack, plan);
        check(rr.status == Status::Refused, "Pascal device-resident IQ source refused for Repack");
        req.source.flags = 0;
        req.role = TensorRole::Norm;
        rr = dev->ops().codec.resolve_weight(*dev, req, FormAction::Repack, plan);
        check(rr.status == Status::Refused, "Pascal Norm role refused for Repack");
        req.role = TensorRole::Vision;
        rr = dev->ops().codec.resolve_weight(*dev, req, FormAction::Repack, plan);
        check(rr.status == Status::Refused, "Pascal Vision role refused for Repack");
    }

    // C7 explicit target override bypasses the device upload and returns a common host repack plan.
    {
        WeightView src;
        src.data = iqv::kIQ3SBlock;
        src.fmt = QuantFormat::IQ3_S;
        src.rows = 1;
        src.cols = 256;
        codec::FormRequestEx ex;
        ex.request.source = src;
        ex.request.role = TensorRole::ExpertGateUp;
        ex.request.policy.allow_decode = false;
        ex.request.policy.allow_repack = true;
        ex.repack_target = QuantFormat::F16;
        FormChoice choice;
        Result rr = codec::resolve_weight_ex(*dev, ex, choice);
        check(rr.ok() && choice.action == FormAction::Repack && choice.plan.device_fmt == QuantFormat::F16 &&
                  choice.plan.row_bytes == 512 && choice.plan.repacked != nullptr &&
                  choice.plan.source_fmt == QuantFormat::IQ3_S &&
                  choice.plan.backend_tag == codec::kWeightTagRepack &&
                  (choice.plan.flags & codec::kWeightFlagRepacked),
              "Pascal C7 explicit F16 repack target returns host plan");
        codec::release_weight_ex(*dev, choice.plan);
        check(choice.plan.repacked == nullptr && choice.plan.data == nullptr,
              "Pascal C7 host repack plan released");
    }

    // prepare/ensure_weight_device accepts an uploaded Q8_0 plan produced by IQ Repack (source IQ, device Q8_0).
    {
        WeightPlan w;
        w.source_fmt = QuantFormat::IQ3_S;
        w.device_fmt = QuantFormat::Q8_0;
        w.data = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x1000));
        w.repacked = const_cast<void*>(w.data);
        w.repacked_bytes = 32 * 34;
        w.rows = 32;
        w.cols = 32;
        w.row_bytes = 34;
        w.backend_tag = kWeightFlagUploaded | kWeightFlagDeviceResident;
        w.flags = codec::kWeightFlagRepacked;
        check(ensure_weight_device(*dev, w).ok() &&
                  w.backend_tag == (kWeightFlagUploaded | kWeightFlagDeviceResident) &&
                  w.device_fmt == QuantFormat::Q8_0 && w.source_fmt == QuantFormat::IQ3_S,
              "Pascal ensure_weight_device accepts uploaded Q8_0 repack plan");

        FfnPlan ffn;
        ffn.n_embd = 32;
        ffn.n_ff = 32;
        ffn.gate = w;
        ffn.up = w;
        ffn.down = w;
        ffn.ops = &dev->ops().ffn;
        StagePlan sp;
        sp.ffn = &ffn;
        check(prepare_stage_plan(*dev, sp, CapturePolicy{}, Stream{}).ok(),
              "Pascal prepare accepts uploaded Q8_0 repack plan");

        WeightPlan bad = w;
        bad.source_fmt = QuantFormat::IQ1_S;
        bad.device_fmt = QuantFormat::Unknown;
        bad.flags = 0;
        bad.backend_tag = kWeightFlagDeviceResident;
        FfnPlan fbad;
        fbad.n_embd = 32;
        fbad.n_ff = 32;
        fbad.gate = bad;
        fbad.up = bad;
        fbad.down = bad;
        fbad.ops = &dev->ops().ffn;
        StagePlan spb;
        spb.ffn = &fbad;
        check(!prepare_stage_plan(*dev, spb, CapturePolicy{}, Stream{}).ok(),
              "Pascal prepare refuses unrepacked IQ source weight plan");
    }
}

void test_prepare_stage_plan() {
    DeviceCaps caps = caps_for(cuda::CudaArch::Sm61);
    std::unique_ptr<Device> dev;
    Result r = create_device(make_backend(), caps, dev);
    check(r.ok() && dev != nullptr, "device for prepare tests");
    if (dev == nullptr) return;

    // Ffn plan with resident dummy weights.
    FfnPlan ffn;
    ffn.n_embd = 4;
    ffn.n_ff = 8;
    ffn.gate = fake_weight(8, 4);
    ffn.up = fake_weight(8, 4);
    ffn.down = fake_weight(4, 8);
    ffn.ops = &dev->ops().ffn;
    StagePlan sp;
    sp.ffn = &ffn;
    check(prepare_stage_plan(*dev, sp, CapturePolicy{RunMode::Captured, true}, Stream{}).ok(), "ffn prepare ok");
    check(ffn.backend_tag == 0, "ffn split backend_tag 0");

    FfnPlan bad = ffn;
    bad.down = fake_weight(8, 8);
    StagePlan sp_bad;
    sp_bad.ffn = &bad;
    check(!prepare_stage_plan(*dev, sp_bad, CapturePolicy{}, Stream{}).ok(), "ffn wrong weight shape refused");

    FfnPlan fused;
    fused.n_embd = 4;
    fused.n_ff = 8;
    fused.gate_up = fake_weight(16, 4);
    fused.down = fake_weight(4, 8);
    fused.ops = &dev->ops().ffn;
    StagePlan sp_fused;
    sp_fused.ffn = &fused;
    check(prepare_stage_plan(*dev, sp_fused, CapturePolicy{}, Stream{}).ok() && fused.backend_tag == 1,
          "ffn fused gate_up prepare");

    // Attention with gated q|gate rows.
    AttentionPlan attn;
    attn.shape.n_embd = 4;
    attn.shape.n_head = 2;
    attn.shape.n_kv = 1;
    attn.shape.head_dim = 2;
    attn.shape.gated_output = true;
    attn.shape.rope.rot_dim = 2;
    attn.shape.rope.theta = 10000.0f;
    attn.q = fake_weight(8, 4);
    attn.k = fake_weight(2, 4);
    attn.v = fake_weight(2, 4);
    attn.o = fake_weight(4, 4);
    attn.ops = &dev->ops().attention;
    StagePlan sp_a;
    sp_a.attention = &attn;
    check(prepare_stage_plan(*dev, sp_a, CapturePolicy{RunMode::Captured, true}, Stream{}).ok(),
          "attention prepare ok");
    check((attn.flags & kAttentionQHasGate) != 0 && near(attn.shape.scale, 1.0f / std::sqrt(2.0f)),
          "attention flags/scale resolved");
    AttentionPlan attn_bad = attn;
    attn_bad.q = fake_weight(4, 4);  // gated output requires 2x rows
    StagePlan sp_ab;
    sp_ab.attention = &attn_bad;
    check(!prepare_stage_plan(*dev, sp_ab, CapturePolicy{}, Stream{}).ok(), "attention wrong q rows refused");

    // Router
    RouterPlan router;
    router.n_embd = 4;
    router.n_expert = 3;
    router.top_k = 2;
    router.router = fake_weight(3, 4);
    router.ops = &dev->ops().router;
    StagePlan sp_r;
    sp_r.router = &router;
    check(prepare_stage_plan(*dev, sp_r, CapturePolicy{RunMode::Captured, true}, Stream{}).ok(), "router prepare ok");

    // Router route_flags validation: selection-only bit accepted, unknown bits refused.
    {
        RouterPlan rf = router;
        rf.route_flags = kRouteBiasSelectionOnly;
        StagePlan spf;
        spf.router = &rf;
        check(prepare_stage_plan(*dev, spf, CapturePolicy{RunMode::Captured, true}, Stream{}).ok(),
              "router selection-only bias flag accepted");
        RouterPlan rbad = router;
        rbad.route_flags = 0x80000000u;
        StagePlan spb;
        spb.router = &rbad;
        check(!prepare_stage_plan(*dev, spb, CapturePolicy{}, Stream{}).ok(),
              "router unknown route_flags bits refused");
    }
    // Row-scale weights (I8/F8_E4M3) with null scales must be refused unless kWeightFlagUnitScale is explicit.
    {
        RouterPlan ri;
        ri.n_embd = 8;
        ri.n_expert = 2;
        ri.top_k = 1;
        ri.router = fake_weight(2, 8, QuantFormat::I8);
        ri.ops = &dev->ops().router;
        StagePlan spi;
        spi.router = &ri;
        Result rr = prepare_stage_plan(*dev, spi, CapturePolicy{}, Stream{});
        check(rr.status == Status::Refused && rr.message.find("requires per-row scales") != std::string::npos,
              "I8 weight without row scales refused");
        ri.router.backend_tag |= kWeightFlagUnitScale;
        rr = prepare_stage_plan(*dev, spi, CapturePolicy{}, Stream{});
        check(rr.ok(), "I8 weight with explicit kWeightFlagUnitScale accepted");
        RouterPlan rif8;
        rif8.n_embd = 8;
        rif8.n_expert = 2;
        rif8.top_k = 1;
        rif8.router = fake_weight(2, 8, QuantFormat::F8_E4M3);
        rif8.ops = &dev->ops().router;
        StagePlan sp8;
        sp8.router = &rif8;
        rr = prepare_stage_plan(*dev, sp8, CapturePolicy{}, Stream{});
        check(rr.status == Status::Refused, "F8_E4M3 weight without row scales refused");
        static const float row_scales[2] = {1.0f, 1.0f};
        rif8.router.scales = row_scales;
        rr = prepare_stage_plan(*dev, sp8, CapturePolicy{}, Stream{});
        check(rr.ok(), "F8_E4M3 weight with row scales accepted");
    }

    // Head
    HeadPlan head;
    head.n_embd = 4;
    head.n_vocab = 8;
    head.weight = fake_weight(8, 4);
    head.ops = &dev->ops().head;
    StagePlan sp_h;
    sp_h.head = &head;
    check(prepare_stage_plan(*dev, sp_h, CapturePolicy{RunMode::Captured, true}, Stream{}).ok(), "head prepare ok");

    // Mixer GDN (channels 12 = (2*1 + 2)*2)
    MixerPlan mix;
    mix.shape.kind = MixerKind::Gdn;
    mix.shape.n_embd = 4;
    mix.shape.n_head = 2;
    mix.shape.head_dim = 2;
    mix.shape.conv_width = 4;
    mix.shape.inner_size = 12;
    mix.qkv = fake_weight(12, 4);
    mix.z = fake_weight(4, 4);
    mix.a = fake_weight(2, 4);
    mix.b = fake_weight(2, 4);
    mix.conv = fake_weight(12, 4);
    mix.out = fake_weight(4, 4);
    mix.ops = &dev->ops().mixer;
    StagePlan sp_m;
    sp_m.mixer = &mix;
    check(prepare_stage_plan(*dev, sp_m, CapturePolicy{RunMode::Captured, true}, Stream{}).ok(), "mixer prepare ok");
    check(mix.state_bytes == (3 * 12 + 2 * 2 * 2) * 4, "mixer state size computed (176)");

    // MoE with device-resident expert blobs
    MoePlan moe;
    moe.n_embd = 4;
    moe.n_ff = 4;
    moe.n_expert = 2;
    moe.top_k = 1;
    moe.router.n_embd = 4;
    moe.router.n_expert = 2;
    moe.router.top_k = 1;
    moe.router.router = fake_weight(2, 4);
    moe.router.ops = &dev->ops().router;
    moe.experts.n_embd = 4;
    moe.experts.n_ff = 4;
    moe.experts.n_expert = 2;
    moe.experts.top_k = 1;
    moe.experts.gate_up = DummyView::make(8, 4, QuantFormat::F32);
    moe.experts.gate_up_fmt = QuantFormat::F32;
    moe.experts.gate_up_expert_stride = 8 * 16;
    moe.experts.down = DummyView::make(4, 4, QuantFormat::F32);
    moe.experts.down_fmt = QuantFormat::F32;
    moe.experts.down_expert_stride = 4 * 16;
    moe.experts.flags = kExpertLayerFlagDeviceResident;
    moe.ops = &dev->ops().moe;
    StagePlan sp_moe;
    sp_moe.moe = &moe;
    check(prepare_stage_plan(*dev, sp_moe, CapturePolicy{RunMode::Captured, true}, Stream{}).ok(),
          "moe prepare ok with resident expert blobs");
    check((moe.backend_tag & kMoePlanPrepared) != 0, "moe prepared tag set");

    // Unsupported expert format refused
    MoePlan moe_bad = moe;
    moe_bad.experts.gate_up.fmt = QuantFormat::IQ1_S;
    StagePlan sp_mb;
    sp_mb.moe = &moe_bad;
    check(!prepare_stage_plan(*dev, sp_mb, CapturePolicy{}, Stream{}).ok(), "moe unsupported expert format refused");

    // Unavailable op groups are refused clearly when a plan is populated for them (direct prepare call bypasses
    // validate_stage_plan's OpInfo pre-check to exercise the backend's own refusal).
    {
        VerifyPlan vp;
        StagePlan sp_v;
        sp_v.verify = &vp;
        Result pr = make_backend().prepare(*dev, sp_v, Stream{});
        check(pr.status == Status::Refused && pr.message.find("unavailable") != std::string::npos,
              "prepare refuses populated verify plan");
        // Non-GDN mixer kind refused by prepare_mixer before weights are validated.
        MixerPlan mamba;
        mamba.shape.kind = MixerKind::LinearAttention;
        mamba.shape.n_embd = 4;
        mamba.shape.n_head = 1;
        mamba.shape.head_dim = 2;
        mamba.ops = &dev->ops().mixer;
        StagePlan sp_mamba;
        sp_mamba.mixer = &mamba;
        Result mr = make_backend().prepare(*dev, sp_mamba, Stream{});
        check(mr.status == Status::Refused && mr.message.find("only MixerKind::Gdn and MixerKind::Mamba") != std::string::npos,
              "prepare refuses non-GDN mixer kind");
    }
}

void test_scratch_helpers_and_early_refusals() {
    FfnPlan ffn;
    ffn.n_embd = 4;
    ffn.n_ff = 8;
    check(ffn_scratch_bytes(ffn, 3) == 512, "ffn scratch exact 512 without norm");
    ffn.norm_w = reinterpret_cast<const float*>(static_cast<uintptr_t>(0x1000));
    check(ffn_scratch_bytes(ffn, 3) == 768, "ffn scratch exact 768 with norm");

    AttentionPlan attn;
    attn.shape.n_embd = 4;
    attn.shape.n_head = 2;
    attn.shape.n_kv = 1;
    attn.shape.head_dim = 2;
    attn.shape.gated_output = true;
    check(attention_scratch_bytes(attn, 2) == 1024, "attention scratch exact 1024");

    RouterPlan router;
    router.n_expert = 3;
    check(router_scratch_bytes(router, 2) == 512, "router scratch exact 512 (logits + status)");
    MoePlan moe;
    moe.n_embd = 4;
    moe.n_ff = 4;
    moe.n_expert = 3;
    moe.top_k = 2;
    check(moe_scratch_bytes(moe, 2) > 0, "moe scratch positive");
    HeadPlan head;
    head.n_embd = 4;
    check(head_scratch_bytes(head, 3) == 0, "head scratch 0 without norm");
    head.norm_w = reinterpret_cast<const float*>(static_cast<uintptr_t>(0x1000));
    check(head_scratch_bytes(head, 3) == 256, "head scratch 256 with norm");
    SamplePlan sample;
    sample.n_vocab = 10;
    check(sample_scratch_bytes(sample, 3) == 256, "sample scratch 256");
    MixerPlan mix;
    mix.shape.kind = MixerKind::Gdn;
    mix.shape.n_embd = 4;
    mix.shape.n_head = 2;
    mix.shape.head_dim = 2;
    mix.shape.conv_width = 4;
    mix.shape.inner_size = 12;
    check(mixer_scratch_bytes(mix, 2) > 0, "mixer scratch positive");

    DeviceCaps caps = caps_for(cuda::CudaArch::Sm61);
    std::unique_ptr<Device> dev;
    if (!create_device(make_backend(), caps, dev).ok()) return;

    // Early refusal paths that return before any kernel launch (host-safe).
    AttentionPlan attn_plan;
    attn_plan.shape.n_embd = 4;
    attn_plan.shape.n_head = 2;
    attn_plan.shape.n_kv = 1;
    attn_plan.shape.head_dim = 2;
    attn_plan.q = fake_weight(4, 4);
    attn_plan.k = fake_weight(2, 4);
    attn_plan.v = fake_weight(2, 4);
    attn_plan.o = fake_weight(4, 4);
    attn_plan.ops = &dev->ops().attention;
    AttentionDecodeArgs dargs;
    uint32_t mask = 1;
    dargs.tree_mask = &mask;
    Result rr = dev->ops().attention.decode(*dev, attn_plan, dargs);
    check(rr.status == Status::Refused, "attention tree_mask refused before launch");

    // Unsupported KV format (FP8/NVFP4/K8V4 are not advertised on Pascal) refused before any launch/scratch check.
    {
        AttentionDecodeArgs dargs2;
        dargs2.x = reinterpret_cast<const float*>(static_cast<uintptr_t>(0x1000));
        dargs2.out = reinterpret_cast<float*>(static_cast<uintptr_t>(0x1000));
        dargs2.rows = 1;
        dargs2.kv.format = KvFormat::FP8;
        Result kr = dev->ops().attention.decode(*dev, attn_plan, dargs2);
        check(kr.status == Status::Refused && kr.message.find("KV format") != std::string::npos,
              "attention FP8 KV refused before launch");
    }

    SamplePlan splan;
    splan.n_vocab = 8;
    const char* grammar_entry = "root";
    const char* const* grammar = &grammar_entry;
    splan.grammar = grammar;
    SampleArgs sargs;
    sargs.logits = reinterpret_cast<const float*>(static_cast<uintptr_t>(0x1000));
    sargs.tokens = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(0x1000));
    sargs.rows = 1;
    Result sr = dev->ops().sample.draw(*dev, splan, sargs);
    check(sr.status == Status::Refused, "sample grammar refused before launch");

    // Unprepared Ffn weights rejected by the stage op before launch.
    FfnPlan ffn2;
    ffn2.n_embd = 4;
    ffn2.n_ff = 8;
    ffn2.gate = fake_weight(8, 4);
    ffn2.up = fake_weight(8, 4);
    ffn2.down = fake_weight(4, 8);
    ffn2.gate.backend_tag = 0;
    ffn2.up.backend_tag = 0;
    ffn2.down.backend_tag = 0;
    FfnDecodeArgs fargs;
    fargs.x = reinterpret_cast<const float*>(static_cast<uintptr_t>(0x1000));
    fargs.out = reinterpret_cast<float*>(static_cast<uintptr_t>(0x1000));
    fargs.rows = 1;
    Result fr = dev->ops().ffn.decode(*dev, ffn2, fargs);
    check(fr.status == Status::Error, "ffn decode rejects non-device-resident weights");
}

void test_quant_math() {
    // E4M3 exhaustive / spot checks
    check(pas_e4m3_to_f32(0x00) == 0.0f, "E4M3 +0");
    check(pas_e4m3_to_f32(0x80) == 0.0f, "E4M3 -0");
    check(near(pas_e4m3_to_f32(0x38), 1.0f), "E4M3 0x38 == 1.0");
    check(near(pas_e4m3_to_f32(0xB8), -1.0f), "E4M3 0xB8 == -1.0");
    check(near(pas_e4m3_to_f32(0x7E), 448.0f), "E4M3 max 448");
    check(near(pas_e4m3_to_f32(0x7C), 384.0f), "E4M3 0x7C == 384");
    check(near(pas_e4m3_to_f32(0x01), 1.0f / 512.0f), "E4M3 min subnormal");
    check(pas_e4m3_to_f32(0x7F) == 0.0f && pas_e4m3_to_f32(0xFF) == 0.0f, "E4M3 NaN -> 0");
    check(near(pas_ue4m3_to_f32_half(0x38), 0.5f), "UE4M3 half 0x38 == 0.5");
    check(pas_ue4m3_to_f32_half(0x7F) == 0.0f, "UE4M3 0x7F -> 0");
    check(pas_ue4m3_to_f32_half(0xB8) == pas_ue4m3_to_f32_half(0x38), "UE4M3 ignores sign bit");

    // E2M1 values and exact fp16 bit patterns
    const float e2m1_expected[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (int c = 0; c < 16; ++c) {
        const float want = e2m1_expected[c & 7] * ((c & 8) ? -1.0f : 1.0f);
        check(pas_e2m1_to_f32(static_cast<uint8_t>(c)) == want, "E2M1 value table");
        check(pas_e2m1_doubled(static_cast<uint8_t>(c)) == want * 2.0f, "E2M1 doubled table");
        check(pas_fp16_to_f32(pas_e2m1_f16_bits(static_cast<uint8_t>(c))) == want, "E2M1 fp16 bits exact");
    }
    check(pas_fp16_to_f32(0x0000) == 0.0f && pas_fp16_to_f32(0x3C00) == 1.0f &&
              pas_fp16_to_f32(0xBC00) == -1.0f && pas_fp16_to_f32(0x7C00) == INFINITY,
          "fp16 decode basics");
    check(near(pas_fp16_to_f32(0x0001), 5.9604644775390625e-08f), "fp16 min subnormal");
    check(near(pas_e8m0_half(128), 1.0f), "e8m0 half 128 == 1.0");
    check(near(pas_ue8m0_to_f32(128), 2.0f), "ue8m0 128 == 2.0");
    check(pas_ue8m0_to_f32(0xFF) == 0.0f, "ue8m0 0xFF -> 0");
    check(near(pas_bf16_to_f32(0x3F80), 1.0f), "bf16 0x3F80 == 1.0");
    check(pas_f32_to_bf16(1.0f) == 0x3F80, "f32->bf16 1.0");

    // block geometry mirrors T0 quant_block_geometry
    const QuantFormat fmts[] = {
        QuantFormat::F32,    QuantFormat::F16,    QuantFormat::BF16,   QuantFormat::I8,     QuantFormat::F8_E4M3,
        QuantFormat::Q4_0,   QuantFormat::Q4_1,   QuantFormat::Q5_0,   QuantFormat::Q5_1,   QuantFormat::Q8_0,
        QuantFormat::Q8_1,   QuantFormat::Q2_0,   QuantFormat::Q2_K,   QuantFormat::Q3_K,   QuantFormat::Q4_K,
        QuantFormat::Q5_K,   QuantFormat::Q6_K,   QuantFormat::Q8_K,   QuantFormat::IQ4_NL, QuantFormat::IQ4_XS,
        QuantFormat::NVFP4,  QuantFormat::MXFP4,  QuantFormat::MXFP8,
    };
    for (QuantFormat f : fmts) {
        int te = 0, tb = 0;
        const bool tok = quant_block_geometry(f, te, tb);
        int ae = 0, ab = 0;
        const bool aok = pas_format_geometry(f, ae, ab);
        check(tok && aok && te == ae && tb == ab, "amp geometry matches T0 quant_block_geometry");
        check(pas_format_row_bytes(f, 256) > 0, "row bytes positive");
    }

    // Q8_0 block: d=0.5, q[0]=1, q[31]=-2
    {
        uint8_t blk[34] = {};
        put16(blk, f16_bits(0.5f));
        blk[2] = 1;
        blk[2 + 31] = static_cast<uint8_t>(static_cast<int8_t>(-2));
        check(near(pas_decode_elem(QuantFormat::Q8_0, blk, 0), 0.5f), "Q8_0 decode 0");
        check(near(pas_decode_elem(QuantFormat::Q8_0, blk, 31), -1.0f), "Q8_0 decode 31");
        float row[64];
        uint8_t two[68] = {};
        std::memcpy(two, blk, 34);
        std::memcpy(two + 34, blk, 34);
        pas_dequant_row(QuantFormat::Q8_0, two, 64, 1.0f, 2.0f, row);
        check(near(row[0], 1.0f) && near(row[31], -2.0f) && near(row[32], 1.0f), "Q8_0 row decode with global scale");
    }
    // Q4_0: d=1, byte0=0x0F -> low 15 (=>7), high -8? high nibble 0 => -8
    {
        uint8_t blk[18] = {};
        put16(blk, f16_bits(1.0f));
        blk[2] = 0x0F;
        check(near(pas_decode_elem(QuantFormat::Q4_0, blk, 0), 7.0f), "Q4_0 low nibble");
        check(near(pas_decode_elem(QuantFormat::Q4_0, blk, 16), -8.0f), "Q4_0 high nibble");
    }
    // Q4_1: d=0.5,m=1, byte0=0x32 -> low2 => 2, high3 => 2.5
    {
        uint8_t blk[20] = {};
        put16(blk, f16_bits(0.5f));
        put16(blk + 2, f16_bits(1.0f) - 0);  // m=1.0 (set below explicitly)
        // m should be 1.0 encoded at blk+2; f16_bits(1.0)=0x3C00
        put16(blk + 2, f16_bits(1.0f));
        blk[4] = 0x32;
        check(near(pas_decode_elem(QuantFormat::Q4_1, blk, 0), 2.0f), "Q4_1 low");
        check(near(pas_decode_elem(QuantFormat::Q4_1, blk, 16), 2.5f), "Q4_1 high");
    }
    // Q5_0: d=1, qh bit16 = 1, top nibble 0 -> element16 = (0 | 16) -16 = 0; element0 = -16
    {
        uint8_t blk[22] = {};
        put16(blk, f16_bits(1.0f));
        put32(blk + 2, 1u << 16);
        check(near(pas_decode_elem(QuantFormat::Q5_0, blk, 0), -16.0f), "Q5_0 elem0");
        check(near(pas_decode_elem(QuantFormat::Q5_0, blk, 16), 0.0f), "Q5_0 elem16 high bit");
    }
    // Q5_1: d=1,m=0.5, qh bit16=1 -> element16 = 16*1+0.5
    {
        uint8_t blk[24] = {};
        put16(blk, f16_bits(1.0f));
        put16(blk + 2, f16_bits(0.5f));
        put32(blk + 4, 1u << 16);
        check(near(pas_decode_elem(QuantFormat::Q5_1, blk, 16), 16.5f), "Q5_1 elem16");
    }
    // Q2_0: d=1, codes per byte 0,1,2,3 (LSB first) -> -1,0,1,2
    {
        uint8_t blk[18] = {};
        put16(blk, f16_bits(1.0f));
        blk[2] = 0xE4;  // 0b11_10_01_00
        check(near(pas_decode_elem(QuantFormat::Q2_0, blk, 0), -1.0f) &&
                  near(pas_decode_elem(QuantFormat::Q2_0, blk, 1), 0.0f) &&
                  near(pas_decode_elem(QuantFormat::Q2_0, blk, 2), 1.0f) &&
                  near(pas_decode_elem(QuantFormat::Q2_0, blk, 3), 2.0f),
              "Q2_0 codes -1/0/1/2");
    }
    // Q2_K: d=1, dmin=0, scales[0]=2 -> group0 dl=2; qs[0]=1 -> code1 => 2
    {
        uint8_t blk[84] = {};
        put16(blk + 80, f16_bits(1.0f));
        blk[0] = 2;
        blk[16] = 1;
        check(near(pas_decode_elem(QuantFormat::Q2_K, blk, 0), 2.0f), "Q2_K elem0");
        // scale[1] = 3 -> group1 (idx16) dl=3, code from qs[16] low bits (byte 16 of qs = blk[32])
        blk[1] = 3;
        blk[32] = 1;
        check(near(pas_decode_elem(QuantFormat::Q2_K, blk, 16), 3.0f), "Q2_K group1");
    }
    // Q4_K: d=1, dmin=0; scales[0]=1 (sc), scales[4]=0 (m); qs[0]=0x75 -> low5=5, high7=7 but high uses
    // scales j=1 -> scales[1]&63; set scales[1]=3 => high val=3*7=21.
    {
        uint8_t blk[144] = {};
        put16(blk, f16_bits(1.0f));
        put16(blk + 2, 0);
        blk[4] = 1;  // scales[0] -> j=0 d
        blk[5] = 3;  // scales[1] -> j=1 d
        blk[8] = 0;  // scales[4] -> j=0 m
        blk[9] = 0;  // scales[5] -> j=1 m
        blk[16] = 0x75;
        check(near(pas_decode_elem(QuantFormat::Q4_K, blk, 0), 5.0f), "Q4_K low group0");
        check(near(pas_decode_elem(QuantFormat::Q4_K, blk, 32), 21.0f), "Q4_K high group1");
    }
    // Q5_K: same scale layout, qh at 16 has bit 0 -> low gets +16 => (5+16)=21; high uses u2=2 -> bit absent
    {
        uint8_t blk[176] = {};
        put16(blk, f16_bits(1.0f));
        put16(blk + 2, 0);
        blk[4] = 1;
        blk[5] = 3;
        blk[8] = 0;
        blk[9] = 0;
        blk[16] = 1;  // qh[0] = 1 -> u1 (low g64=0) high bit set
        blk[48] = 0x75;
        check(near(pas_decode_elem(QuantFormat::Q5_K, blk, 0), 21.0f), "Q5_K low group0 +16");
        check(near(pas_decode_elem(QuantFormat::Q5_K, blk, 32), 21.0f), "Q5_K high group1");
    }
    // Q6_K: d=1 at 208, ql[0]=1 -> q1 = 1-32 = -31, scales[0]=1 -> -31; ql[0] high nibble 0 -> q3=-32,
    // scale index is+4 = 4 -> scales[4]=2 -> -64.
    {
        uint8_t blk[210] = {};
        put16(blk + 208, f16_bits(1.0f));
        blk[0] = 0x01;
        blk[192 + 0] = 1;
        blk[192 + 4] = 2;
        check(near(pas_decode_elem(QuantFormat::Q6_K, blk, 0), -31.0f), "Q6_K q1");
        check(near(pas_decode_elem(QuantFormat::Q6_K, blk, 64), -64.0f), "Q6_K q3");
    }
    // Q3_K: one element with clean packed scales: use all-zero scales -> packed zero -> sc = 0-32 = -32? aux from
    // zeros stays zeros -> scale = 0 - 32 = -32. hmask bit missing => -4, code=0 -> code - (-?) formula:
    // val = d*(sc-32)*(code - (hbit?0:4)) with sc=0 => -32 * (0 - 4) = 128 at d=1.
    {
        uint8_t blk[110] = {};
        put16(blk + 108, f16_bits(1.0f));
        // hmask[0]=0 => hbit=4; q=0 => 0 - 4 = -4; scale = 0 - 32 = -32; product 128
        // Wait: code - hbit = 0 - 4 = -4, * -32 = 128.
        check(near(pas_decode_elem(QuantFormat::Q3_K, blk, 0), 128.0f), "Q3_K synthetic zeros");
    }
    // IQ4_NL: d=1; qs[0]=0x91 -> low code1=-127, high code9=13
    {
        uint8_t blk[18] = {};
        put16(blk, f16_bits(1.0f));
        blk[2] = 0x90;
        check(near(pas_decode_elem(QuantFormat::IQ4_NL, blk, 0), -127.0f), "IQ4_NL low");
        check(near(pas_decode_elem(QuantFormat::IQ4_NL, blk, 16), 13.0f), "IQ4_NL high");
    }
    // IQ4_XS: d=1; scales_l[0]=33 -> ls=33 -> factor 1; qs[0]=0x91 -> low1=-127, high9=13
    {
        uint8_t blk[136] = {};
        put16(blk, f16_bits(1.0f));
        put16(blk + 2, 2);  // scales_h low 2 bits = 2 -> (2<<4)|1 = 33
        blk[4] = 1;         // scales_l low nibble = 1 -> ls = 33 -> factor 1
        blk[8] = 0x90;
        check(near(pas_decode_elem(QuantFormat::IQ4_XS, blk, 0), -127.0f), "IQ4_XS low");
        check(near(pas_decode_elem(QuantFormat::IQ4_XS, blk, 16), 13.0f), "IQ4_XS high");
    }
    // NVFP4: scale byte 0x38 -> half 0.5; qs[0]=0x21 -> low doubled1=1*0.5, high doubled2=2*0.5=1
    {
        uint8_t blk[36] = {};
        blk[0] = 0x38;
        blk[4] = 0x21;
        check(near(pas_decode_elem(QuantFormat::NVFP4, blk, 0), 0.5f), "NVFP4 low");
        check(near(pas_decode_elem(QuantFormat::NVFP4, blk, 8), 1.0f), "NVFP4 high");
    }
    // MXFP4: e=128 -> half 1.0; qs[0]=0x21 -> low 1, high 2
    {
        uint8_t blk[17] = {};
        blk[0] = 128;
        blk[1] = 0x21;
        check(near(pas_decode_elem(QuantFormat::MXFP4, blk, 0), 1.0f), "MXFP4 low");
        check(near(pas_decode_elem(QuantFormat::MXFP4, blk, 16), 2.0f), "MXFP4 high");
    }
    // MXFP8: scale 128 -> 2.0; code 0x38 -> 1.0 => 2.0
    {
        uint8_t blk[132] = {};
        blk[0] = 128;
        blk[4] = 0x38;
        check(near(pas_decode_elem(QuantFormat::MXFP8, blk, 0), 2.0f), "MXFP8 elem0");
    }
    // element formats
    {
        uint8_t f32b[4];
        put32(f32b, 0x40490FDBu);
        check(near(pas_decode_elem(QuantFormat::F32, f32b, 0), 3.14159274f), "F32 decode");
        uint8_t f16b[2];
        put16(f16b, f16_bits(1.0f));
        check(pas_decode_elem(QuantFormat::F16, f16b, 0) == 1.0f, "F16 decode");
        uint8_t bf[2];
        put16(bf, 0x3F80);
        check(pas_decode_elem(QuantFormat::BF16, bf, 0) == 1.0f, "BF16 decode");
        uint8_t i8 = static_cast<uint8_t>(-5);
        check(pas_decode_elem(QuantFormat::I8, &i8, 0) == -5.0f, "I8 decode");
        uint8_t e4 = 0x38;
        check(pas_decode_elem(QuantFormat::F8_E4M3, &e4, 0) == 1.0f, "F8_E4M3 decode");
    }
    // routing helper
    {
        float logits[4] = {1.0f, 3.0f, 2.0f, 0.0f};
        float work[4];
        int32_t ids[2];
        float w[2];
        uint32_t status = 0xFFFFFFFFu;
        check(pas_route_topk(logits, 4, 2, RouterScore::Softmax, true, 1.0f, 0.0f, work, ids, w, nullptr, 0, &status) &&
                  ids[0] == 1 && ids[1] == 2 && status == kRouterStatusOk,
              "route top2 ids");
        check(near(w[0] + w[1], 1.0f, 1e-6f) && w[0] > w[1], "route normalized weights");
        float logits_tie[3] = {1.0f, 1.0f, 1.0f};
        check(pas_route_topk(logits_tie, 3, 1, RouterScore::Softmax, false, 2.0f, 0.0f, work, ids, w) && ids[0] == 0,
              "route tie picks lowest index");
        check(near(w[0], 2.0f / 3.0f, 1e-6f), "route routed_scale applied");

        // Independent Python-derived oracle (HF sigmoid router / upstream Basalt selection-only semantics).
        // logits [0.2,-0.4,0.1,0.7,-0.3], bias [0.1,0.9,-0.2,0.05,0.4], top3, normalize, scale 2.5.
        float lg[5] = {0.2f, -0.4f, 0.1f, 0.7f, -0.3f};
        float bi[5] = {0.1f, 0.9f, -0.2f, 0.05f, 0.4f};
        int32_t si[3];
        float sw[3];
        float wk[5];
        uint32_t st = 0xFFFFFFFFu;
        bool ok = pas_route_topk(lg, 5, 3, RouterScore::Sigmoid, true, 2.5f, 0.0f, wk, si, sw, bi, kRouteBiasSelectionOnly, &st);
        check(ok && st == kRouterStatusOk, "route selection-only sigmoid valid");
        check(si[0] == 1 && si[1] == 4 && si[2] == 3, "route selection-only sigmoid ids");
        check(near(sw[0], 0.671065016f, 1e-5f) && near(sw[1], 0.711607172f, 1e-5f) &&
                  near(sw[2], 1.11732781f, 1e-5f),
              "route selection-only sigmoid unbiased weights");
        // Legacy default (bit clear): bias is added before sigmoid and affects weights/logits.
        ok = pas_route_topk(lg, 5, 3, RouterScore::Sigmoid, true, 2.5f, 0.0f, wk, si, sw, bi, 0, &st);
        check(ok && st == kRouterStatusOk, "route legacy bias valid");
        check(si[0] == 3 && si[1] == 1 && si[2] == 0, "route legacy bias ids");
        check(near(sw[0], 0.905050026f, 1e-5f) && near(sw[1], 0.829467759f, 1e-5f) &&
                  near(sw[2], 0.765482215f, 1e-5f),
              "route legacy bias weights");

        // Selection-only Softmax: logit+bias picks experts, weights are softmax over the chosen unbiased logits.
        float lsm[4] = {1.0f, 3.0f, 2.0f, 0.0f};
        float bsm[4] = {0.0f, 0.0f, 2.0f, -1.0f};
        int32_t smi[2];
        float smw[2];
        float wsm[4];
        st = 0xFFFFFFFFu;
        ok = pas_route_topk(lsm, 4, 2, RouterScore::Softmax, true, 1.0f, 0.0f, wsm, smi, smw, bsm, kRouteBiasSelectionOnly, &st);
        check(ok && st == kRouterStatusOk && smi[0] == 2 && smi[1] == 1,
              "route selection-only softmax ids from logit+bias");
        check(near(smw[0], 0.268941421f, 1e-5f) && near(smw[1], 0.731058579f, 1e-5f),
              "route selection-only softmax unbiased weights");
        ok = pas_route_topk(lsm, 4, 2, RouterScore::Softmax, true, 1.0f, 0.0f, wsm, smi, smw, bsm, 0, &st);
        check(ok && st == kRouterStatusOk && smi[0] == 2 && smi[1] == 1 && near(smw[0], 0.731058579f, 1e-5f) &&
                  near(smw[1], 0.268941421f, 1e-5f),
              "route legacy softmax bias in logits and weights");

        // NaN / non-finite / too-few-finite-candidate rows are deterministically poisoned + degenerate status.
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        const float inf_v = std::numeric_limits<float>::infinity();
        int32_t bad_ids[2] = {7, 7};
        float bad_w[2] = {9.0f, 9.0f};
        st = kRouterStatusOk;
        float lg_nan[3] = {1.0f, nan_v, 2.0f};
        ok = pas_route_topk(lg_nan, 3, 2, RouterScore::Sigmoid, true, 1.0f, 0.0f, wk, bad_ids, bad_w, nullptr, 0, &st);
        check(!ok && st == kRouterStatusDegenerate && bad_ids[0] == -1 && bad_ids[1] == -1 && bad_w[0] == 0.0f &&
                  bad_w[1] == 0.0f,
              "route NaN logit poisons row and sets degenerate status");
        float lg_inf[3] = {1.0f, inf_v, 2.0f};
        ok = pas_route_topk(lg_inf, 3, 2, RouterScore::Sigmoid, true, 1.0f, 0.0f, wk, bad_ids, bad_w, nullptr, 0, &st);
        check(!ok && st == kRouterStatusDegenerate && bad_ids[0] == -1 && bad_w[1] == 0.0f,
              "route inf logit poisons row");
        float lg_none[3] = {-inf_v, -inf_v, -inf_v};
        ok = pas_route_topk(lg_none, 3, 1, RouterScore::Sigmoid, true, 1.0f, 0.0f, wk, bad_ids, bad_w, nullptr, 0, &st);
        check(!ok && st == kRouterStatusDegenerate && bad_ids[0] == -1 && bad_w[0] == 0.0f,
              "route all -inf logits poisons row (no finite candidates)");
        float lg_short[3] = {1.0f, -inf_v, -inf_v};
        ok = pas_route_topk(lg_short, 3, 2, RouterScore::Sigmoid, true, 1.0f, 0.0f, wk, bad_ids, bad_w, nullptr, 0, &st);
        check(!ok && st == kRouterStatusDegenerate && bad_ids[0] == -1 && bad_ids[1] == -1,
              "route fewer than top_k finite candidates poisons row");
        float lg_ok[3] = {0.1f, 0.2f, 0.3f};
        float bias_nan[3] = {0.0f, nan_v, 0.0f};
        ok = pas_route_topk(lg_ok, 3, 1, RouterScore::Sigmoid, true, 1.0f, 0.0f, wk, bad_ids, bad_w, bias_nan,
                    kRouteBiasSelectionOnly, &st);
        check(!ok && st == kRouterStatusDegenerate && bad_ids[0] == -1 && bad_w[0] == 0.0f,
              "route NaN selection bias poisons selection-only row");
        int32_t all_ids[3];
        float all_w[3];
        float lg_all[3] = {-3.0f, -1.0f, -2.0f};
        ok = pas_route_topk(lg_all, 3, 3, RouterScore::Softmax, true, 1.0f, 0.0f, wk, all_ids, all_w, nullptr, 0, &st);
        check(ok && st == kRouterStatusOk && all_ids[0] == 1 && all_ids[1] == 2 && all_ids[2] == 0,
              "route top_k==n_expert selects distinct ids");

        // Expert default stride helper (make_expert_dev uses this when expert_stride <= 0): rows * row_bytes.
        check(pas_expert_default_stride(34, 4) == 136 && pas_expert_default_stride(136, 2) == 272 && pas_expert_default_stride(0, 4) == 0 &&
                  pas_expert_default_stride(34, 0) == 0,
              "expert default stride is rows * row_bytes");
    }
    // Zero/underflow weight sum with normalize is degenerate; normalize=false defines zero weights as Ok.
    {
        const float lg_zero[3] = {-1000.0f, -1001.0f, -1002.0f};
        float work_z[3];
        int32_t ids_z[2] = {9, 9};
        float w_z[2] = {9.0f, 9.0f};
        uint32_t st_z = kRouterStatusOk;
        bool ok_z = basalt::backend::arch::pascal::pas_route_topk(lg_zero, 3, 2, RouterScore::Sigmoid, true, 1.0f, 0.0f, work_z, ids_z,
                                           w_z, nullptr, 0, &st_z);
        check(!ok_z && st_z == kRouterStatusDegenerate && ids_z[0] == -1 && ids_z[1] == -1 && w_z[0] == 0.0f &&
                  w_z[1] == 0.0f,
              "route normalize zero-sum underflow weights are degenerate and poisoned");
        st_z = kRouterStatusDegenerate;
        ok_z = basalt::backend::arch::pascal::pas_route_topk(lg_zero, 3, 2, RouterScore::Sigmoid, false, 2.5f, 0.0f, work_z, ids_z, w_z,
                                      nullptr, 0, &st_z);
        check(ok_z && st_z == kRouterStatusOk && ids_z[0] == 0 && ids_z[1] == 1 && w_z[0] == 0.0f &&
                  w_z[1] == 0.0f,
              "route normalize=false zero weights remain defined Ok row");
        const float lg_pos[3] = {0.0f, 0.5f, 1.0f};
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        st_z = kRouterStatusOk;
        ok_z = basalt::backend::arch::pascal::pas_route_topk(lg_pos, 3, 1, RouterScore::Sigmoid, false, nan_v, 0.0f, work_z, ids_z, w_z,
                                      nullptr, 0, &st_z);
        check(!ok_z && st_z == kRouterStatusDegenerate && ids_z[0] == -1 && w_z[0] == 0.0f,
              "route non-finite routed_scale output weight is degenerate");
    }
    // Router status propagation helpers: host scan/Result and null-status scratch binding.
    {
        const uint32_t good[3] = {kRouterStatusOk, kRouterStatusOk, kRouterStatusOk};
        const uint32_t mixed[4] = {kRouterStatusOk, kRouterStatusDegenerate, kRouterStatusOk, kRouterStatusDegenerate};
        int first = 99;
        check(basalt::backend::arch::pascal::pas_router_status_bad_rows(good, 3, &first) == 0 && first == -1,
              "status scan all-Ok rows");
        check(basalt::backend::arch::pascal::pas_router_status_bad_rows(mixed, 4, &first) == 2 && first == 1,
              "status scan counts degenerate rows and first index");
        Result sr_ok = basalt::backend::arch::pascal::pas_router_status_result(good, 3, "test router");
        check(sr_ok.ok(), "status result Ok for all-Ok rows");
        Result sr_bad = basalt::backend::arch::pascal::pas_router_status_result(mixed, 4, "test router");
        check(sr_bad.status == Status::Error && sr_bad.message.find("test router") != std::string::npos &&
                  sr_bad.message.find("2 of 4") != std::string::npos &&
                  sr_bad.message.find("first row 1") != std::string::npos &&
                  sr_bad.message.find("degenerate") != std::string::npos,
              "status result propagates clear degenerate error with row count/index");
        uint8_t fake_scratch[512] = {};
        RouterOut bound_out;
        bound_out.status = nullptr;
        uint32_t* bound = basalt::backend::arch::pascal::pas_router_status_bind(bound_out, fake_scratch, 256, 2);
        check(bound != nullptr && bound_out.status == bound &&
                  bound == reinterpret_cast<uint32_t*>(fake_scratch + 256),
              "null RouterOut.status binds into scratch status region and persists in RouterOut");
        uint32_t* given = reinterpret_cast<uint32_t*>(fake_scratch + 64);
        RouterOut keep_out;
        keep_out.status = given;
        check(basalt::backend::arch::pascal::pas_router_status_bind(keep_out, fake_scratch, 256, 2) == given && keep_out.status == given,
              "caller-supplied RouterOut.status buffer is preserved");
        check(basalt::backend::arch::pascal::pas_router_status_bytes(2) == 8 && basalt::backend::arch::pascal::pas_router_status_bytes(0) == 0,
              "router status byte extent");
    }

    // rope helper: rot_dim=4, theta=10000 -> pair0 angle = pos, pair1 freq = 10000^(-0.5)=0.01
    {
        RopeDesc rope;
        rope.rot_dim = 4;
        rope.theta = 10000.0f;
        float c0, s0, c1, s1;
        pas_rope_cos_sin(rope, 0, 4, 1.0f, c0, s0);
        check(near(c0, std::cos(1.0f), 1e-5f) && near(s0, std::sin(1.0f), 1e-5f), "rope pair0 angle");
        pas_rope_cos_sin(rope, 1, 4, 1.0f, c1, s1);
        check(near(c1, std::cos(0.01f), 1e-5f) && near(s1, std::sin(0.01f), 1e-5f), "rope pair1 freq");
        rope.scaling = RopeDesc::Scaling::Linear;
        rope.scale = 2.0f;
        pas_rope_cos_sin(rope, 0, 4, 4.0f, c0, s0);
        check(near(c0, std::cos(2.0f), 1e-5f), "rope linear scale pos/scale");
    }
    check(std::fabs(pas_activation(ActivationKind::SwiGLU, 1.0f, 2.0f, 0.0f) - 2.0f / (1.0f + std::exp(-1.0f))) <
              1e-5f,
          "SwiGLU activation");
    check(near(pas_activation(ActivationKind::SwiGLU, 100.0f, 5.0f, 2.0f),
               std::min(100.0f, 2.0f) * 0.0f + (2.0f / (1.0f + std::exp(-2.0f))) * 2.0f),
          "SwiGLU clamp caps gate and clamps up");
}

void test_cpu_expert() {
    DeviceCaps caps = caps_for(cuda::CudaArch::Sm61);
    std::unique_ptr<Device> dev;
    if (!create_device(make_backend(), caps, dev).ok()) {
        check(false, "device for cpu expert test");
        return;
    }
    CpuBridge bridge;
    Result r = CpuBridge::open(*dev, bridge);
    check(r.ok() && bridge.available(), "CpuBridge opens on Pascal backend");

    // Tiny F32 experts: n_embd=2, n_ff=2, n_expert=2, top_k=1.
    // Expert 0 gate_up rows: [1,0], [0,1], [1,1], [2,0]; down rows: [1,0], [0,1].
    const int n_embd = 2, n_ff = 2, n_expert = 2;
    float gate_up[n_expert * 4 * 2] = {};
    float down[n_expert * 2 * 2] = {};
    // expert 0 (gate rows then up rows)
    gate_up[0 * 8 + 0 * 2 + 0] = 1.0f;
    gate_up[0 * 8 + 1 * 2 + 1] = 1.0f;
    gate_up[0 * 8 + 2 * 2 + 0] = 1.0f;
    gate_up[0 * 8 + 2 * 2 + 1] = 1.0f;
    gate_up[0 * 8 + 3 * 2 + 1] = 2.0f;
    down[0 * 4 + 0 * 2 + 0] = 1.0f;
    down[0 * 4 + 1 * 2 + 1] = 1.0f;
    // expert 1: zero weights (output 0)

    CpuExpertPlan plan;
    plan.n_embd = n_embd;
    plan.n_ff = n_ff;
    plan.n_expert = n_expert;
    plan.gate_up_fmt = QuantFormat::F32;
    plan.down_fmt = QuantFormat::F32;
    plan.gate_up_weights = gate_up;
    plan.down_weights = down;
    plan.gate_up_expert_stride = 4 * 2 * sizeof(float);
    plan.down_expert_stride = 2 * 2 * sizeof(float);

    float x[2 * 2] = {1.0f, 0.0f, 0.0f, 1.0f};
    float out[2 * 2] = {9.0f, 9.0f, 9.0f, 9.0f};
    int32_t ids[2] = {0, 0};
    float weights[2] = {0.5f, 1.0f};
    CpuExpertArgs args;
    args.plan = &plan;
    args.x = x;
    args.out = out;
    args.rows = 2;
    args.ids = ids;
    args.weights = weights;
    args.top_k = 1;
    args.n_threads = 1;
    Result dr = bridge.decode(args);
    check(dr.ok(), "cpu expert decode ok");
    const float silu1 = 1.0f / (1.0f + std::exp(-1.0f));
    // row0: gate = [1*1, 0] -> [1,0]; up = [1,1] (row2 [1,1] dot [1,0]=1, row3 [2,0] dot=2) wait up rows:
    // up row f=0 is gate_up row 2 ([1,1]) -> dot x=[1,0] => 1; up row f=1 is row3 ([2,0]) -> 2.
    // ff0 = silu(1)*1; ff1 = silu(0)*2 = 0. down row0 -> ff0; row1 -> ff1 = 0.
    check(near(out[0], 0.5f * silu1, 1e-5f) && near(out[1], 0.0f, 1e-5f), "cpu expert row0 output");
    // row1 x=[0,1]: gate [0,1], up [1,2] -> ff0=silu(0)*1=0, ff1=silu(1)*2 -> down0=0, down1=ff1.
    check(near(out[2], 0.0f, 1e-5f) && near(out[3], 2.0f * silu1, 1e-5f), "cpu expert row1 output");

    // prompt path identical, and expert range filter (expert_count=1 excluding expert 0? start=1 skips expert 0)
    float out2[4] = {};
    CpuExpertArgs args2 = args;
    args2.out = out2;
    args2.expert_start = 1;
    args2.expert_count = 1;
    check(bridge.prompt(args2).ok(), "cpu expert prompt ok");
    check(near(out2[0], 0.0f) && near(out2[1], 0.0f) && near(out2[2], 0.0f) && near(out2[3], 0.0f),
          "cpu expert range filter skips out-of-range expert");

    // CPU expert activation flags: CpuExpertPlan.flags bits 0..2 = ActivationKind (1 = GELU here).
    {
        CpuExpertPlan gp = plan;
        gp.flags = static_cast<uint32_t>(ActivationKind::GELU);
        float gout[2 * 2] = {};
        CpuExpertArgs ga = args;
        ga.plan = &gp;
        ga.out = gout;
        ga.rows = 1;
        ga.n_threads = 1;
        Result gr = bridge.decode(ga);
        check(gr.ok(), "cpu expert GELU flag decode ok");
        const float gelu1 = 0.5f * 1.0f * (1.0f + std::erff(1.0f / std::sqrt(2.0f)));
        // row0: gate=[1,0], up=[1,2] -> ff0=gelu(1)*1, ff1=gelu(0)*2=0; out0=0.5*ff0.
        check(near(gout[0], 0.5f * gelu1, 1e-5f) && near(gout[1], 0.0f, 1e-5f),
              "cpu expert GELU activation uses flags");
        CpuExpertPlan badp = plan;
        badp.flags = 6;  // out of ActivationKind range
        CpuExpertArgs ba = args;
        ba.plan = &badp;
        check(bridge.decode(ba).status == Status::Refused, "cpu expert invalid activation flag refused");
    }

    // Q8_0 cpu expert decode path: one block per row with d=1.0 and codes 1/-1 etc. Build simple 1x? Need n_embd
    // multiple of 32 for Q8_0; use n_embd=32, n_ff=1, one expert, all weight rows [1,0,...] (Q8_0 block d=1, q[0]=1).
    {
        const int E = 32;
        const int F = 1;
        uint8_t gu_q8[(2 * F) * 34] = {};
        uint8_t dn_q8[E * 34] = {};
        for (int r = 0; r < 2 * F; ++r) {
            put16(gu_q8 + r * 34, f16_bits(1.0f));
            gu_q8[r * 34 + 2] = 1;
        }
        for (int r = 0; r < E; ++r) {
            put16(dn_q8 + r * 34, f16_bits(1.0f));
            dn_q8[r * 34 + 2] = 1;  // down row r picks ff[0]
        }
        CpuExpertPlan qp;
        qp.n_embd = E;
        qp.n_ff = F;
        qp.n_expert = 1;
        qp.gate_up_fmt = QuantFormat::Q8_0;
        qp.down_fmt = QuantFormat::Q8_0;
        qp.gate_up_weights = gu_q8;
        qp.down_weights = dn_q8;
        qp.gate_up_expert_stride = 2 * 34;
        qp.down_expert_stride = E * 34;
        float qx[E] = {};
        qx[0] = 2.0f;  // dot row0 [1,0..] = 2 -> gate=2, up=2 -> silu(2)*2
        float qout[E] = {};
        int32_t qid[1] = {0};
        float qw[1] = {1.0f};
        CpuExpertArgs qa;
        qa.plan = &qp;
        qa.x = qx;
        qa.out = qout;
        qa.rows = 1;
        qa.ids = qid;
        qa.weights = qw;
        qa.top_k = 1;
        qa.n_threads = 1;
        check(bridge.decode(qa).ok(), "cpu expert Q8_0 decode ok");
        const float want = (2.0f / (1.0f + std::exp(-2.0f))) * 2.0f;  // silu(2)*2
        check(near(qout[0], want, 1e-5f), "cpu expert Q8_0 output value");
    }
}

// ---- ungated ReLU2 experts/shared expert, selection-only router scale, and ExpertTier/CPU spill host tests --------
void test_ungated_relu2_and_tier() {
    check(basalt::backend::arch::pascal::pas_activation_ungated(ActivationKind::ReLU2, 3.0f, 0.0f) == 9.0f,
          "ungated ReLU2(3)=9");
    check(basalt::backend::arch::pascal::pas_activation_ungated(ActivationKind::ReLU2, -2.0f, 0.0f) == 0.0f,
          "ungated ReLU2(-2)=0");
    check(basalt::backend::arch::pascal::pas_activation_ungated(ActivationKind::ReLU2, 5.0f, 2.0f) == 4.0f,
          "ungated ReLU2 clamp applies to up");
    check(near(basalt::backend::arch::pascal::pas_activation_ungated(ActivationKind::Identity, 1.5f, 0.0f), 1.5f),
          "ungated Identity");
    check(basalt::backend::arch::pascal::pas_activation_ungated_supported(ActivationKind::ReLU2) &&
              basalt::backend::arch::pascal::pas_activation_ungated_supported(ActivationKind::GELU) &&
              basalt::backend::arch::pascal::pas_activation_ungated_supported(ActivationKind::Identity) &&
              !basalt::backend::arch::pascal::pas_activation_ungated_supported(ActivationKind::SwiGLU),
          "ungated activation support set");
    check(near(basalt::backend::arch::pascal::pas_activation(ActivationKind::ReLU2, 2.0f, 3.0f, 0.0f), 12.0f),
          "gated ReLU2 relu(G)^2*up unchanged");

    // Selection-only bias with sigmoid gate + normalize=false + routed_scale (Python-derived values).
    {
        float lg[4] = {0.1f, -0.2f, 0.4f, 0.0f};
        float bi[4] = {0.05f, 0.5f, -0.1f, 0.2f};
        float work[4];
        int32_t ids[2];
        float w[2];
        uint32_t st = kRouterStatusDegenerate;
        bool ok = basalt::backend::arch::pascal::pas_route_topk(lg, 4, 2, RouterScore::Sigmoid, false, 2.5f, 0.0f, work, ids, w, bi,
                                         kRouteBiasSelectionOnly, &st);
        check(ok && st == kRouterStatusOk && ids[0] == 1 && ids[1] == 3,
              "selection-only sigmoid normalize=false ids");
        check(near(w[0], 1.1254150067f, 1e-5f) && near(w[1], 1.25f, 1e-5f),
              "selection-only sigmoid normalize=false weights scale only (unbiased)");
    }

    DeviceCaps caps = caps_for(cuda::CudaArch::Sm61);
    std::unique_ptr<Device> dev;
    Result dr = create_device(basalt::backend::arch::pascal::make_backend(), caps, dev);
    check(dr.ok() && dev != nullptr, "device for ungated/mamba/tier host tests");
    if (dev == nullptr) return;

    // Gated MoE baseline helper views.
    auto make_moe = [&](bool ungated) {
        MoePlan m;
        m.n_embd = 4;
        m.n_ff = 4;
        m.n_expert = 2;
        m.top_k = 1;
        m.router.n_embd = 4;
        m.router.n_expert = 2;
        m.router.top_k = 1;
        m.router.router = fake_weight(2, 4);
        m.router.ops = &dev->ops().router;
        m.experts.n_embd = 4;
        m.experts.n_ff = 4;
        m.experts.n_expert = 2;
        m.experts.top_k = 1;
        if (ungated) {
            m.experts.up = DummyView::make(4, 4, QuantFormat::F32);
            m.experts.gated = false;
            m.gated = false;
            m.act = ActivationKind::ReLU2;
        } else {
            m.experts.gate_up = DummyView::make(8, 4, QuantFormat::F32);
            m.experts.gate_up_fmt = QuantFormat::F32;
            m.experts.gate_up_expert_stride = 8 * 16;
        }
        m.experts.down = DummyView::make(4, 4, QuantFormat::F32);
        m.experts.down_fmt = QuantFormat::F32;
        m.experts.down_expert_stride = 4 * 16;
        m.experts.flags = basalt::backend::arch::pascal::kExpertLayerFlagDeviceResident;
        m.ops = &dev->ops().moe;
        return m;
    };

    // Ungated routed experts + ungated shared expert (ReLU2) prepare path.
    {
        MoePlan m = make_moe(true);
        m.has_shared = true;
        m.shared.gated = false;
        m.shared.act = ActivationKind::ReLU2;
        m.shared.up = fake_weight(8, 4);
        m.shared.down = fake_weight(4, 8);
        StagePlan sp;
        sp.moe = &m;
        Result r = prepare_stage_plan(*dev, sp, CapturePolicy{}, Stream{});
        check(r.ok(), "ungated MoE + ungated ReLU2 shared expert prepare ok");
        check(!m.gated && !m.experts.gated && !m.shared.gated && m.act == ActivationKind::ReLU2 &&
                  m.shared.gate.data == nullptr,
              "ungated flags synchronized");
        check((m.backend_tag & basalt::backend::arch::pascal::kMoePlanPrepared) != 0, "ungated moe prepared tag");
    }
    // MoePlan.gated=false alone selects ungated; relu2 legacy flag selects ReLU2 when act default.
    {
        MoePlan m = make_moe(true);
        m.experts.gated = true;  // left at default true, only MoePlan.gated=false
        m.gated = false;
        m.act = ActivationKind::SwiGLU;
        m.relu2 = true;
        StagePlan sp;
        sp.moe = &m;
        Result r = prepare_stage_plan(*dev, sp, CapturePolicy{}, Stream{});
        check(r.ok() && m.act == ActivationKind::ReLU2 && !m.gated && !m.experts.gated,
              "MoePlan.gated=false + relu2 flag selects ungated ReLU2");
    }
    // Inferred ungated (all gated flags left default true): gate blobs absent + up/down + ungated activation.
    {
        MoePlan m = make_moe(true);
        m.gated = true;
        m.experts.gated = true;
        m.act = ActivationKind::ReLU2;
        StagePlan sp;
        sp.moe = &m;
        check(prepare_stage_plan(*dev, sp, CapturePolicy{}, Stream{}).ok() && !m.gated && !m.experts.gated,
              "ungated inferred when gate blobs absent and activation is ReLU2");
    }
    // Mixed-type layouts: gated fused with different down format; ungated up F32 + down Q8_0.
    {
        MoePlan g = make_moe(false);
        g.experts.down = DummyView::make(4, 4, QuantFormat::Q8_0);
        g.experts.down_fmt = QuantFormat::Q8_0;
        g.has_shared = true;
        g.shared.gated = false;
        g.shared.act = ActivationKind::ReLU2;
        g.shared.up = fake_weight(8, 4);
        g.shared.down = fake_weight(4, 8, QuantFormat::Q8_0);
        StagePlan sp;
        sp.moe = &g;
        check(prepare_stage_plan(*dev, sp, CapturePolicy{}, Stream{}).ok(),
              "gated F32 gate_up + Q8_0 down + ungated mixed-format shared prepare");
        MoePlan u = make_moe(true);
        u.experts.up = DummyView::make(4, 4, QuantFormat::Q8_0);
        u.experts.down = DummyView::make(4, 4, QuantFormat::F32);
        StagePlan spu;
        spu.moe = &u;
        check(prepare_stage_plan(*dev, spu, CapturePolicy{}, Stream{}).ok(),
              "ungated mixed-type up Q8_0 + down F32 prepare");
    }
    // Refusals: ungated with gate blob, ungated SwiGLU, ungated missing up, ungated shared with gate/SwiGLU.
    {
        MoePlan m = make_moe(true);
        m.experts.gate = DummyView::make(4, 4, QuantFormat::F32);
        StagePlan sp;
        sp.moe = &m;
        Result r = prepare_stage_plan(*dev, sp, CapturePolicy{}, Stream{});
        check(!r.ok() && r.message.find("ungated") != std::string::npos, "ungated with gate refused");
        MoePlan s = make_moe(true);
        s.act = ActivationKind::SwiGLU;
        s.gated = false;
        s.experts.gated = false;
        StagePlan sps;
        sps.moe = &s;
        Result rs = prepare_stage_plan(*dev, sps, CapturePolicy{}, Stream{});
        check(rs.status == Status::Refused, "ungated SwiGLU refused");
        MoePlan u = make_moe(true);
        u.experts.up = WeightView{};
        StagePlan spu;
        spu.moe = &u;
        check(!prepare_stage_plan(*dev, spu, CapturePolicy{}, Stream{}).ok(), "ungated missing up refused");
        MoePlan sh = make_moe(false);
        sh.has_shared = true;
        sh.shared.gated = false;
        sh.shared.act = ActivationKind::ReLU2;
        sh.shared.gate = fake_weight(8, 4);
        sh.shared.up = fake_weight(8, 4);
        sh.shared.down = fake_weight(4, 8);
        StagePlan spsh;
        spsh.moe = &sh;
        check(!prepare_stage_plan(*dev, spsh, CapturePolicy{}, Stream{}).ok(),
              "ungated shared expert with gate refused");
        sh.shared.gate = WeightPlan{};
        sh.shared.act = ActivationKind::SwiGLU;
        check(!prepare_stage_plan(*dev, spsh, CapturePolicy{}, Stream{}).ok(),
              "ungated shared SwiGLU refused");
    }
    // Ungated FfnPlan (dense MLP role): prepare accepts up+down ReLU2, refuses default SwiGLU without gate.
    {
        FfnPlan f;
        f.n_embd = 4;
        f.n_ff = 4;
        f.up = fake_weight(4, 4);
        f.down = fake_weight(4, 4);
        f.act = ActivationKind::ReLU2;
        f.ops = &dev->ops().ffn;
        StagePlan sp;
        sp.ffn = &f;
        Result r = prepare_stage_plan(*dev, sp, CapturePolicy{}, Stream{});
        check(r.ok() && f.backend_tag == 2, "ungated FfnPlan ReLU2 prepare ok");
        FfnPlan bad = f;
        bad.act = ActivationKind::SwiGLU;
        bad.backend_tag = 0;
        StagePlan spb;
        spb.ffn = &bad;
        check(!prepare_stage_plan(*dev, spb, CapturePolicy{}, Stream{}).ok(),
              "FfnPlan missing gate with SwiGLU refused");
    }

    // Host-backed experts: prepare must not upload/require device residency, and release must leave host pointers.
    auto host_view = [](int64_t rows, int64_t cols) {
        static float host_blob[1024];
        WeightView v;
        v.data = host_blob;
        v.fmt = QuantFormat::F32;
        v.rows = rows;
        v.cols = cols;
        v.row_bytes = basalt::backend::arch::pascal::pas_format_row_bytes(QuantFormat::F32, cols);
        return v;
    };
    {
        MoePlan hm = make_moe(true);
        hm.experts.up = host_view(4, 4);
        hm.experts.down = host_view(4, 4);
        hm.experts.flags = kExpertLayerFlagHostBacked;
        StagePlan sp;
        sp.moe = &hm;
        Result r = prepare_stage_plan(*dev, sp, CapturePolicy{}, Stream{});
        check(r.ok(), "host-backed ungated MoE prepare ok without CUDA upload");
        check((hm.backend_tag & basalt::backend::arch::pascal::kMoePlanPrepared) != 0 &&
                  (hm.backend_tag & basalt::backend::arch::pascal::kMoePlanHostBacked) != 0,
              "host-backed plan marked prepared+host-backed");
        check((hm.experts.flags & basalt::backend::arch::pascal::kExpertLayerFlagDeviceResident) == 0,
              "host-backed plan not marked device-resident");
        check(hm.experts.up.data == host_view(4, 4).data && hm.experts.down.data == host_view(4, 4).data,
              "host-backed expert pointers preserved");
    }
    // Plan-level ExpertTier hooks with run_missed skip upload; prepare_layer/run_missed callbacks wired.
    {
        static bool prep_called = false;
        static bool miss_called = false;
        ExpertTierHooks hooks;
        hooks.prepare_layer = [](void*, const ExpertLayerView&, Stream) -> Result {
            prep_called = true;
            return {};
        };
        hooks.run_missed = [](void*, const ExpertLayerView&, const float*, float*, int, const int32_t*, const float*,
                              int, Stream) -> Result {
            miss_called = true;
            return {};
        };
        MoePlan tm = make_moe(false);
        tm.experts.gate_up = host_view(8, 4);
        tm.experts.down = host_view(4, 4);
        tm.experts.flags = 0;
        tm.tier = &hooks;
        StagePlan sp;
        sp.moe = &tm;
        Result r = prepare_stage_plan(*dev, sp, CapturePolicy{}, Stream{});
        check(r.ok() && (tm.backend_tag & basalt::backend::arch::pascal::kMoePlanHostBacked) != 0 &&
                  (tm.experts.flags & basalt::backend::arch::pascal::kExpertLayerFlagDeviceResident) == 0,
              "plan-level tier run_missed skips expert upload");
        check(!prep_called && !miss_called, "tier hooks are only called at MoE run time, not prepare");
    }
    // Gated split host-backed layout (gate + up + down in host memory).
    {
        MoePlan hm = make_moe(false);
        hm.experts.gate_up = WeightView{};
        hm.experts.gate = host_view(4, 4);
        hm.experts.up = host_view(4, 4);
        hm.experts.down = host_view(4, 4);
        hm.experts.gated = true;
        hm.experts.flags = kExpertLayerFlagHostBacked;
        StagePlan sp;
        sp.moe = &hm;
        check(prepare_stage_plan(*dev, sp, CapturePolicy{}, Stream{}).ok(),
              "gated split host-backed MoE prepare ok");
    }

    // Mixed per-expert type tables: uniform accepted for host-backed, non-uniform refused clearly.
    {
        static const uint32_t uniform_types[2] = {20, 20};
        static const uint32_t mixed_types[2] = {20, 8};
        MoePlan hm = make_moe(true);
        hm.experts.up = host_view(4, 4);
        hm.experts.down = host_view(4, 4);
        hm.experts.flags = kExpertLayerFlagHostBacked;
        hm.experts.per_expert_gate_up_type = uniform_types;
        hm.experts.per_expert_down_type = uniform_types;
        StagePlan sp;
        sp.moe = &hm;
        check(prepare_stage_plan(*dev, sp, CapturePolicy{}, Stream{}).ok(),
              "host-backed uniform per-expert type tables accepted");
        MoePlan hm2 = hm;
        hm2.backend_tag = 0;
        hm2.experts.per_expert_down_type = mixed_types;
        StagePlan sp2;
        sp2.moe = &hm2;
        Result mr = prepare_stage_plan(*dev, sp2, CapturePolicy{}, Stream{});
        check(!mr.ok() && mr.message.find("mixed quant type") != std::string::npos,
              "non-uniform per-expert type tables refused clearly");
    }

    // Expert I8/F8_E4M3 scale guard: null scales require explicit unit-scale flag; separate scales are refused.
    {
        const uint32_t dev_res = basalt::backend::arch::pascal::kExpertLayerFlagDeviceResident;
        const uint32_t unit_scale = basalt::backend::arch::pascal::kWeightFlagUnitScale;
        // Gated fused path: F8_E4M3 gate_up + I8 down, device-resident dummy views.
        MoePlan g = make_moe(false);
        g.experts.gate_up = DummyView::make(8, 4, QuantFormat::F8_E4M3);
        g.experts.gate_up_fmt = QuantFormat::F8_E4M3;
        g.experts.down = DummyView::make(4, 4, QuantFormat::I8);
        g.experts.down_fmt = QuantFormat::I8;
        g.experts.flags = dev_res;
        StagePlan sp;
        sp.moe = &g;
        Result r = prepare_stage_plan(*dev, sp, CapturePolicy{}, Stream{});
        check(r.status == Status::Refused && r.message.find("requires per-row scales") != std::string::npos &&
                  r.message.find("kWeightFlagUnitScale") != std::string::npos,
              "gated fused F8/I8 experts null scales refused without unit flag");
        g.backend_tag = 0;
        g.experts.gate_up.flags |= unit_scale;
        g.experts.down.flags |= unit_scale;
        r = prepare_stage_plan(*dev, sp, CapturePolicy{}, Stream{});
        check(r.ok(), "gated fused F8/I8 experts accepted with per-role kWeightFlagUnitScale");

        // Non-null per-expert scales are refused even when unit flag is set.
        static const float expert_scales[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        MoePlan gs = make_moe(false);
        gs.experts.gate_up = DummyView::make(8, 4, QuantFormat::I8);
        gs.experts.gate_up_fmt = QuantFormat::I8;
        gs.experts.gate_up.scales = expert_scales;
        gs.experts.gate_up.flags |= unit_scale;
        gs.experts.down = DummyView::make(4, 4, QuantFormat::F8_E4M3);
        gs.experts.down_fmt = QuantFormat::F8_E4M3;
        gs.experts.down.scales = expert_scales;
        gs.experts.down.flags |= unit_scale;
        gs.experts.flags = dev_res;
        StagePlan sps;
        sps.moe = &gs;
        r = prepare_stage_plan(*dev, sps, CapturePolicy{}, Stream{});
        check(r.status == Status::Refused && r.message.find("separate scales") != std::string::npos &&
                  r.message.find("per-expert scales") != std::string::npos,
              "gated fused I8/F8 expert separate scales refused");

        // Gated split path (gate + up + down).
        MoePlan sg = make_moe(false);
        sg.experts.gate_up = WeightView{};
        sg.experts.gate = DummyView::make(4, 4, QuantFormat::I8);
        sg.experts.up = DummyView::make(4, 4, QuantFormat::F8_E4M3);
        sg.experts.down = DummyView::make(4, 4, QuantFormat::F32);
        sg.experts.flags = dev_res;
        StagePlan spsg;
        spsg.moe = &sg;
        r = prepare_stage_plan(*dev, spsg, CapturePolicy{}, Stream{});
        check(r.status == Status::Refused && r.message.find("requires per-row scales") != std::string::npos,
              "gated split I8/F8 expert null scales refused without unit flag");
        sg.backend_tag = 0;
        sg.experts.gate.flags |= unit_scale;
        sg.experts.up.flags |= unit_scale;
        check(prepare_stage_plan(*dev, spsg, CapturePolicy{}, Stream{}).ok(),
              "gated split I8/F8 experts accepted with unit flags");

        // Ungated path (up + down), layer-level unit flag acceptance and separate-scale refusal.
        MoePlan u = make_moe(true);
        u.experts.up = DummyView::make(4, 4, QuantFormat::F8_E4M3);
        u.experts.down = DummyView::make(4, 4, QuantFormat::I8);
        u.experts.flags = dev_res;
        StagePlan spu;
        spu.moe = &u;
        r = prepare_stage_plan(*dev, spu, CapturePolicy{}, Stream{});
        check(r.status == Status::Refused && r.message.find("requires per-row scales") != std::string::npos,
              "ungated I8/F8 experts null scales refused without unit flag");
        u.backend_tag = 0;
        u.experts.flags = dev_res | unit_scale;
        check(prepare_stage_plan(*dev, spu, CapturePolicy{}, Stream{}).ok(),
              "ungated I8/F8 experts accepted with layer-level kWeightFlagUnitScale");
        MoePlan us = make_moe(true);
        us.experts.up = DummyView::make(4, 4, QuantFormat::I8);
        us.experts.up.scales = expert_scales;
        us.experts.up.flags |= unit_scale;
        us.experts.down = DummyView::make(4, 4, QuantFormat::I8);
        us.experts.down.scales = expert_scales;
        us.experts.down.flags |= unit_scale;
        us.experts.flags = dev_res;
        StagePlan spus;
        spus.moe = &us;
        r = prepare_stage_plan(*dev, spus, CapturePolicy{}, Stream{});
        check(r.status == Status::Refused && r.message.find("separate scales") != std::string::npos,
              "ungated I8/F8 expert separate scales refused");

        // ensure_expert_layer_device validates even the device-resident early-return path.
        MoePlan ens = make_moe(true);
        ens.experts.up = DummyView::make(4, 4, QuantFormat::I8);
        ens.experts.down = DummyView::make(4, 4, QuantFormat::I8);
        ens.experts.flags = dev_res;
        Result er = basalt::backend::arch::pascal::ensure_expert_layer_device(*dev, ens);
        check(er.status == Status::Refused && er.message.find("kWeightFlagUnitScale") != std::string::npos,
              "ensure_expert_layer_device refuses device-resident I8 experts without unit flag");
        MoePlan upl = make_moe(true);
        upl.experts.up = DummyView::make(4, 4, QuantFormat::I8);
        upl.experts.down = DummyView::make(4, 4, QuantFormat::I8);
        upl.experts.flags = 0;
        er = basalt::backend::arch::pascal::ensure_expert_layer_device(*dev, upl);
        check(er.status == Status::Refused && er.message.find("kWeightFlagUnitScale") != std::string::npos,
              "ensure_expert_layer_device refuses I8 experts on the upload path without unit flag");

        // Host-backed I8 expert: missing unit flag refused at prepare; explicit unit flags accepted (no upload).
        static float host_blob[1024];
        auto host_i8 = [&]() {
            WeightView v;
            v.data = host_blob;
            v.fmt = QuantFormat::I8;
            v.rows = 4;
            v.cols = 4;
            v.row_bytes = basalt::backend::arch::pascal::pas_format_row_bytes(QuantFormat::I8, 4);
            return v;
        };
        MoePlan hb = make_moe(true);
        hb.experts.up = host_i8();
        hb.experts.down = host_i8();
        hb.experts.flags = kExpertLayerFlagHostBacked;
        StagePlan sph;
        sph.moe = &hb;
        r = prepare_stage_plan(*dev, sph, CapturePolicy{}, Stream{});
        check(r.status == Status::Refused && r.message.find("kWeightFlagUnitScale") != std::string::npos,
              "host-backed I8 experts refused without unit flag");
        hb.backend_tag = 0;
        hb.experts.up.flags |= unit_scale;
        hb.experts.down.flags |= unit_scale;
        check(prepare_stage_plan(*dev, sph, CapturePolicy{}, Stream{}).ok(),
              "host-backed I8 experts accepted with explicit unit flags");

        // Runtime moe_run guard refuses before scratch/kernel launch.
        MoePlan rt = make_moe(true);
        rt.experts.up = DummyView::make(4, 4, QuantFormat::I8);
        rt.experts.down = DummyView::make(4, 4, QuantFormat::I8);
        rt.experts.flags = dev_res;
        static float rt_buf[8];
        MoeDecodeArgs da;
        da.x = rt_buf;
        da.out = rt_buf;
        da.rows = 1;
        Result rr = dev->ops().moe.decode(*dev, rt, da);
        check(rr.status == Status::Refused && rr.message.find("kWeightFlagUnitScale") != std::string::npos,
              "moe_run refuses I8 experts without unit flag before launch");

        // Kernel launcher guard (pre-launch): missing unit flag and separate scales both refused.
        basalt::backend::arch::pascal::ExpertMatLaunch em;
        em.data = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x2000));
        em.fmt = QuantFormat::I8;
        em.row_bytes = 4;
        em.expert_stride = 16;
        basalt::backend::arch::pascal::MoeExpertLaunchArgs la;
        la.n_embd = 4;
        la.n_ff = 4;
        la.n_expert = 2;
        la.top_k = 1;
        la.rows = 1;
        la.gated = false;
        la.act = ActivationKind::ReLU2;
        static int32_t ids_dummy[4] = {0, 0, 0, 0};
        static float w_dummy[4] = {1, 1, 1, 1};
        la.x = rt_buf;
        la.out = rt_buf;
        la.intermediate = rt_buf;
        la.ids = ids_dummy;
        la.weights = w_dummy;
        la.up = em;
        la.down = em;
        Result kr = basalt::backend::arch::pascal::launch_moe_experts(nullptr, la);
        check(kr.status == Status::Refused && kr.message.find("kWeightFlagUnitScale") != std::string::npos,
              "launch_moe_experts refuses ungated I8 experts without unit flag");
        la.up.unit_scale = true;
        la.down.unit_scale = true;
        la.up.scales = expert_scales;
        la.down.scales = expert_scales;
        kr = basalt::backend::arch::pascal::launch_moe_experts(nullptr, la);
        check(kr.status == Status::Refused && kr.message.find("separate scales") != std::string::npos,
              "launch_moe_experts refuses I8 experts with separate scales");
    }

    // CPU expert op: ungated ReLU2 up/down and gated split; refusals for invalid ungated layouts.
    CpuBridge bridge;
    check(CpuBridge::open(*dev, bridge).ok() && bridge.available(), "cpu bridge opens for ungated test");
    {
        const float up[4] = {1.0f, 2.0f, 0.0f, 1.0f};      // [n_ff=2][n_embd=2]
        const float down[4] = {1.0f, 0.0f, 1.0f, 1.0f};    // [n_embd=2][n_ff=2]
        const float gate[4] = {1.0f, 0.0f, 0.0f, 1.0f};
        float x[2] = {1.0f, 2.0f};
        float out[2] = {0.0f, 0.0f};
        int32_t ids[1] = {0};
        float weights[1] = {1.0f};
        CpuExpertPlan cp;
        cp.n_embd = 2;
        cp.n_ff = 2;
        cp.n_expert = 1;
        cp.gate_up_fmt = QuantFormat::F32;
        cp.down_fmt = QuantFormat::F32;
        cp.up_weights = up;
        cp.down_weights = down;
        cp.gated = false;
        cp.flags = static_cast<uint32_t>(ActivationKind::ReLU2);
        CpuExpertArgs ca;
        ca.plan = &cp;
        ca.x = x;
        ca.out = out;
        ca.rows = 1;
        ca.ids = ids;
        ca.weights = weights;
        ca.top_k = 1;
        ca.n_threads = 1;
        Result rr = bridge.decode(ca);
        check(rr.ok(), "cpu expert ungated ReLU2 decode ok");
        check(near(out[0], 25.0f, 1e-4f) && near(out[1], 29.0f, 1e-4f),
              "cpu expert ungated ReLU2 values (relu(up x)^2 down)");

        // Gated split (gate_weights + up_weights) ReLU2: h = relu(gate x)^2 * (up x)
        CpuExpertPlan gp = cp;
        gp.gated = true;
        gp.gate_weights = gate;
        gp.up_weights = up;
        out[0] = out[1] = 0.0f;
        ca.plan = &gp;
        check(bridge.decode(ca).ok(), "cpu expert gated split decode ok");
        check(near(out[0], 5.0f, 1e-4f) && near(out[1], 13.0f, 1e-4f),
              "cpu expert gated split ReLU2 values");

        // Refusals: ungated SwiGLU (flags=0), ungated with gate_up, ungated missing up.
        CpuExpertPlan bad = cp;
        bad.flags = 0;
        ca.plan = &bad;
        check(bridge.decode(ca).status == Status::Refused, "cpu expert ungated SwiGLU refused");
        bad = cp;
        bad.gate_up_weights = up;
        ca.plan = &bad;
        check(bridge.decode(ca).status == Status::Error, "cpu expert ungated with gate_up refused");
        bad = cp;
        bad.up_weights = nullptr;
        ca.plan = &bad;
        check(bridge.decode(ca).status == Status::Error, "cpu expert ungated missing up refused");
    }
}

void test_mamba_mixer() {
    DeviceCaps caps = caps_for(cuda::CudaArch::Sm61);
    std::unique_ptr<Device> dev;
    Result dr = create_device(basalt::backend::arch::pascal::make_backend(), caps, dev);
    check(dr.ok() && dev != nullptr, "device for mamba mixer test");
    if (dev == nullptr) return;

    auto dummy_f = []() { return reinterpret_cast<const float*>(static_cast<uintptr_t>(0x5000)); };
    auto make_mamba = [&]() {
        MixerPlan m;
        m.shape.kind = MixerKind::Mamba;
        m.shape.n_embd = 4;
        m.shape.n_head = 2;
        m.shape.head_dim = 2;
        m.shape.inner_size = 4;
        m.shape.group_count = 2;
        m.shape.state_size = 4;
        m.shape.conv_width = 4;
        m.shape.time_step_rank = 2;
        m.shape.gated = true;
        m.qkv = fake_weight(26, 4);
        m.conv = fake_weight(20, 4);
        m.out = fake_weight(4, 4);
        m.dt_bias = dummy_f();
        m.ssm_a = dummy_f();
        m.ssm_d = dummy_f();
        m.ssm_norm = dummy_f();
        m.conv_bias = dummy_f();
        m.norm_eps = 1e-5f;
        m.ops = &dev->ops().mixer;
        return m;
    };

    MixerPlan m = make_mamba();
    StagePlan sp;
    sp.mixer = &m;
    Result r = prepare_stage_plan(*dev, sp, CapturePolicy{}, Stream{});
    check(r.ok(), "Mamba-2 mixer prepare ok");
    check(m.state_bytes == ((3 * 20) + (2 * 2 * 4)) * 4, "Mamba state_bytes exact (304)");
    check(m.backend_tag == 20, "Mamba backend_tag conv_dim=20");
    check((m.flags & kMixerFlagNoDtClamp) != 0, "Mamba sets kMixerFlagNoDtClamp");
    check(mixer_scratch_bytes(m, 3) == 1024, "Mamba scratch bytes exact (1024 at rows=3)");
    check(mixer_scratch_bytes(m, 1) == 768, "Mamba scratch bytes exact (768 at rows=1)");

    // Cascade-3 geometry (n_embd 2688, H 64, P 64, inner 4096, G 8, N 128, K 4, dt width 64).
    {
        MixerPlan c;
        c.shape.kind = MixerKind::Mamba;
        c.shape.n_embd = 2688;
        c.shape.n_head = 64;
        c.shape.head_dim = 64;
        c.shape.inner_size = 4096;
        c.shape.group_count = 8;
        c.shape.state_size = 128;
        c.shape.conv_width = 4;
        c.shape.time_step_rank = 64;
        c.qkv = fake_weight(10304, 2688);
        c.conv = fake_weight(6144, 4);
        c.out = fake_weight(2688, 4096);
        c.dt_bias = dummy_f();
        c.ssm_a = dummy_f();
        c.ssm_d = dummy_f();
        c.ssm_norm = dummy_f();
        c.conv_bias = dummy_f();
        c.norm_eps = 1e-5f;
        c.ops = &dev->ops().mixer;
        StagePlan spc;
        spc.mixer = &c;
        Result cr = prepare_stage_plan(*dev, spc, CapturePolicy{RunMode::Captured, true}, Stream{});
        check(cr.ok(), "Mamba Cascade-3 shape prepare ok (in_proj 10304, conv 6144x4, out 2688x4096)");
        check(c.state_bytes == ((3 * 6144) + (64 * 64 * 128)) * 4, "Cascade-3 Mamba state_bytes = 2,170,880");
        check(c.backend_tag == 6144 && (c.flags & kMixerFlagNoDtClamp) != 0,
              "Cascade-3 Mamba conv_dim tag + no-dt-clamp flag");
        check(dev->ops().mixer.info.available && dev->ops().mixer.info.capturable,
              "mixer OpInfo available+capturable for capture metadata");
    }
    // Norm WeightPlan fallback (ssm_norm null, F32 flat [inner x 1]).
    {
        MixerPlan mn = make_mamba();
        mn.ssm_norm = nullptr;
        mn.norm = fake_weight(4, 1, QuantFormat::F32);
        StagePlan spn;
        spn.mixer = &mn;
        check(prepare_stage_plan(*dev, spn, CapturePolicy{}, Stream{}).ok(),
              "Mamba norm WeightPlan F32 fallback prepare ok");
    }
    // Refusals / validation (all before any kernel launch).
    {
        auto bad_check = [&](const char* what, void (*mut)(MixerPlan&)) {
            MixerPlan b = make_mamba();
            mut(b);
            StagePlan bs;
            bs.mixer = &b;
            check(!prepare_stage_plan(*dev, bs, CapturePolicy{}, Stream{}).ok(), what);
        };
        bad_check("Mamba time_step_rank != n_head refused", [](MixerPlan& b) { b.shape.time_step_rank = 1; });
        bad_check("Mamba group_count not dividing n_head refused", [](MixerPlan& b) { b.shape.group_count = 3; });
        bad_check("Mamba state_size > 256 refused", [](MixerPlan& b) { b.shape.state_size = 300; });
        bad_check("Mamba conv_width 0 refused", [](MixerPlan& b) { b.shape.conv_width = 0; });
        bad_check("Mamba conv_width > 8 refused", [](MixerPlan& b) { b.shape.conv_width = 9; });
        bad_check("Mamba norm_eps <= 0 refused", [](MixerPlan& b) { b.norm_eps = 0.0f; });
        bad_check("Mamba missing ssm_a refused", [](MixerPlan& b) { b.ssm_a = nullptr; });
        bad_check("Mamba unknown plan flags refused", [](MixerPlan& b) { b.flags = 1u << 10; });
        bad_check("Mamba wrong qkv rows refused", [](MixerPlan& b) { b.qkv = fake_weight(25, 4); });
        bad_check("Mamba missing norm refused", [](MixerPlan& b) { b.ssm_norm = nullptr; });
        MixerPlan lin;
        lin.shape.kind = MixerKind::LinearAttention;
        lin.shape.n_embd = 4;
        lin.shape.n_head = 2;
        lin.shape.head_dim = 2;
        lin.ops = &dev->ops().mixer;
        StagePlan spl;
        spl.mixer = &lin;
        Result lr = prepare_stage_plan(*dev, spl, CapturePolicy{}, Stream{});
        check(lr.status == Status::Refused &&
                  lr.message.find("only MixerKind::Gdn and MixerKind::Mamba") != std::string::npos,
              "unsupported mixer kind refused with updated message");
    }
    // Step/chunk dispatch reaches the Mamba argument builder (pre-launch refusal on missing scratch/state).
    {
        static float dummy_io[64];
        MixerArgs ma;
        ma.x = dummy_io;
        ma.out = dummy_io;
        ma.rows = 1;
        MixerPlan sm = make_mamba();
        StagePlan sps;
        sps.mixer = &sm;
        check(prepare_stage_plan(*dev, sps, CapturePolicy{}, Stream{}).ok(), "mamba plan for dispatch test");
        sm.state = reinterpret_cast<void*>(static_cast<uintptr_t>(0x6000));
        ma.scratch.data = nullptr;
        ma.scratch.bytes = 0;
        Result sr = dev->ops().mixer.step(*dev, sm, ma);
        check(!sr.ok() && sr.message.find("scratch too small (need 768") != std::string::npos,
              "mamba step dispatch hits Mamba scratch check before launch");
        ma.scratch.data = dummy_io;
        ma.scratch.bytes = 4096;
        sm.state = nullptr;
        sm.state_bytes = 0;  // prepare set 304; zero -> build sees p.state null and state_bytes 0 < need
        Result st = dev->ops().mixer.chunk(*dev, sm, ma);
        check(st.status == Status::Refused && st.message.find("state buffer missing or smaller than 304") !=
                                                   std::string::npos,
              "mamba chunk dispatch refuses missing state");
    }
    // dt clamp regression: softplus(-10) ~4.54e-5 must not be clamped to 0.001; tiny steps preserved.
    {
        const float dt = basalt::backend::arch::pascal::pas_mamba2_dt(-10.0f, 0.0f);
        check(dt > 0.0f && dt < 0.001f && near(dt, mamba_test::kExpectedDtHead0Row0, 1e-7f),
              "mamba dt softplus(-10) not clamped (4.54e-5)");
        const float dt_tiny = basalt::backend::arch::pascal::pas_mamba2_dt(-20.0f, 0.0f);
        check(dt_tiny > 0.0f && dt_tiny < 1e-6f && dt_tiny < dt,
              "mamba dt softplus(-20) ~2e-9 preserved (no time_step_min clamp)");
        const float dt_bias = basalt::backend::arch::pascal::pas_mamba2_dt(-10.0f, 0.25f);
        check(near(dt_bias, std::log1p(std::exp(-9.75f)), 1e-6f), "mamba dt adds dt_bias before softplus");
    }
    // Scalar host reference using the backend's dt/step helpers vs independently generated Python oracle.
    {
        auto res = mamba_test::reference_forward(basalt::backend::arch::pascal::pas_mamba2_dt, basalt::backend::arch::pascal::pas_mamba2_step);
        float max_out = 0.0f, max_y = 0.0f, max_hist = 0.0f, max_state = 0.0f;
        for (int i = 0; i < mamba_test::kRows * mamba_test::kEmbd; ++i)
            max_out = std::fmax(max_out, std::fabs(res.out[i] - mamba_test::kFixtureExpectedOut[i]));
        for (int i = 0; i < mamba_test::kRows * mamba_test::kInner; ++i)
            max_y = std::fmax(max_y, std::fabs(res.y[i] - mamba_test::kFixtureExpectedY[i]));
        for (int i = 0; i < (mamba_test::kConvWidth - 1) * mamba_test::kConvDim; ++i)
            max_hist = std::fmax(max_hist, std::fabs(res.hist[i] - mamba_test::kFixtureExpectedHist[i]));
        for (int i = 0; i < mamba_test::kHeads * mamba_test::kHeadDim * mamba_test::kState; ++i)
            max_state = std::fmax(max_state, std::fabs(res.state[i] - mamba_test::kFixtureExpectedState[i]));
        check(max_out < 1e-3f, "mamba reference output matches Python oracle (conv+scan+gated norm+out)");
        check(max_y < 1e-3f, "mamba reference scan y matches Python oracle");
        check(max_hist < 1e-3f, "mamba reference conv history matches Python oracle");
        check(max_state < 1e-3f, "mamba reference scan state matches Python oracle");
    }
}
}  // namespace

int main() {
    test_backend_registration();
    test_runtime_gating();
    test_extension_registry();
    test_op_table_metadata();
    test_codec_queries_and_refusals();
    test_codec_profile_alignment();
    test_iq_scalar_repack_policy();
    test_prepare_stage_plan();
    test_scratch_helpers_and_early_refusals();
    test_quant_math();
    test_cpu_expert();
    test_ungated_relu2_and_tier();
    test_mamba_mixer();
    if (fails == 0) {
        std::printf("PASS: pascal host tests\n");
        return 0;
    }
    std::printf("FAILED: %d pascal host checks\n", fails);
    return 1;
}
