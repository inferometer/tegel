// tests/backend/arch/turing/turing_host_test.cpp - host-only tests for the Turing (sm_75) backend.
//
// Covers: registration/support check (cc 7.5 only), mixed sm86+sm75 backend selection and multi-device planning with
// the Ampere backend, OpTable OpInfo availability/capturability matrix, codec support queries and refusal paths,
// prepare-stage validation with device-resident dummy weights, scratch sizing, scalar codec parity, routing/rope
// helpers, software E4M3/E2M1/BF16 helpers, Turing MMA fragment lowering math (host emulation of m16n8k32 ->
// 4x m8n8k16 and m16n8k16 -> 2x m16n8k8), and the CPU expert path.
// No GPU execution: run via tests/backend/arch/turing/run_host_tests.sh (builds basalt_backend_turing +
// basalt_backend_ampere first).
#include "basalt/backend/backend.hpp"
#include "basalt/backend/cuda/arch.hpp"
#include "basalt/backend/device.hpp"
#include "basalt/backend/ext.hpp"
#include "basalt/backend/plan.hpp"
#include "backend/common/codec/codec.hpp"
#include "backend/common/cpu_bridge.hpp"

#include "backend/arch/ampere/ampere.hpp"
#include "backend/arch/turing/ext_turing.hpp"
#include "backend/arch/turing/turing.hpp"

#include "../../../../tools/backend/codec_parity/iq_vectors.hpp"

#include <algorithm>
#include "../mamba_test_common.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace basalt::backend;
namespace mamba_test = basalt::backend::arch::mamba_test;
namespace tb = basalt::backend::arch::turing;
namespace ab = basalt::backend::arch::ampere;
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
    w.row_bytes = tb::tur_format_row_bytes(fmt, cols);
    w.backend_tag = tb::kWeightFlagDeviceResident;
    return w;
}

struct DummyView {
    static WeightView make(int64_t rows, int64_t cols, QuantFormat fmt) {
        WeightView v;
        v.data = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x2000));
        v.fmt = fmt;
        v.rows = rows;
        v.cols = cols;
        v.row_bytes = tb::tur_format_row_bytes(fmt, cols);
        v.flags = tb::kExpertLayerFlagDeviceResident;
        return v;
    }
};

}  // namespace

// ---- Turing backend registration, selection and mixed sm86+sm75 hooks -----------------------------------------
void test_backend_registration() {
    const Backend& b = tb::make_backend();
    check(valid_backend(b), "turing make_backend() is a valid backend");
    check(b.kind == BackendKind::Cuda, "turing backend kind is Cuda");
    check(std::string(b.name) == "cuda-turing", "backend name is cuda-turing");
    check(b.api_version == kBackendApiVersion, "turing backend api version");
    check(b.ops != nullptr && b.ops->api_version == kStageApiVersion, "turing op table api version");
    check(b.supports_device != nullptr && b.open_device != nullptr && b.close_device != nullptr && b.prepare != nullptr,
          "turing backend hooks populated");

    // supports_device matrix: cc 7.5 only.
    {
        DeviceCaps c;
        c.kind = BackendKind::Cuda;
        c.cc_major = 7;
        c.cc_minor = 5;
        check(b.supports_device(c), "turing supports cc 7.5");
        c.cc_minor = 0;
        check(!b.supports_device(c), "turing refuses Volta sm_70");
        c.cc_minor = 2;
        check(!b.supports_device(c), "turing refuses Volta sm_72");
        c.cc_minor = 5;
        c.cc_major = 6;
        check(!b.supports_device(c), "turing refuses Pascal sm_65-like cc");
        c.cc_major = 6;
        c.cc_minor = 0;
        check(!b.supports_device(c), "turing refuses Pascal sm_60");
        c.cc_major = 6;
        c.cc_minor = 1;
        check(!b.supports_device(c), "turing refuses Pascal sm_61");
        c.cc_major = 8;
        c.cc_minor = 0;
        check(!b.supports_device(c), "turing refuses Ampere sm_80");
        c.cc_major = 8;
        c.cc_minor = 6;
        check(!b.supports_device(c), "turing refuses Ampere sm_86");
        c.cc_minor = 9;
        check(!b.supports_device(c), "turing refuses Ada sm_89");
        c.cc_major = 12;
        c.cc_minor = 0;
        check(!b.supports_device(c), "turing refuses Blackwell sm_120");
    }

    // select_backend_from with both old-GPU backends available: sm75 -> turing, sm80/86 -> ampere.
    const Backend& amp = ab::make_backend();
    {
        const Backend* candidates[] = {&b, &amp};
        const Backend* out = nullptr;
        std::string err;
        DeviceCaps c75 = caps_for(cuda::CudaArch::Sm75);
        check(select_backend_from(candidates, c75, out, err).ok() && out == &b,
              "select_backend_from picks turing on sm75");
        DeviceCaps c86 = caps_for(cuda::CudaArch::Sm86);
        out = nullptr;
        check(select_backend_from(candidates, c86, out, err).ok() && out == &amp,
              "select_backend_from picks ampere on sm86");
        DeviceCaps c80 = caps_for(cuda::CudaArch::Sm80);
        out = nullptr;
        check(select_backend_from(candidates, c80, out, err).ok() && out == &amp,
              "select_backend_from picks ampere on sm80");
        DeviceCaps c61 = caps_for(cuda::CudaArch::Sm61);
        out = nullptr;
        Result r = select_backend_from(candidates, c61, out, err);
        check(r.status == Status::Refused && out == nullptr, "select_backend_from refuses sm61 with both backends");
        check(err.find("does not support") != std::string::npos, "refusal names unsupported device");
    }

    // create_device + close_device (host-only caps device_index = -1 so no CUDA runtime calls).
    {
        DeviceCaps caps = caps_for(cuda::CudaArch::Sm75);
        std::unique_ptr<Device> dev;
        Result r = create_device(b, caps, dev);
        check(r.ok() && dev != nullptr, "create_device succeeds for sm75");
        if (dev != nullptr) {
            check(std::string(dev->backend_name()) == "cuda-turing", "device backend name cuda-turing");
            check(dev->caps().cc_major == 7 && dev->caps().cc_minor == 5, "device caps preserved");
            check(dev->state() != nullptr, "open_device allocated Turing state");
            check(!dev->caps().async_copy && !dev->caps().tma && !dev->caps().tensor_core_fp8 &&
                      !dev->caps().tensor_core_fp4 && !dev->caps().programmatic_dependent_launch,
                  "sm75 caps carry no cp.async/TMA/FP8/FP4/PDL");
            check(dev->caps().tensor_core_f16 && dev->caps().tensor_core_i8 && dev->caps().dp4a,
                  "sm75 caps carry HMMA/IMMA/dp4a");
        }
        DeviceCaps bad = caps_for(cuda::CudaArch::Sm86);
        std::unique_ptr<Device> dev_bad;
        Result rb = create_device(b, bad, dev_bad);
        check(rb.status == Status::Refused && dev_bad == nullptr, "create_device refused for sm86 caps");
        if (!rb.ok()) check(rb.message.find("7.5") != std::string::npos, "turing refusal names cc 7.5");
    }

    // builtin registry: generated builtin_backends.inc lists turing (and ampere) when both libs are linked.
    {
        bool found_turing = false;
        bool found_ampere = false;
        for (const Backend* p : builtin_backends()) {
            if (p != nullptr && std::string(p->name) == "cuda-turing") found_turing = true;
            if (p != nullptr && std::string(p->name) == "cuda-ampere") found_ampere = true;
        }
        check(found_turing, "builtin_backends contains cuda-turing when generated inc is linked");
        check(found_ampere, "builtin_backends contains cuda-ampere (mixed-arch build)");
        DeviceCaps c75 = caps_for(cuda::CudaArch::Sm75);
        std::unique_ptr<Device> dev;
        Result r = open_device(c75, dev);
        check(r.ok() && dev != nullptr && std::string(dev->backend_name()) == "cuda-turing",
              "open_device via registry selects turing on sm75");
        DeviceCaps c86 = caps_for(cuda::CudaArch::Sm86);
        std::unique_ptr<Device> dev86;
        Result r86 = open_device(c86, dev86);
        check(r86.ok() && dev86 != nullptr && std::string(dev86->backend_name()) == "cuda-ampere",
              "open_device via registry selects ampere on sm86");
    }
}

void test_runtime_gating() {
    DeviceCaps c75 = caps_for(cuda::CudaArch::Sm75);
    DeviceCaps c80 = caps_for(cuda::CudaArch::Sm80);
    DeviceCaps c86 = caps_for(cuda::CudaArch::Sm86);
    DeviceCaps c89 = caps_for(cuda::CudaArch::Sm86);
    c89.cc_major = 8;
    c89.cc_minor = 9;
    DeviceCaps c70 = caps_for(cuda::CudaArch::Sm70);
    DeviceCaps c61 = caps_for(cuda::CudaArch::Sm61);
    check(!tb::fp4_dense_supported(c75) && !tb::moe_fp4_supported(c75) && !tb::mxfp8_prompt_supported(c75) &&
              !tb::hc_fp8_mix_supported(c75) && !tb::dense_tc_supported(c75) && !tb::hc_fused_supported(c75) &&
              !tb::qsa_block_scores_bf16_ready(c75) && !tb::cluster_kernels_supported(c75) &&
              !tb::warp_reduce_intrinsics_supported(c75) && !tb::cp_async_supported(c75) &&
              !tb::bf16_tensor_supported(c75) && !tb::fp8_tensor_supported(c75) && !tb::fp4_tensor_supported(c75),
          "sm120a/Ada/sm80-only fast paths and features disabled on Turing");
    check(tb::q8_i8_mma_supported(c75) && tb::hmma_f16_supported(c75) && tb::dp4a_supported(c75),
          "Turing IMMA/HMMA/dp4a paths enabled on sm75");
    for (const DeviceCaps* c : {&c80, &c86, &c89, &c70, &c61}) {
        check(!tb::q8_i8_mma_supported(*c) && !tb::hmma_f16_supported(*c) && !tb::dp4a_supported(*c),
              "Turing instruction predicates reject non-sm75 cards");
    }
}

void test_extension_registry() {
    struct TestExt {
        int magic;
    };
    static const TestExt kExt1{11};
    static const TestExt kExt2{22};
    tb::clear_extension_registry();
    DeviceCaps caps = caps_for(cuda::CudaArch::Sm75);
    std::unique_ptr<Device> dev;
    check(create_device(tb::make_backend(), caps, dev).ok() && dev != nullptr,
          "device for extension registry test");
    if (dev == nullptr) return;
    check(dev->ops().extension == &tb::extension_lookup, "turing OpTable has extension hook");
    check(find_extension(*dev, "test_ext", 1) == nullptr, "empty extension registry returns null");
    check(tb::extension_lookup(nullptr, 1) == nullptr, "null arch lookup returns null");

    const ExtensionEntry table[] = {
        {"test_ext", 1, &kExt1},
        {"test_ext", 2, &kExt2},
        {"null_abi", 1, nullptr},
    };
    check(tb::register_extension_table(table, 3).ok(), "register extension table");
    check(find_extension(*dev, "test_ext", 1) == &kExt1, "extension v1 found through Device");
    check(find_extension(*dev, "test_ext", 2) == &kExt2, "extension v2 found through Device");
    const TestExt* typed = extension_for<TestExt>(*dev, "test_ext", 1);
    check(typed == &kExt1 && typed->magic == 11, "typed extension_for v1");
    check(has_extension(*dev, "test_ext", 2) && !has_extension(*dev, "test_ext", 3),
          "has_extension exact version");
    check(find_extension(*dev, "null_abi", 1) == nullptr, "null abi table slot skipped");
    check(tb::register_extension_table(table, 1).ok(), "duplicate identical extension registration is idempotent");
    check(tb::register_extension("test_ext", 1, &kExt2).status == Status::Refused,
          "conflicting extension registration refused");
    check(tb::register_extension(nullptr, 1, &kExt1).status == Status::Error, "null arch registration error");
    check(tb::register_extension("test_ext", 3, nullptr).status == Status::Error, "null abi registration error");
    check(tb::register_extension_table(nullptr, 1).status == Status::Error, "null table registration error");
    check(tb::register_extension("test_ext3", 7, &kExt1).ok() && tb::extension_lookup("test_ext3", 7) == &kExt1,
          "register_extension single entry");
    check(has_stage(available_stages(dev->ops()), StageId::Extension),
          "extension stage available with installed hook");
    std::string err;
    check(check_stage_support(dev->ops(), StageId::Extension, CapturePolicy{RunMode::Captured, true}, err).ok(),
          "extension stage support check passes");
    tb::clear_extension_registry();
    check(find_extension(*dev, "test_ext", 1) == nullptr && find_extension(*dev, "test_ext3", 7) == nullptr,
          "clear_extension_registry empties registry");
}

void test_codec_profile_alignment() {
    // T3 shared old-GPU policy (profile.cpp) and the Turing backend-local codec (codec_turing.cpp) must agree exactly
    // for every format/role on sm75, with no exceptions: elements + Q8_0/I8 Native, everything else supported Decode
    // (software), scalar-only IQ1/IQ2/IQ3 Repack, NVFP4_PLANES None, Norm only float, Vision None,
    // activation-only/unsupported None, KV F32/F16/INT8 only.
    const TensorRole roles[] = {TensorRole::Dense,    TensorRole::ExpertGateUp, TensorRole::ExpertDown,
                                TensorRole::Router,   TensorRole::Head,         TensorRole::Embedding,
                                TensorRole::Norm,     TensorRole::SideTable,    TensorRole::Vision};
    const QuantFormat fmts[] = {
        QuantFormat::F32,     QuantFormat::F16,     QuantFormat::BF16,       QuantFormat::Q8_0,
        QuantFormat::I8,      QuantFormat::F8_E4M3, QuantFormat::NVFP4,      QuantFormat::NVFP4_PLANES,
        QuantFormat::MXFP4,   QuantFormat::MXFP8,   QuantFormat::Q4_0,       QuantFormat::Q4_1,
        QuantFormat::Q5_0,    QuantFormat::Q5_1,    QuantFormat::Q2_0,       QuantFormat::Q2_K,
        QuantFormat::Q3_K,    QuantFormat::Q4_K,    QuantFormat::Q5_K,       QuantFormat::Q6_K,
        QuantFormat::IQ4_NL,  QuantFormat::IQ4_XS,  QuantFormat::Q8_1,       QuantFormat::Q8_K,
        QuantFormat::Q8P,     QuantFormat::IQ1_S,   QuantFormat::IQ1_M,      QuantFormat::IQ2_XXS,
        QuantFormat::IQ2_XS,  QuantFormat::IQ2_S,   QuantFormat::IQ3_XXS,    QuantFormat::IQ3_S,
        QuantFormat::TQ1_0,   QuantFormat::EXL3_1,  QuantFormat::STQ_P1_N32, QuantFormat::Unknown,
    };
    const codec::CodecProfile profile = codec::profile_from_caps(caps_for(cuda::CudaArch::Sm75));
    check(profile.family == codec::ArchFamily::Turing, "T3 profile maps sm75 to Turing family");
    DeviceCaps caps = caps_for(cuda::CudaArch::Sm75);
    std::unique_ptr<Device> dev;
    if (!create_device(tb::make_backend(), caps, dev).ok() || dev == nullptr) {
        check(false, "device for codec profile alignment test");
        return;
    }
    bool all_ok = true;
    int compared = 0;
    for (TensorRole role : roles) {
        for (QuantFormat f : fmts) {
            const SupportLevel shared_policy = codec::support_level(profile, f, role);
            const SupportLevel backend_level = device_support_level(*dev, f, role);
            ++compared;
            if (shared_policy != backend_level) {
                std::printf("codec mismatch role=%d fmt=%s shared=%s backend=%s\n", static_cast<int>(role),
                            quant_format_name(f), support_level_name(shared_policy),
                            support_level_name(backend_level));
                all_ok = false;
            }
        }
    }
    check(compared == static_cast<int>(sizeof(roles) / sizeof(roles[0])) *
                           static_cast<int>(sizeof(fmts) / sizeof(fmts[0])),
          "T3/Turing codec alignment covered the full matrix");
    check(all_ok, "T3 profile and Turing codec agree exactly for every format/role (no exceptions)");
    // KV policy agreement.
    bool kv_ok = true;
    for (KvFormat kf : {KvFormat::F32, KvFormat::F16, KvFormat::FP8, KvFormat::INT8, KvFormat::NVFP4, KvFormat::K8V4,
                        KvFormat::K8V5}) {
        const bool shared_kv = codec::supports_kv(profile, kf);
        const bool backend_kv = device_supports_kv(*dev, kf);
        if (shared_kv != backend_kv) {
            std::printf("kv policy mismatch fmt=%s shared=%d backend=%d\n", kv_format_name(kf),
                        static_cast<int>(shared_kv), static_cast<int>(backend_kv));
            kv_ok = false;
        }
    }
    check(kv_ok, "T3 KV policy matches Turing codec exactly");
}

void test_op_table_metadata() {
    const Backend& b = tb::make_backend();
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
              ops.codec.kv_decode != nullptr && ops.codec.release_weight != nullptr &&
              ops.codec.repack_weight != nullptr,
          "codec callbacks wired (Turing implements host load-time repack)");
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
    check(ops.extension == &tb::extension_lookup, "extension hook installed");
    check(ops.codec.info.version == kStageApiVersion && ops.attention.info.version == kStageApiVersion &&
              ops.moe.info.version == kStageApiVersion && ops.sample.info.version == kStageApiVersion,
          "op info versions match stage api version");

    std::string err;
    CapturePolicy cap_pol{RunMode::Captured, true};
    check(check_stage_support(ops, StageId::Ffn, cap_pol, err).ok(), "ffn capturable support check passes");
    check(check_stage_support(ops, StageId::Codec, cap_pol, err).status == Status::Refused,
          "codec captured support check refused");
    check(check_stage_support(ops, StageId::Verify, CapturePolicy{}, err).status == Status::Refused,
          "verify support check refused");
    check(check_stage_support(ops, StageId::Drafter, CapturePolicy{}, err).status == Status::Refused,
          "drafter support check refused");
    check(check_stage_support(ops, StageId::Vision, CapturePolicy{}, err).status == Status::Refused,
          "vision support check refused");
    check(check_stage_support(ops, StageId::Extension, cap_pol, err).ok(),
          "extension hook satisfies extension stage support");
}

void test_codec_queries_and_refusals() {
    DeviceCaps caps = caps_for(cuda::CudaArch::Sm75);
    std::unique_ptr<Device> dev;
    Result r = create_device(tb::make_backend(), caps, dev);
    check(r.ok() && dev != nullptr, "device for codec tests");
    if (dev == nullptr) return;

    // Native: element types + Q8_0/I8 (dedicated Turing lowered-IMMA GEMM / dp4a GEMV, plus F16 HMMA).
    const QuantFormat native_fmts[] = {QuantFormat::F32, QuantFormat::F16, QuantFormat::BF16, QuantFormat::Q8_0,
                                       QuantFormat::I8};
    for (QuantFormat f : native_fmts) {
        check(device_support_level(*dev, f, TensorRole::Dense) == SupportLevel::Native, "dense format Native");
        check(device_support_level(*dev, f, TensorRole::ExpertGateUp) == SupportLevel::Native,
              "expert gate_up format Native");
        check(device_support_level(*dev, f, TensorRole::ExpertDown) == SupportLevel::Native,
              "expert down format Native");
    }
    // Decode (software on-the-fly decode fallback; sm_75 has no hardware FP4/FP8 tensor cores or conversions).
    const QuantFormat decode_fmts[] = {
        QuantFormat::F8_E4M3, QuantFormat::Q4_0, QuantFormat::Q4_1,   QuantFormat::Q5_0,   QuantFormat::Q5_1,
        QuantFormat::Q2_0,    QuantFormat::Q2_K, QuantFormat::Q3_K,   QuantFormat::Q4_K,   QuantFormat::Q5_K,
        QuantFormat::Q6_K,    QuantFormat::IQ4_NL, QuantFormat::IQ4_XS, QuantFormat::NVFP4, QuantFormat::MXFP4,
        QuantFormat::MXFP8, QuantFormat::IQ2_XXS, QuantFormat::IQ2_XS, QuantFormat::IQ2_S, QuantFormat::IQ3_XXS,
        QuantFormat::IQ3_S};
    for (QuantFormat f : decode_fmts) {
        check(device_support_level(*dev, f, TensorRole::Dense) == SupportLevel::Decode,
              "dense software-decoded format Decode");
        check(device_support_level(*dev, f, TensorRole::ExpertGateUp) == SupportLevel::Decode,
              "expert gate_up Decode");
        check(device_support_level(*dev, f, TensorRole::ExpertDown) == SupportLevel::Decode,
              "expert down Decode");
        if (f == QuantFormat::NVFP4 || f == QuantFormat::MXFP4 || f == QuantFormat::MXFP8 ||
            f == QuantFormat::F8_E4M3) {
            check(device_support_level(*dev, f, TensorRole::Dense) != SupportLevel::Native,
                  "NVFP4/MXFP4/MXFP8/E4M3 never hardware Native on Turing");
            check(device_support_level(*dev, f, TensorRole::Head) == SupportLevel::Decode,
                  "head NVFP4/MXFP4/MXFP8/E4M3 Decode (software)");
        }
    }
    const QuantFormat iq_repack_fmts[] = {QuantFormat::IQ1_S, QuantFormat::IQ1_M};
    for (QuantFormat f : iq_repack_fmts) {
        check(device_support_level(*dev, f, TensorRole::Dense) == SupportLevel::Repack,
              "IQ format Repack (Dense)");
        check(device_support_level(*dev, f, TensorRole::ExpertGateUp) == SupportLevel::Repack,
              "IQ format Repack (ExpertGateUp)");
        check(device_support_level(*dev, f, TensorRole::ExpertDown) == SupportLevel::Repack,
              "IQ format Repack (ExpertDown)");
        check(device_support_level(*dev, f, TensorRole::Norm) == SupportLevel::None, "IQ norm none");
        check(device_support_level(*dev, f, TensorRole::Vision) == SupportLevel::None, "IQ vision none");
    }
    const QuantFormat unsupported[] = {QuantFormat::EXL3_1, QuantFormat::EXL3R_1, QuantFormat::STQ_P1_N32,
                                       QuantFormat::Q8P, QuantFormat::NVFP4_PLANES, QuantFormat::TQ1_0,
                                       QuantFormat::TQ2_0, QuantFormat::Q1_0, QuantFormat::Q8_1, QuantFormat::Q8_K,
                                       QuantFormat::Unknown};
    for (QuantFormat f : unsupported) {
        check(device_support_level(*dev, f, TensorRole::Dense) == SupportLevel::None, "unsupported format None");
    }
    check(device_support_level(*dev, QuantFormat::F32, TensorRole::Norm) == SupportLevel::Native, "norm F32");
    check(device_support_level(*dev, QuantFormat::F16, TensorRole::Norm) == SupportLevel::Native, "norm F16");
    check(device_support_level(*dev, QuantFormat::BF16, TensorRole::Norm) == SupportLevel::Native, "norm BF16");
    for (QuantFormat f : {QuantFormat::Q8_0, QuantFormat::I8, QuantFormat::NVFP4, QuantFormat::MXFP8,
                          QuantFormat::F8_E4M3, QuantFormat::Q4_K}) {
        check(device_support_level(*dev, f, TensorRole::Norm) == SupportLevel::None,
              "quantized norm weight refused");
    }
    check(device_support_level(*dev, QuantFormat::F32, TensorRole::Vision) == SupportLevel::None, "vision none");
    check(device_support_level(*dev, QuantFormat::F32, TensorRole::Embedding) == SupportLevel::Native,
          "embedding F32 native");

    check(device_supports_kv(*dev, KvFormat::F32) && device_supports_kv(*dev, KvFormat::F16) &&
              device_supports_kv(*dev, KvFormat::INT8),
          "KV F32/F16/INT8 supported");
    check(!device_supports_kv(*dev, KvFormat::FP8) && !device_supports_kv(*dev, KvFormat::NVFP4) &&
              !device_supports_kv(*dev, KvFormat::K8V4) && !device_supports_kv(*dev, KvFormat::K8V5),
          "KV FP8/NVFP4/K8V4/K8V5 refused");

    // IQ repack policy: default policy refuses; explicit allow_repack selects Repack which on this host-only device
    // stops at the CUDA-device upload guard before any CUDA call.
    {
        uint8_t dummy[64] = {};
        FormRequest req;
        req.source.data = dummy;
        req.source.fmt = QuantFormat::IQ1_S;
        req.source.rows = 1;
        req.source.cols = 256;
        req.role = TensorRole::Dense;
        FormChoice ch;
        Result rr = resolve_weight(*dev, req, ch);
        check(rr.status == Status::Refused && ch.action == FormAction::Refuse, "IQ1_S resolve refused");
        check(ch.reason.find("repack") != std::string::npos,
              "IQ1_S refusal explains repack requirement");
        req.policy.allow_repack = true;
        FormChoice ch2;
        Result rr2 = resolve_weight(*dev, req, ch2);
        check(rr2.status == Status::Error && rr2.message.find("CUDA device") != std::string::npos,
              "IQ1_S allow_repack resolves Repack then demands a CUDA device for upload (host-only)");
    }
    // Repack action selected directly goes through the same CUDA-device guard; device-resident/Norm source refused.
    {
        uint8_t dummy[64] = {};
        FormRequest req;
        req.source.data = dummy;
        req.source.fmt = QuantFormat::IQ3_S;
        req.source.rows = 1;
        req.source.cols = 256;
        req.role = TensorRole::ExpertGateUp;
        WeightPlan plan;
        Result rr = dev->ops().codec.resolve_weight(*dev, req, FormAction::Repack, plan);
        check(rr.status == Status::Error && rr.message.find("CUDA device") != std::string::npos,
              "resolve_weight Repack upload needs a CUDA device (host-only)");
        req.source.flags = tb::kWeightFlagDeviceResident;
        rr = dev->ops().codec.resolve_weight(*dev, req, FormAction::Repack, plan);
        check(rr.status == Status::Refused, "device-resident source refused for Repack");
        req.source.flags = 0;
        req.role = TensorRole::Norm;
        rr = dev->ops().codec.resolve_weight(*dev, req, FormAction::Repack, plan);
        check(rr.status == Status::Refused, "Norm role refused for Repack");
        Result rr2 = dev->ops().codec.resolve_weight(*dev, req, FormAction::Refuse, plan);
        check(rr2.status == Status::Refused, "resolve_weight Refuse action refused");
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

    DeviceCaps caps = caps_for(cuda::CudaArch::Sm75);
    std::unique_ptr<Device> dev;
    Result r = create_device(tb::make_backend(), caps, dev);
    check(r.ok() && dev != nullptr, "device for Turing IQ repack policy test");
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
                  "Turing IQ format truthful support level");
            const codec::FormCapabilities fc = codec::form_capabilities(profile, c.fmt, role);
            check(fc.level == want && !fc.native && fc.decode == !repack_only && fc.repack &&
                      fc.repack_target == QuantFormat::Q8_0,
                  "Turing IQ FormCapabilities truthful level");
        }
        for (TensorRole role : {TensorRole::Norm, TensorRole::Vision}) {
            check(device_support_level(*dev, c.fmt, role) == SupportLevel::None &&
                      !codec::can_repack_to(profile, c.fmt, role, QuantFormat::Q8_0),
                  "Turing IQ Norm/Vision refused");
        }

        WeightView src;
        src.data = c.block;
        src.fmt = c.fmt;
        src.rows = 1;
        src.cols = 256;
        float ref[256];
        check(codec::dequantize_weight_rows(src, ref).ok(), "Turing IQ source decode");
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
        check(fields_ok, "Turing repack_weight IQ->Q8_0 plan fields");
        if (fields_ok) {
            float got[256];
            WeightView rv;
            rv.data = out.data;
            rv.fmt = out.device_fmt;
            rv.rows = out.rows;
            rv.cols = out.cols;
            rv.row_bytes = out.row_bytes;
            check(codec::dequantize_weight_rows(rv, got).ok(), "Turing IQ repacked Q8_0 decodes");
            bool ok = true;
            for (int i = 0; i < 256; ++i) ok = ok && std::fabs(got[i] - ref[i]) <= 0.02f * max_abs + 2e-3f;
            check(ok, "Turing IQ->Q8_0 repack values within quantization error");
        }
        dev->ops().codec.release_weight(*dev, out);
        check(out.repacked == nullptr && out.data == nullptr, "Turing repack_weight host buffer freed");
    }

    {
        WeightView src;
        src.data = iqv::kIQ3SBlock;
        src.fmt = QuantFormat::IQ3_S;
        src.rows = 1;
        src.cols = 256;
        codec::FormRequestEx ex;
        ex.request.source = src;
        ex.request.role = TensorRole::ExpertGateUp;
        ex.request.policy.allow_decode = false;   // IQ3_S is Decode by default
        ex.request.policy.allow_repack = true;
        ex.repack_target = QuantFormat::F16;
        FormChoice choice;
        Result rr = codec::resolve_weight_ex(*dev, ex, choice);
        check(rr.ok() && choice.action == FormAction::Repack && choice.plan.device_fmt == QuantFormat::F16 &&
                  choice.plan.row_bytes == 512 && choice.plan.repacked != nullptr &&
                  choice.plan.source_fmt == QuantFormat::IQ3_S &&
                  choice.plan.backend_tag == codec::kWeightTagRepack &&
                  (choice.plan.flags & codec::kWeightFlagRepacked),
              "Turing C7 explicit F16 repack target returns host plan");
        codec::release_weight_ex(*dev, choice.plan);
        check(choice.plan.repacked == nullptr && choice.plan.data == nullptr,
              "Turing C7 host repack plan released");
        codec::FormRequestEx exd = ex;
        exd.repack_target = QuantFormat::Unknown;
        FormChoice chd;
        Result rd = codec::resolve_weight_ex(*dev, exd, chd);
        check(rd.status == Status::Error && rd.message.find("CUDA device") != std::string::npos,
              "Turing C7 default target reaches backend Repack upload");
    }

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
        w.backend_tag = tb::kWeightFlagUploaded | tb::kWeightFlagDeviceResident;
        w.flags = codec::kWeightFlagRepacked;
        check(tb::ensure_weight_device(*dev, w).ok() &&
                  w.backend_tag == (tb::kWeightFlagUploaded | tb::kWeightFlagDeviceResident) &&
                  w.device_fmt == QuantFormat::Q8_0 && w.source_fmt == QuantFormat::IQ3_S,
              "Turing ensure_weight_device accepts uploaded Q8_0 repack plan");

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
              "Turing prepare accepts uploaded Q8_0 repack plan");

        WeightPlan bad = w;
        bad.source_fmt = QuantFormat::IQ1_S;
        bad.device_fmt = QuantFormat::Unknown;
        bad.flags = 0;
        bad.backend_tag = tb::kWeightFlagDeviceResident;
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
              "Turing prepare refuses unrepacked IQ source weight plan");
    }
}

void test_prepare_stage_plan() {
    DeviceCaps caps = caps_for(cuda::CudaArch::Sm75);
    std::unique_ptr<Device> dev;
    Result r = create_device(tb::make_backend(), caps, dev);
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

    // F16 fused gate_up also uses the shape check (F16 native on Turing).
    FfnPlan fused_f16;
    fused_f16.n_embd = 4;
    fused_f16.n_ff = 8;
    fused_f16.gate_up = fake_weight(16, 4, QuantFormat::F16);
    fused_f16.down = fake_weight(4, 8, QuantFormat::F16);
    fused_f16.ops = &dev->ops().ffn;
    StagePlan sp_fused16;
    sp_fused16.ffn = &fused_f16;
    check(prepare_stage_plan(*dev, sp_fused16, CapturePolicy{}, Stream{}).ok(), "ffn F16 fused prepare ok");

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
    check((attn.flags & tb::kAttentionQHasGate) != 0 && near(attn.shape.scale, 1.0f / std::sqrt(2.0f)),
          "attention flags/scale resolved");
    AttentionPlan attn_bad = attn;
    attn_bad.q = fake_weight(4, 4);  // gated output requires 2x rows
    StagePlan sp_ab;
    sp_ab.attention = &attn_bad;
    check(!prepare_stage_plan(*dev, sp_ab, CapturePolicy{}, Stream{}).ok(), "attention wrong q rows refused");

    // Attention with odd rope.rot_dim refused.
    AttentionPlan attn_rope = attn;
    attn_rope.shape.rope.rot_dim = 3;
    StagePlan sp_ar;
    sp_ar.attention = &attn_rope;
    check(!prepare_stage_plan(*dev, sp_ar, CapturePolicy{}, Stream{}).ok(), "attention odd rope rot_dim refused");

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
        ri.router.backend_tag |= tb::kWeightFlagUnitScale;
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

    // MixerPlan.norm WeightPlan support (F32/F16/BF16 flat [head_dim] or [1 x head_dim]).
    {
        MixerPlan mn = mix;
        mn.norm = fake_weight(2, 1, QuantFormat::F32);
        StagePlan spn;
        spn.mixer = &mn;
        check(prepare_stage_plan(*dev, spn, CapturePolicy{}, Stream{}).ok(),
              "mixer norm WeightPlan F32 [head_dim x 1] prepare ok");
        MixerPlan mn2 = mix;
        mn2.norm = fake_weight(1, 2, QuantFormat::BF16);
        StagePlan spn2;
        spn2.mixer = &mn2;
        check(prepare_stage_plan(*dev, spn2, CapturePolicy{}, Stream{}).ok(),
              "mixer norm WeightPlan BF16 [1 x head_dim] prepare ok");
        MixerPlan mn_bad = mix;
        mn_bad.norm = fake_weight(2, 2, QuantFormat::F32);
        StagePlan spnb;
        spnb.mixer = &mn_bad;
        check(!prepare_stage_plan(*dev, spnb, CapturePolicy{}, Stream{}).ok(),
              "mixer norm WeightPlan wrong shape refused");
        MixerPlan mn_badfmt = mix;
        mn_badfmt.norm = fake_weight(2, 1, QuantFormat::Q8_0);
        StagePlan spnf;
        spnf.mixer = &mn_badfmt;
        check(!prepare_stage_plan(*dev, spnf, CapturePolicy{}, Stream{}).ok(),
              "mixer norm WeightPlan quantized format refused");
        MixerPlan mn_f16 = mix;
        mn_f16.norm = fake_weight(1, 2, QuantFormat::F16);
        StagePlan spnf16;
        spnf16.mixer = &mn_f16;
        check(prepare_stage_plan(*dev, spnf16, CapturePolicy{}, Stream{}).ok(),
              "mixer norm WeightPlan F16 prepare ok");
    }

    // Mixer refuses non-GDN kind / conv_width != 4.
    MixerPlan mix_bad = mix;
    mix_bad.shape.conv_width = 3;
    StagePlan sp_mb;
    sp_mb.mixer = &mix_bad;
    check(!prepare_stage_plan(*dev, sp_mb, CapturePolicy{}, Stream{}).ok(), "mixer conv_width!=4 refused");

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
    moe.experts.flags = tb::kExpertLayerFlagDeviceResident;
    moe.ops = &dev->ops().moe;
    StagePlan sp_moe;
    sp_moe.moe = &moe;
    check(prepare_stage_plan(*dev, sp_moe, CapturePolicy{RunMode::Captured, true}, Stream{}).ok(),
          "moe prepare ok with resident expert blobs");
    check((moe.backend_tag & tb::kMoePlanPrepared) != 0, "moe prepared tag set");
    check((moe.backend_tag & tb::kMoePlanUploaded) == 0,
          "externally device-resident moe plan is not marked uploaded");
    // Plan-teardown release helper must not clear externally owned device-resident flags.
    tb::release_moe_uploads(*dev, moe);
    check((moe.backend_tag & tb::kMoePlanPrepared) != 0 &&
              (moe.experts.flags & tb::kExpertLayerFlagDeviceResident) != 0,
          "release_moe_uploads leaves externally resident plan untouched");

    // Unsupported expert format refused.
    MoePlan moe_bad = moe;
    moe_bad.experts.gate_up.fmt = QuantFormat::IQ1_S;
    StagePlan sp_mb2;
    sp_mb2.moe = &moe_bad;
    check(!prepare_stage_plan(*dev, sp_mb2, CapturePolicy{}, Stream{}).ok(), "moe unsupported expert format refused");

    // Turing software-decode formats are accepted for expert blobs (Decode, not hardware native).
    // NVFP4 has 64-value blocks: use n_embd = n_ff = 64 so the expert blob geometry is well-formed.
    MoePlan moe_nvfp4 = moe;
    moe_nvfp4.n_embd = 64;
    moe_nvfp4.n_ff = 64;
    moe_nvfp4.n_expert = 2;
    moe_nvfp4.top_k = 1;
    moe_nvfp4.router.n_embd = 64;
    moe_nvfp4.router.n_expert = 2;
    moe_nvfp4.router.top_k = 1;
    moe_nvfp4.router.router = fake_weight(2, 64);
    moe_nvfp4.experts.n_embd = 64;
    moe_nvfp4.experts.n_ff = 64;
    moe_nvfp4.experts.gate_up = DummyView::make(128, 64, QuantFormat::NVFP4);
    moe_nvfp4.experts.gate_up_fmt = QuantFormat::NVFP4;
    moe_nvfp4.experts.gate_up_expert_stride = 128 * tb::tur_format_row_bytes(QuantFormat::NVFP4, 64);
    moe_nvfp4.experts.down = DummyView::make(64, 64, QuantFormat::NVFP4);
    moe_nvfp4.experts.down_fmt = QuantFormat::NVFP4;
    moe_nvfp4.experts.down_expert_stride = 64 * tb::tur_format_row_bytes(QuantFormat::NVFP4, 64);
    StagePlan sp_nv;
    sp_nv.moe = &moe_nvfp4;
    check(prepare_stage_plan(*dev, sp_nv, CapturePolicy{}, Stream{}).ok(),
          "moe NVFP4 expert blobs accepted as software decode");

    // Unavailable extension stage plans refused by Backend::prepare with a clear message.
    {
        const Backend& b = tb::make_backend();
        PromptPlan prompt_plan;
        StagePlan sp_p;
        sp_p.prompt = &prompt_plan;
        Result pr = b.prepare(*dev, sp_p, Stream{});
        check(pr.status == Status::Refused && pr.message.find("turing prepare") != std::string::npos,
              "backend prepare refuses prompt plan");
        VerifyPlan verify_plan;
        StagePlan sp_v;
        sp_v.verify = &verify_plan;
        Result vr = b.prepare(*dev, sp_v, Stream{});
        check(vr.status == Status::Refused && vr.message.find("unavailable") != std::string::npos,
              "backend prepare refuses verify plan");
        DrafterPlan drafter_plan;
        StagePlan sp_d;
        sp_d.drafter = &drafter_plan;
        Result dr = b.prepare(*dev, sp_d, Stream{});
        check(dr.status == Status::Refused, "backend prepare refuses drafter plan");
        VisionPlan vision_plan;
        StagePlan sp_vis;
        sp_vis.vision = &vision_plan;
        Result visr = b.prepare(*dev, sp_vis, Stream{});
        check(visr.status == Status::Refused, "backend prepare refuses vision plan");
    }
}

void test_scratch_helpers_and_early_refusals() {
    FfnPlan ffn;
    ffn.n_embd = 4;
    ffn.n_ff = 8;
    check(tb::ffn_scratch_bytes(ffn, 3) == 512, "ffn scratch exact 512 without norm");
    ffn.norm_w = reinterpret_cast<const float*>(static_cast<uintptr_t>(0x1000));
    check(tb::ffn_scratch_bytes(ffn, 3) == 768, "ffn scratch exact 768 with norm");

    AttentionPlan attn;
    attn.shape.n_embd = 4;
    attn.shape.n_head = 2;
    attn.shape.n_kv = 1;
    attn.shape.head_dim = 2;
    attn.shape.gated_output = true;
    check(tb::attention_scratch_bytes(attn, 2) == 1024, "attention scratch exact 1024");

    RouterPlan router;
    router.n_expert = 3;
    check(tb::router_scratch_bytes(router, 2) == 512, "router scratch exact 512 (logits + status)");
    MoePlan moe;
    moe.n_embd = 4;
    moe.n_ff = 4;
    moe.n_expert = 3;
    moe.top_k = 2;
    check(tb::moe_scratch_bytes(moe, 2) > 0, "moe scratch positive");
    HeadPlan head;
    head.n_embd = 4;
    check(tb::head_scratch_bytes(head, 3) == 0, "head scratch 0 without norm");
    head.norm_w = reinterpret_cast<const float*>(static_cast<uintptr_t>(0x1000));
    check(tb::head_scratch_bytes(head, 3) == 256, "head scratch 256 with norm");
    SamplePlan sample;
    sample.n_vocab = 10;
    check(tb::sample_scratch_bytes(sample, 3) == 256, "sample scratch 256");
    MixerPlan mix;
    mix.shape.kind = MixerKind::Gdn;
    mix.shape.n_embd = 4;
    mix.shape.n_head = 2;
    mix.shape.head_dim = 2;
    mix.shape.conv_width = 4;
    mix.shape.inner_size = 12;
    check(tb::mixer_scratch_bytes(mix, 2) > 0, "mixer scratch positive");

    DeviceCaps caps = caps_for(cuda::CudaArch::Sm75);
    std::unique_ptr<Device> dev;
    if (!create_device(tb::make_backend(), caps, dev).ok()) return;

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
    check(rr.message.find("tree_mask") != std::string::npos, "attention tree_mask refusal is explicit");

    AttentionDecodeArgs kvargs;
    kvargs.x = reinterpret_cast<const float*>(static_cast<uintptr_t>(0x1000));
    kvargs.out = reinterpret_cast<float*>(static_cast<uintptr_t>(0x1000));
    kvargs.rows = 1;
    kvargs.kv.format = KvFormat::NVFP4;
    Result kvr = dev->ops().attention.decode(*dev, attn_plan, kvargs);
    check(kvr.status == Status::Refused, "attention refuses non-F32/F16/INT8 KV format before launch");

    // Attention batch with tree_mask segment refused.
    AttentionSeg seg;
    seg.rows = 1;
    seg.tree_mask = &mask;
    AttentionBatchArgs bargs;
    bargs.n_segs = 1;
    bargs.segs = &seg;
    bargs.q_or_x = reinterpret_cast<const float*>(static_cast<uintptr_t>(0x1000));
    bargs.out = reinterpret_cast<float*>(static_cast<uintptr_t>(0x1000));
    Result br = dev->ops().attention.batch(*dev, attn_plan, bargs);
    check(br.status == Status::Refused, "attention batch tree_mask refused before launch");

    // INT8 KV head_dim must be a multiple of 64 (shared per-64-scale layout); refusal happens before launch.
    {
        AttentionPlan i8 = attn_plan;
        i8.shape.head_dim = 32;
        i8.shape.n_head = 1;
        i8.shape.n_kv = 1;
        i8.shape.gated_output = false;
        i8.q = fake_weight(32, 4);
        i8.k = fake_weight(32, 4);
        i8.v = fake_weight(32, 4);
        i8.o = fake_weight(4, 32);
        AttentionDecodeArgs ia;
        static float dummy_buf[64];
        static uint16_t dummy_scales[8];
        ia.x = dummy_buf;
        ia.out = dummy_buf;
        ia.rows = 1;
        ia.kv.format = KvFormat::INT8;
        ia.kv.k = dummy_buf;
        ia.kv.v = dummy_buf;
        ia.kv.k_scales = dummy_scales;
        ia.kv.v_scales = dummy_scales;
        ia.kv.n_kv = 1;
        ia.kv.head_dim = 32;
        ia.scratch.data = dummy_buf;
        ia.scratch.bytes = 4096;
        Result ir = dev->ops().attention.decode(*dev, i8, ia);
        check(ir.status == Status::Refused && ir.message.find("multiple of 64") != std::string::npos,
              "attention INT8 KV head_dim%64 validation");

        // Same early validation through the codec kv_encode/kv_decode callbacks (no kernel launch).
        KvCacheView kvi;
        kvi.format = KvFormat::INT8;
        kvi.k = dummy_buf;
        kvi.v = dummy_buf;
        kvi.k_scales = dummy_scales;
        kvi.v_scales = dummy_scales;
        kvi.n_kv = 1;
        kvi.head_dim = 32;
        Result ker = dev->ops().codec.kv_encode(*dev, kvi, dummy_buf, 1, Stream{});
        check(ker.status == Status::Refused && ker.message.find("multiple of 64") != std::string::npos,
              "codec kv_encode INT8 KV head_dim%64 validation");
        Result kdr = dev->ops().codec.kv_decode(*dev, kvi, dummy_buf, 1, Stream{});
        check(kdr.status == Status::Refused && kdr.message.find("multiple of 64") != std::string::npos,
              "codec kv_decode INT8 KV head_dim%64 validation");
        // Valid head_dim but missing scales is an early Error.
        {
            KvCacheView kvm;
            kvm.format = KvFormat::INT8;
            kvm.k = dummy_buf;
            kvm.v = dummy_buf;
            kvm.n_kv = 1;
            kvm.head_dim = 64;
            Result mer = dev->ops().codec.kv_encode(*dev, kvm, dummy_buf, 1, Stream{});
            check(mer.status == Status::Error && mer.message.find("k_scales/v_scales") != std::string::npos,
                  "codec kv_encode INT8 requires scale buffers");
        }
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

    // MoE with non-resident experts refused before launch.
    MoePlan moe2;
    moe2.n_embd = 4;
    moe2.n_ff = 4;
    moe2.n_expert = 2;
    moe2.top_k = 1;
    moe2.router.n_embd = 4;
    moe2.router.n_expert = 2;
    moe2.router.top_k = 1;
    moe2.router.router = fake_weight(2, 4);
    moe2.experts.gate_up = DummyView::make(8, 4, QuantFormat::F32);
    moe2.experts.down = DummyView::make(4, 4, QuantFormat::F32);
    moe2.experts.flags = 0;  // not device-resident
    MoeDecodeArgs margs;
    margs.x = reinterpret_cast<const float*>(static_cast<uintptr_t>(0x1000));
    margs.out = reinterpret_cast<float*>(static_cast<uintptr_t>(0x1000));
    margs.rows = 1;
    Result mr = dev->ops().moe.decode(*dev, moe2, margs);
    check(mr.status == Status::Error, "moe decode rejects unprepared expert layer");
}

void test_mixed_arch_device() {
    DeviceCaps c86 = caps_for(cuda::CudaArch::Sm86);
    c86.name = "RTX 3070";
    DeviceCaps c75 = caps_for(cuda::CudaArch::Sm75);
    c75.name = "RTX 2070 SUPER";
    std::unique_ptr<Device> d86, d75;
    Result r86 = create_device(ab::make_backend(), c86, d86);
    Result r75 = create_device(tb::make_backend(), c75, d75);
    check(r86.ok() && d86 != nullptr, "mixed-arch: sm86 ampere device created");
    check(r75.ok() && d75 != nullptr, "mixed-arch: sm75 turing device created");
    if (!r86.ok() || !r75.ok() || d86 == nullptr || d75 == nullptr) return;

    Requirements req;
    req.stages = stage_bit(StageId::Attention) | stage_bit(StageId::Ffn) | stage_bit(StageId::Moe) |
                 stage_bit(StageId::Router) | stage_bit(StageId::Mixer) | stage_bit(StageId::Head) |
                 stage_bit(StageId::Sample);
    req.capture = CapturePolicy{RunMode::Captured, true};
    Device* devices[] = {d86.get(), d75.get()};
    MultiDevicePlan plan;
    Result pr = plan_multi_device(devices, req, plan);
    check(pr.ok(), "mixed-arch: plan_multi_device accepts sm86 main + sm75 peer");
    check(!plan.homogeneous, "mixed-arch: plan_multi_device marks non-homogeneous");
    check(plan.cards.size() == 2 && plan.cards[0].device == d86.get() && plan.cards[1].device == d75.get(),
          "mixed-arch: per-card device/ops order preserved");
    check(plan.summary.find("cuda-ampere") != std::string::npos &&
              plan.summary.find("cuda-turing") != std::string::npos,
          "mixed-arch: summary names both backends");
    // Each card keeps its own op table pointer.
    check(plan.cards[0].ops == &d86->ops() && plan.cards[1].ops == &d75->ops() &&
              plan.cards[0].ops != plan.cards[1].ops,
          "mixed-arch: distinct per-card op tables");

    // Reversed card order still succeeds and stays non-homogeneous.
    Device* rev[] = {d75.get(), d86.get()};
    MultiDevicePlan rplan;
    check(plan_multi_device(rev, req, rplan).ok() && !rplan.homogeneous &&
              rplan.summary.find("cuda-turing") < rplan.summary.find("cuda-ampere"),
          "mixed-arch: reversed order supported, summary follows card order");

    // Single-card plan is homogeneous.
    Device* single[] = {d75.get()};
    MultiDevicePlan splan;
    check(plan_multi_device(single, req, splan).ok() && splan.homogeneous,
          "mixed-arch: single sm75 plan homogeneous");

    // Missing extension stage is refused naming the failing card/backend (verify is unavailable on both).
    Requirements vreq = req;
    vreq.stages = stage_bit(StageId::Verify);
    MultiDevicePlan vplan;
    Result vr = plan_multi_device(devices, vreq, vplan);
    check(vr.status == Status::Refused && vr.message.find("card 0") != std::string::npos,
          "mixed-arch: verify requirement refused on card 0");
    // With the Ampere card not in the way, the refusal names the Turing card/backend precisely.
    Device* only_turing[] = {d75.get()};
    Requirements dreq;
    dreq.stages = stage_bit(StageId::Drafter);
    MultiDevicePlan dplan;
    Result dr = plan_multi_device(only_turing, dreq, dplan);
    check(dr.status == Status::Refused && dr.message.find("cuda-turing") != std::string::npos,
          "mixed-arch: drafter requirement refused naming cuda-turing");

    // Per-card codec format support: both older backends report NVFP4 as software Decode (no FP4 tensor cores on
    // sm_75/sm_86; T3 profile matches both truthful codecs), Q8_0 Native.
    check(device_support_level(*d86, QuantFormat::NVFP4, TensorRole::Dense) == SupportLevel::Decode,
          "mixed-arch: ampere reports NVFP4 software Decode");
    check(device_support_level(*d75, QuantFormat::NVFP4, TensorRole::Dense) == SupportLevel::Decode,
          "mixed-arch: turing reports NVFP4 software Decode");
    check(device_support_level(*d75, QuantFormat::Q8_0, TensorRole::Dense) == SupportLevel::Native &&
              device_support_level(*d86, QuantFormat::Q8_0, TensorRole::Dense) == SupportLevel::Native,
          "mixed-arch: both report Q8_0 Native");
    check(device_support_level(*d75, QuantFormat::Q4_K, TensorRole::Dense) == SupportLevel::Decode,
          "mixed-arch: turing reports Q4_K software Decode");
    check(device_supports_kv(*d75, KvFormat::INT8) && device_supports_kv(*d86, KvFormat::INT8),
          "mixed-arch: both support INT8 KV");
}

void test_quant_math() {
    // E4M3 exhaustive / spot checks
    check(tb::tur_e4m3_to_f32(0x00) == 0.0f, "E4M3 +0");
    check(tb::tur_e4m3_to_f32(0x80) == 0.0f, "E4M3 -0");
    check(near(tb::tur_e4m3_to_f32(0x38), 1.0f), "E4M3 0x38 == 1.0");
    check(near(tb::tur_e4m3_to_f32(0xB8), -1.0f), "E4M3 0xB8 == -1.0");
    check(near(tb::tur_e4m3_to_f32(0x7E), 448.0f), "E4M3 max 448");
    check(near(tb::tur_e4m3_to_f32(0x7C), 384.0f), "E4M3 0x7C == 384");
    check(near(tb::tur_e4m3_to_f32(0x01), 1.0f / 512.0f), "E4M3 min subnormal");
    check(tb::tur_e4m3_to_f32(0x7F) == 0.0f && tb::tur_e4m3_to_f32(0xFF) == 0.0f, "E4M3 NaN -> 0");
    check(near(tb::tur_ue4m3_to_f32_half(0x38), 0.5f), "UE4M3 half 0x38 == 0.5");
    check(tb::tur_ue4m3_to_f32_half(0x7F) == 0.0f, "UE4M3 0x7F -> 0");
    check(tb::tur_ue4m3_to_f32_half(0xB8) == tb::tur_ue4m3_to_f32_half(0x38), "UE4M3 ignores sign bit");

    // E2M1 values and exact fp16 bit patterns
    const float e2m1_expected[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (int c = 0; c < 16; ++c) {
        const float want = e2m1_expected[c & 7] * ((c & 8) ? -1.0f : 1.0f);
        check(tb::tur_e2m1_to_f32(static_cast<uint8_t>(c)) == want, "E2M1 value table");
        check(tb::tur_e2m1_doubled(static_cast<uint8_t>(c)) == want * 2.0f, "E2M1 doubled table");
        check(tb::tur_fp16_to_f32(tb::tur_e2m1_f16_bits(static_cast<uint8_t>(c))) == want,
              "E2M1 fp16 bits exact");
    }
    check(tb::tur_fp16_to_f32(0x0000) == 0.0f && tb::tur_fp16_to_f32(0x3C00) == 1.0f &&
              tb::tur_fp16_to_f32(0xBC00) == -1.0f && tb::tur_fp16_to_f32(0x7C00) == INFINITY,
          "fp16 decode basics");
    check(near(tb::tur_fp16_to_f32(0x0001), 5.9604644775390625e-08f), "fp16 min subnormal");
    check(near(tb::tur_e8m0_half(128), 1.0f), "e8m0 half 128 == 1.0");
    check(near(tb::tur_ue8m0_to_f32(128), 2.0f), "ue8m0 128 == 2.0");
    check(tb::tur_ue8m0_to_f32(0xFF) == 0.0f, "ue8m0 0xFF -> 0");
    check(near(tb::tur_bf16_to_f32(0x3F80), 1.0f), "bf16 0x3F80 == 1.0");
    check(tb::tur_f32_to_bf16(1.0f) == 0x3F80, "f32->bf16 1.0");

    // block geometry mirrors T0 quant_block_geometry
    const QuantFormat fmts[] = {
        QuantFormat::F32,    QuantFormat::F16,    QuantFormat::BF16,   QuantFormat::I8,     QuantFormat::F8_E4M3,
        QuantFormat::Q4_0,   QuantFormat::Q4_1,   QuantFormat::Q5_0,   QuantFormat::Q5_1,   QuantFormat::Q8_0,
        QuantFormat::Q8_1,   QuantFormat::Q2_0,   QuantFormat::Q2_K,   QuantFormat::Q3_K,   QuantFormat::Q4_K,
        QuantFormat::Q5_K,   QuantFormat::Q6_K,   QuantFormat::Q8_K,   QuantFormat::IQ4_NL, QuantFormat::IQ4_XS,
        QuantFormat::NVFP4,  QuantFormat::MXFP4,  QuantFormat::MXFP8,
    };
    for (QuantFormat f : fmts) {
        int te = 0, tb2 = 0;
        const bool tok = quant_block_geometry(f, te, tb2);
        int ae = 0, ab2 = 0;
        const bool aok = tb::tur_format_geometry(f, ae, ab2);
        check(tok && aok && te == ae && tb2 == ab2, "tur geometry matches T0 quant_block_geometry");
        check(tb::tur_format_row_bytes(f, 256) > 0, "row bytes positive");
    }

    // Q8_0 block: d=0.5, q[0]=1, q[31]=-2
    {
        uint8_t blk[34] = {};
        blk[0] = 0x00;
        blk[1] = 0x38;  // fp16 0.5 little-endian
        blk[2] = 1;
        blk[2 + 31] = static_cast<uint8_t>(static_cast<int8_t>(-2));
        check(near(tb::tur_decode_elem(QuantFormat::Q8_0, blk, 0), 0.5f), "Q8_0 decode 0");
        check(near(tb::tur_decode_elem(QuantFormat::Q8_0, blk, 31), -1.0f), "Q8_0 decode 31");
        float row[64];
        uint8_t two[68] = {};
        std::memcpy(two, blk, 34);
        std::memcpy(two + 34, blk, 34);
        tb::tur_dequant_row(QuantFormat::Q8_0, two, 64, 1.0f, 2.0f, row);
        check(near(row[0], 1.0f) && near(row[31], -2.0f) && near(row[32], 1.0f),
              "Q8_0 row decode with global scale");
    }
    // Q4_0: d=1, byte0=0x0F -> low 15 (=>7), high nibble 0 => -8
    {
        uint8_t blk[18] = {};
        blk[1] = 0x3C;  // fp16 1.0
        blk[2] = 0x0F;
        check(near(tb::tur_decode_elem(QuantFormat::Q4_0, blk, 0), 7.0f), "Q4_0 low nibble");
        check(near(tb::tur_decode_elem(QuantFormat::Q4_0, blk, 16), -8.0f), "Q4_0 high nibble");
    }
    // Q4_1: d=0.5, m=1.0, byte0=0x32 -> low2 => 2, high3 => 2.5
    {
        uint8_t blk[20] = {};
        blk[1] = 0x38;  // 0.5
        blk[3] = 0x3C;  // 1.0
        blk[4] = 0x32;
        check(near(tb::tur_decode_elem(QuantFormat::Q4_1, blk, 0), 2.0f), "Q4_1 low");
        check(near(tb::tur_decode_elem(QuantFormat::Q4_1, blk, 16), 2.5f), "Q4_1 high");
    }
    // Q5_0: d=1, qh bit16 = 1, top nibble 0 -> element16 = (0 | 16) -16 = 0; element0 = -16
    {
        uint8_t blk[22] = {};
        blk[1] = 0x3C;  // 1.0
        blk[2 + 2] = 0x01;  // qh = 1<<16 at bytes 2..5 -> byte 4 = 1
        check(near(tb::tur_decode_elem(QuantFormat::Q5_0, blk, 0), -16.0f), "Q5_0 elem0");
        check(near(tb::tur_decode_elem(QuantFormat::Q5_0, blk, 16), 0.0f), "Q5_0 elem16 high bit");
    }
    // Q5_1: d=1, m=0.5, qh bit16 = 1 -> element16 = 16*1+0.5
    {
        uint8_t blk[24] = {};
        blk[1] = 0x3C;  // 1.0
        blk[3] = 0x38;  // 0.5
        blk[4 + 2] = 0x01;  // qh at bytes 4..7 -> byte 6 = 1
        check(near(tb::tur_decode_elem(QuantFormat::Q5_1, blk, 16), 16.5f), "Q5_1 elem16");
    }
    // Q2_0: d=1, codes per byte 0,1,2,3 (LSB first) -> -1,0,1,2
    {
        uint8_t blk[18] = {};
        blk[1] = 0x3C;
        blk[2] = 0xE4;  // 0b11_10_01_00
        check(near(tb::tur_decode_elem(QuantFormat::Q2_0, blk, 0), -1.0f) &&
                  near(tb::tur_decode_elem(QuantFormat::Q2_0, blk, 1), 0.0f) &&
                  near(tb::tur_decode_elem(QuantFormat::Q2_0, blk, 2), 1.0f) &&
                  near(tb::tur_decode_elem(QuantFormat::Q2_0, blk, 3), 2.0f),
              "Q2_0 codes -1/0/1/2");
    }
    // Q2_K: d=1 (at 80), dmin=0, scales[0]=2 -> group0 dl=2; qs[0]=1 -> code1 => 2
    {
        uint8_t blk[84] = {};
        blk[81] = 0x3C;
        blk[0] = 2;
        blk[16] = 1;
        check(near(tb::tur_decode_elem(QuantFormat::Q2_K, blk, 0), 2.0f), "Q2_K elem0");
        blk[1] = 3;
        blk[32] = 1;
        check(near(tb::tur_decode_elem(QuantFormat::Q2_K, blk, 16), 3.0f), "Q2_K group1");
    }
    // Q4_K: d=1, dmin=0; scales[0]=1, scales[1]=3; qs[0]=0x75 -> low5=5, high7 => 3*7=21
    {
        uint8_t blk[144] = {};
        blk[1] = 0x3C;
        blk[4] = 1;
        blk[5] = 3;
        blk[16] = 0x75;
        check(near(tb::tur_decode_elem(QuantFormat::Q4_K, blk, 0), 5.0f), "Q4_K low group0");
        check(near(tb::tur_decode_elem(QuantFormat::Q4_K, blk, 32), 21.0f), "Q4_K high group1");
    }
    // Q5_K: same scale layout, qh at 16 bit 0 -> low gets +16 => 21; high bit absent => 21
    {
        uint8_t blk[176] = {};
        blk[1] = 0x3C;
        blk[4] = 1;
        blk[5] = 3;
        blk[16] = 1;
        blk[48] = 0x75;
        check(near(tb::tur_decode_elem(QuantFormat::Q5_K, blk, 0), 21.0f), "Q5_K low group0 +16");
        check(near(tb::tur_decode_elem(QuantFormat::Q5_K, blk, 32), 21.0f), "Q5_K high group1");
    }
    // Q6_K: d=1 at 208, ql[0]=1 -> q1 = 1-32 = -31, scales[0]=1 -> -31; ql high nibble 0 -> q3=-32, sc[4]=2.
    {
        uint8_t blk[210] = {};
        blk[208] = 0;  // fp16 1.0 at 208: bytes 208=0x00,209=0x3C
        blk[209] = 0x3C;
        blk[0] = 0x01;
        blk[192 + 0] = 1;
        blk[192 + 4] = 2;
        check(near(tb::tur_decode_elem(QuantFormat::Q6_K, blk, 0), -31.0f), "Q6_K q1");
        check(near(tb::tur_decode_elem(QuantFormat::Q6_K, blk, 64), -64.0f), "Q6_K q3");
    }
    // Q3_K synthetic zeros -> 128
    {
        uint8_t blk[110] = {};
        blk[109] = 0x3C;
        check(near(tb::tur_decode_elem(QuantFormat::Q3_K, blk, 0), 128.0f), "Q3_K synthetic zeros");
    }
    // IQ4_NL: d=1; qs[0]=0x90 -> low code0=-127, high code9=13
    {
        uint8_t blk[18] = {};
        blk[1] = 0x3C;
        blk[2] = 0x90;
        check(near(tb::tur_decode_elem(QuantFormat::IQ4_NL, blk, 0), -127.0f), "IQ4_NL low");
        check(near(tb::tur_decode_elem(QuantFormat::IQ4_NL, blk, 16), 13.0f), "IQ4_NL high");
    }
    // IQ4_XS: d=1; scales_h low 2 bits = 2, scales_l low nibble = 1 -> ls=33 -> factor 1
    {
        uint8_t blk[136] = {};
        blk[1] = 0x3C;
        blk[2] = 2;
        blk[4] = 1;
        blk[8] = 0x90;
        check(near(tb::tur_decode_elem(QuantFormat::IQ4_XS, blk, 0), -127.0f), "IQ4_XS low");
        check(near(tb::tur_decode_elem(QuantFormat::IQ4_XS, blk, 16), 13.0f), "IQ4_XS high");
    }
    // NVFP4: scale byte 0x38 -> half 0.5; qs[0]=0x21 -> low doubled1=0.5, high doubled2=1
    {
        uint8_t blk[36] = {};
        blk[0] = 0x38;
        blk[4] = 0x21;
        check(near(tb::tur_decode_elem(QuantFormat::NVFP4, blk, 0), 0.5f), "NVFP4 low");
        check(near(tb::tur_decode_elem(QuantFormat::NVFP4, blk, 8), 1.0f), "NVFP4 high");
    }
    // MXFP4: e=128 -> half 1.0; qs[0]=0x21 -> low 1, high 2
    {
        uint8_t blk[17] = {};
        blk[0] = 128;
        blk[1] = 0x21;
        check(near(tb::tur_decode_elem(QuantFormat::MXFP4, blk, 0), 1.0f), "MXFP4 low");
        check(near(tb::tur_decode_elem(QuantFormat::MXFP4, blk, 16), 2.0f), "MXFP4 high");
    }
    // MXFP8: scale 128 -> 2.0; code 0x38 -> 1.0 => 2.0
    {
        uint8_t blk[132] = {};
        blk[0] = 128;
        blk[4] = 0x38;
        check(near(tb::tur_decode_elem(QuantFormat::MXFP8, blk, 0), 2.0f), "MXFP8 elem0");
    }
    // element formats
    {
        uint8_t f32b[4] = {0xDB, 0x0F, 0x49, 0x40};
        check(near(tb::tur_decode_elem(QuantFormat::F32, f32b, 0), 3.14159274f), "F32 decode");
        uint8_t f16b[2] = {0x00, 0x3C};
        check(tb::tur_decode_elem(QuantFormat::F16, f16b, 0) == 1.0f, "F16 decode");
        uint8_t bf[2] = {0x80, 0x3F};
        check(tb::tur_decode_elem(QuantFormat::BF16, bf, 0) == 1.0f, "BF16 decode");
        uint8_t i8 = static_cast<uint8_t>(-5);
        check(tb::tur_decode_elem(QuantFormat::I8, &i8, 0) == -5.0f, "I8 decode");
        uint8_t e4 = 0x38;
        check(tb::tur_decode_elem(QuantFormat::F8_E4M3, &e4, 0) == 1.0f, "F8_E4M3 decode");
    }
    // routing helper
    {
        float logits[4] = {1.0f, 3.0f, 2.0f, 0.0f};
        float work[4];
        int32_t ids[2];
        float w[2];
        uint32_t status = 0xFFFFFFFFu;
        check(tb::tur_route_topk(logits, 4, 2, RouterScore::Softmax, true, 1.0f, 0.0f, work, ids, w, nullptr, 0, &status) &&
                  ids[0] == 1 && ids[1] == 2 && status == kRouterStatusOk,
              "route top2 ids");
        check(near(w[0] + w[1], 1.0f, 1e-6f) && w[0] > w[1], "route normalized weights");
        float logits_tie[3] = {1.0f, 1.0f, 1.0f};
        check(tb::tur_route_topk(logits_tie, 3, 1, RouterScore::Softmax, false, 2.0f, 0.0f, work, ids, w) && ids[0] == 0,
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
        bool ok = tb::tur_route_topk(lg, 5, 3, RouterScore::Sigmoid, true, 2.5f, 0.0f, wk, si, sw, bi, kRouteBiasSelectionOnly, &st);
        check(ok && st == kRouterStatusOk, "route selection-only sigmoid valid");
        check(si[0] == 1 && si[1] == 4 && si[2] == 3, "route selection-only sigmoid ids");
        check(near(sw[0], 0.671065016f, 1e-5f) && near(sw[1], 0.711607172f, 1e-5f) &&
                  near(sw[2], 1.11732781f, 1e-5f),
              "route selection-only sigmoid unbiased weights");
        // Legacy default (bit clear): bias is added before sigmoid and affects weights/logits.
        ok = tb::tur_route_topk(lg, 5, 3, RouterScore::Sigmoid, true, 2.5f, 0.0f, wk, si, sw, bi, 0, &st);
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
        ok = tb::tur_route_topk(lsm, 4, 2, RouterScore::Softmax, true, 1.0f, 0.0f, wsm, smi, smw, bsm, kRouteBiasSelectionOnly, &st);
        check(ok && st == kRouterStatusOk && smi[0] == 2 && smi[1] == 1,
              "route selection-only softmax ids from logit+bias");
        check(near(smw[0], 0.268941421f, 1e-5f) && near(smw[1], 0.731058579f, 1e-5f),
              "route selection-only softmax unbiased weights");
        ok = tb::tur_route_topk(lsm, 4, 2, RouterScore::Softmax, true, 1.0f, 0.0f, wsm, smi, smw, bsm, 0, &st);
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
        ok = tb::tur_route_topk(lg_nan, 3, 2, RouterScore::Sigmoid, true, 1.0f, 0.0f, wk, bad_ids, bad_w, nullptr, 0, &st);
        check(!ok && st == kRouterStatusDegenerate && bad_ids[0] == -1 && bad_ids[1] == -1 && bad_w[0] == 0.0f &&
                  bad_w[1] == 0.0f,
              "route NaN logit poisons row and sets degenerate status");
        float lg_inf[3] = {1.0f, inf_v, 2.0f};
        ok = tb::tur_route_topk(lg_inf, 3, 2, RouterScore::Sigmoid, true, 1.0f, 0.0f, wk, bad_ids, bad_w, nullptr, 0, &st);
        check(!ok && st == kRouterStatusDegenerate && bad_ids[0] == -1 && bad_w[1] == 0.0f,
              "route inf logit poisons row");
        float lg_none[3] = {-inf_v, -inf_v, -inf_v};
        ok = tb::tur_route_topk(lg_none, 3, 1, RouterScore::Sigmoid, true, 1.0f, 0.0f, wk, bad_ids, bad_w, nullptr, 0, &st);
        check(!ok && st == kRouterStatusDegenerate && bad_ids[0] == -1 && bad_w[0] == 0.0f,
              "route all -inf logits poisons row (no finite candidates)");
        float lg_short[3] = {1.0f, -inf_v, -inf_v};
        ok = tb::tur_route_topk(lg_short, 3, 2, RouterScore::Sigmoid, true, 1.0f, 0.0f, wk, bad_ids, bad_w, nullptr, 0, &st);
        check(!ok && st == kRouterStatusDegenerate && bad_ids[0] == -1 && bad_ids[1] == -1,
              "route fewer than top_k finite candidates poisons row");
        float lg_ok[3] = {0.1f, 0.2f, 0.3f};
        float bias_nan[3] = {0.0f, nan_v, 0.0f};
        ok = tb::tur_route_topk(lg_ok, 3, 1, RouterScore::Sigmoid, true, 1.0f, 0.0f, wk, bad_ids, bad_w, bias_nan,
                    kRouteBiasSelectionOnly, &st);
        check(!ok && st == kRouterStatusDegenerate && bad_ids[0] == -1 && bad_w[0] == 0.0f,
              "route NaN selection bias poisons selection-only row");
        int32_t all_ids[3];
        float all_w[3];
        float lg_all[3] = {-3.0f, -1.0f, -2.0f};
        ok = tb::tur_route_topk(lg_all, 3, 3, RouterScore::Softmax, true, 1.0f, 0.0f, wk, all_ids, all_w, nullptr, 0, &st);
        check(ok && st == kRouterStatusOk && all_ids[0] == 1 && all_ids[1] == 2 && all_ids[2] == 0,
              "route top_k==n_expert selects distinct ids");

        // Expert default stride helper (make_expert_dev uses this when expert_stride <= 0): rows * row_bytes.
        check(tb::tur_expert_default_stride(34, 4) == 136 && tb::tur_expert_default_stride(136, 2) == 272 && tb::tur_expert_default_stride(0, 4) == 0 &&
                  tb::tur_expert_default_stride(34, 0) == 0,
              "expert default stride is rows * row_bytes");
    }
    // Zero/underflow weight sum with normalize is degenerate; normalize=false defines zero weights as Ok.
    {
        const float lg_zero[3] = {-1000.0f, -1001.0f, -1002.0f};
        float work_z[3];
        int32_t ids_z[2] = {9, 9};
        float w_z[2] = {9.0f, 9.0f};
        uint32_t st_z = kRouterStatusOk;
        bool ok_z = basalt::backend::arch::turing::tur_route_topk(lg_zero, 3, 2, RouterScore::Sigmoid, true, 1.0f, 0.0f, work_z, ids_z,
                                           w_z, nullptr, 0, &st_z);
        check(!ok_z && st_z == kRouterStatusDegenerate && ids_z[0] == -1 && ids_z[1] == -1 && w_z[0] == 0.0f &&
                  w_z[1] == 0.0f,
              "route normalize zero-sum underflow weights are degenerate and poisoned");
        st_z = kRouterStatusDegenerate;
        ok_z = basalt::backend::arch::turing::tur_route_topk(lg_zero, 3, 2, RouterScore::Sigmoid, false, 2.5f, 0.0f, work_z, ids_z, w_z,
                                      nullptr, 0, &st_z);
        check(ok_z && st_z == kRouterStatusOk && ids_z[0] == 0 && ids_z[1] == 1 && w_z[0] == 0.0f &&
                  w_z[1] == 0.0f,
              "route normalize=false zero weights remain defined Ok row");
        const float lg_pos[3] = {0.0f, 0.5f, 1.0f};
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        st_z = kRouterStatusOk;
        ok_z = basalt::backend::arch::turing::tur_route_topk(lg_pos, 3, 1, RouterScore::Sigmoid, false, nan_v, 0.0f, work_z, ids_z, w_z,
                                      nullptr, 0, &st_z);
        check(!ok_z && st_z == kRouterStatusDegenerate && ids_z[0] == -1 && w_z[0] == 0.0f,
              "route non-finite routed_scale output weight is degenerate");
    }
    // Router status propagation helpers: host scan/Result and null-status scratch binding.
    {
        const uint32_t good[3] = {kRouterStatusOk, kRouterStatusOk, kRouterStatusOk};
        const uint32_t mixed[4] = {kRouterStatusOk, kRouterStatusDegenerate, kRouterStatusOk, kRouterStatusDegenerate};
        int first = 99;
        check(basalt::backend::arch::turing::tur_router_status_bad_rows(good, 3, &first) == 0 && first == -1,
              "status scan all-Ok rows");
        check(basalt::backend::arch::turing::tur_router_status_bad_rows(mixed, 4, &first) == 2 && first == 1,
              "status scan counts degenerate rows and first index");
        Result sr_ok = basalt::backend::arch::turing::tur_router_status_result(good, 3, "test router");
        check(sr_ok.ok(), "status result Ok for all-Ok rows");
        Result sr_bad = basalt::backend::arch::turing::tur_router_status_result(mixed, 4, "test router");
        check(sr_bad.status == Status::Error && sr_bad.message.find("test router") != std::string::npos &&
                  sr_bad.message.find("2 of 4") != std::string::npos &&
                  sr_bad.message.find("first row 1") != std::string::npos &&
                  sr_bad.message.find("degenerate") != std::string::npos,
              "status result propagates clear degenerate error with row count/index");
        uint8_t fake_scratch[512] = {};
        RouterOut bound_out;
        bound_out.status = nullptr;
        uint32_t* bound = basalt::backend::arch::turing::tur_router_status_bind(bound_out, fake_scratch, 256, 2);
        check(bound != nullptr && bound_out.status == bound &&
                  bound == reinterpret_cast<uint32_t*>(fake_scratch + 256),
              "null RouterOut.status binds into scratch status region and persists in RouterOut");
        uint32_t* given = reinterpret_cast<uint32_t*>(fake_scratch + 64);
        RouterOut keep_out;
        keep_out.status = given;
        check(basalt::backend::arch::turing::tur_router_status_bind(keep_out, fake_scratch, 256, 2) == given && keep_out.status == given,
              "caller-supplied RouterOut.status buffer is preserved");
        check(basalt::backend::arch::turing::tur_router_status_bytes(2) == 8 && basalt::backend::arch::turing::tur_router_status_bytes(0) == 0,
              "router status byte extent");
    }

    // rope helper: rot_dim=4, theta=10000 -> pair0 angle = pos, pair1 freq = 10000^(-0.5)=0.01
    {
        RopeDesc rope;
        rope.rot_dim = 4;
        rope.theta = 10000.0f;
        float c0, s0, c1, s1;
        tb::tur_rope_cos_sin(rope, 0, 4, 1.0f, c0, s0);
        check(near(c0, std::cos(1.0f), 1e-5f) && near(s0, std::sin(1.0f), 1e-5f), "rope pair0 angle");
        tb::tur_rope_cos_sin(rope, 1, 4, 1.0f, c1, s1);
        check(near(c1, std::cos(0.01f), 1e-5f) && near(s1, std::sin(0.01f), 1e-5f), "rope pair1 freq");
        rope.scaling = RopeDesc::Scaling::Linear;
        rope.scale = 2.0f;
        tb::tur_rope_cos_sin(rope, 0, 4, 4.0f, c0, s0);
        check(near(c0, std::cos(2.0f), 1e-5f), "rope linear scale pos/scale");
    }
    check(std::fabs(tb::tur_activation(ActivationKind::SwiGLU, 1.0f, 2.0f, 0.0f) -
                    2.0f / (1.0f + std::exp(-1.0f))) < 1e-5f,
          "SwiGLU activation");
    check(near(tb::tur_activation(ActivationKind::SwiGLU, 100.0f, 5.0f, 2.0f),
               (2.0f / (1.0f + std::exp(-2.0f))) * 2.0f),
          "SwiGLU clamp caps gate and clamps up");
}

// ---- Host emulation of the Turing MMA fragment lowering math ---------------------------------------------------
// These tests verify the register/tile mappings documented in kernels/turing_mma.cuh against naive matmul. They do
// not execute the PTX instructions (no GPU work in host tests), but they catch fragment-layout/grouping mistakes in
// the lowered m16n8k32 -> 4x m8n8k16 and m16n8k16 -> 2x m16n8k8 helpers used by gemm_kernels.cu.

namespace {

// Emulate one m8n8k16 s8 MMA tile: per-lane A/B registers hold 4 int8 each (tile layout documented in
// turing_mma.cuh); d[lane][2] is the 2 x int32 accumulator/output fragment. If accumulate is true the existing
// d values are used as C.
void emulate_m8n8k16_s8(const int8_t a_reg[32][4], const int8_t b_reg[32][4], int32_t d_reg[32][2], bool accumulate) {
    int8_t A[8][16] = {};
    int8_t B[16][8] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int t = lane & 3;
        for (int i = 0; i < 4; ++i) {
            A[g][4 * t + i] = a_reg[lane][i];
            B[4 * t + i][g] = b_reg[lane][i];
        }
    }
    int32_t C[32][2] = {};
    if (accumulate) {
        for (int lane = 0; lane < 32; ++lane) {
            C[lane][0] = d_reg[lane][0];
            C[lane][1] = d_reg[lane][1];
        }
    }
    int32_t D[8][8] = {};
    for (int m = 0; m < 8; ++m) {
        for (int n = 0; n < 8; ++n) {
            int32_t sum = 0;
            for (int k = 0; k < 16; ++k) sum += static_cast<int32_t>(A[m][k]) * B[k][n];
            D[m][n] = sum;
        }
    }
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int t = lane & 3;
        d_reg[lane][0] = C[lane][0] + D[g][2 * t];
        d_reg[lane][1] = C[lane][1] + D[g][2 * t + 1];
    }
}

int8_t clamp_i8(int v) {
    if (v > 127) v = 127;
    if (v < -127) v = -127;
    return static_cast<int8_t>(v);
}

void test_turing_mma_lowering_host() {
    // ---- int8: m16n8k32 (-shaped) lowering to four m8n8k16 ----
    {
        constexpr int M = 16, N = 8, K = 32;
        int8_t A[M][K], B[K][N];
        int32_t C[M][N];
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < K; ++k) A[m][k] = clamp_i8(((m * 7 + k * 3) % 17) - 8);
        for (int k = 0; k < K; ++k)
            for (int n = 0; n < N; ++n) B[k][n] = clamp_i8(((k * 5 + n * 11) % 15) - 7);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) C[m][n] = ((m * 3 + n * 5) % 11) - 5;
        int32_t Dref[M][N];
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                int32_t s = C[m][n];
                for (int k = 0; k < K; ++k) s += static_cast<int32_t>(A[m][k]) * B[k][n];
                Dref[m][n] = s;
            }

        // Build the m16n8k32-shaped per-lane registers (see turing_mma.cuh layout comments).
        int8_t a0[32][4], a1[32][4], a2[32][4], a3[32][4], b0[32][4], b1[32][4];
        for (int lane = 0; lane < 32; ++lane) {
            const int g = lane >> 2;
            const int t = lane & 3;
            for (int i = 0; i < 4; ++i) {
                a0[lane][i] = A[g][4 * t + i];
                a1[lane][i] = A[g + 8][4 * t + i];
                a2[lane][i] = A[g][16 + 4 * t + i];
                a3[lane][i] = A[g + 8][16 + 4 * t + i];
                b0[lane][i] = B[4 * t + i][g];
                b1[lane][i] = B[16 + 4 * t + i][g];
            }
        }
        // Emulate tur_mma_s8_m16n8k32's four m8n8k16 calls:
        //   d_low  (rows 0..7)  = C_low  + a0*b0 + a2*b1
        //   d_high (rows 8..15) = C_high + a1*b0 + a3*b1
        int32_t d_low[32][2] = {}, d_high[32][2] = {};
        for (int lane = 0; lane < 32; ++lane) {
            const int g = lane >> 2;
            const int t = lane & 3;
            d_low[lane][0] = C[g][2 * t];
            d_low[lane][1] = C[g][2 * t + 1];
            d_high[lane][0] = C[g + 8][2 * t];
            d_high[lane][1] = C[g + 8][2 * t + 1];
        }
        emulate_m8n8k16_s8(a0, b0, d_low, true);
        emulate_m8n8k16_s8(a2, b1, d_low, true);
        emulate_m8n8k16_s8(a1, b0, d_high, true);
        emulate_m8n8k16_s8(a3, b1, d_high, true);
        bool ok = true;
        for (int lane = 0; lane < 32; ++lane) {
            const int g = lane >> 2;
            const int t = lane & 3;
            if (d_low[lane][0] != Dref[g][2 * t] || d_low[lane][1] != Dref[g][2 * t + 1] ||
                d_high[lane][0] != Dref[g + 8][2 * t] || d_high[lane][1] != Dref[g + 8][2 * t + 1]) {
                ok = false;
            }
        }
        check(ok, "Turing m16n8k32 s8 lowering (4x m8n8k16) matches naive 16x8x32 matmul");
    }

    // ---- f16: m16n8k16 (-shaped) lowering to two m16n8k8 ----
    {
        constexpr int M = 16, N = 8, K = 16;
        float A[M][K], B[K][N], C[M][N];
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < K; ++k) A[m][k] = static_cast<float>(((m + k) % 9) - 4) * 0.25f;
        for (int k = 0; k < K; ++k)
            for (int n = 0; n < N; ++n) B[k][n] = static_cast<float>(((k * 3 + n) % 7) - 3) * 0.5f;
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) C[m][n] = static_cast<float>(((m * 2 + n) % 5) - 2) * 0.25f;
        float Dref[M][N];
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                float s = C[m][n];
                for (int k = 0; k < K; ++k) s += A[m][k] * B[k][n];
                Dref[m][n] = s;
            }

        // Emulate m16n8k8 f16 tile: A 2 float-pairs per lane, B 1 float-pair per lane, D 4 floats per lane.
        // Fragment layout: lane (g,t): a0 = A[g][2t..2t+1], a1 = A[g+8][2t..2t+1], b0 = B[2t..2t+1][g];
        // d0/d1 = row g cols 2t/2t+1; d2/d3 = row g+8 cols 2t/2t+1.
        struct F16Regs {
            float a0[32][2], a1[32][2], b[32][2];
            float d[32][4];
        };
        auto run_m16n8k8 = [](const F16Regs& in, bool accumulate, F16Regs& out) {
            float At[16][8] = {}, Bt[8][8] = {};
            for (int lane = 0; lane < 32; ++lane) {
                const int g = lane >> 2;
                const int t = lane & 3;
                for (int i = 0; i < 2; ++i) {
                    At[g][2 * t + i] = in.a0[lane][i];
                    At[g + 8][2 * t + i] = in.a1[lane][i];
                    Bt[2 * t + i][g] = in.b[lane][i];
                }
            }
            float Dt[16][8] = {};
            for (int m = 0; m < 16; ++m)
                for (int n = 0; n < 8; ++n) {
                    float s = 0.0f;
                    for (int k = 0; k < 8; ++k) s += At[m][k] * Bt[k][n];
                    Dt[m][n] = s;
                }
            for (int lane = 0; lane < 32; ++lane) {
                const int g = lane >> 2;
                const int t = lane & 3;
                float c0 = accumulate ? in.d[lane][0] : 0.0f;
                float c1 = accumulate ? in.d[lane][1] : 0.0f;
                float c2 = accumulate ? in.d[lane][2] : 0.0f;
                float c3 = accumulate ? in.d[lane][3] : 0.0f;
                out.d[lane][0] = c0 + Dt[g][2 * t];
                out.d[lane][1] = c1 + Dt[g][2 * t + 1];
                out.d[lane][2] = c2 + Dt[g + 8][2 * t];
                out.d[lane][3] = c3 + Dt[g + 8][2 * t + 1];
            }
        };

        // Build m16n8k16 fragment registers: a[0..3], b[0..1] per lane.
        float a[32][4][2], b[32][2][2];
        for (int lane = 0; lane < 32; ++lane) {
            const int g = lane >> 2;
            const int t = lane & 3;
            for (int i = 0; i < 2; ++i) {
                a[lane][0][i] = A[g][2 * t + i];
                a[lane][1][i] = A[g + 8][2 * t + i];
                a[lane][2][i] = A[g][8 + 2 * t + i];
                a[lane][3][i] = A[g + 8][8 + 2 * t + i];
                b[lane][0][i] = B[2 * t + i][g];
                b[lane][1][i] = B[8 + 2 * t + i][g];
            }
        }
        // Lowered sequence: m16n8k8(d, a0,a1,b0) then m16n8k8(d, a2,a3,b1), starting from C.
        F16Regs r1{}, r2{};
        for (int lane = 0; lane < 32; ++lane) {
            const int g = lane >> 2;
            const int t = lane & 3;
            for (int i = 0; i < 2; ++i) {
                r1.a0[lane][i] = a[lane][0][i];
                r1.a1[lane][i] = a[lane][1][i];
                r1.b[lane][i] = b[lane][0][i];
                r2.a0[lane][i] = a[lane][2][i];
                r2.a1[lane][i] = a[lane][3][i];
                r2.b[lane][i] = b[lane][1][i];
            }
            r1.d[lane][0] = C[g][2 * t];
            r1.d[lane][1] = C[g][2 * t + 1];
            r1.d[lane][2] = C[g + 8][2 * t];
            r1.d[lane][3] = C[g + 8][2 * t + 1];
        }
        F16Regs out1{}, out2{};
        run_m16n8k8(r1, true, out1);
        r2.d[0][0] = 0.0f;  // placeholder; copy accumulator from out1 per lane below
        for (int lane = 0; lane < 32; ++lane)
            for (int e = 0; e < 4; ++e) r2.d[lane][e] = out1.d[lane][e];
        run_m16n8k8(r2, true, out2);
        bool ok = true;
        for (int lane = 0; lane < 32; ++lane) {
            const int g = lane >> 2;
            const int t = lane & 3;
            if (std::fabs(out2.d[lane][0] - Dref[g][2 * t]) > 1e-4f ||
                std::fabs(out2.d[lane][1] - Dref[g][2 * t + 1]) > 1e-4f ||
                std::fabs(out2.d[lane][2] - Dref[g + 8][2 * t]) > 1e-4f ||
                std::fabs(out2.d[lane][3] - Dref[g + 8][2 * t + 1]) > 1e-4f) {
                ok = false;
            }
        }
        check(ok, "Turing m16n8k16 f16 lowering (2x m16n8k8) matches naive 16x8x16 matmul");
    }

    // ---- dp4a GEMV block math: per-32 quantized activation dot matches dequantized-dot semantics ----
    {
        // Q8_0 block: d = 0.5, codes 1..32 pattern; x block of 32 floats; compare dp4a scaling to the fp32 dot of
        // dequantized weights * quantized activations (the dp4a path itself uses __dp4a on int8 packs).
        uint8_t blk[34] = {};
        blk[1] = 0x38;  // d = 0.5
        float x[32];
        for (int i = 0; i < 32; ++i) {
            blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(((i * 7) % 15) - 7));
            x[i] = static_cast<float>((i * 5) % 13 - 6) * 0.375f;
        }
        float amax = 0.0f;
        for (float v : x) amax = std::max(amax, std::fabs(v));
        const float xsc = amax > 0.0f ? amax / 127.0f : 0.0f;
        const float inv = xsc > 0.0f ? 1.0f / xsc : 0.0f;
        // Group of 8 lanes each handling 4 values (block split across 8 lanes, as in gemm_dp4a_q8_i8_kernel).
        float lane_result = 0.0f;
        for (int lane = 0; lane < 8; ++lane) {
            int32_t dot = 0;
            for (int i = 0; i < 4; ++i) {
                const int idx = 4 * lane + i;
                const int8_t w8 = static_cast<int8_t>(blk[2 + idx]);
                const float qf = std::max(-127.0f, std::min(127.0f, std::round(x[idx] * inv)));
                const int8_t x8 = static_cast<int8_t>(qf);
                dot += static_cast<int32_t>(w8) * x8;
            }
            lane_result += static_cast<float>(dot) * (0.5f * xsc);
        }
        float ref = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float w = static_cast<float>(static_cast<int8_t>(blk[2 + i])) * 0.5f;
            const float xq = std::max(-127.0f, std::min(127.0f, std::round(x[i] * inv))) * xsc;
            ref += w * xq;
        }
        check(near(lane_result, ref, 1e-3f), "dp4a GEMV 8-lane block scaling matches dequantized-dot reference");
    }
}

}  // namespace

void test_cpu_expert() {
    DeviceCaps caps = caps_for(cuda::CudaArch::Sm75);
    std::unique_ptr<Device> dev;
    if (!create_device(tb::make_backend(), caps, dev).ok()) {
        check(false, "device for cpu expert test");
        return;
    }
    CpuBridge bridge;
    Result r = CpuBridge::open(*dev, bridge);
    check(r.ok() && bridge.available(), "CpuBridge opens on Turing backend");

    // Tiny F32 experts: n_embd=2, n_ff=2, n_expert=2, top_k=1.
    const int n_embd = 2, n_ff = 2, n_expert = 2;
    float gate_up[n_expert * 4 * 2] = {};
    float down[n_expert * 2 * 2] = {};
    gate_up[0 * 8 + 0 * 2 + 0] = 1.0f;
    gate_up[0 * 8 + 1 * 2 + 1] = 1.0f;
    gate_up[0 * 8 + 2 * 2 + 0] = 1.0f;
    gate_up[0 * 8 + 2 * 2 + 1] = 1.0f;
    gate_up[0 * 8 + 3 * 2 + 1] = 2.0f;
    down[0 * 4 + 0 * 2 + 0] = 1.0f;
    down[0 * 4 + 1 * 2 + 1] = 1.0f;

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
    check(near(out[0], 0.5f * silu1, 1e-5f) && near(out[1], 0.0f, 1e-5f), "cpu expert row0 output");
    check(near(out[2], 0.0f, 1e-5f) && near(out[3], 2.0f * silu1, 1e-5f), "cpu expert row1 output");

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

    // Q8_0 cpu expert decode path: n_embd=32, n_ff=1, one expert, rows [1,0...] (Q8_0 block d=1, q[0]=1).
    {
        const int E = 32;
        const int F = 1;
        uint8_t gu_q8[(2 * F) * 34] = {};
        uint8_t dn_q8[E * 34] = {};
        for (int r = 0; r < 2 * F; ++r) {
            gu_q8[r * 34 + 1] = 0x3C;  // d = 1.0
            gu_q8[r * 34 + 2] = 1;
        }
        for (int r = 0; r < E; ++r) {
            dn_q8[r * 34 + 1] = 0x3C;
            dn_q8[r * 34 + 2] = 1;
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
        qx[0] = 2.0f;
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
        const float want = (2.0f / (1.0f + std::exp(-2.0f))) * 2.0f;
        check(near(qout[0], want, 1e-5f), "cpu expert Q8_0 output value");
    }
}

// ---- ungated ReLU2 experts/shared expert, selection-only router scale, and ExpertTier/CPU spill host tests --------
void test_ungated_relu2_and_tier() {
    check(basalt::backend::arch::turing::tur_activation_ungated(ActivationKind::ReLU2, 3.0f, 0.0f) == 9.0f,
          "ungated ReLU2(3)=9");
    check(basalt::backend::arch::turing::tur_activation_ungated(ActivationKind::ReLU2, -2.0f, 0.0f) == 0.0f,
          "ungated ReLU2(-2)=0");
    check(basalt::backend::arch::turing::tur_activation_ungated(ActivationKind::ReLU2, 5.0f, 2.0f) == 4.0f,
          "ungated ReLU2 clamp applies to up");
    check(near(basalt::backend::arch::turing::tur_activation_ungated(ActivationKind::Identity, 1.5f, 0.0f), 1.5f),
          "ungated Identity");
    check(basalt::backend::arch::turing::tur_activation_ungated_supported(ActivationKind::ReLU2) &&
              basalt::backend::arch::turing::tur_activation_ungated_supported(ActivationKind::GELU) &&
              basalt::backend::arch::turing::tur_activation_ungated_supported(ActivationKind::Identity) &&
              !basalt::backend::arch::turing::tur_activation_ungated_supported(ActivationKind::SwiGLU),
          "ungated activation support set");
    check(near(basalt::backend::arch::turing::tur_activation(ActivationKind::ReLU2, 2.0f, 3.0f, 0.0f), 12.0f),
          "gated ReLU2 relu(G)^2*up unchanged");

    // Selection-only bias with sigmoid gate + normalize=false + routed_scale (Python-derived values).
    {
        float lg[4] = {0.1f, -0.2f, 0.4f, 0.0f};
        float bi[4] = {0.05f, 0.5f, -0.1f, 0.2f};
        float work[4];
        int32_t ids[2];
        float w[2];
        uint32_t st = kRouterStatusDegenerate;
        bool ok = basalt::backend::arch::turing::tur_route_topk(lg, 4, 2, RouterScore::Sigmoid, false, 2.5f, 0.0f, work, ids, w, bi,
                                         kRouteBiasSelectionOnly, &st);
        check(ok && st == kRouterStatusOk && ids[0] == 1 && ids[1] == 3,
              "selection-only sigmoid normalize=false ids");
        check(near(w[0], 1.1254150067f, 1e-5f) && near(w[1], 1.25f, 1e-5f),
              "selection-only sigmoid normalize=false weights scale only (unbiased)");
    }

    DeviceCaps caps = caps_for(cuda::CudaArch::Sm75);
    std::unique_ptr<Device> dev;
    Result dr = create_device(basalt::backend::arch::turing::make_backend(), caps, dev);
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
        m.experts.flags = basalt::backend::arch::turing::kExpertLayerFlagDeviceResident;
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
        check((m.backend_tag & basalt::backend::arch::turing::kMoePlanPrepared) != 0, "ungated moe prepared tag");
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
        v.row_bytes = basalt::backend::arch::turing::tur_format_row_bytes(QuantFormat::F32, cols);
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
        check((hm.backend_tag & basalt::backend::arch::turing::kMoePlanPrepared) != 0 &&
                  (hm.backend_tag & basalt::backend::arch::turing::kMoePlanHostBacked) != 0,
              "host-backed plan marked prepared+host-backed");
        check((hm.experts.flags & basalt::backend::arch::turing::kExpertLayerFlagDeviceResident) == 0,
              "host-backed plan not marked device-resident");
        check((hm.backend_tag & basalt::backend::arch::turing::kMoePlanUploaded) == 0, "host-backed plan not marked uploaded");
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
        check(r.ok() && (tm.backend_tag & basalt::backend::arch::turing::kMoePlanHostBacked) != 0 &&
                  (tm.experts.flags & basalt::backend::arch::turing::kExpertLayerFlagDeviceResident) == 0,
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
        const uint32_t dev_res = basalt::backend::arch::turing::kExpertLayerFlagDeviceResident;
        const uint32_t unit_scale = basalt::backend::arch::turing::kWeightFlagUnitScale;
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
        Result er = basalt::backend::arch::turing::ensure_expert_layer_device(*dev, ens);
        check(er.status == Status::Refused && er.message.find("kWeightFlagUnitScale") != std::string::npos,
              "ensure_expert_layer_device refuses device-resident I8 experts without unit flag");
        MoePlan upl = make_moe(true);
        upl.experts.up = DummyView::make(4, 4, QuantFormat::I8);
        upl.experts.down = DummyView::make(4, 4, QuantFormat::I8);
        upl.experts.flags = 0;
        er = basalt::backend::arch::turing::ensure_expert_layer_device(*dev, upl);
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
            v.row_bytes = basalt::backend::arch::turing::tur_format_row_bytes(QuantFormat::I8, 4);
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
        basalt::backend::arch::turing::ExpertMatLaunch em;
        em.data = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x2000));
        em.fmt = QuantFormat::I8;
        em.row_bytes = 4;
        em.expert_stride = 16;
        basalt::backend::arch::turing::MoeExpertLaunchArgs la;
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
        Result kr = basalt::backend::arch::turing::launch_moe_experts(nullptr, la);
        check(kr.status == Status::Refused && kr.message.find("kWeightFlagUnitScale") != std::string::npos,
              "launch_moe_experts refuses ungated I8 experts without unit flag");
        la.up.unit_scale = true;
        la.down.unit_scale = true;
        la.up.scales = expert_scales;
        la.down.scales = expert_scales;
        kr = basalt::backend::arch::turing::launch_moe_experts(nullptr, la);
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
    DeviceCaps caps = caps_for(cuda::CudaArch::Sm75);
    std::unique_ptr<Device> dev;
    Result dr = create_device(basalt::backend::arch::turing::make_backend(), caps, dev);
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
    check(tb::mixer_scratch_bytes(m, 3) == 1024, "Mamba scratch bytes exact (1024 at rows=3)");
    check(tb::mixer_scratch_bytes(m, 1) == 768, "Mamba scratch bytes exact (768 at rows=1)");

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
        const float dt = basalt::backend::arch::turing::tur_mamba2_dt(-10.0f, 0.0f);
        check(dt > 0.0f && dt < 0.001f && near(dt, mamba_test::kExpectedDtHead0Row0, 1e-7f),
              "mamba dt softplus(-10) not clamped (4.54e-5)");
        const float dt_tiny = basalt::backend::arch::turing::tur_mamba2_dt(-20.0f, 0.0f);
        check(dt_tiny > 0.0f && dt_tiny < 1e-6f && dt_tiny < dt,
              "mamba dt softplus(-20) ~2e-9 preserved (no time_step_min clamp)");
        const float dt_bias = basalt::backend::arch::turing::tur_mamba2_dt(-10.0f, 0.25f);
        check(near(dt_bias, std::log1p(std::exp(-9.75f)), 1e-6f), "mamba dt adds dt_bias before softplus");
    }
    // Scalar host reference using the backend's dt/step helpers vs independently generated Python oracle.
    {
        auto res = mamba_test::reference_forward(basalt::backend::arch::turing::tur_mamba2_dt, basalt::backend::arch::turing::tur_mamba2_step);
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

int main() {
    test_backend_registration();
    test_runtime_gating();
    test_extension_registry();
    test_codec_profile_alignment();
    test_op_table_metadata();
    test_codec_queries_and_refusals();
    test_iq_scalar_repack_policy();
    test_prepare_stage_plan();
    test_scratch_helpers_and_early_refusals();
    test_mixed_arch_device();
    test_quant_math();
    test_turing_mma_lowering_host();
    test_cpu_expert();
    test_ungated_relu2_and_tier();
    test_mamba_mixer();
    if (fails == 0) {
        std::printf("PASS: turing host tests\n");
        return 0;
    }
    std::printf("FAILED: %d turing host checks\n", fails);
    return 1;
}
