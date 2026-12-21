// tests/backend/host_gating_test.cpp - T2 host seam gating: CUDA cap mapping, profile/target gating diagnostics,
// per-device backend selection and mixed-arch multi-device planning (host only, no CUDA runtime calls).
#include "basalt/backend/backend.hpp"
#include "basalt/backend/device.hpp"
#include "basalt/backend/ops.hpp"
#include "basalt/backend/plan.hpp"
#include "basalt/backend/cuda/arch.hpp"
#include "basalt/backend/cuda/probe.hpp"
#include "basalt/core/cuda_cc.hpp"

#include "backend/fake_backend.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt::backend;
namespace core = basalt::core;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

#define CHECK_STR(got, want)                                                                                  \
    do {                                                                                                      \
        const std::string g_ = (got);                                                                         \
        const std::string w_ = (want);                                                                        \
        if (g_ != w_) {                                                                                       \
            std::printf("FAIL %s:%d: got \"%s\" want \"%s\"\n", __FILE__, __LINE__, g_.c_str(), w_.c_str()); \
            ++g_failures;                                                                                     \
        }                                                                                                     \
    } while (0)

bool has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

cuda::CudaDeviceProps make_props(int ordinal, const char* name, int major, int minor) {
    cuda::CudaDeviceProps p;
    p.ordinal = ordinal;
    p.name = name != nullptr ? name : "";
    p.cc_major = major;
    p.cc_minor = minor;
    p.sms = 46;
    p.max_threads_per_block = 1024;
    p.max_smem_per_block = 49152;
    p.max_smem_optin = 101376;
    p.l2_bytes = 4 * 1024 * 1024;
    p.mem_bytes = 8ull * 1024ull * 1024ull * 1024ull;
    p.integrated = false;
    return p;
}

// ---- fake per-arch backends (no registry needed; selection uses select_backend_from) ------------------------

int g_amp_opens = 0, g_amp_closes = 0;
int g_tur_opens = 0, g_tur_closes = 0;

bool supports_ampere(const DeviceCaps& c) {
    return c.kind == BackendKind::Cuda && c.cc_major == 8 && (c.cc_minor == 0 || c.cc_minor == 6);
}
bool supports_turing(const DeviceCaps& c) {
    return c.kind == BackendKind::Cuda && c.cc_major == 7 && c.cc_minor == 5;
}
Result open_ampere(Device&) { ++g_amp_opens; return {}; }
void close_ampere(Device&) { ++g_amp_closes; }
Result open_turing(Device&) { ++g_tur_opens; return {}; }
void close_turing(Device&) { ++g_tur_closes; }

Result open_failing(Device&) { return refused("simulated open failure"); }

Backend make_backend(const char* name, OpTable* ops, bool (*supports)(const DeviceCaps&),
                     Result (*open)(Device&), void (*close)(Device&)) {
    Backend b;
    b.kind = BackendKind::Cuda;
    b.name = name;
    b.api_version = kBackendApiVersion;
    b.ops = ops;
    b.supports_device = supports;
    b.open_device = open;
    b.close_device = close;
    return b;
}

void check_arch_flag_set(const DeviceCaps& caps, const char* label, bool f16, bool i8, bool fp8, bool fp4, bool async,
                         bool tma, bool pdl, bool dp4a) {
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL arch caps %s: %s\n", label, what);
            ++g_failures;
        }
    };
    check(caps.tensor_core_f16 == f16, "tensor_core_f16");
    check(caps.tensor_core_i8 == i8, "tensor_core_i8");
    check(caps.tensor_core_fp8 == fp8, "tensor_core_fp8");
    check(caps.tensor_core_fp4 == fp4, "tensor_core_fp4");
    check(caps.async_copy == async, "async_copy");
    check(caps.tma == tma, "tma");
    check(caps.programmatic_dependent_launch == pdl, "pdl");
    check(caps.dp4a == dp4a, "dp4a");
    check(caps.graph_capture, "graph_capture");
    check(has_feature(caps, Feature::TensorCoreF16) == f16, "has_feature f16");
    check(has_feature(caps, Feature::Int8Dot) == dp4a, "has_feature dp4a");
}

void test_arch_traits_and_caps_mapping() {
    using namespace basalt::backend::cuda;
    const Profile prof = compiled_profile();

    // Pure arch table: cuda_cc_backend_family and profile sets agree with cuda_cc_is_ours for every CC.
    CHECK_STR(core::cuda_cc_backend_family(6, 0), "pascal");
    CHECK_STR(core::cuda_cc_backend_family(6, 1), "pascal");
    CHECK_STR(core::cuda_cc_backend_family(7, 0), "volta");
    CHECK_STR(core::cuda_cc_backend_family(7, 2), "volta");
    CHECK_STR(core::cuda_cc_backend_family(7, 5), "turing");
    CHECK_STR(core::cuda_cc_backend_family(8, 0), "ampere");
    CHECK_STR(core::cuda_cc_backend_family(8, 6), "ampere");
    CHECK(core::cuda_cc_backend_family(8, 9) == nullptr && core::cuda_cc_backend_family(9, 0) == nullptr &&
          core::cuda_cc_backend_family(12, 0) == nullptr);

    if (prof == Profile::Legacy || prof == Profile::Modern) {
        // direct expected profile table
        const bool legacy = prof == Profile::Legacy;
        const auto in_profile = [&](int ma, int mi) {
            if (ma == 6) return legacy && (mi == 0 || mi == 1);
            if (ma == 7) return legacy ? (mi == 0 || mi == 2 || mi == 5) : mi == 5;
            if (ma == 8) return mi == 0 || mi == 6;
            return false;
        };
        const int ccs[][2] = {{6, 0}, {6, 1}, {7, 0}, {7, 2}, {7, 5}, {8, 0}, {8, 6}, {8, 9}, {9, 0}, {10, 0}, {12, 0}, {12, 1}, {5, 2}};
        for (const auto& cc : ccs) {
            const bool want = in_profile(cc[0], cc[1]);
            CHECK(core::cuda_cc_is_ours(cc[0], cc[1]) == want);
            CHECK(core::cuda_cc_peer_compiled(cc[0], cc[1]) == want);
            CHECK(profile_supports_cc(prof, cc[0], cc[1]) == want);
            CHECK(core::cuda_cc_is_ours(cc[0], cc[1]) == profile_supports_cc(cc[0], cc[1]));
        }
        CHECK_STR(core::cuda_cc_profile_name(), profile_name(prof));
        CHECK_STR(core::cuda_cc_name(), profile_arch_names(prof));
        CHECK(core::kCudaCC == 0 && core::kCudaCCMajor == 0 && core::kCudaCCMinor == 0);
        if (legacy) {
            CHECK_STR(core::cuda_cc_name(), "sm_60/61/70/72/75/80/86");
            CHECK_STR(core::cuda_cc_dotted(), "6.0/6.1/7.0/7.2/7.5/8.0/8.6");
        } else {
            CHECK_STR(core::cuda_cc_name(), "sm_75/80/86");
            CHECK_STR(core::cuda_cc_dotted(), "7.5/8.0/8.6");
        }

        // cuda_caps_from_props: supported arches map through apply_cuda_arch_caps and copy runtime attrs.
        struct Expect {
            int major, minor;
            bool f16, i8, fp8, fp4, async, tma, pdl, dp4a;
        };
        static const Expect kExpect[] = {
            {6, 0, false, false, false, false, false, false, false, false},
            {6, 1, false, false, false, false, false, false, false, true},
            {7, 0, true, false, false, false, false, false, false, true},
            {7, 2, true, false, false, false, false, false, false, true},
            {7, 5, true, true, false, false, false, false, false, true},
            {8, 0, true, true, false, false, true, false, false, true},
            {8, 6, true, true, false, false, true, false, false, true},
        };
        for (const Expect& e : kExpect) {
            CudaDeviceProps p = make_props(1, "Test GPU", e.major, e.minor);
            p.integrated = (e.major == 7 && e.minor == 5);
            DeviceCaps caps;
            std::string err = "leftover";
            const Result r = cuda_caps_from_props(p, caps, &err);
            if (!in_profile(e.major, e.minor)) {
                CHECK(r.status == Status::Refused);
                CHECK(has(err, "not available in the modern profile") && has(err, profile_arch_names(prof)));
                CHECK(caps.cc_major == 0 && caps.cc_minor == 0 && caps.sms == 0);  // refused leaves out cleared
                continue;
            }
            CHECK(r.ok());
            CHECK(err.empty());
            CHECK(caps.kind == BackendKind::Cuda && caps.device_index == 1);
            CHECK_STR(caps.name, "Test GPU");
            CHECK(caps.cc_major == e.major && caps.cc_minor == e.minor);
            CHECK(caps.sms == 46 && caps.max_threads_per_block == 1024 && caps.max_smem_per_block == 49152 &&
                      caps.max_smem_optin == 101376 && caps.l2_bytes == 4 * 1024 * 1024 &&
                      caps.mem_bytes == 8ull * 1024ull * 1024ull * 1024ull);
            CHECK(caps.integrated == p.integrated);
            char label[32];
            std::snprintf(label, sizeof label, "sm_%d%d", e.major, e.minor);
            check_arch_flag_set(caps, label, e.f16, e.i8, e.fp8, e.fp4, e.async, e.tma, e.pdl, e.dp4a);
        }
        // name fallback uses the arch name
        {
            DeviceCaps caps;
            const Result r = cuda_caps_from_props(make_props(0, "", 8, 6), caps);
            CHECK(r.ok() && caps.name == "sm_86");
        }
        // non-targets refused with clear classification + profile target list
        {
            DeviceCaps caps;
            std::string err;
            CHECK(cuda_caps_from_props(make_props(0, "RTX 4090", 8, 9), caps, &err).status == Status::Refused);
            CHECK(has(err, "sm_89") && has(err, "Ada") && has(err, "not an Inferrum target") && has(err, profile_name(prof)));
            CHECK(has(err, profile_arch_names(prof)));
            CHECK(has(err, "RTX 4090"));
            CHECK(cuda_caps_from_props(make_props(0, "", 9, 0), caps, &err).status == Status::Refused);
            CHECK(has(err, "sm_90") && has(err, "Hopper"));
            CHECK(cuda_caps_from_props(make_props(0, "", 10, 0), caps, &err).status == Status::Refused);
            CHECK(has(err, "sm_100") && has(err, "Blackwell datacenter"));
            CHECK(cuda_caps_from_props(make_props(0, "RTX 5090", 12, 0), caps, &err).status == Status::Refused);
            CHECK(has(err, "sm_120") && has(err, "Blackwell") && has(err, "not supported by Inferrum old-GPU builds"));
            CHECK(cuda_caps_from_props(make_props(0, "", 12, 1), caps, &err).status == Status::Refused);
            CHECK(has(err, "sm_121") && has(err, "Blackwell"));
            CHECK(cuda_caps_from_props(make_props(0, "", 5, 2), caps, &err).status == Status::Refused);
            CHECK(has(err, "sm_52") && has(err, "not a supported Inferrum CUDA target"));
            CHECK(cuda_caps_from_props(make_props(0, "", 0, 0), caps, &err).status == Status::Refused);
            CHECK(has(err, "unknown compute capability"));
            // out is cleared even when pre-populated
            caps.cc_major = 9;
            caps.sms = 123;
            CHECK(cuda_caps_from_props(make_props(0, "", 8, 9), caps, &err).status == Status::Refused);
            CHECK(caps.cc_major == 0 && caps.cc_minor == 0 && caps.sms == 0);
        }
        // tensor compatibility: homogeneous backend family only; mixed sm86+sm75 refused
        CHECK(core::cuda_cc_tensor_compatible(8, 6, 8, 0));
        CHECK(core::cuda_cc_tensor_compatible(8, 6, 8, 6));
        CHECK(core::cuda_cc_tensor_compatible(7, 5, 7, 5));
        CHECK(core::cuda_cc_tensor_compatible(6, 1, 6, 0));
        CHECK(!core::cuda_cc_tensor_compatible(8, 6, 7, 5));
        CHECK(!core::cuda_cc_tensor_compatible(8, 6, 8, 9));
        CHECK(!core::cuda_cc_tensor_compatible(12, 0, 12, 0));
        // refusal reason strings
        CHECK(core::cuda_cc_unsupported_reason(8, 6).empty());
        CHECK(has(core::cuda_cc_unsupported_reason(8, 9), "Ada") &&
              has(core::cuda_cc_unsupported_reason(8, 9), profile_name(prof)));
        CHECK(has(core::cuda_cc_unsupported_reason(12, 0), "Blackwell"));
        if (!legacy) {
            CHECK(has(core::cuda_cc_unsupported_reason(6, 1), "legacy-profile target"));
            CHECK(has(core::cuda_cc_unsupported_reason(6, 1), "modern"));
        }
        // package hint keeps upstream explicit-build behavior for upstream tests
        CHECK(has(core::cuda_cc_package_hint(12, 1, 120), "integrated Blackwell"));
        CHECK(has(core::cuda_cc_package_hint(12, 0, 121), "discrete Blackwell"));
        CHECK(core::cuda_cc_package_hint(12, 0, 120).empty());
        CHECK(core::cuda_cc_package_hint(12, 1, 121).empty());
        CHECK(core::cuda_cc_package_hint(8, 9, 120).empty());
        CHECK(has(core::cuda_cc_package_hint(8, 9, 0), "Ada"));
    } else {
        // Upstream single-CC build: old behavior preserved and the backend probe refuses explicitly.
        CHECK(core::cuda_cc_is_ours(core::kCudaCCMajor, core::kCudaCCMinor));
        CHECK(!core::cuda_cc_is_ours(8, 6) && !core::cuda_cc_is_ours(8, 9));
        CHECK(core::cuda_cc_peer_compiled(core::kCudaCCMajor, core::kCudaCCMinor));
        CHECK_STR(core::cuda_cc_profile_name(), "upstream");
        CHECK(core::cuda_cc_tensor_compatible(core::kCudaCCMajor, core::kCudaCCMinor, core::kCudaCCMajor, core::kCudaCCMinor));
        CHECK(!core::cuda_cc_tensor_compatible(8, 6, 8, 6));
        DeviceCaps caps;
        std::string err;
        const Result r = cuda_caps_from_props(make_props(0, "RTX 3070", 8, 6), caps, &err);
        CHECK(r.status == Status::Refused && has(err, "upstream single-CC profile"));
        // upstream Blackwell package hints unchanged
        CHECK(has(core::cuda_cc_package_hint(12, 1, 120), "integrated Blackwell"));
        CHECK(has(core::cuda_cc_package_hint(12, 0, 121), "discrete Blackwell"));
        CHECK(core::cuda_cc_package_hint(12, 0, 120).empty());
        CHECK(core::cuda_cc_package_hint(8, 9, 120).empty());
    }
    CHECK(prof != Profile::Unknown);
}

void test_backend_selection_and_mixed_plan() {
    using namespace basalt::backend::cuda;
    OpTable amp_ops, tur_ops;
    test::install_stub_ops(amp_ops, true, true);
    test::install_stub_ops(tur_ops, true, true);
    Backend amp = make_backend("cuda-ampere", &amp_ops, &supports_ampere, &open_ampere, &close_ampere);
    Backend tur = make_backend("cuda-turing", &tur_ops, &supports_turing, &open_turing, &close_turing);
    const Backend* candidates[] = {&amp, &tur};

    const DeviceCaps c86 = cuda::cuda_caps_for(cuda::CudaArch::Sm86);
    const DeviceCaps c80 = cuda::cuda_caps_for(cuda::CudaArch::Sm80);
    const DeviceCaps c75 = cuda::cuda_caps_for(cuda::CudaArch::Sm75);
    const DeviceCaps c61 = cuda::cuda_caps_for(cuda::CudaArch::Sm61);
    const DeviceCaps c89 = [] {
        DeviceCaps c;
        c.cc_major = 8;
        c.cc_minor = 9;
        c.name = "RTX 4090";
        return c;
    }();

    // Per-device selection among compiled arch backends: sm86 -> ampere, sm75 -> turing.
    {
        const Backend* chosen = nullptr;
        std::string err;
        CHECK(select_backend_from(candidates, c86, chosen, err).ok() && chosen == &amp);
        chosen = nullptr;
        CHECK(select_backend_from(candidates, c75, chosen, err).ok() && chosen == &tur);
        chosen = nullptr;
        CHECK(select_backend_from(candidates, c80, chosen, err).ok() && chosen == &amp);
        // unsupported card: actionable refusal naming device + every candidate reason
        chosen = nullptr;
        const Result r = select_backend_from(candidates, c61, chosen, err);
        CHECK(r.status == Status::Refused && chosen == nullptr);
        CHECK(has(err, "no compiled backend matches"));
        CHECK(has(err, "cuda-ampere") && has(err, "cuda-turing"));
        CHECK(has(err, "cc 6.1"));
        chosen = nullptr;
        const Result ada = select_backend_from(candidates, c89, chosen, err);
        CHECK(ada.status == Status::Refused && has(err, "RTX 4090") && has(err, "cc 8.9"));
        // empty table refusal
        chosen = nullptr;
        const Result empty = select_backend_from(std::span<const Backend* const>{}, c86, chosen, err);
        CHECK(empty.status == Status::Refused && has(err, "no backend is compiled into this binary"));
    }

    // create_device calls open_device once per device and binds the backend.
    std::unique_ptr<Device> d86, d80, d75;
    std::string err;
    CHECK(create_device(amp, c86, d86, &err).ok());
    CHECK(d86 != nullptr && g_amp_opens == 1);
    CHECK_STR(d86->backend_name(), "cuda-ampere");
    CHECK(d86->caps().cc_major == 8 && d86->caps().cc_minor == 6);
    CHECK(create_device(amp, c80, d80, &err).ok());
    CHECK(create_device(tur, c75, d75, &err).ok());
    CHECK(g_amp_opens == 2 && g_tur_opens == 1);
    {
        Backend bad = make_backend("cuda-broken", &amp_ops, &supports_ampere, &open_failing, nullptr);
        std::unique_ptr<Device> failed;
        const Result r = create_device(bad, c86, failed, &err);
        CHECK(r.status == Status::Refused && has(err, "simulated open failure") && failed == nullptr);
    }

    // Mixed-arch plan: sm86 (ampere) + sm75 (turing) both satisfy the stages; not homogeneous, peer/split eligible.
    Requirements req;
    req.stages = stage_bit(StageId::Attention) | stage_bit(StageId::Moe) | stage_bit(StageId::Router);
    req.capture = CapturePolicy{RunMode::Eager, true};
    {
        std::vector<Device*> devices = {d86.get(), d75.get()};
        MultiDevicePlan plan;
        const Result r = plan_multi_device(devices, req, plan);
        CHECK(r.ok());
        CHECK(plan.cards.size() == 2 && plan.cards[0].device == d86.get() && plan.cards[1].device == d75.get());
        CHECK(plan.cards[1].ops == &tur_ops);
        CHECK(!plan.homogeneous);
        CHECK(has(plan.summary, "cuda-ampere") && has(plan.summary, "cuda-turing"));
    }
    // Homogeneous plan: two devices on the same backend object (even sm86 + sm80) are homogeneous.
    {
        std::vector<Device*> devices = {d86.get(), d80.get()};
        MultiDevicePlan plan;
        CHECK(plan_multi_device(devices, req, plan).ok());
        CHECK(plan.homogeneous);
        CHECK(has(plan.summary, "cuda-ampere"));
        CHECK(!has(plan.summary, "cuda-turing"));
    }
    // Missing stage on one card names that card and the stage.
    {
        tur_ops.moe.info.available = false;
        std::vector<Device*> devices = {d86.get(), d75.get()};
        MultiDevicePlan plan;
        const Result r = plan_multi_device(devices, req, plan);
        CHECK(r.status == Status::Refused);
        CHECK(has(r.message, "card 1") && has(r.message, "moe stage is unavailable") && has(r.message, "cuda-turing"));
        tur_ops.moe.info.available = true;
    }
    // Capture policy: non-capturable stage refused in Captured strict mode, allowed in Eager mode.
    {
        amp_ops.attention.info.capturable = false;
        Requirements captured = req;
        captured.capture = CapturePolicy{RunMode::Captured, true};
        std::vector<Device*> devices = {d86.get(), d75.get()};
        MultiDevicePlan plan;
        const Result r = plan_multi_device(devices, captured, plan);
        CHECK(r.status == Status::Refused && has(r.message, "attention stage is not graph-capturable"));
        CHECK(plan_multi_device(devices, req, plan).ok());
        amp_ops.attention.info.capturable = true;
    }
    // Extension stage is only present when the backend provides an extension hook.
    {
        std::string why;
        CHECK(check_stage_support(amp_ops, stage_bit(StageId::Extension), req.capture, why).status == Status::Refused);
        CHECK(has(why, "extension stage is unavailable"));
    }

    // Destruction order: Devices close through their own backend hook when destroyed.
    d75.reset();
    CHECK(g_tur_closes == 1 && g_tur_opens == 1);
    d80.reset();
    d86.reset();
    CHECK(g_amp_closes == 2);
}

void test_mixed_arch_capability_helpers() {
    using namespace basalt::backend::cuda;
    // Caps from props (old-GPU profiles) agree with DeviceCaps used for backend choice.
    if (compiled_profile() == Profile::Legacy || compiled_profile() == Profile::Modern) {
        DeviceCaps c86, c75, c61;
        CHECK(cuda_caps_from_props(make_props(0, "RTX 3070", 8, 6), c86).ok());
        CHECK(cuda_caps_from_props(make_props(1, "RTX 2070 SUPER", 7, 5), c75).ok());
        c61 = cuda::cuda_caps_for(cuda::CudaArch::Sm61);
        CHECK(c86.cc_major == 8 && c86.cc_minor == 6 && c75.cc_major == 7 && c75.cc_minor == 5);
        CHECK(!core::cuda_cc_tensor_compatible(c86.cc_major, c86.cc_minor, c75.cc_major, c75.cc_minor));
        CHECK(core::cuda_cc_backend_family(c86.cc_major, c86.cc_minor) != nullptr);
        CHECK_STR(core::cuda_cc_backend_family(8, 6), "ampere");
        CHECK_STR(core::cuda_cc_backend_family(7, 5), "turing");
        (void) c61;
    }
}

}  // namespace

int main() {
    test_arch_traits_and_caps_mapping();
    test_backend_selection_and_mixed_plan();
    test_mixed_arch_capability_helpers();
    if (g_failures != 0) {
        std::printf("host_gating_test: %d failures\n", g_failures);
        return 1;
    }
    std::printf("host_gating_test: ok\n");
    return 0;
}
