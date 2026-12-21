// tests/backend/backend_plan_test.cpp - form resolution, capture policy, plan prepare and mixed-arch helpers (host only).
#include "fake_backend.hpp"

#include "backend/common/cpu_bridge.hpp"

#include <array>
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

struct SupportConfig {
    QuantFormat native_fmt = QuantFormat::Unknown;
    QuantFormat decode_fmt = QuantFormat::Unknown;
    QuantFormat repack_fmt = QuantFormat::Unknown;
    QuantFormat alt_native_fmt = QuantFormat::Unknown;
    QuantFormat alt_decode_fmt = QuantFormat::Unknown;
    int calls = 0;
    int resolve_calls = 0;
    Result resolve_result{};
    QuantFormat resolved_fmt = QuantFormat::Unknown;
    FormAction seen_action = FormAction::Refuse;
    QuantFormat seen_source = QuantFormat::Unknown;
    TensorRole seen_role = TensorRole::Dense;
    void* fake_repacked = nullptr;
};

SupportConfig g_support;
int g_release_calls = 0;

SupportLevel cfg_supports_format(Device&, QuantFormat fmt, TensorRole) {
    ++g_support.calls;
    if (fmt == g_support.native_fmt) return SupportLevel::Native;
    if (fmt == g_support.decode_fmt) return SupportLevel::Decode;
    if (fmt == g_support.repack_fmt) return SupportLevel::Repack;
    if (fmt == g_support.alt_native_fmt) return SupportLevel::Native;
    if (fmt == g_support.alt_decode_fmt) return SupportLevel::Decode;
    return SupportLevel::None;
}

Result cfg_resolve_weight(Device&, const FormRequest& req, FormAction action, WeightPlan& plan) {
    ++g_support.resolve_calls;
    g_support.seen_action = action;
    g_support.seen_source = req.source.fmt;
    g_support.seen_role = req.role;
    if (!g_support.resolve_result.ok()) return g_support.resolve_result;
    plan.device_fmt = g_support.resolved_fmt;
    plan.backend_tag = 0xABC;
    if (action == FormAction::Repack) {
        plan.repacked = g_support.fake_repacked;
        plan.repacked_bytes = 4096;
    }
    return {};
}

void cfg_release_weight(Device&, WeightPlan&) { ++g_release_calls; }

void reset_support() {
    g_support = SupportConfig{};
    g_release_calls = 0;
}

WeightView make_view(QuantFormat fmt, int64_t rows = 16, int64_t cols = 32, const void* data = nullptr) {
    WeightView v;
    v.fmt = fmt;
    v.rows = rows;
    v.cols = cols;
    v.data = data;
    v.row_bytes = cols;
    v.bytes = rows * cols;
    return v;
}

}  // namespace

int run_backend_plan_test() {
    fails = 0;
    using namespace basalt::backend::test;

    // ================= form resolution =================
    {
        reset_fake_counters();
        reset_support();
        g_support.native_fmt = QuantFormat::Q8_0;
        g_support.decode_fmt = QuantFormat::Q4_K;
        g_support.repack_fmt = QuantFormat::Q2_K;
        g_support.alt_native_fmt = QuantFormat::NVFP4;

        FakeBackend fb;
        init_fake_backend(fb, "fake-ampere", 8, 6);
        fb.ops.codec.supports_format = &cfg_supports_format;
        fb.ops.codec.resolve_weight = nullptr;  // default pure-host resolution
        std::unique_ptr<Device> device;
        check(make_fake_device(fb, fake_caps("RTX 3070", 8, 6), device).ok() && device != nullptr, "device open");

        // 1. native source
        {
            const char placeholder = 0;
            FormRequest req;
            req.source = make_view(QuantFormat::Q8_0, 4, 8, &placeholder);
            req.role = TensorRole::Dense;
            FormChoice choice;
            Result r = resolve_weight(*device, req, choice);
            check(r.ok() && choice.action == FormAction::Native, "native source resolved Native");
            check(choice.plan.source_fmt == QuantFormat::Q8_0 && choice.plan.device_fmt == QuantFormat::Q8_0 &&
                      choice.plan.data == &placeholder && choice.plan.rows == 4 && choice.plan.cols == 8,
                  "native plan copies source view fields");
            check(choice.reason.empty(), "native choice has no refusal reason");
            check(g_support.resolve_calls == 0, "no resolve hook call when none installed");
        }

        // 2. alternative native
        {
            const char primary = 0, alt = 0;
            WeightView alt_view = make_view(QuantFormat::NVFP4, 4, 8, &alt);
            FormRequest req;
            req.source = make_view(QuantFormat::Q4_0, 4, 8, &primary);
            req.alternative = &alt_view;
            FormChoice choice;
            Result r = resolve_weight(*device, req, choice);
            check(r.ok() && choice.action == FormAction::Alternative, "alternative native chosen");
            check(choice.plan.source_fmt == QuantFormat::NVFP4 && choice.plan.data == &alt,
                  "alternative plan uses alternative view");
            req.policy.allow_alternative = false;
            r = resolve_weight(*device, req, choice);
            check(r.status == Status::Refused && choice.action == FormAction::Refuse,
                  "alternative disabled refuses");
            check(contains(choice.reason, "Q4_0") && contains(choice.reason, "dense") &&
                      contains(choice.reason, "fake-ampere"),
                  "refusal names format/role/backend");
        }

        // 3. decode policy
        {
            FormRequest req;
            req.source = make_view(QuantFormat::Q4_K);
            FormChoice choice;
            Result r = resolve_weight(*device, req, choice);
            check(r.ok() && choice.action == FormAction::Decode, "decode source chosen when allowed");
            check(choice.plan.device_fmt == QuantFormat::Q4_K, "decode keeps source format as device fmt");
            req.policy.allow_decode = false;
            r = resolve_weight(*device, req, choice);
            check(r.status == Status::Refused && choice.action == FormAction::Refuse &&
                      contains(choice.reason, "allow_decode=false"),
                  "decode disabled refuses with policy in reason");
        }

        // 4. repack policy and hooks
        {
            FormRequest req;
            req.source = make_view(QuantFormat::Q2_K);
            FormChoice choice;
            Result r = resolve_weight(*device, req, choice);
            check(r.status == Status::Refused && contains(choice.reason, "allow_repack=false"),
                  "repack disabled by default refuses");
            req.policy.allow_repack = true;
            r = resolve_weight(*device, req, choice);
            check(r.ok() && choice.action == FormAction::Repack, "repack with stub repack_weight succeeds");
            fb.ops.codec.repack_weight = nullptr;
            r = resolve_weight(*device, req, choice);
            check(r.status == Status::Refused &&
                      contains(choice.reason, "no resolve_weight/repack_weight"),
                  "repack without hooks refuses");
            fb.ops.codec.repack_weight = &fake_repack_weight;
        }

        // 5. resolve_weight refinement / failure
        {
            fb.ops.codec.resolve_weight = &cfg_resolve_weight;
            g_support.resolved_fmt = QuantFormat::Q8P;
            const char placeholder = 0;
            g_support.fake_repacked = const_cast<char*>(&placeholder);
            FormRequest req;
            req.source = make_view(QuantFormat::Q2_K);
            req.role = TensorRole::ExpertDown;
            req.policy.allow_repack = true;
            FormChoice choice;
            Result r = resolve_weight(*device, req, choice);
            check(r.ok() && choice.action == FormAction::Repack, "resolve hook repack ok");
            check(g_support.resolve_calls == 1 && g_support.seen_action == FormAction::Repack &&
                      g_support.seen_source == QuantFormat::Q2_K && g_support.seen_role == TensorRole::ExpertDown,
                  "resolve hook sees chosen view/action/role");
            check(choice.plan.device_fmt == QuantFormat::Q8P && choice.plan.backend_tag == 0xABC &&
                      choice.plan.repacked == const_cast<char*>(&placeholder) && choice.plan.repacked_bytes == 4096,
                  "resolve hook refines plan fields");

            fb.ops.codec.release_weight = &cfg_release_weight;
            release_weight(*device, choice.plan);
            check(g_release_calls == 1 && choice.plan.repacked == nullptr && choice.plan.repacked_bytes == 0,
                  "release_weight invokes hook and clears repacked");

            // resolve hook failure propagates
            g_support.resolve_result = error("cannot repack on this GPU");
            r = resolve_weight(*device, req, choice);
            check(r.status == Status::Error && r.message == "cannot repack on this GPU" &&
                      choice.action == FormAction::Refuse && choice.plan.data == nullptr,
                  "resolve hook failure propagates and clears plan");
            g_support.resolve_result = {};
        }

        // 6. unknown source format / missing codec
        {
            fb.ops.codec.resolve_weight = nullptr;
            FormRequest req;
            req.source = make_view(QuantFormat::Unknown);
            FormChoice choice;
            Result r = resolve_weight(*device, req, choice);
            check(r.status == Status::Refused && contains(choice.reason, "Unknown"), "Unknown format refuses");

            fb.ops.codec.info.available = false;
            req.source = make_view(QuantFormat::Q8_0);
            r = resolve_weight(*device, req, choice);
            check(r.status == Status::NotImplemented && contains(choice.reason, "no codec format support"),
                  "missing codec returns NotImplemented");
            fb.ops.codec.info.available = true;
            fb.ops.codec.supports_format = nullptr;
            r = resolve_weight(*device, req, choice);
            check(r.status == Status::NotImplemented, "null supports_format returns NotImplemented");
            fb.ops.codec.supports_format = &cfg_supports_format;
        }
    }

    // ================= codec support query helpers =================
    {
        reset_fake_counters();
        reset_support();
        g_support.native_fmt = QuantFormat::Q8_0;
        g_support.decode_fmt = QuantFormat::Q4_K;
        FakeBackend fb;
        init_fake_backend(fb, "fake-ampere", 8, 6);
        fb.ops.codec.supports_format = &cfg_supports_format;
        std::unique_ptr<Device> device;
        check(make_fake_device(fb, fake_caps("RTX 3070", 8, 6), device).ok(), "device for support helper");
        check(device_support_level(*device, QuantFormat::Q8_0, TensorRole::Dense) == SupportLevel::Native,
              "device_support_level native");
        check(device_support_level(*device, QuantFormat::Q4_K, TensorRole::Dense) == SupportLevel::Decode,
              "device_support_level decode");
        check(device_support_level(*device, QuantFormat::Q4_0, TensorRole::Dense) == SupportLevel::None,
              "device_support_level unsupported");
        check(device_supports_kv(*device, KvFormat::F16) && device_supports_kv(*device, KvFormat::INT8) &&
                  !device_supports_kv(*device, KvFormat::FP8),
              "device_supports_kv follows codec hook");
        fb.ops.codec.info.available = false;
        check(device_support_level(*device, QuantFormat::Q8_0, TensorRole::Dense) == SupportLevel::None &&
                  !device_supports_kv(*device, KvFormat::F16),
              "support helpers return none/false when codec unavailable");
    }

    // ================= capture policy / plan validation / prepare =================
    {
        reset_fake_counters();
        reset_support();
        g_support.native_fmt = QuantFormat::Q8_0;
        FakeBackend fb;
        init_fake_backend(fb, "fake-ampere", 8, 6);
        std::unique_ptr<Device> device;
        check(make_fake_device(fb, fake_caps("RTX 3070", 8, 6), device).ok(), "device open for plan test");

        AttentionPlan attention;
        attention.ops = &device->ops().attention;
        MoePlan moe;
        moe.ops = &device->ops().moe;
        RouterPlan router;
        router.ops = &device->ops().router;
        HeadPlan head;
        head.ops = &device->ops().head;
        SamplePlan sample;
        sample.ops = &device->ops().sample;
        StagePlan plan;
        plan.attention = &attention;
        plan.moe = &moe;
        plan.router = &router;
        plan.head = &head;
        plan.sample = &sample;

        check(populated_stages(plan) == (stage_bit(StageId::Attention) | stage_bit(StageId::Router) |
                                         stage_bit(StageId::Moe) | stage_bit(StageId::Head) |
                                         stage_bit(StageId::Sample)),
              "populated_stages bitmask");

        const StageMask all = available_stages(device->ops());
        check((all & (stage_bit(StageId::Attention) | stage_bit(StageId::Router) | stage_bit(StageId::Moe) |
                      stage_bit(StageId::Ffn) | stage_bit(StageId::Mixer) | stage_bit(StageId::Prompt) |
                      stage_bit(StageId::Verify) | stage_bit(StageId::Head) | stage_bit(StageId::Sample) |
                      stage_bit(StageId::Drafter) | stage_bit(StageId::Codec) | stage_bit(StageId::CpuExpert) |
                      stage_bit(StageId::Vision))) ==
                  (stage_bit(StageId::Attention) | stage_bit(StageId::Router) | stage_bit(StageId::Moe) |
                   stage_bit(StageId::Ffn) | stage_bit(StageId::Mixer) | stage_bit(StageId::Prompt) |
                   stage_bit(StageId::Verify) | stage_bit(StageId::Head) | stage_bit(StageId::Sample) |
                   stage_bit(StageId::Drafter) | stage_bit(StageId::Codec) | stage_bit(StageId::CpuExpert) |
                   stage_bit(StageId::Vision)),
              "available_stages includes all stub stages");
        check(!has_stage(all, StageId::Extension), "extension absent without hook");
        check(capturable_stages(device->ops()) == all, "all stub stages capturable");

        CapturePolicy eager;
        CapturePolicy captured;
        captured.mode = RunMode::Captured;
        CapturePolicy captured_lax;
        captured_lax.mode = RunMode::Captured;
        captured_lax.strict = false;

        Result r = validate_stage_plan(*device, plan, eager);
        check(r.ok(), "eager plan validates");
        fake_counters.prepare = 0;
        r = prepare_stage_plan(*device, plan, eager, Stream{});
        check(r.ok() && fake_counters.prepare == 1, "prepare invokes backend hook once");
        r = validate_stage_plan(*device, plan, captured);
        check(r.ok(), "captured plan validates with capturable ops");

        // uncapturable op
        fb.ops.attention.info.capturable = false;
        r = validate_stage_plan(*device, plan, captured);
        check(r.status == Status::Refused && contains(r.message, "attention") &&
                  contains(r.message, "graph-capturable"),
              "uncapturable attention refused in captured mode");
        check(validate_stage_plan(*device, plan, captured_lax).ok(), "lax captured mode allows uncapturable");
        check(validate_stage_plan(*device, plan, eager).ok(), "eager mode allows uncapturable");
        fake_counters.prepare = 0;
        r = prepare_stage_plan(*device, plan, captured, Stream{});
        check(r.status == Status::Refused && fake_counters.prepare == 0,
              "prepare does not warm hook when validation refuses");
        check(!has_stage(capturable_stages(device->ops()), StageId::Attention) &&
                  has_stage(available_stages(device->ops()), StageId::Attention),
              "capturable_stages excludes uncapturable op while available keeps it");
        fb.ops.attention.info.capturable = true;

        // availability / missing callback / wrong ops / null ops
        fb.ops.moe.info.available = false;
        r = validate_stage_plan(*device, plan, eager);
        check(r.status == Status::Refused && contains(r.message, "moe") && contains(r.message, "unavailable"),
              "unavailable stage refused");
        check(!has_stage(available_stages(device->ops()), StageId::Moe), "available_stages excludes unavailable");
        fb.ops.moe.info.available = true;
        fb.ops.moe.decode = nullptr;
        r = validate_stage_plan(*device, plan, eager);
        check(r.status == Status::Error && contains(r.message, "decode") && contains(r.message, "null"),
              "available stage with null callback is an error");
        fb.ops.moe.decode = &fake_moe_decode;

        FakeBackend other;
        init_fake_backend(other, "fake-other", 8, 6);
        StagePlan wrong_plan = plan;
        AttentionPlan foreign;
        foreign.ops = &other.ops.attention;
        wrong_plan.attention = &foreign;
        r = validate_stage_plan(*device, wrong_plan, eager);
        check(r.status == Status::Error && contains(r.message, "do not belong"),
              "plan ops from another device rejected");

        StagePlan null_ops_plan = plan;
        AttentionPlan no_ops;
        no_ops.ops = nullptr;
        null_ops_plan.attention = &no_ops;
        r = validate_stage_plan(*device, null_ops_plan, eager);
        check(r.status == Status::Error && contains(r.message, "null ops"), "null ops pointer is an error");

        // prepare hook failure propagates
        fake_counters.prepare_status = Status::Refused;
        fake_counters.prepare_message = "warm failed";
        r = prepare_stage_plan(*device, plan, eager, Stream{});
        check(r.status == Status::Refused && r.message == "warm failed", "prepare hook failure propagates");
        fake_counters.prepare_status = Status::Ok;
        fake_counters.prepare_message.clear();

        // device without capture support
        std::unique_ptr<Device> no_capture_device;
        DeviceCaps no_capture_caps = fake_caps("RTX 3070", 8, 6);
        no_capture_caps.graph_capture = false;
        check(make_fake_device(fb, no_capture_caps, no_capture_device).ok(), "open no-capture device");
        AttentionPlan nc_attention;
        nc_attention.ops = &no_capture_device->ops().attention;
        StagePlan nc_plan;
        nc_plan.attention = &nc_attention;
        r = validate_stage_plan(*no_capture_device, nc_plan, captured);
        check(r.status == Status::Refused && contains(r.message, "graph capture"),
              "captured validation refuses device without capture support");
        check(validate_stage_plan(*no_capture_device, nc_plan, eager).ok(),
              "eager validation allows no-capture device");
    }

    // ================= check_stage_support =================
    {
        reset_fake_counters();
        FakeBackend fb;
        init_fake_backend(fb, "fake-ampere", 8, 6);
        std::unique_ptr<Device> device;
        check(make_fake_device(fb, fake_caps("RTX 3070", 8, 6), device).ok(), "device open for support test");
        std::string err;
        CapturePolicy eager;
        Result r = check_stage_support(device->ops(), StageId::Attention | StageId::Moe | StageId::Codec, eager, err);
        check(r.ok() && err.empty(), "stage support accepts available stages");

        CapturePolicy captured;
        captured.mode = RunMode::Captured;
        fb.ops.router.info.capturable = false;
        r = check_stage_support(device->ops(), StageId::Router | StageId::Head, captured, err);
        check(r.status == Status::Refused && contains(err, "router") && contains(err, "graph-capturable"),
              "stage support capture policy refuses uncapturable stage");
        r = check_stage_support(device->ops(), StageId::Router, eager, err);
        check(r.ok(), "eager support accepts uncapturable stage");

        fb.ops.ffn.info.available = false;
        r = check_stage_support(device->ops(), StageId::Ffn, eager, err);
        check(r.status == Status::Refused && contains(err, "ffn") && contains(err, "unavailable"),
              "stage support refuses unavailable stage");

        r = check_stage_support(device->ops(), StageId::Extension, eager, err);
        check(r.status == Status::Refused && contains(err, "extension"), "extension stage requires hook");
        fb.ops.extension = [](const char*, uint32_t) -> const void* { return nullptr; };
        check(check_stage_support(device->ops(), StageId::Extension, captured, err).ok(),
              "extension hook satisfies extension stage (host lookup)");
        check(has_stage(available_stages(device->ops()), StageId::Extension), "extension counted available");

        OpTable bad = device->ops();
        bad.api_version = kStageApiVersion + 1;
        r = check_stage_support(bad, StageId::Ffn, eager, err);
        check(r.status == Status::Error && contains(err, "api_version"), "op table api version mismatch is error");
    }

    // ================= mixed-arch planning =================
    {
        reset_fake_counters();
        FakeBackend ampere, turing;
        init_fake_backend(ampere, "fake-ampere", 8, 6);
        init_fake_backend(turing, "fake-turing", 7, 5);
        std::unique_ptr<Device> dev_a, dev_t, dev_t2;
        check(make_fake_device(ampere, fake_caps("RTX 3070", 8, 6), dev_a).ok(), "ampere device");
        check(make_fake_device(turing, fake_caps("RTX 2070 SUPER", 7, 5), dev_t).ok(), "turing device");
        Requirements req;
        req.stages = StageId::Attention | StageId::Moe | StageId::Ffn | StageId::Codec;
        MultiDevicePlan mixed;
        Result r = plan_multi_device(std::array<Device*, 2>{dev_a.get(), dev_t.get()}, req, mixed);
        check(r.ok() && mixed.cards.size() == 2 && !mixed.homogeneous, "mixed-arch plan succeeds non-homogeneous");
        check(mixed.cards[0].ops == &dev_a->ops() && mixed.cards[1].ops == &dev_t->ops() &&
                  mixed.cards[0].ops != mixed.cards[1].ops,
              "per-card ops point at each device's backend table");
        check(contains(mixed.summary, "RTX 3070") && contains(mixed.summary, "fake-ampere") &&
                  contains(mixed.summary, "RTX 2070 SUPER") && contains(mixed.summary, "fake-turing"),
              "multi-device summary names cards and backends");

        MultiDevicePlan same;
        check(make_fake_device(ampere, fake_caps("RTX 3070 #2", 8, 6), dev_t2).ok(), "second ampere device");
        r = plan_multi_device(std::array<Device*, 2>{dev_a.get(), dev_t2.get()}, req, same);
        check(r.ok() && same.homogeneous && same.cards[0].ops == same.cards[1].ops,
              "same backend on two cards is homogeneous");

        // missing stage on card 1
        turing.ops.attention.info.available = false;
        r = plan_multi_device(std::array<Device*, 2>{dev_a.get(), dev_t.get()}, req, mixed);
        check(r.status == Status::Refused && contains(r.message, "card 1") &&
                  contains(r.message, "attention") && contains(r.message, "unavailable"),
              "missing stage on card 1 refuses naming card/stage");
        turing.ops.attention.info.available = true;

        // capture policy on mixed arch
        Requirements captured = req;
        captured.capture.mode = RunMode::Captured;
        turing.ops.moe.info.capturable = false;
        r = plan_multi_device(std::array<Device*, 2>{dev_a.get(), dev_t.get()}, captured, mixed);
        check(r.status == Status::Refused && contains(r.message, "card 1") &&
                  contains(r.message, "moe") && contains(r.message, "graph-capturable"),
              "mixed-arch captured requirement refuses uncapturable card op");
        turing.ops.moe.info.capturable = true;
        r = plan_multi_device(std::array<Device*, 2>{dev_a.get(), dev_t.get()}, captured, mixed);
        check(r.ok() && mixed.cards.size() == 2, "mixed-arch captured requirement succeeds when capturable");

        // device without capture support
        FakeBackend nc;
        init_fake_backend(nc, "fake-nc", 8, 6);
        std::unique_ptr<Device> dev_nc;
        DeviceCaps nc_caps = fake_caps("NoCapture", 8, 6);
        nc_caps.graph_capture = false;
        check(make_fake_device(nc, nc_caps, dev_nc).ok(), "no-capture device for mixed plan");
        r = plan_multi_device(std::array<Device*, 1>{dev_nc.get()}, captured, mixed);
        check(r.status == Status::Refused && contains(r.message, "card 0") &&
                  contains(r.message, "does not support graph capture"),
              "captured mixed plan refuses no-capture card");

        // empty / null device lists
        const std::array<Device*, 0> no_devices{};
        r = plan_multi_device(no_devices, req, mixed);
        check(r.status == Status::Refused && contains(r.message, "no devices"), "empty device list refuses");
        r = plan_multi_device(std::array<Device*, 1>{nullptr}, req, mixed);
        check(r.status == Status::Error && contains(r.message, "null"), "null device entry is an error");
    }

    // ================= CpuBridge =================
    {
        reset_fake_counters();
        FakeBackend fb;
        init_fake_backend(fb, "fake-ampere", 8, 6);
        std::unique_ptr<Device> device;
        check(make_fake_device(fb, fake_caps("RTX 3070", 8, 6), device).ok(), "device for cpu bridge");
        CpuBridge bridge;
        check(!bridge.available(), "default bridge unavailable");
        CpuExpertPlan expert_plan;
        CpuExpertArgs args;
        args.plan = &expert_plan;
        check(bridge.decode(args).status == Status::NotImplemented, "closed bridge decode NotImplemented");
        check(bridge.prompt(args).status == Status::NotImplemented, "closed bridge prompt NotImplemented");

        Result r = CpuBridge::open(*device, bridge);
        check(r.ok() && bridge.available() && bridge.ops() == &device->ops().cpu, "cpu bridge opens with cpu ops");
        float dummy = 0.0f;
        args.x = &dummy;
        args.out = &dummy;
        args.rows = 1;
        r = bridge.decode(args);
        check(r.ok() && fake_counters.cpu_decode == 1 && fake_counters.last_cpu_decode_called,
              "cpu bridge decode dispatches to ops with args");
        r = bridge.prompt(args);
        check(r.ok() && fake_counters.cpu_prompt == 1 && fake_counters.last_cpu_prompt_called,
              "cpu bridge prompt dispatches to ops with args");

        fb.ops.cpu.info.available = false;
        CpuBridge closed;
        r = CpuBridge::open(*device, closed);
        check(r.status == Status::NotImplemented && !closed.available() &&
                  contains(r.message, "CPU expert ops"),
              "cpu bridge open reports missing cpu ops");
    }

    return fails ? 1 : 0;
}

int main() { return run_backend_plan_test(); }
