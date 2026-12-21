// tests/backend/fake_backend.hpp - host-only fake backend/op table fixtures for backend boundary unit tests.
#pragma once

#include "basalt/backend/backend.hpp"
#include "basalt/backend/device.hpp"
#include "basalt/backend/ext.hpp"
#include "basalt/backend/ops.hpp"
#include "basalt/backend/plan.hpp"

#include <memory>
#include <string>

namespace basalt::backend::test {

struct FakeCounters {
    int open = 0;
    int close = 0;
    int prepare = 0;
    int cpu_decode = 0;
    int cpu_prompt = 0;
    int resolve = 0;
    Status prepare_status = Status::Ok;
    std::string prepare_message;
    QuantFormat last_resolve_fmt = QuantFormat::Unknown;
    FormAction last_resolve_action = FormAction::Refuse;
    bool last_cpu_decode_called = false;
    bool last_cpu_prompt_called = false;
};

inline FakeCounters fake_counters;

inline void reset_fake_counters() { fake_counters = FakeCounters{}; }

inline SupportLevel fake_supports_format(Device&, QuantFormat fmt, TensorRole) {
    if (fmt == QuantFormat::Unknown) return SupportLevel::None;
    return SupportLevel::Native;
}

inline bool fake_supports_kv(Device&, KvFormat fmt) {
    return fmt == KvFormat::F16 || fmt == KvFormat::INT8;
}

inline Result fake_quantize_act(Device&, const QuantizeArgs&) { return {}; }
inline Result fake_dequantize_rows(Device&, const DequantizeArgs&) { return {}; }
inline Result fake_repack_weight(Device&, const RepackArgs&) { return {}; }
inline Result fake_kv_encode(Device&, const KvCacheView&, const float*, int64_t, Stream) { return {}; }
inline Result fake_kv_decode(Device&, const KvCacheView&, float*, int64_t, Stream) { return {}; }
inline void fake_release_weight(Device&, WeightPlan&) {}

inline Result fake_attention_decode(Device&, const AttentionPlan&, const AttentionDecodeArgs&) { return {}; }
inline Result fake_attention_prompt(Device&, const AttentionPlan&, const AttentionPromptArgs&) { return {}; }
inline Result fake_attention_batch(Device&, const AttentionPlan&, const AttentionBatchArgs&) { return {}; }

inline Result fake_router_topk(Device&, const RouterPlan&, const float*, int, RouterOut&, Scratch, Stream) { return {}; }

inline Result fake_moe_decode(Device&, const MoePlan&, const MoeDecodeArgs&) { return {}; }
inline Result fake_moe_prompt(Device&, const MoePlan&, const MoePromptArgs&) { return {}; }

inline Result fake_ffn_decode(Device&, const FfnPlan&, const FfnDecodeArgs&) { return {}; }
inline Result fake_ffn_prompt(Device&, const FfnPlan&, const FfnPromptArgs&) { return {}; }

inline Result fake_mixer_step(Device&, const MixerPlan&, const MixerArgs&) { return {}; }
inline Result fake_mixer_chunk(Device&, const MixerPlan&, const MixerArgs&) { return {}; }

inline Result fake_prompt_plan_chunk(Device&, const PromptShape&, PromptPlan&) { return {}; }
inline Result fake_prompt_run_chunk(Device&, const PromptPlan&, const PromptArgs&) { return {}; }

inline Result fake_verify_prepare(Device&, const VerifyDesc&, VerifyPlan&) { return {}; }
inline Result fake_verify_run(Device&, const VerifyPlan&, const VerifyArgs&) { return {}; }

inline Result fake_head_logits(Device&, const HeadPlan&, const HeadArgs&) { return {}; }
inline Result fake_head_logits_and_sample(Device&, const HeadPlan&, const SamplePlan&, const HeadArgs&,
                                          const SampleArgs&) {
    return {};
}
inline Result fake_sample_draw(Device&, const SamplePlan&, const SampleArgs&) { return {}; }

inline Result fake_drafter_plan(Device&, const DrafterPlan&, Scratch&) { return {}; }
inline Result fake_drafter_step(Device&, const DrafterPlan&, const DrafterArgs&) { return {}; }
inline Result fake_drafter_batch_step(Device&, const DrafterPlan&, const DrafterArgs&) { return {}; }
inline Result fake_drafter_commit(Device&, const DrafterPlan&, int, Stream) { return {}; }

inline Result fake_cpu_decode(Device&, const CpuExpertArgs& args) {
    ++fake_counters.cpu_decode;
    fake_counters.last_cpu_decode_called = args.plan != nullptr;
    return {};
}
inline Result fake_cpu_prompt(Device&, const CpuExpertArgs& args) {
    ++fake_counters.cpu_prompt;
    fake_counters.last_cpu_prompt_called = args.plan != nullptr;
    return {};
}

inline Result fake_vision_encode(Device&, const VisionPlan&, const VisionEncodeArgs&) { return {}; }

inline void set_op_info(OpInfo& info, bool available, bool capturable) {
    info.version = static_cast<uint16_t>(kStageApiVersion);
    info.available = available;
    info.capturable = capturable;
    info.deterministic = true;
}

/// Fills `ops` with available/capturable stubs for every stage, plus codec/cpu helpers.
inline void install_stub_ops(OpTable& ops, bool available = true, bool capturable = true) {
    ops = OpTable{};
    ops.api_version = kStageApiVersion;

    set_op_info(ops.codec.info, available, capturable);
    ops.codec.supports_format = &fake_supports_format;
    ops.codec.supports_kv = &fake_supports_kv;
    ops.codec.quantize_act = &fake_quantize_act;
    ops.codec.dequantize_rows = &fake_dequantize_rows;
    ops.codec.repack_weight = &fake_repack_weight;
    ops.codec.kv_encode = &fake_kv_encode;
    ops.codec.kv_decode = &fake_kv_decode;
    ops.codec.release_weight = &fake_release_weight;

    set_op_info(ops.attention.info, available, capturable);
    ops.attention.decode = &fake_attention_decode;
    ops.attention.prompt = &fake_attention_prompt;
    ops.attention.batch = &fake_attention_batch;

    set_op_info(ops.router.info, available, capturable);
    ops.router.topk = &fake_router_topk;

    set_op_info(ops.moe.info, available, capturable);
    ops.moe.decode = &fake_moe_decode;
    ops.moe.prompt = &fake_moe_prompt;

    set_op_info(ops.ffn.info, available, capturable);
    ops.ffn.decode = &fake_ffn_decode;
    ops.ffn.prompt = &fake_ffn_prompt;

    set_op_info(ops.mixer.info, available, capturable);
    ops.mixer.step = &fake_mixer_step;
    ops.mixer.chunk = &fake_mixer_chunk;

    set_op_info(ops.prompt.info, available, capturable);
    ops.prompt.plan_chunk = &fake_prompt_plan_chunk;
    ops.prompt.run_chunk = &fake_prompt_run_chunk;

    set_op_info(ops.verify.info, available, capturable);
    ops.verify.prepare = &fake_verify_prepare;
    ops.verify.run = &fake_verify_run;

    set_op_info(ops.head.info, available, capturable);
    ops.head.logits = &fake_head_logits;
    ops.head.logits_and_sample = &fake_head_logits_and_sample;

    set_op_info(ops.sample.info, available, capturable);
    ops.sample.draw = &fake_sample_draw;

    set_op_info(ops.drafter.info, available, capturable);
    ops.drafter.plan = &fake_drafter_plan;
    ops.drafter.step = &fake_drafter_step;
    ops.drafter.batch_step = &fake_drafter_batch_step;
    ops.drafter.commit = &fake_drafter_commit;

    set_op_info(ops.cpu.info, available, capturable);
    ops.cpu.decode = &fake_cpu_decode;
    ops.cpu.prompt = &fake_cpu_prompt;

    set_op_info(ops.vision.info, available, capturable);
    ops.vision.encode = &fake_vision_encode;
}

inline Result fake_open_hook(Device&) {
    ++fake_counters.open;
    return {};
}
inline void fake_close_hook(Device&) { ++fake_counters.close; }
inline Result fake_prepare_hook(Device&, StagePlan&, Stream) {
    ++fake_counters.prepare;
    if (fake_counters.prepare_status != Status::Ok) {
        return Result{fake_counters.prepare_status, fake_counters.prepare_message};
    }
    return {};
}

template <int Major, int Minor>
inline bool supports_cc(const DeviceCaps& caps) {
    return caps.kind == BackendKind::Cuda && caps.cc_major == Major && caps.cc_minor == Minor;
}

inline bool supports_any_cuda(const DeviceCaps& caps) { return caps.kind == BackendKind::Cuda; }

struct FakeBackend {
    OpTable ops;
    Backend backend;
};

/// Initializes a fake backend in place (`fb` must outlive every Device created from it).
inline void init_fake_backend(FakeBackend& fb, const char* name, int cc_major, int cc_minor,
                              bool available = true, bool capturable = true, bool with_hooks = true) {
    install_stub_ops(fb.ops, available, capturable);
    fb.backend = Backend{};
    fb.backend.kind = BackendKind::Cuda;
    fb.backend.name = name;
    fb.backend.api_version = kBackendApiVersion;
    fb.backend.ops = &fb.ops;
    if (cc_major == 8 && cc_minor == 6) fb.backend.supports_device = &supports_cc<8, 6>;
    else if (cc_major == 8 && cc_minor == 0) fb.backend.supports_device = &supports_cc<8, 0>;
    else if (cc_major == 7 && cc_minor == 5) fb.backend.supports_device = &supports_cc<7, 5>;
    else if (cc_major == 6 && cc_minor == 1) fb.backend.supports_device = &supports_cc<6, 1>;
    else if (cc_major == 6 && cc_minor == 0) fb.backend.supports_device = &supports_cc<6, 0>;
    else fb.backend.supports_device = &supports_any_cuda;
    if (with_hooks) {
        fb.backend.open_device = &fake_open_hook;
        fb.backend.close_device = &fake_close_hook;
        fb.backend.prepare = &fake_prepare_hook;
    }
}

inline DeviceCaps fake_caps(const char* name, int cc_major, int cc_minor, int sms = 46) {
    DeviceCaps caps;
    caps.kind = BackendKind::Cuda;
    caps.name = name != nullptr ? name : "";
    caps.cc_major = cc_major;
    caps.cc_minor = cc_minor;
    caps.sms = sms;
    caps.max_threads_per_block = 1024;
    caps.max_smem_per_block = 49152;
    caps.max_smem_optin = 101376;
    caps.mem_bytes = 8ull * 1024ull * 1024ull * 1024ull;
    caps.graph_capture = true;
    return caps;
}

inline Result make_fake_device(FakeBackend& fb, DeviceCaps caps, std::unique_ptr<Device>& out) {
    return create_device(fb.backend, caps, out);
}

}  // namespace basalt::backend::test
