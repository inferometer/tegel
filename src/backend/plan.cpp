// src/backend/plan.cpp - form resolution, plan validation/prepare, capture policy and mixed-arch planning helpers.
#include "basalt/backend/plan.hpp"

#include "basalt/backend/op_info.hpp"
#include "basalt/backend/ops.hpp"

#include <string>
#include <utility>
#include <vector>

namespace basalt::backend {

const char* stage_name(StageId id) {
    switch (id) {
        case StageId::Attention: return "attention";
        case StageId::Router: return "router";
        case StageId::Moe: return "moe";
        case StageId::Ffn: return "ffn";
        case StageId::Mixer: return "mixer";
        case StageId::Prompt: return "prompt";
        case StageId::Verify: return "verify";
        case StageId::Head: return "head";
        case StageId::Sample: return "sample";
        case StageId::Drafter: return "drafter";
        case StageId::Codec: return "codec";
        case StageId::CpuExpert: return "cpu-expert";
        case StageId::Vision: return "vision";
        case StageId::Extension: return "extension";
    }
    return "?";
}

namespace {

constexpr StageId kAllStages[] = {
    StageId::Attention, StageId::Router, StageId::Moe,      StageId::Ffn,    StageId::Mixer,
    StageId::Prompt,    StageId::Verify, StageId::Head,     StageId::Sample, StageId::Drafter,
    StageId::Codec,     StageId::CpuExpert, StageId::Vision, StageId::Extension,
};

const OpInfo* stage_info(const OpTable& ops, StageId id) {
    switch (id) {
        case StageId::Attention: return &ops.attention.info;
        case StageId::Router: return &ops.router.info;
        case StageId::Moe: return &ops.moe.info;
        case StageId::Ffn: return &ops.ffn.info;
        case StageId::Mixer: return &ops.mixer.info;
        case StageId::Prompt: return &ops.prompt.info;
        case StageId::Verify: return &ops.verify.info;
        case StageId::Head: return &ops.head.info;
        case StageId::Sample: return &ops.sample.info;
        case StageId::Drafter: return &ops.drafter.info;
        case StageId::Codec: return &ops.codec.info;
        case StageId::CpuExpert: return &ops.cpu.info;
        case StageId::Vision: return &ops.vision.info;
        case StageId::Extension: return nullptr;
    }
    return nullptr;
}

/// True when the stage's required callback pointers are all present. `missing` gets the first missing callback name.
bool stage_callbacks_ok(const OpTable& ops, StageId id, std::string* missing = nullptr) {
    auto fail = [&](const char* cb) {
        if (missing != nullptr) *missing = cb;
        return false;
    };
    switch (id) {
        case StageId::Attention:
            if (ops.attention.decode == nullptr) return fail("decode");
            if (ops.attention.prompt == nullptr) return fail("prompt");
            return true;
        case StageId::Router:
            return ops.router.topk != nullptr || fail("topk");
        case StageId::Moe:
            if (ops.moe.decode == nullptr) return fail("decode");
            if (ops.moe.prompt == nullptr) return fail("prompt");
            return true;
        case StageId::Ffn:
            if (ops.ffn.decode == nullptr) return fail("decode");
            if (ops.ffn.prompt == nullptr) return fail("prompt");
            return true;
        case StageId::Mixer:
            if (ops.mixer.step == nullptr) return fail("step");
            if (ops.mixer.chunk == nullptr) return fail("chunk");
            return true;
        case StageId::Prompt:
            if (ops.prompt.plan_chunk == nullptr) return fail("plan_chunk");
            if (ops.prompt.run_chunk == nullptr) return fail("run_chunk");
            return true;
        case StageId::Verify:
            if (ops.verify.prepare == nullptr) return fail("prepare");
            if (ops.verify.run == nullptr) return fail("run");
            return true;
        case StageId::Head:
            return ops.head.logits != nullptr || fail("logits");
        case StageId::Sample:
            return ops.sample.draw != nullptr || fail("draw");
        case StageId::Drafter:
            if (ops.drafter.step == nullptr) return fail("step");
            if (ops.drafter.commit == nullptr) return fail("commit");
            return true;
        case StageId::Codec:
            return ops.codec.supports_format != nullptr || fail("supports_format");
        case StageId::CpuExpert:
            if (ops.cpu.decode == nullptr) return fail("decode");
            if (ops.cpu.prompt == nullptr) return fail("prompt");
            return true;
        case StageId::Vision:
            return ops.vision.encode != nullptr || fail("encode");
        case StageId::Extension:
            return ops.extension != nullptr || fail("extension");
    }
    return false;
}

bool stage_available(const OpTable& ops, StageId id) {
    if (id == StageId::Extension) return ops.extension != nullptr;
    const OpInfo* info = stage_info(ops, id);
    return info != nullptr && info->available && stage_callbacks_ok(ops, id);
}

bool stage_capturable(const OpTable& ops, StageId id) {
    if (id == StageId::Extension) return ops.extension != nullptr;  // host lookup, only called before capture
    const OpInfo* info = stage_info(ops, id);
    return info != nullptr && info->available && info->capturable && stage_callbacks_ok(ops, id);
}

const char* role_name(TensorRole role) {
    switch (role) {
        case TensorRole::Dense: return "dense";
        case TensorRole::ExpertGateUp: return "expert-gate-up";
        case TensorRole::ExpertDown: return "expert-down";
        case TensorRole::Router: return "router";
        case TensorRole::Head: return "head";
        case TensorRole::Embedding: return "embedding";
        case TensorRole::Norm: return "norm";
        case TensorRole::SideTable: return "side-table";
        case TensorRole::Vision: return "vision";
    }
    return "?";
}

std::string describe_backend(const Device& device) {
    return "backend '" + std::string(device.backend_name()) + "'";
}

}  // namespace

StageMask populated_stages(const StagePlan& plan) {
    StageMask mask = 0;
    if (plan.attention != nullptr) mask |= stage_bit(StageId::Attention);
    if (plan.router != nullptr) mask |= stage_bit(StageId::Router);
    if (plan.moe != nullptr) mask |= stage_bit(StageId::Moe);
    if (plan.ffn != nullptr) mask |= stage_bit(StageId::Ffn);
    if (plan.mixer != nullptr) mask |= stage_bit(StageId::Mixer);
    if (plan.prompt != nullptr) mask |= stage_bit(StageId::Prompt);
    if (plan.verify != nullptr) mask |= stage_bit(StageId::Verify);
    if (plan.head != nullptr) mask |= stage_bit(StageId::Head);
    if (plan.sample != nullptr) mask |= stage_bit(StageId::Sample);
    if (plan.drafter != nullptr) mask |= stage_bit(StageId::Drafter);
    if (plan.vision != nullptr) mask |= stage_bit(StageId::Vision);
    return mask;
}

StageMask available_stages(const OpTable& ops) {
    StageMask mask = 0;
    for (StageId id : kAllStages)
        if (stage_available(ops, id)) mask |= stage_bit(id);
    return mask;
}

StageMask capturable_stages(const OpTable& ops) {
    StageMask mask = 0;
    for (StageId id : kAllStages)
        if (stage_capturable(ops, id)) mask |= stage_bit(id);
    return mask;
}

Result resolve_weight(Device& device, const FormRequest& request, FormChoice& out) {
    out = FormChoice{};
    out.action = FormAction::Refuse;
    const CodecOps& codec = device.ops().codec;
    if (!codec.info.available || codec.supports_format == nullptr) {
        out.reason = describe_backend(device) + " has no codec format support";
        return not_implemented(out.reason);
    }
    if (request.source.fmt == QuantFormat::Unknown) {
        out.reason = "weight source format is Unknown for role " + std::string(role_name(request.role));
        return refused(out.reason);
    }

    const SupportLevel src_level = codec.supports_format(device, request.source.fmt, request.role);
    SupportLevel alt_level = SupportLevel::None;
    if (request.alternative != nullptr)
        alt_level = codec.supports_format(device, request.alternative->fmt, request.role);

    const WeightView* chosen = &request.source;
    FormAction action = FormAction::Refuse;
    if (src_level == SupportLevel::Native) {
        action = FormAction::Native;
    } else if (request.policy.allow_alternative && request.alternative != nullptr &&
               alt_level == SupportLevel::Native) {
        action = FormAction::Alternative;
        chosen = request.alternative;
    } else if (request.policy.allow_decode && src_level == SupportLevel::Decode) {
        action = FormAction::Decode;
    } else if (request.policy.allow_repack && src_level == SupportLevel::Repack) {
        action = FormAction::Repack;
    } else if (request.policy.allow_repack && request.alternative != nullptr &&
               alt_level == SupportLevel::Repack) {
        action = FormAction::Repack;
        chosen = request.alternative;
    }

    if (action == FormAction::Refuse) {
        std::string reason = "cannot resolve " + std::string(quant_format_name(request.source.fmt)) + " for role " +
                             role_name(request.role);
        if (request.alternative != nullptr) {
            reason += " (alternative " + std::string(quant_format_name(request.alternative->fmt)) + " support " +
                      support_level_name(alt_level) + ")";
        }
        reason += " on " + describe_backend(device) + ": source support " + support_level_name(src_level) +
                  ", allow_decode=" + (request.policy.allow_decode ? "true" : "false") +
                  ", allow_repack=" + (request.policy.allow_repack ? "true" : "false");
        out.reason = std::move(reason);
        return refused(out.reason);
    }

    if (action == FormAction::Repack && codec.resolve_weight == nullptr && codec.repack_weight == nullptr) {
        out.reason = describe_backend(device) + " selected repack for " +
                     std::string(quant_format_name(chosen->fmt)) + " but provides no resolve_weight/repack_weight hook";
        return refused(out.reason);
    }

    out.action = action;
    WeightPlan& plan = out.plan;
    plan = WeightPlan{};
    plan.source_fmt = chosen->fmt;
    plan.device_fmt = action == FormAction::Repack ? QuantFormat::Unknown : chosen->fmt;
    plan.data = chosen->data;
    plan.scales = chosen->scales;
    plan.aux = chosen->aux;
    plan.rows = chosen->rows;
    plan.cols = chosen->cols;
    plan.row_bytes = chosen->row_bytes;
    plan.flags = chosen->flags;
    plan.backend_tag = 0;
    plan.repacked = nullptr;
    plan.repacked_bytes = 0;

    if (codec.resolve_weight != nullptr) {
        FormRequest effective = request;
        effective.source = *chosen;
        effective.alternative = nullptr;
        Result refined = codec.resolve_weight(device, effective, action, plan);
        if (!refined.ok()) {
            out.action = FormAction::Refuse;
            out.plan = WeightPlan{};
            out.reason = refined.message.empty() ? "codec resolve_weight failed" : refined.message;
            return refined;
        }
        if (plan.source_fmt == QuantFormat::Unknown) plan.source_fmt = chosen->fmt;
    }
    if (action == FormAction::Repack && plan.device_fmt == QuantFormat::Unknown && codec.repack_weight == nullptr) {
        out.action = FormAction::Refuse;
        out.plan = WeightPlan{};
        out.reason = describe_backend(device) + " chose repack but produced no device form";
        return refused(out.reason);
    }
    out.reason.clear();
    return {};
}

SupportLevel device_support_level(Device& device, QuantFormat fmt, TensorRole role) {
    const CodecOps& codec = device.ops().codec;
    if (!codec.info.available || codec.supports_format == nullptr) return SupportLevel::None;
    return codec.supports_format(device, fmt, role);
}

bool device_supports_kv(Device& device, KvFormat fmt) {
    const CodecOps& codec = device.ops().codec;
    if (!codec.info.available || codec.supports_kv == nullptr) return false;
    return codec.supports_kv(device, fmt);
}

KvFormatCaps device_kv_format_caps(Device& device) {
    KvFormatCaps caps;
    const CodecOps& codec = device.ops().codec;
    if (!codec.info.available || codec.supports_kv == nullptr) return caps;
    // Query every known format through the public hook so the mask is exactly the backend's explicit advertisement.
    const KvFormat formats[] = {KvFormat::F32,  KvFormat::F16,  KvFormat::FP8,  KvFormat::INT8,
                                KvFormat::NVFP4, KvFormat::K8V4, KvFormat::K8V5, KvFormat::Zha};
    for (KvFormat fmt : formats) {
        if (codec.supports_kv(device, fmt)) caps.advertise(fmt);
    }
    return caps;
}

DrafterCaps device_drafter_caps(Device& device) {
    const DrafterOps& drafter = device.ops().drafter;
    if (!drafter.info.available || drafter.caps == nullptr) return {};
    DrafterCaps caps = drafter.caps(device);
    caps.supported_kinds &= (uint32_t{1} << kDrafterKindCount) - 1u;
    return caps;
}

void release_weight(Device& device, WeightPlan& plan) {
    const CodecOps& codec = device.ops().codec;
    if (codec.release_weight != nullptr) codec.release_weight(device, plan);
    plan.repacked = nullptr;
    plan.repacked_bytes = 0;
}

Result check_stage_support(const OpTable& ops, StageMask stages, const CapturePolicy& policy, std::string& err) {
    err.clear();
    if (ops.api_version != kStageApiVersion) {
        err = "op table api_version " + std::to_string(ops.api_version) + " != " + std::to_string(kStageApiVersion);
        return error(err);
    }
    for (StageId id : kAllStages) {
        if (!has_stage(stages, id)) continue;
        if (id == StageId::Extension) {
            if (ops.extension == nullptr) {
                err = "extension stage is unavailable (no extension hook)";
                return refused(err);
            }
            continue;
        }
        const OpInfo* info = stage_info(ops, id);
        if (info == nullptr || !info->available) {
            err = std::string(stage_name(id)) + " stage is unavailable on this backend";
            return refused(err);
        }
        std::string missing;
        if (!stage_callbacks_ok(ops, id, &missing)) {
            err = std::string(stage_name(id)) + " stage is marked available but callback '" + missing + "' is null";
            return refused(err);
        }
        if (policy.mode == RunMode::Captured && policy.strict && !info->capturable) {
            err = std::string(stage_name(id)) + " stage is not graph-capturable on this backend";
            return refused(err);
        }
    }
    return {};
}

Result validate_stage_plan(const Device& device, const StagePlan& plan, const CapturePolicy& policy) {
    if (policy.mode == RunMode::Captured && !caps_support_capture(device.caps())) {
        return refused(caps_summary(device.caps()) + " does not support graph capture");
    }
    const OpTable& ops = device.ops();
    const std::string backend = describe_backend(device);

    auto check = [&](StageId id, const void* plan_ops, const void* expected_ops) -> Result {
        if (plan_ops == nullptr) {
            return error("plan has a populated " + std::string(stage_name(id)) + " stage with null ops pointer");
        }
        if (expected_ops == nullptr || plan_ops != expected_ops) {
            return error(std::string(stage_name(id)) + " plan ops do not belong to " + backend);
        }
        if (id == StageId::Extension) return {};
        const OpInfo* info = stage_info(ops, id);
        if (info == nullptr || !info->available) {
            return refused(std::string(stage_name(id)) + " stage is unavailable on " + backend);
        }
        std::string missing;
        if (!stage_callbacks_ok(ops, id, &missing)) {
            return error(std::string(stage_name(id)) + " stage on " + backend + " is marked available but callback '" +
                         missing + "' is null");
        }
        if (policy.mode == RunMode::Captured && policy.strict && !info->capturable) {
            return refused(std::string(stage_name(id)) + " stage is not graph-capturable on " + backend);
        }
        return {};
    };

    if (plan.attention != nullptr) {
        Result r = check(StageId::Attention, plan.attention->ops, &ops.attention);
        if (!r.ok()) return r;
    }
    if (plan.router != nullptr) {
        Result r = check(StageId::Router, plan.router->ops, &ops.router);
        if (!r.ok()) return r;
    }
    if (plan.moe != nullptr) {
        Result r = check(StageId::Moe, plan.moe->ops, &ops.moe);
        if (!r.ok()) return r;
    }
    if (plan.ffn != nullptr) {
        Result r = check(StageId::Ffn, plan.ffn->ops, &ops.ffn);
        if (!r.ok()) return r;
    }
    if (plan.mixer != nullptr) {
        Result r = check(StageId::Mixer, plan.mixer->ops, &ops.mixer);
        if (!r.ok()) return r;
    }
    if (plan.prompt != nullptr) {
        Result r = check(StageId::Prompt, plan.prompt->ops, &ops.prompt);
        if (!r.ok()) return r;
    }
    if (plan.verify != nullptr) {
        Result r = check(StageId::Verify, plan.verify->ops, &ops.verify);
        if (!r.ok()) return r;
    }
    if (plan.head != nullptr) {
        Result r = check(StageId::Head, plan.head->ops, &ops.head);
        if (!r.ok()) return r;
    }
    if (plan.sample != nullptr) {
        Result r = check(StageId::Sample, plan.sample->ops, &ops.sample);
        if (!r.ok()) return r;
    }
    if (plan.drafter != nullptr) {
        Result r = check(StageId::Drafter, plan.drafter->ops, &ops.drafter);
        if (!r.ok()) return r;
    }
    if (plan.vision != nullptr) {
        Result r = check(StageId::Vision, plan.vision->ops, &ops.vision);
        if (!r.ok()) return r;
    }
    return {};
}

Result prepare_stage_plan(Device& device, StagePlan& plan, const CapturePolicy& policy, Stream stream) {
    Result valid = validate_stage_plan(device, plan, policy);
    if (!valid.ok()) return valid;
    const Backend& backend = device.backend();
    if (backend.prepare == nullptr) return {};
    Result prepared = backend.prepare(device, plan, stream);
    if (!prepared.ok() && prepared.message.empty()) {
        prepared.message = "prepare failed on backend '" + std::string(backend.name) + "'";
    }
    return prepared;
}

Result plan_multi_device(std::span<Device* const> devices, const Requirements& req, MultiDevicePlan& out) {
    out = MultiDevicePlan{};
    if (devices.empty()) return refused("no devices to plan");
    const Backend* first_backend = nullptr;
    bool homogeneous = true;
    std::string summary;
    for (std::size_t i = 0; i < devices.size(); ++i) {
        Device* device = devices[i];
        if (device == nullptr) return error("device " + std::to_string(i) + " is null");
        if (req.capture.mode == RunMode::Captured && !caps_support_capture(device->caps())) {
            return refused("card " + std::to_string(i) + " (" + caps_summary(device->caps()) + ", " +
                           describe_backend(*device) + ") does not support graph capture");
        }
        std::string why;
        Result support = check_stage_support(device->ops(), req.stages, req.capture, why);
        if (!support.ok()) {
            std::string msg = "card " + std::to_string(i) + " (" + caps_summary(device->caps()) + ", " +
                              describe_backend(*device) + "): " + why;
            if (support.status == Status::Error) return error(msg);
            return refused(msg);
        }
        out.cards.push_back(MultiDevicePlan::Card{device, &device->ops()});
        if (first_backend == nullptr) first_backend = &device->backend();
        else if (first_backend != &device->backend()) homogeneous = false;
        if (!summary.empty()) summary += ", ";
        summary += device->caps().name.empty() ? std::string("<unnamed device>") : device->caps().name;
        summary += " [";
        summary += device->backend().name != nullptr ? device->backend().name : "?";
        summary += "]";
    }
    out.homogeneous = homogeneous;
    out.summary = std::move(summary);
    return {};
}

}  // namespace basalt::backend
