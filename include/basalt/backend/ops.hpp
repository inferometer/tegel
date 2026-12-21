// include/basalt/backend/ops.hpp - the per-backend op table: grouped function-pointer tables for fused model stages.
//
// Function pointers (not virtuals/templates) cross the boundary so host model code is compiled once and can run on
// mixed-arch devices: each Device carries its own backend's static OpTable. Default-constructed entries mean
// unavailable (OpInfo::available == false, null callbacks). Stage plan structs cache `const <Stage>Ops*` pointers
// resolved from the device's table at plan time; no lookup, mutex or capability query happens on the per-token path.
#pragma once

#include "basalt/backend/backend.hpp"
#include "basalt/backend/op_info.hpp"
#include "basalt/backend/result.hpp"
#include "basalt/backend/types.hpp"

#include "basalt/backend/stages/attention.hpp"
#include "basalt/backend/stages/cpu.hpp"
#include "basalt/backend/stages/drafter.hpp"
#include "basalt/backend/stages/ffn.hpp"
#include "basalt/backend/stages/head.hpp"
#include "basalt/backend/stages/mixer.hpp"
#include "basalt/backend/stages/moe.hpp"
#include "basalt/backend/stages/prompt.hpp"
#include "basalt/backend/stages/quant.hpp"
#include "basalt/backend/stages/verify.hpp"
#include "basalt/backend/stages/vision.hpp"

#include <cstdint>

namespace basalt::backend {

/// All stage groups a backend can provide. Optional entries stay default-constructed (`available == false`).
/// `extension(model_arch, version)` returns a backend-specific model extension ABI pointer (see ext.hpp), or null.
struct OpTable {
    uint32_t api_version = kStageApiVersion;
    CodecOps codec;
    AttentionOps attention;
    RouterOps router;
    MoeOps moe;
    FfnOps ffn;
    MixerOps mixer;
    PromptOps prompt;
    VerifyOps verify;
    HeadOps head;
    SampleOps sample;
    DrafterOps drafter;
    CpuExpertOps cpu;
    VisionOps vision;
    const void* (*extension)(const char* model_arch, uint32_t version) = nullptr;
};

}  // namespace basalt::backend
