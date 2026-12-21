// include/basalt/backend/stages/vision.hpp - optional multimodal encoder/projector stage.
//
// Old-card backends may leave this unavailable and let the engine use the CPU encoder; a GPU backend that supports the
// model's vision tower exposes it here. Weights are model-specific and carried through WeightPlan handles resolved by
// prepare; `backend_tag` selects the tower variant.
#pragma once

#include "basalt/backend/op_info.hpp"
#include "basalt/backend/result.hpp"
#include "basalt/backend/types.hpp"

#include <cstdint>

namespace basalt::backend {

class Device;
struct VisionOps;

struct VisionPlan {
    int n_embd = 0;
    int proj_dim = 0;
    int patch_size = 0;
    int image_size = 0;
    int n_layers = 0;
    WeightPlan patch;
    WeightPlan projector;
    uint32_t flags = 0;
    const VisionOps* ops = nullptr;
    uint32_t backend_tag = 0;
};

struct VisionEncodeArgs {
    const float* image = nullptr;     ///< device preprocessed image tensor
    int width = 0;
    int height = 0;
    float* out = nullptr;             ///< device [out_rows][n_embd] projected embeddings
    int64_t out_rows = 0;
    Scratch scratch;
    Stream stream;
};

struct VisionOps {
    OpInfo info;
    Result (*encode)(Device& device, const VisionPlan& plan, const VisionEncodeArgs& args) = nullptr;
};

}  // namespace basalt::backend
