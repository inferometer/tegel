// src/models/mistral5/oldgpu/attend_part.hpp - the sparse MQA's kernels on tensor cores, and what they and the FP32 ones
// leave the merge.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::mistral5::oldgpu {

constexpr int kAttendKeys = 256;   ///< keys a block takes

/// A row's softmax over one block's keys: per head the largest score, the sum of exp(score - largest) and the values' sum.
struct AttendPart {
    float m[kSdsaMaxHeads], l[kSdsaMaxHeads];
    float o[kSdsaMaxHeads][kSdsaHeadDim];
};

/// Whether the current card has the tensor cores.
bool has_prompt_attend();
/// Every row's parts over its keys, as attend's own kernel fills them.
void prompt_attend_parts(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int top_k, float scale,
                         const uint16_t* kv, int chunks, AttendPart* parts, void* stream);
/// idx_scores over the indexer's rows `idx`.
void prompt_scores(const float* qf, const float* qw, const int32_t* pos, int rows, int64_t keys, const uint8_t* idx, float* scores,
                   int64_t ld, void* stream);

}  // namespace basalt::models::mistral5::oldgpu
