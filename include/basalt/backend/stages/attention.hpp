// include/basalt/backend/stages/attention.hpp - gated/plain GQA attention stage (decode, prompt chunk, batch window).
//
// A backend returns one implementation per device; variants (KV format, head width, window mask) are selected in
// plan/prepare, not per call. All pointers are device pointers; activations are FP32 boundary rows unless a field says
// otherwise. Calls enqueue on `stream` only and must be capturable when OpInfo::capturable is true.
#pragma once

#include "basalt/backend/op_info.hpp"
#include "basalt/backend/result.hpp"
#include "basalt/backend/types.hpp"

namespace basalt::backend {

class Device;
struct AttentionOps;

/// Static shape of one attention block (weights are in AttentionPlan; KV buffers are per call in the args).
struct AttentionShape {
    int n_embd = 0;
    int n_head = 0;
    int n_kv = 0;
    int head_dim = 0;
    float scale = 0.0f;              ///< softmax scale (0: 1/sqrt(head_dim) chosen by backend)
    int64_t sliding_window = 0;      ///< 0: full causal; >0: last N positions
    bool gated_output = false;       ///< output multiplied by sigmoid of a query-side gate
    bool output_bf16 = false;        ///< write BF16 rows (uint16 pairs) instead of FP32
    RopeDesc rope;
};

/// Resolved plan of one attention block. Built at load/attach; holds resolved weights and cached op pointers.
struct AttentionPlan {
    AttentionShape shape;
    WeightPlan q, k, v, o;           ///< projection weights (may resolve to a fused QKV layout inside the backend)
    const float* q_norm = nullptr;   ///< optional device per-head q norm weight [head_dim]
    const float* k_norm = nullptr;   ///< optional device per-head k norm weight [head_dim]
    const float* out_gate_bias = nullptr; ///< optional device bias for a gated output projection
    uint32_t flags = 0;              ///< backend-defined plan flags
    const AttentionOps* ops = nullptr;
    uint32_t backend_tag = 0;        ///< backend-private resolved variant id
};

/// One decode/window call: `rows` token rows starting at absolute position `pos0` (or device-resident `pos_dev` for a
/// captured window). KV cache is updated in place for the new rows.
struct AttentionDecodeArgs {
    const float* x = nullptr;        ///< [rows][n_embd]
    float* out = nullptr;            ///< [rows][n_embd] (or BF16 when shape.output_bf16)
    int rows = 1;
    int64_t pos0 = 0;
    const int32_t* pos_dev = nullptr;///< device [rows] positions overriding pos0 (captured graphs)
    KvCacheView kv;
    const uint32_t* tree_mask = nullptr; ///< optional device tree-verify ancestor mask [rows]
    Scratch scratch;
    Stream stream;
};

/// One prompt-chunk call: `rows` token rows starting at `pos0`, causal over the chunk and the KV written before it.
struct AttentionPromptArgs {
    const float* x = nullptr;        ///< [rows][n_embd]
    float* out = nullptr;            ///< [rows][n_embd]
    int rows = 0;
    int64_t pos0 = 0;
    KvCacheView kv;
    Scratch scratch;
    Stream stream;
};

/// One segment of a multi-session batch window. Segment rows are consecutive in the shared x/out buffers.
struct AttentionSeg {
    int rows = 0;
    int64_t pos0 = 0;
    const int32_t* pos_dev = nullptr;
    KvCacheView kv;
    const uint32_t* tree_mask = nullptr;
};

/// Batched multi-session window (segments share one kernel dispatch; each row behaves as if decoded alone).
struct AttentionBatchArgs {
    const float* q_or_x = nullptr;   ///< concatenated rows of all segments
    float* out = nullptr;            ///< concatenated rows of all segments
    const AttentionSeg* segs = nullptr;
    int n_segs = 0;
    Scratch scratch;
    Stream stream;
};

struct AttentionOps {
    OpInfo info;
    /// returns Result so backends can report refusal before launch (no exceptions on the hot path).
    Result (*decode)(Device& device, const AttentionPlan& plan, const AttentionDecodeArgs& args) = nullptr;
    Result (*prompt)(Device& device, const AttentionPlan& plan, const AttentionPromptArgs& args) = nullptr;
    Result (*batch)(Device& device, const AttentionPlan& plan, const AttentionBatchArgs& args) = nullptr;
};

}  // namespace basalt::backend
