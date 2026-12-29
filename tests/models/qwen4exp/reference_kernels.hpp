// tests/models/qwen4exp/reference_kernels.hpp - see reference_kernels.cu.
#pragma once

#include "basalt/models/qwen4exp/backend_ext.hpp"

#include <cstdint>

namespace basalt::models::qwen4exp::backend_ext {

struct PleGateReference {
    float* gated;        ///< [rows][hc * n_embd] key projection in, gated values out
    const float* value;  ///< [rows][n_embd] value projection
    const float *norm_key, *norm_query, *norm_conv, *R;
    float* normalized;   ///< [rows][hc * n_embd] the convolution's input
    int hc, n_embd;
};
void ple_gate_reference(const PleGateReference& args, int rows, void* stream);

/// The first n_rot of each vector's cols values turned in place by its position's angles, pair (i, i + n_rot / 2).
void rotate_reference(float* x, const int32_t* pos, const float* cos_tab, const float* sin_tab, int count, int cols, int n_rot, void* stream);

/// One token over at most 2,304 selected cells whose K/V are in the pools.
struct AttentionReference {
    QsaKvPools pools;
    const float *q, *q_full;     ///< as QsaAttnArgs, of this token
    const int32_t *ids, *steps;
    float *attn, *attn_gated;
    int n_head, n_head_kv, head_dim, page_size;
};
void attention_reference(const AttentionReference& args, void* stream);

/// out[i] = pair::exp_of_difference(a[i], b[i]): the exponential the routing kernel takes.
void route_exp_reference(const float* a, const float* b, double* out, int count, void* stream);

}  // namespace basalt::models::qwen4exp::backend_ext
