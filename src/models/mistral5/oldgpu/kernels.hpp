// src/models/mistral5/oldgpu/kernels.hpp - the sparse MQA and the routed experts' sum in FP32, for cards without FP8
// tensor cores. Conventions as basalt/models/mistral5/kernels.hpp, whose idx_topk and DeltaProduct kernels these run beside.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::mistral5::oldgpu {

/// A cached position: key then value, 256 FP16 values each; its indexer key is kIdxRowBytes in the release's rounding
/// (128 E4M3 codes, an FP32 power-of-two scale).
constexpr size_t kKvRowBytes = 4 * (size_t) kSdsaHeadDim;
struct Cache {
    uint16_t* kv = nullptr;
    uint8_t* idx = nullptr;
};

/// Keys and values (k, v: 256 values each at row r * ld) into positions pos0 + r.
void kv_store(const float* k, const float* v, int64_t ld, int64_t pos0, int rows, const Cache& c, void* stream);
/// The indexer's inputs of rows at positions pos0 + r; see mistral5::idx_prepare.
void idx_prepare(const float* q, const float* k, int64_t ld_k, const float* w, int64_t ld_w, const float* k_norm, const float* k_bias, float eps,
                 int64_t pos0, int rows, int heads, float head_scale, const Cache& c, float* qf, float* qw, void* stream);
/// Four-head scores of the rows (at positions pos[r]) over keys 0..keys, into scores [rows][ld]; keys past a row's own
/// position score -inf. `prompt`: on the FP16 tensor cores of a card that has them, within 1e-6 of the largest score.
void idx_scores(const float* qf, const float* qw, const int32_t* pos, int rows, int64_t keys, const Cache& c,
                float* scores, int64_t ld, bool prompt, void* stream);
/// Scratch of attend for `rows` rows over at most `keys` keys each.
size_t attend_scratch_bytes(int rows, int64_t keys);
/// Each row's attention over its keys: sel [rows][top_k] when pos[r] >= top_k, else 0..pos[r]. q [rows][16][256] at
/// `ld_q` floats a row, into out [rows][16][256]. Keys go in fixed chunks, so a row's result is its own.
/// `prompt`: on the FP16 tensor cores of a card that has them, within 1e-5 of the FP32 products.
void attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int top_k, float scale,
            const Cache& c, int64_t keys, void* scratch, float* out, bool prompt, void* stream);
/// gdp_scan in place over a prompt's rows, faster and with other FP32 rounding. How the rows divide into calls does not
/// change a bit.
void prompt_scan(const float* conv, const float* ab, int64_t ld_ab, float* state, int rows, const GdpShape& s, float* out, void* stream);
/// The router from its logits [rows][n_expert]: the k experts of largest sigmoid(logit) + bias (the lower index wins a
/// tie), largest first, and their sigmoids over their sum, times scale. k at most 16, n_expert at most 512.
void route(const float* logits, const float* bias, int rows, int n_expert, int k, float scale, int32_t* ids,
           float* weights, void* stream);
/// out[r] = (x[r] - mean) / sqrt(var + eps) * w + b over rows of n values, a multiple of 256, at most 4096.
void layernorm(const float* x, const float* w, const float* b, int rows, int n, float eps, float* out, void* stream);
/// latent_combine over pairs whose rows are on the card (e) or, where off[r * k + j] is set, in mapped host memory
/// (host), at the same index.
void latent_combine_split(const float* e, const float* host, const uint8_t* off, const float* w, int rows, int k,
                          int width, const float* norm, float eps, float* out, void* stream);
/// Row i of `from` into row dst[i] of `to` (null: row i), either of them and dst on the card or in mapped host memory.
void move_rows(const float* from, float* to, const int32_t* dst, int rows, int width, void* stream);

}  // namespace basalt::models::mistral5::oldgpu
