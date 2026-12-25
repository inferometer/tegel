// src/models/museglimmer/oldgpu/kernels.hpp - the model's attention, its drafter's convolutions and the picks from the head's
// rows, for cards without FP8 tensor cores. They run beside the glue of basalt/models/museglimmer/kernels.hpp and take its
// shapes, rotary tables and caches (fp16 cells). Pointers are device memory.
#pragma once

#include "basalt/models/museglimmer/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::museglimmer::oldgpu {

/// out[r] = rms(x[r]) * w over rows of `width` values, at most 8192; w null: no weight. `out` may be `x`.
void rms_rows(const float* x, const float* w, float eps, int rows, int width, float* out, void* stream);
/// gate[i] = silu(gate[i]) * up[i].
void swiglu(float* gate, const float* up, int64_t n, void* stream);
/// x[i] += y[i].
void add(float* x, const float* y, int64_t n, void* stream);

/// Rows at positions pos0 + r before their attention: per head, queries and keys through an RMS norm (weighted where there
/// is a weight [128]), the queries times q_scale, both rotated by the layer's tables; keys and values into their cells.
/// Row r's heads lie at q + r * n_head * 128, k and v + r * n_kv * 128. q null: keys and values alone.
struct Prepare {
    const float *q = nullptr, *k = nullptr, *v = nullptr;
    const float *q_weight = nullptr, *k_weight = nullptr;
    float q_scale = 1.0f, eps = 1e-5f;
    int64_t pos0 = 0;
    RopeTab rope;
    bool adjacent = false;         ///< the rotated pairs are (2 i, 2 i + 1), as llama.cpp stores the model; else (i, i + 64)
    LayerShape sh;
    SegKv kv;                      ///< cap a multiple of kKeys
    float* q_out = nullptr;        ///< [rows][n_head][128]
};
void prepare(const Prepare& p, int rows, void* stream);

constexpr int kKeys = 256;         ///< keys a block of attend_rows takes, on a fixed grid of positions
/// Attention of rows at positions pos0 + r over the layer's cells (`prepare` wrote them, these rows' included), the output
/// times sigmoid(gate) where there is one: q, gate and out [rows][n_head][128].
struct Attend {
    const float* q = nullptr;      ///< prepared, the softmax's scale in it
    int64_t pos0 = 0;
    const float* gate = nullptr;
    LayerShape sh;                 ///< 4 or 16 query heads per key head; 16 for attend_chunk
    SegKv kv;
    int64_t last = -1;             ///< every row sees the keys up to here (a block that is not causal); -1: up to its own
    int64_t from = 0;              ///< the first position the cells hold
    float* out = nullptr;
};
/// Scratch of attend_rows for `rows` rows that see at most `keys` keys each.
size_t attend_scratch_bytes(int rows, int64_t keys, int n_kv);
/// In FP32: a row's bits are its own in any call.
void attend_rows(const Attend& a, int rows, void* scratch, void* stream);
/// On FP16 tensor cores (attend_cores): queries and softmax weights rounded to FP16, sums in FP32.
bool attend_cores();
void attend_chunk(const Attend& a, int rows, void* stream);

/// The drafter's two-tap grouped convolution along a block's rows: out[r][i] = (dyn[r][i / group] + base[0][i]) x[r][i] +
/// (dyn[r][groups + i / group] + base[1][i]) x[r - 1][i], nothing before row 0; dyn at `ld_dyn` floats a row.
void block_conv(const float* x, const float* dyn, int64_t ld_dyn, const float* base, int rows, int width, int group, float* out, void* stream);

/// The `kTopRow` best of every row's parts of the vocabulary: `parts` = top_parts(vocab) a row, each its kTopRow largest
/// logits (largest first, the lower id among equals) with their ids. The host merges a row's parts.
constexpr int kTopRow = 16;
struct TopPart {
    float value[kTopRow];
    int32_t id[kTopRow];
};
int top_parts(int64_t vocab);
void top_rows(const float* logits, int64_t ld, int rows, int64_t vocab, TopPart* out, void* stream);

}  // namespace basalt::models::museglimmer::oldgpu
