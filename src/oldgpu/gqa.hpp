// src/oldgpu/gqa.hpp - attention of query heads in groups over a key/value head of 128 values, with rotary positions and a
// sliding window, in FP32: a model's own layers of this shape and a DFlash 2 drafter's. Beside it the drafter's convolution
// and the picks from a head's rows. Pointers are device memory.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::oldgpu::gqa {

constexpr int kDim = 128;          ///< every head's width
constexpr int kMaxGroup = 16;      ///< query heads per key/value head

struct Shape {
    int n_head = 0, n_kv = 0, hd = kDim;
    int rot = 0;                   ///< rotated pairs (0: no rotation)
    int window = 0;                ///< a position sees the last `window`; 0: all
};
/// The rotary angles as (cos, sin) pairs: [256][hd / 2] for a position's low 8 bits, [positions / 256][hd / 2] for the rest.
struct Rope {
    const float* lo = nullptr;
    const float* hi = nullptr;
};
inline size_t rope_lo_floats(int hd) { return static_cast<size_t>(256) * hd; }
inline size_t rope_hi_floats(int hd, int64_t positions) { return static_cast<size_t>((positions + 255) / 256) * hd; }
/// The tables of `positions` positions in host memory: pair i turns by base^(-2 i / hd) a position, i < rot.
void rope_tables(int hd, int rot, double base, int64_t positions, float* lo, float* hi);
/// A layer's cells, FP16 [cap][n_kv][hd] each, position p in cell p % cap.
struct Cells {
    void* k = nullptr;
    void* v = nullptr;
    int64_t cap = 0;
};

/// Rows at positions pos0 + r before their attention: per head, queries and keys through an RMS norm (weighted where there
/// is a weight [128]), the queries times q_scale, both rotated by the layer's tables; keys and values into their cells.
/// Row r's heads lie at q, k and v + r * ld; ld 0: at q + r * n_head * 128, k and v + r * n_kv * 128. q null: keys and values alone.
struct Prepare {
    const float *q = nullptr, *k = nullptr, *v = nullptr;
    int64_t ld = 0;
    const float *q_weight = nullptr, *k_weight = nullptr;
    float q_scale = 1.0f, eps = 1e-5f;
    int64_t pos0 = 0;
    Rope rope;
    bool adjacent = false;         ///< the rotated pairs are (2 i, 2 i + 1); else (i, i + 64)
    Shape sh;
    Cells kv;                      ///< cap a multiple of kKeys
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
    Shape sh;                      ///< 4, 8 or 16 query heads per key head
    Cells kv;
    int64_t last = -1;             ///< every row sees the keys up to here (a block that is not causal); -1: up to its own
    int64_t first = 0;             ///< and none before here
    float* out = nullptr;
};
/// Scratch of attend_rows for `rows` rows that see at most `keys` keys each.
size_t attend_scratch_bytes(int rows, int64_t keys, int n_kv);
/// In FP32: a row's bits are its own in any call.
void attend_rows(const Attend& a, int rows, void* scratch, void* stream);
/// The same for a prompt's rows, 16 query heads per key head: other bits, a row's again its own in any call, and the same scratch.
void attend_prompt(const Attend& a, int rows, void* scratch, void* stream);

/// The drafter's two-tap grouped convolution along a block's rows: out[r][i] = (dyn[r][i / group] + base[0][i]) x[r][i] +
/// (dyn[r][groups + i / group] + base[1][i]) x[r - 1][i], nothing before row 0; dyn at `ld_dyn` floats a row.
void block_conv(const float* x, const float* dyn, int64_t ld_dyn, const float* base, int rows, int width, int group, float* out, void* stream);

/// The `kTopRow` best of every row's parts of the vocabulary: `parts` = top_parts(vocab) a row, each its kTopRow largest
/// logits (largest first, the lower id among equals) with their ids. The host merges a row's parts.
/// A part with NaN has the values NaN and the ids -1.
constexpr int kTopRow = 16;
struct TopPart {
    float value[kTopRow];
    int32_t id[kTopRow];
};
int top_parts(int64_t vocab);
void top_rows(const float* logits, int64_t ld, int rows, int64_t vocab, TopPart* out, void* stream);

}  // namespace basalt::oldgpu::gqa
