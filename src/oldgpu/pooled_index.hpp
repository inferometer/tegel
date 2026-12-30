// src/oldgpu/pooled_index.hpp - the sparse attention's indexer with pooled keys, for cards without FP8 tensor cores: which
// earlier positions a row attends. The model keeps one key for every `pool` positions; a row scores every complete group
// before its own, takes the `keep` best groups whole and the positions of its own group (the tail). pool = 1 without a
// compressor is the unpooled indexer.
//
//   raw rows   a position's key k (the model's projection) normed by k_norm, then two [dim][dim] FP32 products: its value
//              and its gate, kept for the last positions in a ring
//   pool       a group's key: for each element the softmax over the group's positions of gate + ape, times the values;
//              normed by norm_w; its last `rot` values rotated at the group's first position; stored as FP16
//   scores     score(group) = sum over heads h, in order, of w[h] * max(q[h] . key, 0)
//   select     the `keep` groups of largest score, the lower group among equals, in group order; then the tail
//
// Formulas after Basalt's idx_pool, idx_scores and idx_select (docs/oldgpu/TECHNIQUES.md, 14, names the file) and
// llama.cpp's graph of the first model with this indexer (MIT, The ggml authors). Plain FP32 with one stated order for
// every sum; the selection is exact. The scores have no tensor-core form here yet (Basalt has one with the query in two
// FP16 halves).
// Host references in double precision at the end; the selection's reference is exact.
//
// Device pointers unless noted; a call enqueues; a failed launch throws std::runtime_error.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::oldgpu::index {

inline constexpr int kMostDim = 256, kMostPool = 8, kMostHeads = 16;

struct Shape {
    int heads = 0, dim = 0;        ///< dim a multiple of 32, heads * dim at most 2,048
    int rot = 0, pool = 1;
    float base = 1e7f;
    float eps = 1e-5f;             ///< of the norms
    const int32_t* cell_pos = nullptr;   ///< pictures: as mla::Shape
    int sec_h = 0, sec_w = 0;
};

/// The cells a row at position `pos` attends in a sparse layer that keeps `keep` groups of `pool` positions beside the
/// row's own group: every position up to its own while it has no more complete groups than `keep` before its own
/// (selects false, count = pos + 1), else keep * pool listed cells and the 1 to pool cells of its own group.
struct RowCells {
    int32_t groups = 0;   ///< complete groups before the row's own
    int32_t tail0 = 0;    ///< first position of its own group
    int32_t tail_n = 0;   ///< positions of its own group up to the row
    int32_t count = 0;    ///< cells it attends
    bool selects = false;
};
constexpr RowCells row_cells(int64_t pos, int keep, int pool) {
    RowCells c;
    c.groups = static_cast<int32_t>(pos / pool), c.tail0 = c.groups * pool, c.tail_n = static_cast<int32_t>(pos - c.tail0 + 1);
    c.selects = c.groups > keep;
    c.count = c.selects ? keep * pool + c.tail_n : static_cast<int32_t>(pos + 1);
    return c;
}
/// The most cells any row attends: what a list's stride and the attention's scratch must hold. A model whose `keep`
/// counts the row's own group (Hy4's kpool_select_tail) has top_k of them, one that keeps top_k / pool groups beside
/// its own has top_k + pool.
constexpr int most_cells(int keep, int pool) { return (keep + 1) * pool; }

/// The value and gate rows of `rows` positions pos[r] into rings of `ring` positions (cell pos % ring, ring a multiple of
/// pool, and no two of a call's positions in one cell): k [rows][dim] normed by k_norm [dim], times w_value and w_gate [dim][dim] (FP32, row o is output o).
void raw_rows(const Shape& s, const float* k, const float* k_norm, const float* w_value, const float* w_gate, const int32_t* pos, int rows, int ring,
              float* values, float* gates, void* stream);

/// The pooled keys of n_groups groups from position first_pos (a multiple of pool) on, into pooled[group][dim] as FP16.
/// ape [pool][dim], norm_w [dim].
void pool(const Shape& s, const float* values, const float* gates, const float* ape, const float* norm_w, int ring, int first_pos, int n_groups, uint16_t* pooled,
          void* stream);

/// Rows that select: meta [rows][3] = {groups to score, the tail's first cell, its cells}.
/// scores[r * stride + g] for g < groups of row r, from q [rows][heads][dim] (already rotated) and w [rows][heads] times
/// w_scale. A row with no more groups than `keep` is left alone. q and pooled lie on 16 bytes.
void scores(const Shape& s, const float* q, const float* w, float w_scale, const uint16_t* pooled, const int32_t* meta, int rows, int keep, float* out, int64_t stride,
            void* stream);
/// cells[r * cells_stride ..]: keep * pool cells of the chosen groups, then the tail. A row with no more groups than
/// `keep` is left alone (it attends every cell before it).
void select(const float* scores, int64_t stride, const int32_t* meta, int rows, int keep, int pool, int32_t* cells, int cells_stride, void* stream);

// ---- host references --------------------------------------------------------------------------------------------------
void raw_rows_reference(const Shape& s, const float* k, const float* k_norm, const float* w_value, const float* w_gate, int rows, double* values, double* gates);
/// One group's key before FP16 from its positions' rows (values, gates [pool][dim]) at group_pos3 = t, h, w.
void pool_reference(const Shape& s, const float* values, const float* gates, const float* ape, const float* norm_w, const int32_t group_pos3[3], double* key);
double score_reference(const Shape& s, const float* q, const float* w, float w_scale, const uint16_t* key);
/// Exact: the cells of one row from its scores.
void select_reference(const float* scores, int groups, int keep, int pool, int tail0, int tail_n, int32_t* cells);
float half_value_host(uint16_t h);

}  // namespace basalt::oldgpu::index
