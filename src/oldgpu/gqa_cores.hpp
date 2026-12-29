// src/oldgpu/gqa_cores.hpp - attention of grouped query heads on FP16 tensor cores (RTX 20 and later), for heads of 128, 256
// and 512 values: a block takes the queries of several rows over one key/value head and walks their keys once, with the
// softmax kept running. Queries, softmax weights and keys a layer derives from its values are rounded to FP16; every sum
// is FP32. A query's steps lie on a fixed grid of positions and its sums have one order, so a row's bits do not depend on
// the rows beside it, on the block it falls into or on the card. Pointers are device memory.
//
// The plan of a block follows llama.cpp's fattn-mma-f16 (MIT, see THIRD_PARTY_LICENSES): a warp holds 8 or 16 queries over
// the whole head width, its scores, softmax and output sums in registers, and the block stages a step's keys and values
// in shared memory for all of them. The idea of one pass with a running softmax: FlashAttention (Dao et al.).
#pragma once

#include "oldgpu/gqa.hpp"

namespace basalt::oldgpu::gqa {

/// attend_rows()' arguments, and for a layer whose keys are its values (kv.k null): K = rope(V * k_weight), the first
/// sh.rot pairs (i, i + hd / 2) turned by the key's position; sh.rot must be an eighth of the head's width then.
struct Cores {
    const float* q = nullptr;         ///< [rows][n_head][hd], prepared, the softmax's scale in it
    int64_t pos0 = 0;
    int64_t last = -1;                ///< every row sees the keys up to here; -1: up to its own
    const float* gate = nullptr;      ///< the output times sigmoid(gate) where there is one
    const float* k_weight = nullptr;  ///< [hd], for keys from values
    Rope rope;                        ///< for keys from values
    Shape sh;
    Cells kv;
    float* out = nullptr;             ///< [rows][n_head][hd]
};
/// Whether the current card has the cores and the shared memory for this shape, and the shape a kernel; else `why` says what is missing.
bool cores_can(const Cores& a, const char*& why);
/// A prompt's rows, heads of 256 or 512 values (a head of 128 has no plan here: a kernel that takes four
/// rows a block runs at the memory's rate there, and the plans tried here took 13 to 15 % longer). `two`: queries, softmax
/// weights and derived keys as two FP16 terms each, as attend_few_on_cores has them; else every value is rounded to FP16 once.
/// On a card with 64 KB of shared memory a block, heads of 512 are fastest where `out` lies apart from `q` and there is no
/// gate: a block then keeps its queries in their place of `out` until the sums go there, and takes four times the queries in
/// two terms; the bits are the same either way. The same holds for attend_few_on_cores.
/// Throws where cores_can() is false.
void attend_on_cores(const Cores& a, int rows, bool two, void* stream);
/// A few rows (written ones, a window of drafts): the keys in parts on the grid of positions, every part a block of its
/// own, and the parts joined in rising order. Queries, softmax weights and derived keys are two FP16 terms each here (the
/// value and what its rounding left), so the result is within FP32's own error of unrounded sums; a few rows wait for
/// memory, not for products. A row's parts follow from its own keys, so one row and a window give it the same bits.
/// Scratch for `rows` rows at any depth:
size_t cores_scratch_floats(const Cores& a, int rows);
void attend_few_on_cores(const Cores& a, int rows, float* scratch, void* stream);

}  // namespace basalt::oldgpu::gqa
