// src/oldgpu/attend.hpp - attention over every cell of a cache, query heads in groups that share a key/value head of 256
// values. Everything is device memory and a pure enqueue; a failed launch throws std::runtime_error.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::oldgpu::attention {

constexpr int kDim = 256;        ///< of a head
constexpr int kMaxPer = 8;       ///< query heads a key/value head has at most
constexpr int kFewRows = 64;     ///< up to here a row's bits are its own, on every card

/// A layer's cache: FP16 [kv_heads][cells][256], keys normed and turned to their positions.
struct Cache {
    uint16_t *k = nullptr, *v = nullptr;
    int64_t cells = 0;
    static size_t values(int kv_heads, int64_t cells) { return static_cast<size_t>(kv_heads) * static_cast<size_t>(cells) * kDim; }   ///< of k, and of v
};
struct Shape {
    int heads = 0, kv_heads = 0;
    float eps = 0.0f;                ///< of the norms
    const float* turn = nullptr;     ///< [cells][rot / 2][2]: the cosine and sine of a position's angles
    int rot = 0;                     ///< the first values of a head turn, value i with value i + rot / 2; at most 128
};

/// Rows at positions pos0 + r: keys k and values v [rows][kv_heads * 256] into the cache, the keys through their norm [256].
void store(const Shape& s, const Cache& c, const float* k, const float* v, const float* k_norm, int64_t pos0, int rows, cudaStream_t st);
/// Queries qg [rows][heads][512], a head's query and then its gate: q [rows][heads][256] normed and turned.
void queries(const Shape& s, const float* qg, const float* q_norm, int64_t pos0, int rows, float* q, cudaStream_t st);
/// Whether the current card has the FP16 tensor cores attend() uses: RTX 20 and later.
bool has_cores();
/// Bytes of attend's scratch for a cache of `cells`.
size_t scratch_bytes(const Shape& s, int64_t cells);
/// out [rows][heads][256] = softmax(q k / 16) v over cells 0 .. pos0 + r, times sigmoid(gate). `cores`: on FP16 tensor cores
/// (has_cores()), which round otherwise. Either way a row has the same bits beside any others.
void attend(const Shape& s, const Cache& c, const float* q, const float* qg, int64_t pos0, int rows, bool cores, void* scratch, float* out, cudaStream_t st);

}  // namespace basalt::oldgpu::attention
