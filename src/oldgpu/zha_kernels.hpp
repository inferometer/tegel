// src/oldgpu/zha_kernels.hpp - the launches of zha.hpp's index, in the order a call makes them. They enqueue on the stream and
// throw std::runtime_error when a launch fails.
#pragma once

#include "oldgpu/zha.hpp"

namespace basalt::oldgpu::zha {

/// The parts a head's sums come in: values [kDim], the largest score, the sum of the weights under it.
constexpr int kPartFloats = kDim + 2;
constexpr int kTokenExact = 16, kTokenTail = 32;   ///< of a written token
constexpr int kTileExact = 3, kTileTail = 8;       ///< of a prompt's row: the exact chunks', at most so many of the others'
constexpr int kListInts = kMost + 2;               ///< a token's list: how many chunks, then the chunks in their order

// ---- zha_store.cu
/// The rows from their fp16 cells into the 4-bit rows and the ring.
void store(const Feed& f, int kv_heads, const Rows4& rows, const Ring8& ring, cudaStream_t st);
/// The summaries of chunks [from, to), out of the 4-bit rows.
void summarize(const float* refs, const Rows4& rows, int from, int to, int kv_heads, int chunks, const Sums& sums, cudaStream_t st);
void forget(const Pool& p, int kv_heads, int chunks, cudaStream_t st);

// ---- zha_choose.cu
/// One token: score and ref [heads][chunks]; bits [kv_heads][chunks / 32] and list [kv_heads][kListInts] of the chunks it reads
/// exactly, those of the ring left out; place [kv_heads][kMost + 1] of the list's chunks in the pool, where they are afterwards.
void score_token(const float* q, const Sums& sums, int kv_heads, int chunks, int built, float* score, uint8_t* ref, cudaStream_t st);
void choose_token(const float* score, int kv_heads, int chunks, int64_t pos, uint32_t* bits, int* list, cudaStream_t st);
void pool(const Rows4& rows, const Pool& p, const int* list, int* place, int kv_heads, int chunks, int now, cudaStream_t st);

/// A prompt's rows for key/value head g, whose tiles are blocks: score and ref [kPer][rows][chunks], top [kPer][rows], bits
/// [tiles][chunks / 32].
struct Tiles {
    int g = 0, kv_heads = 0, chunks = 0, built = 0;
    int64_t pos = 0;
    int rows = 0;
    float *score = nullptr, *top = nullptr;
    uint8_t* ref = nullptr;
    uint32_t* bits = nullptr;
    __host__ __device__ int lead() const { return static_cast<int>(pos % kTile); }   ///< of the first tile, the places before the first row
    __host__ __device__ int count() const { return (lead() + rows + kTile - 1) / kTile; }
};
void choose_tiles(const Tiles& t, cudaStream_t st);
/// Chunks the tiles read that `have` [chunks / 32] lacks, from the 4-bit rows into `stage`, chunk c at row c * kChunk.
void stage(const Tiles& t, const Rows4& rows, const Rows4& stage, uint32_t* have, cudaStream_t st);

// ---- zha_token.cu
/// The chunks not chosen, then the chosen ones and the recent keys, then the parts [heads][kTokenExact + kTokenTail] joined.
void token_attention(const Feed& f, int row, const Shape& s, const Ring8& ring, const Sums& sums, const Pool& p, const float* score, const uint8_t* ref,
                     const uint32_t* bits, const int* list, const int* place, float* part, cudaStream_t st);

// ---- zha_tiles.cu
void score_tiles(const Tiles& t, const float* q, const Sums& sums, bool cores, cudaStream_t st);
/// bias [kPer][rows][extent], part [rows][kPer][kTileExact + kTileTail]
void tile_attention(const Tiles& t, const Feed& f, const Shape& s, const Ring8& ring, const Rows4& stage, const Sums& sums, float* bias, float* part, cudaStream_t st);

}  // namespace basalt::oldgpu::zha
