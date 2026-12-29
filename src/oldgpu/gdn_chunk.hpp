// src/oldgpu/gdn_chunk.hpp - the GDN recurrence of a long prompt in chunks of 16 tokens on the FP16
// tensor cores.
//
// The recurrence of gdn_forward() takes a row after the other, each a walk over the state in FP32.  A chunk of 16 rows can
// be solved at once: the rows' influence on each other is a 16 x 16 triangular system, and the state enters and leaves
// through products of 16 rows by 128 keys.  Those products run on the FP16 tensor cores with FP32 sums; the state itself
// stays FP32.  The rounding differs from the row form's, and it depends on where the chunks of 16 begin, so only feeds
// that are in the prompt arithmetic take it, and cards without FP16 tensor cores keep the row form.
//
// Qwen4 and the dense models with such layers share it; their buffers differ in two layouts, which the arguments name.
#pragma once

#include "basalt/backend/types.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>

namespace basalt::oldgpu {

inline constexpr int kGdnChunk = 16;                  ///< tokens solved together
inline constexpr int kGdnMostGroup = 3;               ///< the most value heads of a key head
inline constexpr int kGdnChunkQkBytes = 8192;         ///< scratch of a chunk and key head
inline constexpr int kGdnChunkControlBytes = 1152;    ///< and of a chunk and value head

/// The scratch gdn_chunk_solve() needs for `rows` rows.
inline constexpr uint64_t gdn_chunk_bytes(int64_t rows, int64_t k_heads, int64_t v_heads) {
    return static_cast<uint64_t>((rows + kGdnChunk - 1) / kGdnChunk) *
           static_cast<uint64_t>(k_heads * kGdnChunkQkBytes + v_heads * kGdnChunkControlBytes);
}

struct GdnChunkArgs {
    const float* qkv;       ///< [rows][(2 k_heads + v_heads) 128]: the projections, before the convolution
    const uint8_t* conv;    ///< [(2 k_heads + v_heads) 128][4]: a channel's weights over its last four rows, conv_row_bytes apart
    backend::QuantFormat conv_format;
    int64_t conv_row_bytes;
    float* history;         ///< a channel's three rows before the first, in and out: [channels][3], or [3][channels] with history_by_row
    float eps;              ///< of the q and k rows' norm
    const float* alpha;     ///< [rows][v_heads], before the softplus; a row's are gate_step floats after the row's before
    const float* beta;      ///< [rows][v_heads], before the sigmoid, as alpha
    const float* dt_bias;   ///< [v_heads]
    const float* ssm_a;     ///< [v_heads]
    float* state;           ///< [128 keys][v_heads][128], in and out
    float* y;               ///< [rows][v_heads][128]: q . state / sqrt(128)
    uint8_t* work;          ///< gdn_chunk_bytes()
    int rows, k_heads, v_heads;
    int gate_step = 0;             ///< 0: v_heads
    bool history_by_row = false;
};

/// Whether the kernels take this geometry (a state of 128, up to kGdnMostGroup value heads a key head).
bool gdn_chunk_covers(int state_size, int k_heads, int v_heads);
/// Enqueues the recurrence over the rows on `stream`.  Only on a card with FP16 tensor cores.
void gdn_chunk_solve(cudaStream_t stream, const GdnChunkArgs& args);
/// Loads the kernels now.
void load_gdn_chunk();

}  // namespace basalt::oldgpu
