// src/models/qwen4exp/backend_ext_hc_chunk.hpp - the hyper-connection products of a long prompt on the FP16 tensor cores.
//
// A read of the hyper-connections multiplies the normalized residual ([rows][hc n_embd]) by `down` and `inject` (Q8_0 or
// BF16) and the low-rank rows by `up` (Q6_K or BF16), then mixes the hc streams.  Here rows and weights are FP16: a row's values and
// a weight (a code times its scale, or a BF16 value) each rounded to 11 bits, where the integer products round the rows to 8, and the
// sums FP32.  A weight under 6e-5 keeps 3e-8 of absolute precision.  The low-rank rows' activation and the mix of the
// streams happen where the sums are, so the second product's output does not pass through memory.
//
// Two forms with the same bits: tiles that decode the weights they stage, and from sm_80 on tiles that copy weights decoded
// once for all pieces of a chunk (HcChunkArgs::half).
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace basalt::models::qwen4exp::backend_ext::cuda {

struct HcChunkArgs {
    const uint8_t* down;     ///< Q8_0 or with `bf16` BF16 [lr][hc n_embd]
    const uint8_t* inject;   ///< the same [hc][hc n_embd], or null with inject_out
    const uint8_t* up;       ///< Q6_K or BF16 [hc n_embd][lr]
    const uint16_t* xn;      ///< [rows][hc n_embd] FP16: the normalized residual
    float* lo;               ///< [rows][lr]: silu(down xn / hc)
    float* inject_out;       ///< [rows][hc]: inject xn
    float* mixed;            ///< [rows][n_embd]: sum over the streams of xn sigmoid(up lo), over hc
    float* work;             ///< rows * hc * n_embd floats
    int rows, hc, n_embd, lr;
    bool tall;               ///< tiles of 256 rows for a piece of more than 128, where hc_tall_tiles() says so; same bits
    bool bf16;               ///< all three matrices are BF16, 16-byte aligned
    const uint16_t* half = nullptr;   ///< the matrices as hc_chunk_decode() writes them: the products take these; `tall` and `bf16` do not matter then
};

inline constexpr int kHcSegment = 1024;   ///< inputs of `down` and `inject` a block sums

/// Whether the kernels take these sizes: 4 streams, n_embd in 256s, lr in 256s or with BF16 weights in 32s, and `work` holds each segment's sums of `down`
/// and `inject` (in tiles of 64 outputs) and the low-rank rows in FP16.  The formats are the caller's to check.
constexpr bool hc_chunk_covers(int64_t hc, int64_t n_embd, int64_t lr, bool bf16) {
    return hc == 4 && n_embd > 0 && n_embd % 256 == 0 && lr > 0 && lr % (bf16 ? 32 : 256) == 0 &&
           hc * n_embd / kHcSegment * ((lr + hc + 63) / 64 * 64) + lr / 2 <= hc * n_embd;
}
/// The FP16 values of a read's matrices: down [lr][hc n_embd], inject [hc][hc n_embd], up [hc n_embd][lr].
constexpr int64_t hc_chunk_halves(int64_t hc, int64_t n_embd, int64_t lr) { return (2 * lr + hc) * hc * n_embd; }
/// Whether a card of this compute capability has the kernels for decoded weights.
constexpr bool hc_half_tiles(int cc_major) { return cc_major >= 8; }
/// The least piece that takes decoded weights.  A tile of theirs walks all inputs of `down`, so a short piece leaves the card half empty.
inline constexpr int64_t kHcHalfRows = 513;
/// Writes the values of `down`, `inject` (null: none) and `up`, Q8_0 and Q6_K, to `to`, rounded as the other form's tiles round them.
void hc_chunk_decode(cudaStream_t stream, const uint8_t* down, const uint8_t* inject, const uint8_t* up, uint16_t* to, int hc, int n_embd, int lr);
/// Enqueues both products on `stream`.  Only on a card with FP16 tensor cores, and after load_hc_chunk() there.
void hc_chunk_products(cudaStream_t stream, const HcChunkArgs& args);
/// Whether a card of this compute capability is faster with tiles of 256 rows.  2,048 rows alone: RTX 2070 SUPER 1,670 to 1,711 us
/// against 1,816 to 1,825 with 128; RTX 3070 1,324 to 1,423 against 1,240 to 1,270.
constexpr bool hc_tall_tiles(int cc_major) { return cc_major < 8; }
/// Gives the kernels their shared memory on the current card and loads them; `half`: those of decoded weights too.
cudaError_t load_hc_chunk(bool tall, bool half);

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
