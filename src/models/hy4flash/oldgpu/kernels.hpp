// src/models/hy4flash/oldgpu/kernels.hpp - what only Hy4-flash needs on cards without FP8 tensor cores, beside the shared
// parts (oldgpu/mla.hpp, heads_product.hpp, pooled_index.hpp, hyper.hpp, routing.hpp): the Engram step on the four
// streams, the attention's output gate, and products with the FP32 matrices the pack keeps (the router, the indexer's
// head weights). Plain FP32, a row's bits its own in any call. Device pointers; a call enqueues; a failed launch throws
// std::runtime_error. Host references in double precision at the end, for kernels_parity.cpp.
//
// The Engram formulas are those of Basalt's engram_kernel and engram_norm_e4m3 (src/models/hy4flash/kernels/ops.cu),
// which follow llama.cpp's hy_v4_flash graph (MIT, The ggml authors).
#pragma once

#include <cstdint>

namespace basalt::models::hy4flash::oldgpu {

/// The Engram step, in place on x [rows][4][n]: for stream i with key = kv[r][i] + kv_b[i] and value = kv[r][4] + kv_b[4],
///   d = sum_j (x_i[j] / rms(x_i)) (key[j] / rms(key)) gate_w[i][j] / sqrt(n),  gate = sigmoid(sign(d) sqrt(max(|d|, 1e-6))),
///   x_i[j] += (value[j] / rms(value)) pre_gamma[j] (gate + hc_scale[i][j]) valid[r];   rms(v) = sqrt(mean v^2 + eps).
/// kv [rows][5][n], kv_b [5][n], gate_w and hc_scale [4][n], pre_gamma [n], valid [rows]. n a multiple of 256.
void engram_apply(const float* kv, const float* kv_b, const float* gate_w, const float* pre_gamma, const float* hc_scale, const float* valid, int rows, int n,
                  float eps, float* x, void* stream);

/// x[i] *= 1 / (1 + exp(-g[i])), `count` values.
void gate_sigmoid(const float* g, float* x, int64_t count, void* stream);

/// y[r][o] = scale * sum_c w[o][c] x[r][c], c in order with one FMA each; w is FP32 [n_out][n_in]. y's rows are ld_y apart
/// (0: n_out).
void f32_rows(const float* w, int n_out, int n_in, float scale, const float* x, int rows, float* y, int64_t ld_y, void* stream);

/// A table row as the Engram projection takes it, on the host: out[i] = ((v[i] * r) * norm_w[i]) * valid with
/// r = 1 / sqrt(sum v^2 / n + 1.1920929e-07), the sum in order, in float: Basalt's host loop, bit for bit.
void engram_norm_row(const float* v, const float* norm_w, float valid, int n, float* out);
/// A table row's values from its bytes: `type` 43 or 44 (E4M3, a byte a value), 30 (BF16) or 20 (IQ4_NL, blocks of 32).
/// False for another type or a row that is not whole blocks.
bool engram_row_values(int type, const uint8_t* row, int n, float* out);
/// A row's bytes in the table, 0 for a type engram_row_values() does not read.
uint32_t engram_row_bytes(int type, int n);

// ---- host references ---------------------------------------------------------------------------------------------------
void engram_apply_reference(const float* kv, const float* kv_b, const float* gate_w, const float* pre_gamma, const float* hc_scale, const float* valid, int rows,
                            int n, float eps, const float* x, double* out);

}  // namespace basalt::models::hy4flash::oldgpu
