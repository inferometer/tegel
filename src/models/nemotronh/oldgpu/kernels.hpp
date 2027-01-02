// src/models/nemotronh/oldgpu/kernels.hpp - Nemotron-H's layers for cards without FP8 tensor cores: the Mamba-2 mixer, the
// attention without positions, and the steps between the matrix products.
//
// Activations are FP32 rows ([rows][width], row-major) and every pointer device memory unless a comment says otherwise.
// A row has the same bits in any call, whatever rows share it, and on every card; attend_prompt alone rounds otherwise.
// `stream` may be null. A failed launch throws.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::nemotronh::oldgpu {

// ---- Mamba-2 ----------------------------------------------------------------------------------------------------------

constexpr int kState = 128;      ///< a head's state is [kHeadDim][kState]
constexpr int kHeadDim = 64;
constexpr int kTaps = 4;         ///< of the causal convolution
constexpr int kNormGroup = 512;  ///< values the gated norm takes together

/// The projection's row is gate z [inner] | x [inner] | B [groups][kState] | C [groups][kState] | dt [heads].
struct MambaShape {
    int heads = 0, groups = 0;
    int inner() const { return heads * kHeadDim; }
    int conv() const { return inner() + 2 * groups * kState; }   ///< columns of the convolution: x, B and C
    int proj() const { return inner() + conv() + heads; }
    int64_t scan_floats() const { return static_cast<int64_t>(heads) * kHeadDim * kState; }
    int64_t conv_floats() const { return static_cast<int64_t>(kTaps - 1) * conv(); }
};
struct MambaWeights {
    const float *conv = nullptr, *conv_bias = nullptr;   ///< [conv()][kTaps], the oldest input's tap first
    const float *a = nullptr, *d = nullptr, *dt_bias = nullptr;   ///< [heads]; a is negative
    const float* norm = nullptr;                          ///< [inner()]
};
/// The scan's inputs: x, B and C through the convolution (history [kTaps - 1][conv()], the oldest first, moved past the
/// rows) and SiLU into `in` [rows][conv()], and each head's {decay, dt} into `steps` [rows][heads][2]: dt = softplus(dt +
/// dt_bias), decay = exp(dt a). dt has no lower bound: long memories live on steps far below the config's time_step_min.
void mamba_inputs(const float* proj, const MambaWeights& w, const MambaShape& s, float* history, int rows, float* in, float* steps, void* stream);
/// The recurrence in row order, the state in registers from the first row to the last:
///   S = decay S + (dt x) B^T,  out = S C + d x,   S [heads][kHeadDim][kState] in place, out [rows][inner()].
void mamba_scan(const float* in, const float* steps, const float* d, const MambaShape& s, float* state, int rows, float* out, void* stream);
/// y[r][g] = rms(y[r][g] * silu(z[r][g])) * w[g] over groups of kNormGroup values, z the projection's gate.
void mamba_gate_norm(float* y, const float* proj, const float* w, float eps, const MambaShape& s, int rows, void* stream);

// ---- attention --------------------------------------------------------------------------------------------------------

constexpr int kAttnDim = 128;     ///< a head's width
constexpr int kGroupHeads = 16;   ///< query heads that share a KV head
constexpr int kKeysPart = 256;    ///< keys a block of attend takes

/// A position's cells: for each KV head the key, then the value, FP16.
constexpr size_t kv_row_values(int kv_heads) { return static_cast<size_t>(kv_heads) * 2 * kAttnDim; }
/// k and v [rows][kv_heads][kAttnDim] into positions pos0 + r.
void kv_store(const float* k, const float* v, int kv_heads, int64_t pos0, int rows, uint16_t* kv, void* stream);
/// Bytes of attend's scratch for `rows` rows over at most `keys` positions.
size_t attend_scratch_bytes(int rows, int64_t keys, int kv_heads);
/// Causal attention of the rows at positions pos0 + r over 0..pos0 + r, scores times 1 / sqrt(kAttnDim); q and out
/// [rows][kv_heads * kGroupHeads][kAttnDim]. A row's keys go in parts of kKeysPart.
void attend(const float* q, int kv_heads, int64_t pos0, int rows, const uint16_t* kv, void* scratch, float* out, void* stream);
/// The same on the FP16 tensor cores (core::has_tensor_cores), for a long prompt chunk: queries and softmax weights round
/// to FP16.
void attend_prompt(const float* q, int kv_heads, int64_t pos0, int rows, const uint16_t* kv, float* out, void* stream);
/// The same in FP32, for the rows of a long prompt in a run with a card that has no tensor cores: many rows share the reads
/// of the cells. Its sums have another order than attend's, so its last bits differ.
void attend_prompt_fp32(const float* q, int kv_heads, int64_t pos0, int rows, const uint16_t* kv, float* out, void* stream);
/// Of at most `most` rows, as many as attend_prompt_fp32 takes without leaving processors of the card idle at the end.
int attend_prompt_fp32_rows(int most, int kv_heads, int device);
/// The card's compute capability, 86 for 8.6.
int compute_capability(int device);

// ---- between the products ---------------------------------------------------------------------------------------------

/// out[r] = x[r] / sqrt(mean(x[r]^2) + eps) * w, and the same into `host`, page-locked, where there is one.
void rms_norm(const float* x, const float* w, int rows, int width, float eps, float* out, void* stream, float* host = nullptr);
/// add(x, a, b) over the rows and then rms_norm(x), in one launch; without `a` the norm alone.
void add_norm(float* x, const float* a, const float* b, const float* w, int rows, int width, float eps, float* out, void* stream, float* host = nullptr);
/// x = max(x, 0)^2 over n values.
void relu2(float* x, int64_t n, void* stream);
/// x += a + b over n values; b may be null.
void add(float* x, const float* a, const float* b, int64_t n, void* stream);
/// out[r] = x[r] W^T for an FP32 W [n_out][n_in], n_in a multiple of 128.
void f32_rows(const float* w, int n_out, int n_in, const float* x, int rows, float* out, void* stream);

}  // namespace basalt::models::nemotronh::oldgpu
