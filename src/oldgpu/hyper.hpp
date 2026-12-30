// src/oldgpu/hyper.hpp - hyper-connections on cards without FP8 tensor cores: several residual streams a token, mixed into a
// sublayer's input by coefficients computed from the streams themselves, and its output spread back over them. Both forms
// the models have: with a Sinkhorn-normalised mix between the streams, and the identity form, where a stream keeps its own
// residual.
//
// The formulas are those of Basalt's include/basalt/kernels/mhc.hpp, which adapted them from llama.cpp's build_hc_mixes,
// build_hc_sinkhorn, build_hc_pre and build_hc_post (MIT, The ggml authors). Basalt's kernels use cp.async and the card's
// own exp and rsqrt; these are plain FP32 for sm_60 to sm_86 with the arithmetic of backend/common/expert_math.hpp and one
// stated order of every sum, so the host functions below give the card's bits and serve as the parity test's reference.
// Against Basalt's kernels the results agree within rounding, not bit for bit.
//
// Streams lie [rows][streams][n]; coefficients are kCoef floats a row: pre[4], post[4], comb[16] as comb[src * 4 + dst].
// Device pointers, a call enqueues on the stream, a row has the same bits in any call, a failed launch throws.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::oldgpu::hyper {

inline constexpr int kStreams = 4, kCoef = 24;

struct Shape {
    int n = 0;                 ///< a stream's width, a multiple of 4
    float rms_eps = 1e-20f;    ///< of the streams' rms
    float eps = 1e-6f;         ///< the sigmoids' offset and the Sinkhorn floor
    int sinkhorn = 20;         ///< rounds of the mix between streams; 0: the identity form
    float magnitude = 2.0f;    ///< the identity form's post = magnitude * sigmoid + eps
    int mixes = kCoef;         ///< rows of fn: 24 with Sinkhorn; the identity form has 8 (pre, post), or 4 for the head (pre alone)
};
/// Floats mixes() writes a row: 24, or 4 for the identity form's head.
inline int coef_stride(const Shape& s) { return s.sinkhorn == 0 && s.mixes == 4 ? 4 : kCoef; }

/// coef[rows][coef_stride] from the streams x: m = fn[mixes][4 n] . x_flat / sqrt(mean(x_flat^2) + rms_eps), then
///   Sinkhorn form: pre = sigmoid(m scale[0] + base) + eps, post = 2 sigmoid(m scale[1] + base), comb = softmax over dst for
///     each src, + eps, one column normalisation, then sinkhorn - 1 rounds of row and column normalisation;
///   identity form: pre as above, post = magnitude sigmoid(m scale[1] + base) + eps, comb the identity.
/// fn is FP32 [mixes][4 n], scale [3] (2 for the identity form), base [mixes]. `few`: scratch of kFewFloats; with it up to
/// kFewRows rows of the identity form are spread over the card, else a row is one block. The bits are the same.
inline constexpr int kFewRows = 8, kFewFloats = kFewRows * 8 * 9;
void mixes(const Shape& s, const float* x, const float* fn, const float* scale, const float* base, int rows, float* coef, void* stream, float* few = nullptr);
/// out[rows][n] = sum_s pre[s] x[s], pre the first 4 floats of a row of `coef` (stride floats a row).
void collapse(const float* x, const float* coef, int stride, int rows, int n, float* out, void* stream);
/// x_out[dst] = post[dst] f + sum_src comb[src * 4 + dst] x[src], f [rows][n]. x_out may be x.
void expand(const float* f, const float* x, const float* coef, int rows, int n, float* x_out, void* stream);
/// x[rows][4][n] = four copies of row[rows][n]: the embedding at the model's start.
void spread(const float* row, int rows, int n, float* x, void* stream);

/// The same on the host with the same bits, host pointers.
void mixes_host(const Shape& s, const float* x, const float* fn, const float* scale, const float* base, int rows, float* coef);
void collapse_host(const float* x, const float* coef, int stride, int rows, int n, float* out);
void expand_host(const float* f, const float* x, const float* coef, int rows, int n, float* x_out);

}  // namespace basalt::oldgpu::hyper
