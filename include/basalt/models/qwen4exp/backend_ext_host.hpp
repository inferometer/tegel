// include/basalt/models/qwen4exp/backend_ext_host.hpp - host scalar reference for the Qwen4 old-GPU extension ops.
//
// Every function here mirrors the portable CUDA kernels in backend_ext_kernels.cu (Phase 1) and
// backend_ext_qsa.cu (QSA Phase 2); they share backend_ext_math.cuh's decoders/helpers, operating on plain host
// buffers.  Used by tests/models/qwen4exp/backend_ext_*_host_test.cpp and as the parity oracle for future GPU
// runs; no CUDA headers, no device calls.
#pragma once

#include "basalt/backend/result.hpp"
#include "basalt/backend/types.hpp"
#include "basalt/models/qwen4exp/backend_ext.hpp"

#include <cstdint>

namespace basalt::models::qwen4exp::backend_ext::host {

/// Host matrix view for the reference ops.  Supported formats are backend_ext::linear_format_supported()
/// (F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K); row_bytes <= 0 derives the packed stride from fmt/cols.
struct Matrix {
    backend::QuantFormat fmt = backend::QuantFormat::Unknown;
    const void* data = nullptr;
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t row_bytes = 0;  ///< <= 0: derived from fmt and cols
};

/// y [rows][out_rows] = x [rows][in_cols] * W^T, W [out_rows][in_cols] (FP32 accumulate, ascending k order).
backend::Result linear(const Matrix& weight, const float* x, float* out, int rows);

/// out[r][c] = x[r][c] * rsqrt(mean_c x[r][c]^2 + eps) * gamma[c].  out may equal x exactly.
backend::Result rms_norm(const float* x, const float* gamma, float* out, int rows, int cols, float eps);

/// acc[i] += src[i].
backend::Result add_rows(const float* src, float* acc, int64_t count);

/// Partial NEOX rope in place: for each row, first n_rot dims rotate pair (i, i + n_rot/2) with
/// cos_tab/sin_tab [max_pos][n_rot/2]; tail dims untouched.  pos is [rows] host int32; max_pos > 0 validates.
backend::Result rope(float* x, const int32_t* pos, const float* cos_tab, const float* sin_tab, int rows, int head_dim,
                     int n_rot, int max_pos = 0);

/// Hyper-connection weights: norm [hc][n_embd] (or flat [1][hc*n_embd]), down [hc_lr][hc*n_embd],
/// up [hc*n_embd][hc_lr], inject [hc][hc*n_embd] optional (data null / rows 0 for the final mixer).
struct HcWeights {
    Matrix norm;
    Matrix down;
    Matrix up;
    Matrix inject;
    int hc = 0;
    int n_embd = 0;
    int hc_lr = 0;
    float eps = 0.0f;
};

struct HcReadArgs {
    float* R = nullptr;              ///< [rows][hc*n_embd], in/out (R' written when apply)
    const float* bo_prev = nullptr;  ///< [rows][n_embd], required when apply
    const float* inj_prev = nullptr; ///< [rows][hc], required when apply
    bool apply = false;
    float* mixed = nullptr;          ///< [rows][n_embd]
    float* lo = nullptr;             ///< [rows][hc_lr]
    float* rs = nullptr;             ///< [rows][hc]
    float* inject_out = nullptr;     ///< optional [rows][hc]; requires inject weight
    int rows = 0;
};

/// Qwen4 hyper-connection read (see backend_ext.hpp HcReadArgs).
backend::Result hc_read(const HcWeights& w, const HcReadArgs& a);

struct HcWriteArgs {
    float* R = nullptr;     ///< [rows][hc*n_embd] in/out
    const float* bo = nullptr;  ///< [rows][n_embd]
    const float* inj = nullptr; ///< [rows][hc]
    int rows = 0;
    int hc = 0;
    int n_embd = 0;
};

/// R[t,c,d] += bo[t,d] * 2 * sigmoid(inj[t,c] / hc).
backend::Result hc_write(const HcWriteArgs& a);

/// Qwen4 GDN weights/geometry (backend_ext.hpp GdnPlan).  state is [S][v_heads][S] FP32 followed by conv history
/// [conv_channels][conv_kernel-1] FP32, both updated in place.
struct GdnWeights {
    Matrix qkv;
    Matrix gate;
    Matrix out;
    Matrix alpha;
    Matrix beta;
    Matrix conv;
    const float* norm_w = nullptr;   ///< [state_size]
    const float* dt_bias = nullptr;  ///< [v_heads]
    const float* ssm_a = nullptr;    ///< [v_heads] direct multiplier
    int n_embd = 0;
    int conv_channels = 0;
    int k_heads = 0;
    int v_heads = 0;
    int state_size = 0;
    int conv_kernel = 0;
    bool gate_silu = false;
    float eps = 0.0f;
};

struct GdnArgs {
    const float* x = nullptr;    ///< [rows][n_embd]
    float* out = nullptr;        ///< [rows][n_embd]
    float* state = nullptr;      ///< in/out
    int rows = 0;
};

/// Qwen4 GDN for `rows` sequential tokens (both step and chunk use this same math).
backend::Result gdn(const GdnWeights& w, const GdnArgs& a);

/// PLE weights: key [D][n_embd], value [n_embd][n_embd], conv [D][conv_kernel] (row c holds taps k=0..K-1);
/// D = hc*n_embd; norm_key/norm_query/norm_conv [D] device F32-shaped host arrays; dilation = ngram_size (3).
struct PleWeights {
    Matrix key;
    Matrix value;
    Matrix conv;
    const float* norm_key = nullptr;
    const float* norm_query = nullptr;
    const float* norm_conv = nullptr;
    int hc = 0;
    int n_embd = 0;
    int conv_kernel = 0;
    int dilation = 3;
};

struct PleArgs {
    const float* emb = nullptr;  ///< [rows][n_embd]
    float* R = nullptr;          ///< [rows][hc*n_embd] in/out
    float* hist_rows = nullptr;  ///< [hc*n_embd][history_rows] row-fastest in/out, history_rows=(conv_kernel-1)*dilation
    int rows = 0;
};

/// PLE block over `rows` sequential tokens (updates hist_rows in place after each token).
backend::Result ple_block(const PleWeights& w, const PleArgs& a);

/// Shared expert: gate/up [n_ff][n_embd], down [n_embd][n_ff], gate_vec [1][n_embd] (or flat rows*cols==n_embd).
struct SharedExpertWeights {
    Matrix gate;
    Matrix up;
    Matrix down;
    Matrix gate_vec;
    int n_embd = 0;
    int n_ff = 0;
};

/// out = sigmoid(gate_vec . x) * down(silu(gate x) * (up x)).
backend::Result shared_expert_gated(const SharedExpertWeights& w, const float* x, float* out, int rows);

// ---- QSA (Phase 2) host references ------------------------------------------------------------------------------
// These take the same ABI structs as the CUDA ops, with host-accessible buffers (the "device" comments describe
// layouts only).  They mirror the portable CUDA kernels' validation and exact Qwen4/QSA arithmetic, including
// the steps-record validation that a capture-safe CUDA launcher cannot do on the host.

/// Indexer key append/pooling/rotation (rounded raw keys via fp16, block mean norm+rope, dead spare, block_pos).
backend::Result qsa_index_append(const QsaIndexPlan& plan, const QsaIndexArgs& args);

/// Block scores (RELU per head, tail dead key + 1e9 tail bias) and top-k cell selection (ascending ids, ties by
/// lowest cell index); quiet rows write no ids.
backend::Result qsa_select(const QsaSelectPlan& plan, const QsaSelectArgs& args);

/// QSA attention over paged F16/INT8 KV (append active rows' new_k/new_v, then selected-cell GQA attention, optional
/// sigmoid output gate into attn_gated).  Decode and prompt share the selected-cell arithmetic; the prompt op's
/// causal selection is carried in its per-row steps/ids exactly like upstream.
backend::Result qsa_decode_attn(const QsaAttnPlan& plan, const QsaAttnArgs& args);
backend::Result qsa_prompt_attn(const QsaAttnPlan& plan, const QsaAttnArgs& args);

}  // namespace basalt::models::qwen4exp::backend_ext::host
