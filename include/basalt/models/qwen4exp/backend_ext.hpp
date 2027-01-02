// include/basalt/models/qwen4exp/backend_ext.hpp - Qwen4 old-GPU model extension ABI (v1).
//
// Qwen4-Exp (Qwen3.8-Flash-Next / Qwen4-35B-A3B) has its own engine and its own Blackwell-oriented CUDA
// kernels (QSA sparse attention + indexer, hyper-connections, Qwen4's GDN convention, PLE, BF16/GGUF dense
// projections).  The generic T0 stage table (include/basalt/backend/ops.hpp) cannot express those stages, and
// the old-GPU builds of the upstream kernels are refusing stubs (src/models/qwen4exp/oldgpu).  This
// header is the model-owned extension contract an old-GPU backend implements so a Qwen4 engine can run on
// Pascal through Ampere without calling any upstream Blackwell kernel.
//
// Split of responsibility with the generic T0 stages:
//   * generic T0 stages reused by the Qwen4 old-GPU path:
//       - CodecOps (support levels / form resolution for every weight format),
//       - RouterOps (Qwen4 router: Softmax over n_expert, top_k, normalize = Geometry::norm_topk, no bias,
//         no softcap; RouterPlan.route_flags = 0),
//       - MoeOps (routed experts: gated SwiGLU, gate_up_fused or gate+up + down, mixed formats, ExpertTierHooks/
//         CPU/RAM tier through MoePlan::tier or kExpertLayerFlagHostBacked),
//       - CpuExpertOps (expert RAM/host tier when the backend runs missed experts on the CPU),
//       - HeadOps / SampleOps (logits + sampling; the final RMSNorm can be folded into HeadPlan::norm_w/eps).
//   * this extension owns the Qwen4-specific stages:
//       - dense linear projections (BF16 or decoded GGUF/K-quant/IQ4_XS WeightPlans),
//       - weighted RMSNorm alone or with partial NEOX rope, residual row add,
//       - hyper-connection read/write (include/basalt/models/qwen4exp/kernels/hc_fused.hpp,
//         kernels/fused_gr.hpp, prefill/kernels_body_hc.inc),
//       - Qwen4 GDN step/chunk (upstream convention: conv+SiLU on the whole qkv stream, L2 q/k norm, gate =
//         softplus(alpha + dt_bias) * ssm_a, closing norm * sigmoid(z) [or silu when Geometry::gdn_gate_silu],
//         state [S][v_heads][S] FP32 followed by conv history [C][conv_kernel-1] FP32),
//       - QSA indexer append/select and sparse attention (F16 or INT8 KV pools only; NVFP4/K8V4/K8V5 are not
//         part of v1),
//       - PLE block (the host-side n-gram hash and gathered table rows stay in shared host code: kernels/ngram.cpp,
//         PleTable; only the device block is an op),
//       - gated shared expert (SwiGLU expert times sigmoid(w_gate . x), added to the routed output by add_rows).
//
// Lookup: backend::extension_for<backend_ext::Ops>(device, "qwen4exp", backend_ext::kVersion) once at plan time.
// The table is a pure POD of function pointers (no CUDA/model headers).  A backend registers its table through
// its ext_<arch> registry (src/models/qwen4exp/backend_ext.cpp mirrors src/models/qwen35/backend_ext.cpp).
// Every op returns backend::Result; an op refused/unimplemented must return Status::Refuted/NotImplemented with a
// clear message rather than silently substituting different math.  A null function pointer means "not
// implemented"; the planner (oldgpu_plan.hpp) refuses the model before allocation unless every required op is
// present and every required format/stage is supported.
//
// Numerical contract: the boundary rows are FP32, the weights are backend::WeightPlan resolved through the
// backend's CodecOps (device_fmt Native or Decode).  Upstream Blackwell kernels mix BF16/FP16 fast paths with
// FP32 accumulation, so an old-GPU implementation may differ in rounding; parity/KLD/identity gates must pass
// before a plan is considered equivalent.  The planner records this as a general contract, not a per-op promise.
//
// Source references for the exact upstream semantics each struct documents:
//   * decode layer operations: src/models/qwen4exp/decode/layer_ops.cpp (:gdn_layer, :moe_route, :moe_shared,
//     :moe_finish, :moe_combine_parts), decode/layer_run.cpp (:qsa_layer), decode/layer.cpp (hc blocks).
//   * prompt operations: src/models/qwen4exp/prefill/{layer.cpp,gdn.cpp,qsa.cpp,ple.cpp,projection.cpp,
//     shared_expert.cpp,kernels_body_hc.inc}.
//   * kernels/headers: include/basalt/models/qwen4exp/kernels/{qsa.hpp,qsa_select.hpp,qsa_decode_attn.hpp,
//     qsa_prompt_attn.hpp,native_qsa_indexer.hpp,ple.hpp,shared_expert.hpp,hc_fused.hpp,fused_gr.hpp,
//     fused_gdn.hpp,native_rope.hpp,rope.hpp}.
//   * geometry: src/models/qwen4exp/meta.hpp, include/basalt/models/qwen4exp/shape.hpp,
//     decode/layout.hpp (ModelGeometry).
#pragma once

#include "basalt/backend/result.hpp"
#include "basalt/backend/types.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::backend {
class Device;
}

namespace basalt::models::qwen4exp::backend_ext {

/// Exact ABI version requested with backend::extension_for<Ops>().  Bump on any signature/layout/semantic change.
inline constexpr uint32_t kVersion = 1;

/// One bit per extension op; used by the planner's refusal diagnostics and by host tests.
enum class OpBit : uint32_t {
    Linear = 1u << 0,
    RmsNorm = 1u << 1,
    AddRows = 1u << 2,
    HcRead = 1u << 4,
    HcWrite = 1u << 5,
    GdnStep = 1u << 6,
    GdnChunk = 1u << 7,
    QsaIndexAppend = 1u << 8,
    QsaSelect = 1u << 9,
    QsaDecodeAttn = 1u << 10,
    QsaPromptAttn = 1u << 11,
    PleBlock = 1u << 12,
    SharedExpertGated = 1u << 13,
    RoutedSum = 1u << 15,
    RowProducts = 1u << 16,
    RowHcOpen = 1u << 17,
    RowGdn = 1u << 18,
    RowGdnKeep = 1u << 19,
    RowHistoryKeep = 1u << 20,
    RowBest = 1u << 21,
    RoutedAdd = 1u << 22,
    NormRope = 1u << 23,
    RowHcRead = 1u << 24,
};

constexpr uint32_t op_bit(OpBit bit) { return static_cast<uint32_t>(bit); }

inline constexpr uint32_t kAllOps =
    op_bit(OpBit::Linear) | op_bit(OpBit::RmsNorm) | op_bit(OpBit::AddRows) |
    op_bit(OpBit::HcRead) | op_bit(OpBit::HcWrite) | op_bit(OpBit::GdnStep) | op_bit(OpBit::GdnChunk) |
    op_bit(OpBit::QsaIndexAppend) | op_bit(OpBit::QsaSelect) | op_bit(OpBit::QsaDecodeAttn) |
    op_bit(OpBit::QsaPromptAttn) | op_bit(OpBit::PleBlock) | op_bit(OpBit::SharedExpertGated) |
    op_bit(OpBit::RoutedSum) |
    op_bit(OpBit::RowProducts) | op_bit(OpBit::RowHcOpen) | op_bit(OpBit::RowGdn) | op_bit(OpBit::RowGdnKeep) |
    op_bit(OpBit::RowHistoryKeep) | op_bit(OpBit::RowBest) | op_bit(OpBit::RoutedAdd) |
    op_bit(OpBit::NormRope) | op_bit(OpBit::RowHcRead);

/// Names used in planner diagnostics ("linear", "hc_read", ...), in OpBit declaration order.  Null for an
/// unknown bit/mask; `op_mask_names` renders a comma-separated list.
const char* op_name(OpBit bit);
void append_op_names(uint32_t mask, std::string& out);

/// Geometry Qwen4 kernels are built for (source: ModelGeometry in decode/layout.hpp, shape.hpp, meta.hpp).
/// The planner checks the pack's metadata against this before asking a backend to plan weights.
struct Geometry {
    int64_t n_layers = 0;
    int64_t n_embd = 0;
    int64_t n_head = 0;        ///< QSA query heads (16 for Qwen4-35B-A3B, 24 for Flash-Next)
    int64_t n_head_kv = 0;     ///< QSA KV heads (2)
    int64_t head_dim = 0;      ///< 256
    int64_t n_rot = 0;         ///< partial NEOX rope dims (64 of 256; indexer uses the same 64 of idx_dim)
    int64_t n_expert = 0;      ///< routed experts per layer (256 for Qwen4-35B-A3B); 0 = dense Qwen4
    int64_t n_expert_used = 0; ///< router top-k (8 for Qwen4-35B-A3B)
    int64_t n_ff = 0;          ///< routed / shared expert width (512)
    int64_t shared_ff = 0;     ///< shared expert width (0: n_ff)
    int64_t n_vocab = 0;
    int64_t context_length = 0;
    // GDN
    int64_t ssm_state_size = 0;      ///< S (128)
    int64_t ssm_k_heads = 0;         ///< key heads (16)
    int64_t ssm_v_heads = 0;         ///< value heads (32 for A3B, 48 for Flash-Next)
    int64_t ssm_d_conv = 0;          ///< conv kernel (4)
    int64_t ssm_conv_channels = 0;   ///< 2*k_heads*S + v_heads*S (8192 for A3B)
    int64_t ssm_value_dim = 0;       ///< v_heads*S (4096 for A3B)
    // QSA
    int64_t qsa_interval = 4;        ///< every qsa_interval-th layer is QSA (layer % interval == interval - 1)
    int64_t idx_q_heads = 0;         ///< indexer query heads (4)
    int64_t idx_key_dim = 0;         ///< indexer key width (128 for A3B)
    int64_t idx_top_k = 0;           ///< indexer selection budget in cells (2048)
    int64_t idx_block = 0;           ///< cells pooled per indexer block (4)
    // hyper-connections
    int64_t hc = 0;                  ///< streams (4)
    int64_t hc_lr = 0;               ///< low rank (256 for A3B)
    // PLE
    int64_t ple_dim = 0;             ///< row width of the gathered n-gram table rows (128 for A3B)
    bool has_ple = true;
    bool dense = false;              ///< true: dense Qwen4 (no routed experts/PLE)
    bool gdn_gate_silu = false;      ///< false: sigmoid(z) closing gate (Qwen4 default); true: silu(z)
    bool norm_topk = true;           ///< router normalises the selected weights
    float eps = 1e-6f;               ///< attention/GDN RMS epsilon (qwen4exp.attention.layer_norm_rms_epsilon)

    int64_t hc_dim() const { return hc * n_embd; }
    int64_t q_rows() const { return n_head * 2 * head_dim; }   // attn_q holds query + gate halves
    int64_t kv_rows() const { return n_head_kv * head_dim; }
    int64_t idx_q_rows() const { return idx_q_heads * idx_key_dim; }
    int64_t idx_k_rows() const { return idx_key_dim; }
    bool has_experts() const { return !dense && n_expert > 0; }
};

// ---------------------------------------------------------------------------------------------------------------
// Linear projection / glue ops
// ---------------------------------------------------------------------------------------------------------------

/// y[rows][out_rows] = x[rows][in_cols] * W^T, W = WeightPlan [out_rows][in_cols] on device.
/// x and out are FP32 boundary rows.  The weight can be any device_fmt the backend's codec resolved (F32/F16/
/// BF16 Native, or e.g. Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS Decode).  The op decodes/accumulates in FP32 (rounding may
/// differ from upstream BF16/FP16 tensor-core fast paths; parity gate required).
struct LinearPlan {
    backend::WeightPlan weight;  ///< rows = out_rows, cols = in_cols
    int in_cols = 0;
    int out_rows = 0;
};

struct LinearArgs {
    const float* x = nullptr;    ///< device [rows][in_cols] FP32
    float* out = nullptr;        ///< device [rows][out_rows] FP32
    const LinearPlan* before = nullptr;   ///< optional: the product launched last on this stream read the same x; its rounding of x is used again where it fits
    int rows = 0;
    backend::Scratch scratch;
    backend::Stream stream;
};

/// out[r][c] = x[r][c] * rsqrt(mean_c x[r][c]^2 + eps) * gamma[c].
/// Matches upstream native_qsa_rms_norm_weighted (kernels/native_qsa.hpp) and RMSNorm in prefill/projection.cpp.
/// gamma is a device FP32 [cols] vector; x/out may alias only exactly (out == x).
struct RmsNormArgs {
    const float* x = nullptr;
    const float* gamma = nullptr;
    float* out = nullptr;
    int rows = 0;
    int cols = 0;
    float eps = 0.0f;
    backend::Stream stream;
};

/// acc[i] += src[i] for count elements (the residual add / adding the gated shared expert to the routed sum).
struct AddRowsArgs {
    const float* src = nullptr;
    float* acc = nullptr;
    int64_t count = 0;
    backend::Stream stream;
};

/// Up to three sets of vectors in one launch: rms_norm, then the partial NEOX rope of the first n_rot values, pair
/// (i, i + n_rot/2) = (a, b): a*cos - b*sin and a*sin + b*cos, the products with sin rounded, those with cos fused.
struct NormRopeSet {
    const float* x = nullptr;       ///< vector i at i * stride
    int64_t stride = 0;             ///< in floats
    const float* gamma = nullptr;   ///< [cols]
    const int32_t* pos = nullptr;   ///< [count] device positions
    float* out = nullptr;           ///< [count][cols]; may be x when stride is cols
    int count = 0;
    int cols = 0;                   ///< at most 256
};
struct NormRopeArgs {
    NormRopeSet sets[3];
    int n_sets = 0;
    const float* cos_tab = nullptr;   ///< [max_pos][n_rot/2], built on the host in float64 with the rope scaling in it
    const float* sin_tab = nullptr;
    int n_rot = 0;
    float eps = 0.0f;
    backend::Stream stream;
};

// ---------------------------------------------------------------------------------------------------------------
// Hyper-connections (hc_fused.hpp, fused_gr.hpp, prefill/kernels_body_hc.inc)
// ---------------------------------------------------------------------------------------------------------------

/// The formats a pack also stores rounded to BF16.  A matrix marked `as_bf16` holds one of them, and every product but a
/// prompt product rounds each weight to BF16 as it reads it: the bits of the rounded copy from about half the bytes.
inline constexpr bool rounds_to_bf16(backend::QuantFormat f) {
    return f == backend::QuantFormat::Q8_0 || f == backend::QuantFormat::Q6_K;
}

/// Weights of one hyper-connection half (`hc_attn_*` or `hc_ffn_*`), all in the pack's dense section (BF16 in
/// the compat-bf16 pack; hc8 copies may be used internally as an optimization but are not required).
///   norm   [hc][n_embd] F32 (flat hc*n_embd)
///   down   [hc_lr][hc*n_embd]
///   up     [hc*n_embd][hc_lr]
///   inject [hc][hc*n_embd], or empty (null data, rows=0) for the final output mixer; inject_out must then be null.
struct HcPlan {
    backend::WeightPlan norm;
    backend::WeightPlan down;
    backend::WeightPlan up;
    backend::WeightPlan inject;
    int hc = 0;
    int n_embd = 0;
    int hc_lr = 0;
    float eps = 0.0f;
    bool as_bf16 = false;   ///< down, up and inject are rounds_to_bf16() formats: see there
};

/// One hyper-connection read for `rows` tokens (decode window rows or prompt chunk rows):
///   when apply:  R'[t,c,d] = R[t,c,d] + bo_prev[t,d] * 2 * sigmoid(inj_prev[t,c] / hc)
///   rs[t,c]     = rsqrt(mean_d R'[t,c,d]^2 + eps)
///   xn[t,c,d]   = R'[t,c,d] * rs[t,c] * norm[c,d]
///   lo[t,k]     = silu( (sum_{c,d} down[k,c,d] * xn[t,c,d]) / hc )                       k < hc_lr
///   inject_out[t,c] = sum_{c',d} inject[c,c',d] * xn[t,c',d]                             (when inject_out)
///   mixed[t,d]  = (1/hc) * sum_c xn[t,c,d] * sigmoid( sum_j up[c*n_embd + d, j] * lo[t,j] )
/// R is updated in place to R' when apply (the caller then reads/writes the residual stack in place).
/// All buffers are device FP32; `scratch` holds at least hc_scratch_bytes() bytes.
struct HcReadArgs {
    float* R = nullptr;              ///< device [rows][hc*n_embd] FP32 in/out (R' written when apply)
    const float* bo_prev = nullptr;  ///< device [rows][n_embd] (previous half's block output), null when !apply
    const float* inj_prev = nullptr; ///< device [rows][hc] (previous half's injection logits), null when !apply
    bool apply = false;
    float* mixed = nullptr;          ///< device [rows][n_embd] output
    float* lo = nullptr;             ///< device [rows][hc_lr] output
    float* rs = nullptr;             ///< device [rows][hc] output
    float* inject_out = nullptr;     ///< optional device [rows][hc] output (null on the final mixer)
    /// Optional, where cuda::prompt_hc_sums() says so: the last routed_add() of bo_prev, which stays as it is, its sum going into R alone.
    /// The read takes `v`, `items`, `weights`, `gate` and `bounds`, here one for every row of the read and the end of the last.
    const struct RoutedAddArgs* sum = nullptr;
    /// Optional, with `sum`: R stays as it is, and bo_prev with its sum goes to `kept` [rows][n_embd], for the next read of R to write both.
    float* kept = nullptr;
    /// Optional, where a read takes sums: what the read before kept, and its inj_prev; written to R before bo_prev is.
    const float* bo_kept = nullptr;
    const float* inj_kept = nullptr;
    int rows = 0;
    backend::Scratch scratch;
    backend::Stream stream;
};

/// Scratch bytes HcReadArgs::scratch needs for `rows` tokens: the normed stack and the up projection.
inline constexpr uint64_t hc_scratch_bytes(int64_t rows, int64_t hc, int64_t n_embd) {
    const uint64_t d = static_cast<uint64_t>(hc) * static_cast<uint64_t>(n_embd);
    return (static_cast<uint64_t>(rows) * 2 * d * 4ull + 255ull) & ~255ull;
}

/// The explicit hyper-connection write (used where the read does not fold it):
///   R[t,c,d] += bo[t,d] * 2 * sigmoid(inj[t,c] / hc).
struct HcWriteArgs {
    float* R = nullptr;             ///< device [rows][hc*n_embd] FP32 in/out
    const float* bo = nullptr;      ///< device [rows][n_embd]
    const float* inj = nullptr;     ///< device [rows][hc]
    int rows = 0;
    int hc = 0;
    int n_embd = 0;
    backend::Stream stream;
};

// ---------------------------------------------------------------------------------------------------------------
// Qwen4 GDN (decode layer_ops.cpp :gdn_layer, prefill/gdn.cpp, fused_gdn.hpp, gdn_prompt.hpp)
// ---------------------------------------------------------------------------------------------------------------

/// GDN weights.  Shapes (WeightPlan rows x cols):
///   qkv   [C][n_embd]      C = 2*k_heads*S + v_heads*S       (GGUF Q5_K/Q8_0/... decode)
///   gate  [v_heads*S][n_embd]  `attn_gate.weight` (z)        (GGUF Q8_0/... decode)
///   out   [n_embd][v_heads*S]  `ssm_out.weight`
///   alpha [v_heads][n_embd]    `ssm_alpha.weight` (BF16 in pack)
///   beta  [v_heads][n_embd]    `ssm_beta.weight`
///   conv  [C][ssm_d_conv] F32  `ssm_conv1d.weight`, row c taps oldest..newest (GGUF shape [4, C], ne0=4)
///   norm_w device F32 [S]      `ssm_norm.weight`
///   dt_bias device F32 [v_heads] `ssm_dt.bias`
///   ssm_a device F32 [v_heads]   `ssm_a` (direct multiplier, NOT log)
/// Schedule (per row t in order, same math for gdn_step (decode rows) and gdn_chunk (prompt rows); both must be
/// capturable and process rows sequentially, advancing state):
///   xq[t] = qkv @ x[t] (C), z[t] = gate @ x[t] (v_heads*S), alpha[t] = alpha @ x[t], beta_raw[t] = beta @ x[t]
///   h[c] = silu(sum_{j=0}^{K-2} hist[c,j]*conv[c,j] + xq[t,c]*conv[c,K-1]); hist[c] shifts and appends xq[t,c]
///   q = h[0 : k_heads*S] (k_heads heads of S); k = h[k_heads*S : 2*k_heads*S]; v = h[2*k_heads*S : C]
///   q,k per-head L2 norm: head /= sqrt(sum_i head[i]^2 + eps)   (v is NOT normed)
///   gate[t,h] = softplus(alpha[t,h] + dt_bias[h]) * ssm_a[h]; beta[t,h] = sigmoid(beta_raw[t,h])
///   decay = exp(gate[t,h]); kh = h % k_heads
///   delta[j] = (v[h,j] - decay * sum_i state[(i*v_heads + h)*S + j] * k[kh,i]) * beta[t,h]
///   state[(i*v_heads + h)*S + j] = decay*state[...] + k[kh,i]*delta[j]
///   o[h,j] = (sum_i state[(i*v_heads+h)*S+j] * q[kh,i]) / sqrt(S)
///   y[h,j] = rms_norm(o head, S, eps) * norm_w[j] * (gate_silu ? silu(z[t,h*S+j]) : sigmoid(z[t,h*S+j]))
///   out[t] = out_weight @ y (n_embd)
/// State layout (device FP32): [S][v_heads][S] (index state[(i*v_heads+h)*S+j]) followed by conv history
/// [C][K-1] row-major channel-major, oldest first (hist[c*(K-1) + j]).  state_bytes =
/// (S*v_heads*S + C*(K-1))*4.  This matches the upstream Qwen4 gdn_recurrence/gdn_step_norm layout and the
/// qwen35 dense extension's upstream state layout, with gate = direct ssm_a scale and sigmoid closing gate for
/// Qwen4.
struct GdnPlan {
    backend::WeightPlan qkv;
    backend::WeightPlan gate;
    backend::WeightPlan out;
    backend::WeightPlan alpha;
    backend::WeightPlan beta;
    backend::WeightPlan conv;
    const float* norm_w = nullptr;
    const float* dt_bias = nullptr;
    const float* ssm_a = nullptr;
    int n_embd = 0;
    int conv_channels = 0;
    int k_heads = 0;
    int v_heads = 0;
    int state_size = 0;
    int conv_kernel = 0;
    bool gate_silu = false;
    float eps = 0.0f;
};

/// Calling convention/scratch: `scratch` must hold at least gdn_scratch_bytes() bytes (256-byte aligned); the op
/// uses it for the per-token projections/intermediates and does not allocate or synchronize.  Supported weight
/// formats: see linear_format_supported().
struct GdnArgs {
    const float* x = nullptr;    ///< device [rows][n_embd] FP32 (already pre-normed by the caller)
    float* out = nullptr;        ///< device [rows][n_embd] FP32 (residual is added by the caller's add_rows)
    float* state = nullptr;      ///< device state region, layout above, in/out
    int rows = 0;
    backend::Scratch scratch;
    backend::Stream stream;
};

/// Scratch bytes GdnArgs::scratch needs for `rows` tokens: projections, gates and head outputs of every row, and for every
/// 16 rows what a long prompt's recurrence keeps of each key head (8,192 bytes) and value head (1,152 bytes).
inline constexpr uint64_t gdn_scratch_bytes(int64_t rows, int64_t conv_channels, int64_t v_heads, int64_t state_size) {
    const uint64_t v = static_cast<uint64_t>(v_heads) * static_cast<uint64_t>(state_size);
    const uint64_t floats = static_cast<uint64_t>(rows) *
                            (static_cast<uint64_t>(conv_channels) + 2 * v + 2 * static_cast<uint64_t>(v_heads));
    const uint64_t k_heads = (static_cast<uint64_t>(conv_channels) / static_cast<uint64_t>(state_size) - static_cast<uint64_t>(v_heads)) / 2;
    const uint64_t chunks = (static_cast<uint64_t>(rows) + 15) / 16;
    return ((floats * 4ull + 255ull) & ~255ull) + chunks * (k_heads * 8192ull + static_cast<uint64_t>(v_heads) * 1152ull);
}

// ---------------------------------------------------------------------------------------------------------------
// QSA sparse attention + indexer (qsa.hpp, qsa_select.hpp, qsa_decode_attn.hpp, qsa_prompt_attn.hpp,
// qsa_prompt_union.hpp, native_qsa_indexer.hpp, kv_q8.hpp, prefill/qsa.cpp, decode/layer_run.cpp :qsa_layer)
// ---------------------------------------------------------------------------------------------------------------

/// QSA geometry (source: QsaShapes in kernels/qsa.hpp; Qwen4-35B-A3B: 16 heads / 2 KV / 256, n_rot 64,
/// indexer 4 heads x 128 dims, block 4, top_k 2048, page_size 4).
struct QsaShape {
    int64_t n_head = 0;
    int64_t n_head_kv = 0;
    int64_t head_dim = 0;
    int64_t n_rot = 0;
    int64_t idx_n_head = 0;
    int64_t idx_dim = 0;
    int64_t idx_block = 0;
    int64_t idx_top_k = 0;
    int64_t page_size = 0;
};

/// Per-row step record, device int32 [rows][kQsaStepCount].  Same words as qsa.hpp::QsaStep.
enum QsaStepWord : int { kQsaStepPos = 0, kQsaStepNKv = 1, kQsaStepNBid = 2, kQsaStepWidth = 3, kQsaStepCount = 4 };

inline int64_t qsa_selection_width(int64_t n_kv, const QsaShape& s) {
    const int64_t w = s.idx_top_k + s.idx_block - 1;
    return n_kv < w ? n_kv : w;
}

/// Per-sequence indexer state for one QSA layer (device pointers; source native_qsa_indexer.hpp / qsa.hpp):
///   tail  [idx_block - 1][idx_dim] F32 raw keys of the incomplete block, slot cell % idx_block (cells 0..r-2,
///         each key rounded to IEEE fp16 and expanded back to F32, as native_qsa_indexer_append stores it).
///         The completing cell (slot r-1) is not stored in tail; it enters the pooled mean directly.
///   dead  [idx_dim] F32 spare key = rms_norm(raw cell 0, idx_k_norm) rotated at table row 0 (always angle 0 in
///         every rope scaling); constant for the sequence.
///   pooled [max_cells/idx_block + 2][pooled_stride] F32 completed block keys (row b = rotated rms_norm(mean of
///         block b's r raw keys) at rotation position pos_base + b*idx_block), then the spare key at row
///         b+1 after a completion and at row 0 after cell 0.  pooled_stride is in floats and >= idx_dim.
///   block_pos [1] i32 scratch: the last completed block's absolute first-cell rotation position
///         (pos_base + b*idx_block); written only on a block completion.
///   max_cells positive capacity of the sequence (cells 0..max_cells-1).
struct QsaIndexerBuffers {
    float* tail = nullptr;
    float* dead = nullptr;
    float* pooled = nullptr;
    int64_t pooled_stride = 0;
    int32_t* block_pos = nullptr;
    int64_t max_cells = 0;
};

/// Indexer key append + pooling (native_qsa_indexer_append / native_qsa_indexer_append_batch semantics; Qwen4 has
/// only an indexer KEY cache, no indexer value cache):
///   raw_k is [rows][idx_dim] FP32, NEVER normed and NEVER rotated.  Every raw key is first rounded through IEEE
///   fp16 round-to-nearest-even (`f16_from_f32`/`f32_from_f16`, as SET_ROWS + GET_ROWS in the upstream native
///   indexer) before it is stored in tail/dead or averaged into a pooled block key.
///   Row i's relative cell index is pos_dev[i] (device int32; 0..max_cells-1) when pos_dev is non-null, else i.
///   Absolute rotation coordinates add pos_base: cell 0 sits at RoPE position pos_base (text sequences: 0).
///   Device positions outside [0, max_cells) are ignored defensively (the row has no effect), matching
///   native_qsa_indexer_append.  Slot = cell % idx_block; block b = cell / idx_block.
///   - On cell == 0: dead = rotate_0(norm_0(raw cell 0)) and pooled[0] = dead (rotation uses table row 0, which
///     carries rope scaling's mscale; it is NOT rotated at pos_base).
///   - On every cell (slot < idx_block - 1): tail[slot] = rounded raw cell.
///   - On block completion (slot == idx_block - 1): mean over tail rows 0..r-2 and the incoming cell in cell
///     order, rms_norm(mean, idx_k_norm, eps), partial NEOX rope at table row pos_base + b*idx_block; writes
///     pooled[b] = rotated row, pooled[b+1] = dead (the moving spare slot), block_pos = pos_base + b*idx_block.
///   cos_tab/sin_tab are device FP32 [max_pos][n_rot/2] (host built with rope scaling folded in); max_pos must
///   cover pos_base + max_cells and row 0.  Rows with different blocks are processed in row order; the result is
///   the same as calling this op once per row in order (and as upstream's batch append).
///   eps must be finite and > 0.  This op is capture-safe when pos_dev is a device pointer (no host scalars).
struct QsaIndexPlan {
    QsaShape shape;
    const float* idx_k_norm = nullptr;  ///< device F32 [idx_dim] `indexer.k_norm.weight`
    float eps = 0.0f;
};

struct QsaIndexArgs {
    const float* raw_k = nullptr;       ///< device [rows][idx_dim] FP32
    const int32_t* pos_dev = nullptr;   ///< device [rows] relative cell indices (0..max_cells-1); null => row i is cell i
    int32_t pos_base = 0;               ///< RoPE position of relative cell 0 (>= 0; text sequences 0)
    const float* cos_tab = nullptr;     ///< device F32 [max_pos][n_rot/2]
    const float* sin_tab = nullptr;
    QsaIndexerBuffers buffers;
    int rows = 0;
    /// >= 0: pos_dev holds first_cell, first_cell + 1, ... (the caller knows a chunk's cells).  A card then pools the
    /// chunk's blocks side by side, with the end state of the appends in order.
    int64_t first_cell = -1;
    backend::Stream stream;
};

/// Block scores + top-k selection over complete indexer blocks plus the dead key for the tail (upstream
/// qsa_block_scores + qsa_block_topk).  For each row r with steps[r] = (pos, n_kv, n_bid, width):
///   score(b) = sum_{h=0..idx_n_head-1} ReLU(dot(key_b, q_idx[r,h]))  (dot over idx_dim, FP32)
///     key_b = pooled[b] for b < n_bid; key_b = dead for b == n_bid (the incomplete tail block; pooled[n_bid]
///     may already hold a later completed block in a chunk, so it is never read for the tail).
///     score(n_bid) += 1e9f when n_kv % idx_block != 0 (the tail cells are forced into the selection).
///   Block b contributes weight idx_block for b < n_bid and weight n_kv - n_bid*idx_block for b == n_bid.
///   If n_kv <= width the selection is the identity: ids = 0,1,...,n_kv-1 (ascending).  Otherwise the `width`
///   cells with the largest block scores are selected, ties broken by ASCENDING cell index; ids are emitted
///   ASCENDING and unique.  A quiet row (n_kv <= 0 or width <= 0) writes no ids.
///   The optional scores device buffer receives score(b) at [r][b] for 0 <= b <= n_bid (b < max_blocks); when
///   null, the op uses QsaSelectArgs::scratch sized by qsa_select_scratch_bytes().
///   cap must be >= the largest width over rows (contract; width is device-resident), max_blocks must cover
///   n_bid+1 for every active row, pooled_stride >= idx_dim.
struct QsaSelectPlan {
    QsaShape shape;
    bool cores = false;   ///< the scores against finished blocks take the query and the pooled key rounded once to FP16, on a
                          ///< card with FP16 tensor cores: other bits than the exact scores, the same on those cards and for
                          ///< any division of the rows
    float key_norm = 0.0f;   ///< no finished block's pooled key is longer than this, the keys being finite (0: not known).  With it
                             ///< the rows of a chunk on such a card are scored in FP16 first and exactly near the cut alone: the
                             ///< ids are those of the exact scores, which goes before `cores`
};

struct QsaSelectArgs {
    const float* q_idx = nullptr;       ///< device [rows][idx_n_head][idx_dim] FP32 (normed + rotated)
    const float* pooled = nullptr;      ///< device pooled block keys (row stride pooled_stride)
    int64_t pooled_stride = 0;
    const float* dead = nullptr;        ///< device [idx_dim] FP32
    const int32_t* steps = nullptr;     ///< device [rows][kQsaStepCount]
    const float* scores = nullptr;      ///< optional device [rows][max_blocks] scores output (null: use scratch)
    int32_t* ids = nullptr;             ///< device [rows][cap] selection output
    int64_t cap = 0;
    int64_t max_blocks = 0;
    int64_t cells = 0;                  ///< the most cells (n_kv) of a row, as the host knows it (0: few).  It picks the faster of two
                                        ///< launches that choose the same ids from the device's steps: a wrong count costs time only
    int rows = 0;
    backend::Scratch scratch;           ///< when scores is null: >= qsa_select_scratch_bytes(rows, max_blocks)
    backend::Stream stream;
};

inline constexpr int kQsaSelectGroup = 8;   ///< blocks of a group; the choice among many cells keeps each group's largest key

/// Scratch bytes of QsaSelectArgs::scratch: packed block scores [rows][max_blocks] FP32 (256-byte aligned; unused when
/// QsaSelectArgs::scores is given), then the groups' largest keys [rows][max_blocks / kQsaSelectGroup] (256-byte aligned).
/// A caller that passes scores may pass no scratch: its rows then take the choice for few cells.
inline constexpr uint64_t qsa_select_scratch_bytes(int64_t rows, int64_t max_blocks) {
    if (rows <= 0 || max_blocks <= 0) return 0;
    const uint64_t groups = (static_cast<uint64_t>(max_blocks) + kQsaSelectGroup - 1) / kQsaSelectGroup;
    return ((static_cast<uint64_t>(rows) * static_cast<uint64_t>(max_blocks) * 4ull + 255ull) & ~255ull) +
           ((static_cast<uint64_t>(rows) * groups * 4ull + 255ull) & ~255ull);
}

/// QSA KV pool format and views.  v1 supports F16 and INT8 only (upstream NVFP4/K8V4/K8V5 pools are refused):
///   F16:  k_pool/v_pool uint16 [page][n_head_kv][page_size][head_dim]
///   INT8: k_q/v_q int8 same layout, k_scale/v_scale uint16 (fp16) [page][n_head_kv][page_size][head_dim/64]
/// Page mapping: logical cell t, KV head h lives in physical page page_table[t / page_size] at
/// (page * n_head_kv + h) * page_size + (t % page_size).  See kernels/qsa.hpp and qsa_decode_attn.hpp.
/// The pool pointers are writable because qsa_decode_attn / qsa_prompt_attn append the call's new_k/new_v rows.
/// pools.mode must equal QsaAttnPlan::kv_mode (a mismatch is refused).
enum class QsaKvMode : uint8_t { F16 = 0, INT8 = 1 };

struct QsaKvPools {
    QsaKvMode mode = QsaKvMode::F16;
    uint16_t* k_pool = nullptr;         ///< F16: [page][kv][page_size][head_dim]
    uint16_t* v_pool = nullptr;
    int8_t* k_q = nullptr;              ///< INT8 codes, same layout
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;        ///< INT8: fp16 scales [page][kv][page_size][head_dim/64]
    uint16_t* v_scale = nullptr;
    const int32_t* page_table = nullptr;///< device i32 logical page -> physical page (-1 masks/skips the cell)
};

/// QSA attention plan.  `gated_output` declares whether the model's attention uses the output gate (Qwen4 always
/// does): when true, q_full may carry the gate half and attn_gated may be requested; when false, q_full and
/// attn_gated must be null.  `eps` is currently unused by the attention arithmetic (scale is 1/sqrt(head_dim))
/// and must be finite and >= 0.
struct QsaAttnPlan {
    QsaShape shape;
    QsaKvMode kv_mode = QsaKvMode::F16;
    bool gated_output = true;
    float eps = 0.0f;
    bool fp32 = false;   ///< the prompt attention without tensor cores, whose bits are the same on every card
    /// On tensor cores the prompt attention rounds queries and softmax weights to FP16 once; else each is two FP16 halves,
    /// within 2e-5 of FP32 at twice the products.
    bool one_rounding = false;
};

/// QSA attention call.  The model produces q/q_full (normed + rotated), new_k/new_v (normed + rotated), indexer
/// selection ids/steps and passes the layer's pools; the op appends new_k/new_v at each active row's step pos
/// into the paged pool (updating pools), then runs sparse attention over the selected cells:
///   * append: for each row r with width = steps[r][kQsaStepWidth] > 0, cell = steps[r][kQsaStepPos] (>= 0):
///       F16:  value = fp16( clamp_half_finite(x) ), stored as uint16 at physical row
///             (page * n_head_kv + h) * page_size + (cell % page_size), page = page_table[cell / page_size].
///       INT8: per (row, kv head, 64-value group): x = clamp_half_finite(value), amax = max |x|,
///             sbits = fp16(min(amax/127, 65504)), sf = float(sbits), qcap = min(127, floor(65504/sf)),
///             code = clamp(round_nearest_even(x / sf), -qcap, qcap) (0 when sf == 0); codes int8 at the same
///             physical row * head_dim + d, scale fp16 at physical row * (head_dim/64) + group.
///             Rows with page < 0 skip the store (no host mirror exists in v1).  Quiet rows (width <= 0) are
///             skipped entirely (no append; zero output).
///   * attention: per row r, active cells are ids[r][0..width) (ids is [rows][cap]); width comes from steps.
///     GQA mapping is kv = h / (n_head / n_head_kv) (integer division, NOT h % n_head_kv).
///     score(h, j) = (q[r,h] . K(cell_j, kv)) / sqrt(head_dim), softmax over valid selected cells, where a cell
///     with page_table[cell / page_size] < 0 is masked (weight 0); dequantization is INT8 code * fp16 scale
///     with a non-finite scale read as 0, or F16 stored values.  attn[r,h] = sum_j p_j * V(cell_j, kv) (FP32).
///     Output attn is raw attention always; attn_gated, when non-null, receives
///     attn * sigmoid(q_full[r,h,head_dim + d]) (FP32, same math as native_qsa_gate_apply) and requires
///     plan.gated_output and q_full non-null.
///   * qsa_decode_attn: rows are decode/verify rows, each with its own selection ids[r] (qsa_decode_attn_batch
///     contract).  qsa_prompt_attn: rows are a prompt chunk whose per-row steps/ids already encode the causal /
///     block-causal selection (the model builds steps with n_kv = pos+1 and the indexer selection); both ops
///     apply the same selected-cell attention arithmetic (no additional mask beyond per-row width and invalid
///     pages).  Internal tiling may differ, so outputs are mathematically equal, not promised bitwise equal.
/// Attn output is device FP32 [rows][n_head][head_dim]; q_full is [rows][n_head][2*head_dim], second half gate.
/// new_k/new_v are [rows][n_head_kv][head_dim] FP32 (already normed/rotated).  Arithmetic is capture-safe:
/// no host readback, no allocation, no synchronization.
inline constexpr int64_t kQsaAttnTile = 256;  ///< selected cells one tile of the attention reads

/// Floats of a tile's record: the scores of its cells, which its weighted values, maximum and weight sum replace.
inline constexpr int64_t qsa_attn_record(int64_t head_dim) { return (head_dim > kQsaAttnTile ? head_dim : kQsaAttnTile) + 2; }

/// Scratch bytes QsaAttnArgs::scratch needs: every tile's record.
inline constexpr uint64_t qsa_attn_scratch_bytes(int64_t rows, const QsaShape& s, int64_t cap) {
    const int64_t tiles = (cap + kQsaAttnTile - 1) / kQsaAttnTile;
    return (static_cast<uint64_t>(rows * s.n_head * tiles * qsa_attn_record(s.head_dim)) * 4ull + 255ull) & ~255ull;
}

/// A prompt call without `attn` and `attn_gated` appends the rows' K/V and computes nothing else: it takes new_k, new_v, the pools,
/// steps and rows, and needs no q, ids, cap or scratch. The pools are then those of the full call, bit for bit.
struct QsaAttnArgs {
    const float* q = nullptr;           ///< device [rows][n_head][head_dim] FP32 (query half, normed+rotated)
    const float* q_full = nullptr;      ///< optional device [rows][n_head][2*head_dim] (for gate; null if ungated)
    const float* new_k = nullptr;       ///< device [rows][n_head_kv][head_dim] FP32
    const float* new_v = nullptr;
    QsaKvPools pools;
    const int32_t* ids = nullptr;       ///< device [rows][cap]
    const int32_t* steps = nullptr;     ///< device [rows][kQsaStepCount]
    int64_t cap = 0;
    int64_t cells = 0;                  ///< the most cells a row of steps selects, as the host knows it (0: cap)
    float* attn = nullptr;              ///< device [rows][n_head][head_dim] FP32 raw attention output
    float* attn_gated = nullptr;        ///< optional device same shape, gated output
    int rows = 0;
    QsaKvPools history;                 ///< with a page table: pools that take the new rows too
    backend::Scratch scratch;
    backend::Stream stream;
};

// ---------------------------------------------------------------------------------------------------------------
// PLE (per-layer embeddings; kernels/ple.hpp, prefill/ple.cpp, decode/native_dense.cpp; host gather ngram.cpp)
// ---------------------------------------------------------------------------------------------------------------

/// PLE layer weights (one layer, `blk.1.*`).  Shapes (WeightPlan rows x cols):
///   key    [hc*n_embd][n_embd]   `ple_key.weight` (BF16 in compat pack; native GGUF key types also allowed)
///   value  [n_embd][n_embd]      `ple_value.weight` (BF16)
///   conv   [hc*n_embd][conv_kernel] F16/F32/BF16 `ple_conv1d.weight`; row c holds its conv_kernel taps
///          k=0..conv_kernel-1 (GGUF shape [conv_kernel, hc*n_embd], ne0=conv_kernel fastest -> flat k + conv_kernel*c)
///   norm_key/query/conv device F32 [hc*n_embd] (per-stream gammas, memory order stream c, column d: c*n_embd+d)
///   hc, n_embd, conv_kernel, dilation (Qwen4: hc=4, conv_kernel=4, dilation=3); history_rows=(conv_kernel-1)*dilation.
/// The op processes `rows` tokens sequentially, updating `hist_rows` in place after each token.  `hist_rows` is
/// row-fastest: hist_rows[c*history_rows + r], r=0 oldest .. history_rows-1 newest, holding the last `history_rows`
/// NORMALIZED rows of channel c (upstream `native_ple_postops_body.inc`: NG_HIST=9 for dilation 3, kernel 4).
/// For each token: emb = gathered n-gram rows [n_embd] FP32 (host-side PleTable read, passed in), hidden = R row
/// [hc*n_embd] FP32 residual stack:
///   key = grouped_norm(key @ emb), query = grouped_norm(hidden): for each stream c (row of n_embd),
///         scale = rsqrt(mean_d x[c,d]^2 + eps); y[c,d] = scale * x[c,d] * gamma[c*n_embd+d]
///   s[c] = sum_d key[c,d]*query[c,d] / sqrt(n_embd); gate[c] = sigmoid(sign(s)*sqrt(max(|s|,1e-6)))
///   gated[c,d] = value[d] * gate[c]; normalized = grouped_norm(gated, norm_conv)
///   conv[c] = sum_{k=0}^{conv_kernel-2} normalized_at_token(t - (conv_kernel-1-k)*dilation)[c]
///             * conv_weight[c,k] + normalized[c]*conv_weight[c,conv_kernel-1]
///   R'[:,c] = R[:,c] + gated[:,c] + silu(conv[c])
///   then history shifts left and normalized is appended as the newest row.
/// Upstream derives conv taps from the history at row k*dilation (0,3,6 for K=4, dilation=3), matching the
/// token offsets above.
struct PlePlan {
    backend::WeightPlan key;
    backend::WeightPlan value;
    backend::WeightPlan conv;
    const float* norm_key = nullptr;
    const float* norm_query = nullptr;
    const float* norm_conv = nullptr;
    int hc = 0;
    int n_embd = 0;
    int conv_kernel = 0;
    int dilation = 3;
    int history_rows = 0;  ///< 0 => (conv_kernel - 1) * dilation
};

/// `scratch` must hold at least ple_scratch_bytes() bytes.  emb is [rows][n_embd] gathered rows (host table lookup,
/// head-slowest: 16 heads x (n_embd/16) per token, as upstream PleTable::gather_batch emits), R is the residual
/// stack in/out, hist_rows is [hc*n_embd][history_rows] row-fastest in/out.
struct PleArgs {
    const float* emb = nullptr;      ///< device [rows][n_embd] FP32 gathered rows (host table lookup)
    float* R = nullptr;              ///< device [rows][hc*n_embd] FP32 residual stack in/out
    float* hist_rows = nullptr;      ///< device [hc*n_embd][history_rows] FP32 row-fastest, in/out
    int rows = 0;
    backend::Scratch scratch;
    backend::Stream stream;
};

/// Scratch bytes PleArgs::scratch needs: every row's key, value and convolution input.
inline constexpr uint64_t ple_scratch_bytes(int64_t rows, int64_t hc, int64_t n_embd) {
    const uint64_t d = static_cast<uint64_t>(hc) * static_cast<uint64_t>(n_embd);
    const uint64_t floats = static_cast<uint64_t>(rows) * (2 * d + static_cast<uint64_t>(n_embd));
    return (floats * 4ull + 255ull) & ~255ull;
}

// ---------------------------------------------------------------------------------------------------------------
// Gated shared expert (kernels/shared_expert.hpp, prefill/shared_expert.cpp, layer_ops.cpp :moe_shared)
// ---------------------------------------------------------------------------------------------------------------

///   h = silu(gate @ x) * (up @ x)      gate/up [n_ff][n_embd]
///   y = down @ h                       down [n_embd][n_ff]
///   g = sigmoid(gate_vec . x)          gate_vec [1][n_embd] (pack `ffn_gate_inp_shexp.weight`, BF16)
///   out = y * g                        (rows FP32).  Upstream adds out PLAIN to the routed expert sum.
struct SharedExpertGatedPlan {
    backend::WeightPlan gate;
    backend::WeightPlan up;
    backend::WeightPlan down;
    backend::WeightPlan gate_vec;
    int n_embd = 0;
    int n_ff = 0;
};

struct SharedExpertGatedArgs {
    const float* x = nullptr;    ///< device [rows][n_embd] FP32
    float* out = nullptr;        ///< device [rows][n_embd] FP32
    float* gate = nullptr;       ///< device [rows], optional: takes the gates' logits, and `out` stays ungated for RoutedAddArgs::gate
    int rows = 0;
    backend::Scratch scratch;
    backend::Stream stream;
};

/// Scratch bytes SharedExpertGatedArgs::scratch needs (gate and up projections and the output gate of every row).
inline constexpr uint64_t shared_expert_scratch_bytes(int64_t rows, int64_t n_ff) {
    return (static_cast<uint64_t>(rows) * (2 * static_cast<uint64_t>(n_ff) + 1) * 4ull + 255ull) & ~255ull;
}

// ---------------------------------------------------------------------------------------------------------------
// Routed experts resident on the card
// ---------------------------------------------------------------------------------------------------------------

struct RoutedExpertsPlan {
    backend::QuantFormat gate_up_fmt = backend::QuantFormat::Unknown;  ///< gate then up, each [n_ff][n_embd]
    backend::QuantFormat down_fmt = backend::QuantFormat::Unknown;     ///< [n_embd][n_ff], right after up
    int n_embd = 0;
    int n_ff = 0;
    backend::QuantFormat gate_fmt = backend::QuantFormat::Unknown;     ///< of the gate rows when not gate_up_fmt
    backend::QuantFormat gate() const { return gate_fmt == backend::QuantFormat::Unknown ? gate_up_fmt : gate_fmt; }
    bool mixed() const { return gate() != gate_up_fmt; }
};

/// Feeds of at most this many rows keep the arithmetic every op shares with the CPU expert engine.  A longer one is read
/// in the prompt arithmetic, whatever the rows of its chunks and of a call: how a card cuts it does not change a bit.
/// Cards below sm_75 have no tensor cores for the prompt attention and give slightly different bits there, unless
/// QsaAttnPlan::fp32 keeps the others from using theirs.
inline constexpr int kFewRows = 64;

/// Readies the prompt products on the current device: in the prompt arithmetic (cuda::prompt_arithmetic) every op's products
/// then run on 16-bit activations where the format allows, and prompt_experts works.  `rows` 0 releases them.  With
/// `matrices` it also loads every kernel a prompt chunk launches: at a first launch that waits for the uploads queued.
struct PromptProductsArgs {
    int64_t rows = 0;    ///< the most rows of one dense product
    int64_t items = 0;   ///< the most items of one PromptExpertsArgs
    int64_t cols = 0;    ///< the most columns of a matrix
    std::vector<std::pair<backend::QuantFormat, int64_t>> matrices{}; ///< the dense matrices' formats and rows
    std::vector<RoutedExpertsPlan> experts{};                         ///< the layers' experts
    QsaKvMode kv_mode = QsaKvMode::F16;                               ///< QsaAttnPlan's, as are fp32 and one_rounding
    bool fp32 = false;
    bool one_rounding = false;
    bool dense8 = false;   ///< dense products take their rows in 8-bit codes, not 16-bit ones
    bool gdn_chunks = false;   ///< the GDN recurrence takes 16 rows at once on FP16 tensor cores, where every card has them
    bool hc_cores = false;     ///< the hyper-connections' products take FP16 rows on those cores, not integer codes
    bool bf16_cores = false;   ///< products with BF16 matrices run there too, in FP16, not in FP32; with dense8 only
};

///   out[i] = down_e @ (silu(gate_e @ x) * (up_e @ x))   for item i, the items grouped by expert.  A down matrix is read
/// past its end by prefill::mmq::read_past_bytes, which must be zeros.
struct PromptExpertsArgs {
    const float* x = nullptr;                ///< device [..][n_embd]
    const void* rounded = nullptr;           ///< device, optional: all `x_rows` rows of x as mmq::quantize() rounds them for the gate's format; the
    int64_t x_rows = 0;                      ///< items' rows are then copied from there. x may be null where the up rows round alike
    const int32_t* rows = nullptr;           ///< device [n_items]: each item's row of x
    const int32_t* bounds = nullptr;         ///< device [n_experts + 1]: expert e has items [bounds[e], bounds[e + 1])
    const void* const* gate_up = nullptr;    ///< device [n_experts]
    const void* const* up = nullptr;         ///< device [n_experts]: the up rows, for a mixed() plan
    const void* const* down = nullptr;       ///< device [n_experts]
    float* out = nullptr;                    ///< device [n_items][n_embd]
    int n_experts = 0;
    int64_t n_items = 0;
    int64_t max_rows = 0;                    ///< the most items of one expert
    const void* gate_up_parts = nullptr;     ///< for MXFP8 rows: the experts' items as backend::mx::order_parts() makes them, on
    const void* down_parts = nullptr;        ///< the card or in page-locked memory, for gate_up and for down
    int parts[3] = {0, 0, 0};                ///< how many of each size, the same for both
    backend::Scratch scratch;                ///< prompt_experts_scratch_bytes()
    backend::Stream stream;
};

/// Gate and up of every item.
inline constexpr uint64_t prompt_experts_scratch_bytes(int64_t n_items, int64_t n_ff) {
    return (static_cast<uint64_t>(n_items) * 2 * static_cast<uint64_t>(n_ff) * 4ull + 255ull) & ~255ull;
}

///   out[r] = sum over k ascending of weights[r][k] * v[r][k]   (one FMA each), where v is card[src] for src >= 0 and
/// host[r][k] for src < 0.
struct RoutedSumArgs {
    const float* card = nullptr;    ///< device [n_items][n_embd], the experts' outputs
    const float* host = nullptr;    ///< device [rows][top_k][n_embd]
    const float* weights = nullptr; ///< device [rows][top_k]
    const int32_t* src = nullptr;   ///< device [rows][top_k]
    float* out = nullptr;           ///< device [rows][n_embd]
    int rows = 0;
    int top_k = 0;
    int n_embd = 0;
    backend::Stream stream;
};

/// One launch's share of the routed sums, for rows whose experts come from several launches:
///   acc[rows[j]] += weights[i] * v[items[i]]   for i in [bounds[j], bounds[j + 1]) ascending   (one FMA each)
/// A row occurs once, so launches that take the experts in one order give a sum that does not depend on where they part.
struct RoutedAddArgs {
    const float* v = nullptr;         ///< device [..][n_embd], the launch's outputs
    const int32_t* rows = nullptr;    ///< device [n_rows]
    const int32_t* bounds = nullptr;  ///< device [n_rows + 1]
    const int32_t* items = nullptr;   ///< device, indexed by `bounds`
    const float* weights = nullptr;   ///< device, as `items`
    float* acc = nullptr;             ///< device [..][n_embd]
    int n_rows = 0;
    int n_embd = 0;
    const float* gate = nullptr;      ///< device [..], optional: acc[r] is first multiplied by sigmoid(gate[r])
    backend::Stream stream;
};

/// The routes of a prompt's rows, found on the card: host_routing.hpp's router_topk_rows() for every row whose result the
/// card's arithmetic settles, bit for bit.  ids[r * top_k] is kRouteOnHost for a row it does not settle (a logit that is not
/// finite, a rounding too close to call, experts too close to order): the host routes that one from its logits.
inline constexpr int32_t kRouteOnHost = -1;
/// The logits of the rows left to the host, for it to take with the routes: `count` rows were left, and the first `rows` of
/// them (in no order) are here, each with its row.  The caller sets count to 0 before the launch.
struct RouteSpill {
    int32_t* count = nullptr;   ///< device, one
    int32_t* row = nullptr;     ///< device [rows]
    float* logits = nullptr;    ///< device [rows][n_expert]
    int rows = 0;               ///< the most it holds
};
struct RouteRowsArgs {
    const float* logits = nullptr;   ///< device [rows][n_expert]
    int32_t* ids = nullptr;          ///< device [rows][top_k]
    float* weights = nullptr;        ///< device [rows][top_k]
    RouteSpill spill;                ///< optional
    int rows = 0;
    int n_expert = 0;
    int top_k = 0;
    bool renorm = false;
    /// For the kernel test: this lane of every row's warp decides, by itself and from the start, to leave the row to the host,
    /// as one lane does whose own weight fails its rounding check.  A shuffle that such a lane would skip then stops the test.
    int lone_lane = -1;
    backend::Stream stream;
};

// ---------------------------------------------------------------------------------------------------------------
// One to kRowTokens tokens: the steps of a layer in few launches.  Every result has the bits of the ops above.
// ---------------------------------------------------------------------------------------------------------------

inline constexpr int kRowTokens = 8;
/// Up to here a kernel of its own takes each count of tokens; five to kRowTokens cost nearly the same.
inline constexpr int kEveryRowCount = 4;

/// What a product's sums s[r] = w[r] . x become, for each token.
enum class RowPost : uint8_t {
    Plain,       ///< out[r] = s[r]
    ScaledSilu,  ///< out[r] = silu(s[r] * scale)
    GdnConv,     ///< out[r] = silu(conv of channel r's history and s[r]); aux = taps F32 [rows][4], state = history [rows][3],
                 ///< which the tokens advance in order.  With null weights x[r] is s[r], and out may be x
    HcMix,       ///< out[d] = scale * sum over c < 4 of aux[c * rows / 4 + d] * sigmoid(s[c * rows / 4 + d])
    SwiGlu,      ///< no weights: out[r] = silu(x[r]) * aux[r]
    Copy,        ///< no weights: out[r] = x[r]
};

/// One matrix over the activations of `tokens` tokens; its weights are read once.  Token k reads x + token[k] * x_stride
/// (SwiGlu, Copy and a GdnConv without weights: x + k * x_stride) and aux + k * aux_stride (GdnConv: aux as it is) and writes out + k * out_stride.  cols is a multiple of 32, the rows are packed, x and the weights are aligned to 16 bytes.
/// out may be page-locked host memory; the values are there once the stream has passed the launch.
struct RowProduct {
    const void* data = nullptr;   ///< device weight rows
    backend::QuantFormat fmt = backend::QuantFormat::Unknown;
    int64_t row_bytes = 0;
    int rows = 0;
    int cols = 0;
    const float* x = nullptr;
    float* out = nullptr;
    RowPost post = RowPost::Plain;
    bool as_bf16 = false;   ///< HcPlan::as_bf16
    float scale = 1.0f;
    const float* aux = nullptr;
    float* state = nullptr;
    float* state_out = nullptr;   ///< GdnConv: where the advanced history goes (null: in place)
    float* raw = nullptr;         ///< GdnConv: also s, laid out as out (optional)
    int tokens = 1;
    int x_stride = 0;    ///< in floats, like the others; a multiple of 4
    int out_stride = 0;
    int aux_stride = 0;
    uint8_t token[kRowTokens] = {0, 1, 2, 3, 4, 5, 6, 7};
};

/// Up to kRowProducts independent products in one launch: none may read what another writes.
inline constexpr int kRowProducts = 33;
struct RowProductsArgs {
    const RowProduct* products = nullptr;   ///< host
    int count = 0;
    backend::Stream stream;
};

/// The hyper-connection write of the half before and the norm of the read after it, for one token:
///   R[c,d] += bo[d] * 2 * sigmoid(inj[c] / hc)                          (when inj)
///   xn[c,d] = R[c,d] * norm[c,d] * rsqrt(mean_d R[c,d]^2 + eps)         (when xn)
/// bo is an array, or the routed sum of `slots` plus the gated shared expert:
///   bo[d] = (sum over k ascending of weights[k] * slots[k][d]) + shared[d] * sigmoid(shared_gate[0])
inline constexpr int kRowSlots = 16;
struct RowHcOpenArgs {
    float* R = nullptr;
    const float* bo = nullptr;
    const float* inj = nullptr;
    const float* slots[kRowSlots] = {};
    float weights[kRowSlots] = {};
    int n_slots = 0;
    const float* shared = nullptr;
    const float* shared_gate = nullptr;
    const float* norm = nullptr;    ///< F32 [hc * n_embd]
    float* xn = nullptr;
    int hc = 0;
    int n_embd = 0;
    float eps = 0.0f;
    backend::Stream stream;
};

/// How far a read in one launch is, on the card: its parts of work taken, its streams open, its shares of the down product done.
struct RowHcReadCounts { uint32_t taken, opened, summed; };
/// The counts of a stream's reads.  They take the two places by turns and each clears the other's, so every launch has its own
/// and finds them at 0.
struct RowHcReadTurns {
    RowHcReadCounts* card = nullptr;   ///< [2], zeros before the first read
    int now = 0;
    bool alone = false;                ///< the only stream of its card with this set: its reads are about 1 us shorter
};

/// A hyper-connection read: row_hc_open, then the products down and inject over its xn, then the product up over down's out.
/// The shapes of the released models take one launch for one token, if there are turns.
struct RowHcReadArgs {
    const RowHcOpenArgs* open = nullptr;   ///< host [tokens], with xn
    int tokens = 1;
    RowProduct down;     ///< RowPost::ScaledSilu
    RowProduct inject;   ///< RowPost::Plain, or no rows
    RowProduct up;       ///< RowPost::HcMix
    RowHcReadTurns* turns = nullptr;   ///< of open's stream
};

/// The GDN step between its input and output projections: head norms of q and k, the recurrence, the closing norm and gate.
struct RowGdnArgs {
    const float* h = nullptr;       ///< [tokens][conv_channels], after the convolution
    const float* z = nullptr;       ///< [tokens][v_heads * state_size]
    const float* alpha = nullptr;   ///< [tokens][v_heads]
    const float* beta = nullptr;    ///< [tokens][v_heads]
    float* state = nullptr;         ///< GdnArgs::state
    float* y = nullptr;             ///< [tokens][v_heads * state_size]
    backend::Stream stream;
    int tokens = 1;
    float* state_out = nullptr;     ///< where the advanced state goes (null: in place); not the convolution's history
};

/// Takes the GDN layers of a card back to the first `kept` tokens of a window that ran with state_out: the state and the
/// history they leave, from the state before the window and the window's log.  Layer l of `layers` is at l * state_stride
/// and l * log_stride (floats) from the pointers.
inline constexpr int kKeepLayers = 64;
struct RowGdnKeepArgs {
    const GdnPlan* const* plans = nullptr;   ///< host [layers], of one shape
    int layers = 0;
    const float* before = nullptr;   ///< GdnArgs::state before the window
    float* state = nullptr;          ///< the same after it, out
    int64_t state_stride = 0;
    const float* h = nullptr;        ///< the window's RowGdnArgs::h, alpha and beta, and RowProduct::raw
    const float* raw = nullptr;
    const float* alpha = nullptr;
    const float* beta = nullptr;
    int64_t log_stride = 0;
    int kept = 0;                    ///< 1..kRowTokens
    backend::Stream stream;
};

/// The same for a history of `depth` >= `tokens` values a channel, newest last: the window appended `tokens`, `kept` stay.
struct RowHistoryKeepArgs {
    const float* before = nullptr;   ///< [channels][depth] before the window
    float* history = nullptr;        ///< [channels][depth] after it, in/out
    int channels = 0;
    int depth = 0;
    int tokens = 0;
    int kept = 0;
    backend::Stream stream;
};

/// The highest value of each of a few rows and its first index: best[r] = {value, index}, the index -1 when the row holds a
/// value that is not finite.
struct RowBest {
    float value = 0.0f;
    int32_t index = -1;
};
struct RowBestArgs {
    const float* x = nullptr;        ///< [rows][cols]
    RowBest* best = nullptr;         ///< device [rows]
    int rows = 0;
    int cols = 0;
    backend::Stream stream;
};

/// X(name) for each QuantFormat of a dense matrix, and for those that few packs have: these run in kernels of their own, because
/// every type more in a kernel of one to four tokens, or beside it in its module, slows the others.
#define QWEN4_DENSE_FORMATS(X) \
    X(F32) X(F16) X(BF16) X(Q8_0) X(Q4_K) X(Q5_K) X(Q6_K) X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ3_XXS) X(IQ3_S) X(IQ4_NL) X(IQ4_XS) X(Q2_0)
#define QWEN4_RARE_DENSE_FORMATS(X) X(Q3_K) X(Q4_0) X(Q4_1) X(Q5_0) X(Q5_1)
/// Whether a format is in one of these lists. Every op that decodes a WeightPlan matrix uses them and returns a clear refusal
/// for any other format.
bool linear_format_supported(backend::QuantFormat fmt);
const char* linear_supported_formats();

// ---------------------------------------------------------------------------------------------------------------
// The extension table
// ---------------------------------------------------------------------------------------------------------------

/// Versioned Qwen4 extension ops.  Every function pointer is nullable (null = not implemented).  All ops take the
/// per-device backend::Device& first (matching the dense qwen35 extension ABI) and return backend::Result;
/// refusals must name the op and reason.  Calls enqueue on args.stream only; when called inside stream capture
/// they must make no allocation, no host synchronization and no host readback.
struct Ops {
    backend::Result (*linear)(backend::Device& device, const LinearPlan& plan, const LinearArgs& args) = nullptr;
    backend::Result (*rms_norm)(backend::Device& device, const RmsNormArgs& args) = nullptr;
    backend::Result (*add_rows)(backend::Device& device, const AddRowsArgs& args) = nullptr;
    backend::Result (*hc_read)(backend::Device& device, const HcPlan& plan, const HcReadArgs& args) = nullptr;
    backend::Result (*hc_write)(backend::Device& device, const HcWriteArgs& args) = nullptr;
    backend::Result (*gdn_step)(backend::Device& device, const GdnPlan& plan, const GdnArgs& args) = nullptr;
    backend::Result (*gdn_chunk)(backend::Device& device, const GdnPlan& plan, const GdnArgs& args) = nullptr;
    backend::Result (*qsa_index_append)(backend::Device& device, const QsaIndexPlan& plan,
                                        const QsaIndexArgs& args) = nullptr;
    backend::Result (*qsa_select)(backend::Device& device, const QsaSelectPlan& plan, const QsaSelectArgs& args) = nullptr;
    backend::Result (*qsa_decode_attn)(backend::Device& device, const QsaAttnPlan& plan,
                                       const QsaAttnArgs& args) = nullptr;
    backend::Result (*qsa_prompt_attn)(backend::Device& device, const QsaAttnPlan& plan,
                                       const QsaAttnArgs& args) = nullptr;
    backend::Result (*ple_block)(backend::Device& device, const PlePlan& plan, const PleArgs& args) = nullptr;
    backend::Result (*shared_expert_gated)(backend::Device& device, const SharedExpertGatedPlan& plan,
                                           const SharedExpertGatedArgs& args) = nullptr;
    backend::Result (*routed_sum)(backend::Device& device, const RoutedSumArgs& args) = nullptr;
    /// Optional: a card they are not built for refuses, and its prompts run on the other ops.
    backend::Result (*prompt_products)(backend::Device& device, const PromptProductsArgs& args) = nullptr;
    backend::Result (*prompt_experts)(backend::Device& device, const RoutedExpertsPlan& plan,
                                      const PromptExpertsArgs& args) = nullptr;
    backend::Result (*row_products)(backend::Device& device, const RowProductsArgs& args) = nullptr;
    backend::Result (*row_hc_open)(backend::Device& device, const RowHcOpenArgs* tokens, int count) = nullptr;
    backend::Result (*row_gdn)(backend::Device& device, const GdnPlan& plan, const RowGdnArgs& args) = nullptr;
    backend::Result (*row_gdn_keep)(backend::Device& device, const RowGdnKeepArgs& args) = nullptr;
    backend::Result (*row_history_keep)(backend::Device& device, const RowHistoryKeepArgs& args) = nullptr;
    backend::Result (*row_best)(backend::Device& device, const RowBestArgs& args) = nullptr;
    backend::Result (*routed_add)(backend::Device& device, const RoutedAddArgs& args) = nullptr;
    backend::Result (*norm_rope)(backend::Device& device, const NormRopeArgs& args) = nullptr;
    backend::Result (*row_hc_read)(backend::Device& device, const RowHcReadArgs& args) = nullptr;
    /// Optional: refuses a geometry its warps do not hold, and the host routes.
    backend::Result (*route_rows)(backend::Device& device, const RouteRowsArgs& args) = nullptr;
};

/// Bitmask of non-null function pointers in `ops` (null ops -> 0).
uint32_t implemented_ops(const Ops* ops);

/// Extension ops a text-only Qwen4 pack needs (PleBlock is omitted when !geometry.has_ple; the expert ops are
/// omitted for a dense pack).  Every other op is required for both prompt and decode.
uint32_t required_ops(const Geometry& geometry);

/// Registers this model's extension table with every old-GPU backend registry compiled into this build (legacy:
/// ampere/turing/pascal/volta; modern: ampere/turing), mirroring qwen35's backend_ext::register_extensions().  In
/// an upstream profile returns NotImplemented without side effects.  The table holds every portable CUDA
/// op (linear/rms_norm/add_rows/norm_rope/hc_read/hc_write/gdn_step/gdn_chunk/qsa_index_append/qsa_select/
/// qsa_decode_attn/qsa_prompt_attn/ple_block/shared_expert_gated/routed_sum/routed_add and the row ops) in old-GPU builds.
backend::Result register_extensions();

/// The model-owned extension table pointer (every portable CUDA op in old-GPU builds, all-null in upstream
/// builds).  Exposed for tests and registration without constructing a Device.
const Ops* extension_ops();

}  // namespace basalt::models::qwen4exp::backend_ext
