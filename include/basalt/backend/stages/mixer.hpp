// include/basalt/backend/stages/mixer.hpp - recurrent/linear-attention mixer stage (GDN, Mamba-style, etc.).
//
// The mixer owns an opaque recurrent state region (device memory) per slot. `step` processes decode rows, `chunk`
// processes a prompt chunk and updates the state; both must be rollback-safe when the caller commits only accepted
// verify rows (the model extension/verify stage handles snapshot/restore, or backends expose commit via VerifyOps).
#pragma once

#include "basalt/backend/op_info.hpp"
#include "basalt/backend/result.hpp"
#include "basalt/backend/types.hpp"

namespace basalt::backend {

class Device;
struct MixerOps;

enum class MixerKind : uint8_t { Gdn = 0, Mamba, LinearAttention, Custom };

/// MixerPlan.flags bits (low bits are generic; dense model-extension GDN bits start at 8).
///
/// kMixerFlagNoDtClamp (Mamba-2): the time step MUST NOT be clamped at any time_step_min / floor. softplus is applied
/// directly to dt_raw + dt_bias; small steps (dt < 0.001, < 1e-6, ...) are representable and must not be raised
/// (Nemotron Cascade 3 has ~19% of dt values below 0.001 and clamping breaks long-context recall). Mamba-2 prepare
/// always sets this bit and backends never clamp dt; a caller may set it explicitly. Mamba-2 prepare refuses unknown
/// flag bits.
constexpr uint32_t kMixerFlagNoDtClamp = 1u << 0;

/// Shape of one mixer block.
///
/// GDN (kind = Gdn): n_embd; n_head = value heads (h_v); head_dim = per-head state width (S); inner_size = channels
///   (2*h_k + h_v)*S; conv_width = 4.
///
/// Mamba-2 (kind = Mamba, Nemotron-H): n_embd = model hidden; n_head = SSM head count H (== dt/time_step_rank);
///   head_dim = per-head state row count P (inner_size / n_head); inner_size = d_inner = H*P; group_count = number
///   of B/C groups G (n_head % group_count == 0); state_size = N (per state row; 128 for Cascade 3, backends support
///   up to 256); conv_width = depthwise causal conv kernel width K (1..8, 4 for Cascade 3; conv_dim =
///   inner_size + 2*group_count*state_size); time_step_rank = dt projection width (0 => n_head; Mamba-2 backends
///   require it to equal n_head: per-head dt). gated is unused by Mamba-2 (always gated y by silu(z)).
struct MixerShape {
    MixerKind kind = MixerKind::Gdn;
    int n_embd = 0;
    int n_head = 0;
    int head_dim = 0;
    int conv_width = 0;
    int state_size = 0;
    int inner_size = 0;
    int group_count = 0;   ///< Mamba-2: B/C group count G
    int time_step_rank = 0;///< Mamba-2: dt width (0 => n_head; must equal n_head when set)
    bool gated = true;
};

/// Weight slots are generic: a backend consumes the ones its `kind` needs and leaves the rest default.
///
/// GDN: qkv [channels][n_embd], z/gate [h_v*S][n_embd], a/b [h_v][n_embd], conv [channels][4], out [n_embd][h_v*S],
///      norm/norm_w per-head [head_dim]. state = conv[3][channels] then rec[S][h_v][S] FP32.
///
/// Mamba-2:
///   qkv     = ssm_in / in_proj weight [in_proj_width][n_embd], rows z | xBC | dt with widths
///             [inner_size, conv_dim, n_head] (conv_dim = inner_size + 2*group_count*state_size);
///   conv    = ssm_conv1d weight [conv_dim][conv_width] row-major taps (tap 0 oldest .. tap K-1 current);
///   out     = ssm_out weight [n_embd][inner_size];
///   dt_bias = device FP32 [n_head]; ssm_a = device FP32 [n_head] raw GGUF ssm_a = A = -exp(A_log) (already
///             negative; dA = exp(dt * A)); ssm_d = device FP32 [n_head]; conv_bias = optional device FP32 [conv_dim]
///             (null => zero bias);
///   ssm_norm = device FP32 [inner_size] grouped RMSNorm weight laid out group-major (group g size inner/G) matching
///             the flattened GGUF [group_size, group_count] tensor; if null, norm WeightPlan F32/F16/BF16 flat
///             [inner_size] is used instead. norm_eps > 0 is required (Cascade 3: 1e-5).
///   state layout: (conv_width-1)*conv_dim FP32 conv history rows (oldest first) followed by
///             n_head*head_dim*state_size FP32 scan state [head][p][n]; state_bytes = total*4. Zero-initialised before
///             the first call; step() and chunk() advance it in place. Rollback/snapshot for speculative verify is
///             the model/session's responsibility (MixerOps has no commit callback; snapshot the state region and
///             restore on rejection).
/// Both `step` (decode rows) and `chunk` (prompt rows) process rows in order from pos0-relative state and update it.
struct MixerPlan {
    MixerShape shape;
    WeightPlan qkv;
    WeightPlan gate;
    WeightPlan z;
    WeightPlan a;
    WeightPlan b;
    WeightPlan conv;
    WeightPlan norm;
    WeightPlan out;
    const float* dt_bias = nullptr;
    const float* a_log = nullptr;       ///< GDN: log alpha scale (exp applied by mixer); Mamba-2 uses ssm_a
    const float* norm_w = nullptr;      ///< GDN: device FP32 [head_dim] closing norm weight
    const float* conv_bias = nullptr;   ///< Mamba-2: optional device FP32 [conv_dim] conv1d bias
    const float* ssm_a = nullptr;       ///< Mamba-2: device FP32 [n_head] raw A (GGUF ssm_a = -exp(A_log))
    const float* ssm_d = nullptr;       ///< Mamba-2: device FP32 [n_head] skip connection D
    const float* ssm_norm = nullptr;    ///< Mamba-2: device FP32 [inner_size] grouped norm weight (group-major)
    float norm_eps = 0.0f;              ///< Mamba-2: grouped RMSNorm epsilon (>0 required); GDN uses its own 1e-6
    void* state = nullptr;
    int64_t state_bytes = 0;
    uint32_t flags = 0;                 ///< kMixerFlagNoDtClamp etc.
    const MixerOps* ops = nullptr;
    uint32_t backend_tag = 0;
};

struct MixerArgs {
    const float* x = nullptr;         ///< [rows][n_embd]
    float* out = nullptr;             ///< [rows][n_embd]
    int rows = 1;
    int64_t pos0 = 0;
    void* state = nullptr;            ///< overrides plan.state when non-null (multi-slot sessions)
    Scratch scratch;
    Stream stream;
};

struct MixerOps {
    OpInfo info;
    Result (*step)(Device& device, const MixerPlan& plan, const MixerArgs& args) = nullptr;
    Result (*chunk)(Device& device, const MixerPlan& plan, const MixerArgs& args) = nullptr;
};

}  // namespace basalt::backend
