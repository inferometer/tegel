// src/backend/arch/turing/turing.hpp - internal contract of the Inferrum Turing (sm_75) backend.
//
// Fork-owned. Everything here is private to src/backend/arch/turing/*; models interact only through the T0 backend
// API (include/basalt/backend/**). No CUDA headers are included here so host-side callbacks and host tests can include
// this header; CUDA launchers are declared with plain pointers/stream handles and implemented in kernels/*.cu.
//
// Turing (sm_75, primary target RTX 2070 SUPER) has:
//   * FP16 HMMA `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` (no m16n8k16; an m16n8k16-shaped interface is
//     lowered to two m16n8k8 in kernels/turing_mma.cuh),
//   * INT8 IMMA `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32` (no m16n8k32; the Q8_0/I8 prompt tile lowers an
//     m16n8k32-shaped fragment to four m8n8k16 in kernels/turing_mma.cuh),
//   * `__dp4a` (int8 dot; used by the Q8_0/I8 small-row GEMV path) and warp shuffles (no sm_80 `__reduce_*_sync`),
//   * NO cp.async, NO TMA/mbarrier, NO thread-block clusters, NO BF16 tensor cores, NO FP8/FP4 hardware conversion or
//     tensor cores. NVFP4/MXFP4/MXFP8/F8_E4M3 are software-decoded on the fly and reported as SupportLevel::Decode,
//     never hardware Native.
// All kernels in this directory are compiled with CUDA_ARCHITECTURES `75-real` by cmake/backend_targets.cmake; the
// device headers reject compilation for any other arch.
#pragma once

#include "basalt/backend/backend.hpp"
#include "basalt/backend/compat.hpp"
#include "basalt/backend/device.hpp"
#include "basalt/backend/ops.hpp"
#include "basalt/backend/plan.hpp"
#include "basalt/backend/stages/attention.hpp"
#include "basalt/backend/stages/cpu.hpp"
#include "basalt/backend/stages/ffn.hpp"
#include "basalt/backend/stages/head.hpp"
#include "basalt/backend/stages/mixer.hpp"
#include "basalt/backend/stages/moe.hpp"
#include "basalt/backend/stages/quant.hpp"

#include "quant_math.hpp"

#include <cstdint>
#include <vector>

namespace basalt::backend::arch::turing {

/// Per-arch backend factory expanded by the T0 registry (BASALT_BUILT_BACKEND(turing)).
const Backend& make_backend();

// ---- stable flags shared with T5 model migration --------------------------------------------------------------
//
// WeightView.flags / WeightPlan.flags / backend_tag bits (high bits so they never collide with the shared T3
// codec's WeightView.flags scale-dtype bits 0..1 or repacked bit 8; see t3 codec.hpp):
//   kWeightFlagDeviceResident - data (and scales, if any) already point at device memory; skip upload in
//                               resolve_weight/prepare.
//   kWeightFlagUploaded       - WeightPlan.repacked owns the device allocation (set by resolve_weight/prepare;
//                               release_weight frees it).
//   kWeightFlagRepacked       - shared T3 bit 8: a load-time repack (IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/
//                               IQ3_S -> Q8_0 on Turing) was resolved through the common codec's scalar reference
//                               decoder before upload.
//   kWeightFlagHasRowScales   - plan.scales points at a device fp32 array [rows] (I8/F8_E4M3).
//   kWeightFlagHasGlobalScale - plan.scales points at a device fp32 scalar (block formats with a tensor scale).
// ExpertLayerView.flags bit:
//   kExpertLayerFlagDeviceResident - all expert blob pointers already device memory.
// Shared T3 scale dtype bits 0..1 (WeightView.flags): 0=FP32, 1=BF16, 2=FP16 row scales; host uploads convert
// BF16/FP16 row scales to device FP32 so the kernels always read float scales.
constexpr uint32_t kWeightFlagDeviceResident = 1u << 16;
constexpr uint32_t kWeightFlagUploaded = 1u << 17;
constexpr uint32_t kWeightFlagHasRowScales = 1u << 18;
constexpr uint32_t kWeightFlagHasGlobalScale = 1u << 19;
//   kWeightFlagUnitScale     - explicit declaration that I8/F8_E4M3 weights intentionally use unit row
//                               scales with null scales (synthetic tests only; validate_weight/stage ops
//                               refuse missing row scales without it). For routed experts it may be set on the
//                               populated role WeightView::flags or on ExpertLayerView::flags; I8/F8_E4M3 expert
//                               blobs with separate scales are always refused because old-GPU MoE/CPU kernels do
//                               not apply per-expert scales.
constexpr uint32_t kWeightFlagUnitScale = 1u << 20;

/// MoE expert I8/F8_E4M3 scale policy shared by prepare/upload/runtime and kernel launcher:
///   * a populated blob of a row-scaled format with non-null scales (or tensor_scale) is refused because the old-GPU
///     MoE and CPU expert paths do not apply per-expert scales (silent wrong output otherwise);
///   * null scales are accepted only with explicit kWeightFlagUnitScale on the role WeightView::flags or layer flags.
inline Result tur_expert_scale_guard(const WeightView& v, uint32_t layer_flags, const char* role, const char* arch) {
    if (v.data == nullptr || !tur_format_uses_row_scales(v.fmt)) return {};
    const std::string where = std::string(arch) + " MoE " + role;
    if (v.scales != nullptr || v.tensor_scale != nullptr) {
        return refused(where + ": " + quant_format_name(v.fmt) +
                       " expert blob carries separate scales, but the old-GPU MoE/CPU expert path does not apply "
                       "per-expert scales; use unit-scaled I8/F8_E4M3 (null scales + kWeightFlagUnitScale) or an "
                       "unscaled format");
    }
    if (((v.flags | layer_flags) & kWeightFlagUnitScale) == 0) {
        return refused(where + ": " + quant_format_name(v.fmt) +
                       " requires per-row scales or an explicit unit scale (set kWeightFlagUnitScale on the role "
                       "WeightView::flags or ExpertLayerView::flags)");
    }
    return {};
}
constexpr uint32_t kExpertLayerFlagDeviceResident = 1u << 16;

// MoePlan.backend_tag bits (set by prepare): bit 0 = expert blobs device-resident.
constexpr uint32_t kMoePlanPrepared = 1u << 0;
constexpr uint32_t kMoePlanHostBacked = 1u << 2;  // experts host-backed/tier-managed; not uploaded
constexpr uint32_t kMoePlanUploaded = 1u << 1;  // expert blobs were uploaded by prepare (owner of device allocations)

// CpuExpertPlan.flags bits 0..2: activation kind (static_cast<uint32_t>(ActivationKind); 0=SwiGLU default,
// 1=GELU, 2=GELUApprox, 3=ReLU2, 4=SiLU, 5=Identity). Values > 5 are refused by the CPU expert path.
constexpr uint32_t kCpuExpertFlagActShift = 0;
constexpr uint32_t kCpuExpertFlagActMask = 0x7u;

// AttentionPlan.flags bit: the q projection weight has [n_head][2*head_dim] rows (q followed by gate per head).
constexpr uint32_t kAttentionQHasGate = 1u << 0;

// KV cache contract used by the Turing attention/codec kernels (aligned with the shared T3 KV reference and the T4b
// Ampere backend so mixed sm86/sm75 runs share one layout):
//   * F32: cell = float[n_kv * head_dim], F16: half[n_kv * head_dim], INT8: int8[...];
//     cell_stride defaults to n_kv*head_dim*element_size bytes. FP8/NVFP4/K8V4/K8V5 are refused (not advertised).
//   * INT8 scales: little-endian fp16 amax/127 scales, one per 64 values: in kv.k_scales / kv.v_scales at byte
//     offset ((cell_slot * n_kv + kv_head) * (head_dim / 64) + dim / 64) * 2. head_dim must be a multiple of 64 when
//     INT8 KV is used; k_scales/v_scales (and far.k_scales/far.v_scales when a far split is active) are required.
//   * A logical token position p maps to cell slot = (capacity>0 ? (c0 + p) % capacity : c0 + p), where c0 is
//     *kv.cell0_dev when cell0_dev is non-null (captured windows), else kv.cell0. Far buffers are used when
//     p >= kv.far.from.
//   * AttentionShape has no head-map field: query head h uses kv head h / (n_head/n_kv) when n_head % n_kv == 0,
//     else h % n_kv. Qwen4 q|gate layout (gated_output): q weight rows = n_head * 2 * head_dim with each head's
//     [q(head_dim) | gate(head_dim)] contiguous; gated output multiplies attn_out by sigmoid(gate + gate_bias[d]).
//     out_gate_bias (optional device [head_dim]) is added before the sigmoid.
//   * Attention q_norm/k_norm are direct RMSNorm weights (no +1 offset), eps = 1e-6 in the generic kernel.

struct ExpertUpload {
    void* ptr = nullptr;
    const MoePlan* owner = nullptr;  // MoePlan that triggered the upload (for plan-teardown release)
};

struct TuringDeviceState {
    int cc = 0;
    int sms = 0;
    int max_smem_optin = 0;
    bool warm_done = false;
    // Expert blob uploads made in Backend::prepare (MoePlan has no per-plan ownership field in the T0 API).
    // T5 can free one plan's blobs at teardown with release_moe_uploads/release_stage_plan_uploads; close_device
    // remains the fallback that frees everything still owned by the Device.
    std::vector<ExpertUpload> expert_uploads;
};

TuringDeviceState* device_state(Device& device);
void release_device_allocations(Device& device, TuringDeviceState* st);
/// Frees expert-blob device uploads owned by `plan` (plan teardown helper; idempotent). For uploaded plans clears
/// kExpertLayerFlagDeviceResident/kMoePlanPrepared/kMoePlanUploaded so accidental reuse fails instead of reading
/// freed pointers; externally device-resident plans (never uploaded here) are left untouched.
void release_moe_uploads(Device& device, MoePlan& plan);
/// Calls release_moe_uploads for plan.moe when populated.
void release_stage_plan_uploads(Device& device, StagePlan& plan);

// ---- host helpers (codec_turing.cpp / ops_turing.cpp) -------------------------------------------------------
Result resolve_weight(Device& device, const FormRequest& req, FormAction action, WeightPlan& plan);
Result repack_weight(Device& device, const RepackArgs& args);
void release_weight(Device& device, WeightPlan& plan);
/// Ensures a WeightPlan backed by host pack bytes is uploaded to device memory (called from Backend::prepare).
Result ensure_weight_device(Device& device, WeightPlan& plan);
/// Uploads ExpertLayerView blobs/tables when not already device-resident.
Result ensure_expert_layer_device(Device& device, MoePlan& plan);

SupportLevel supports_format(Device& device, QuantFormat fmt, TensorRole role);
bool supports_kv(Device& device, KvFormat fmt);

// ---- launch argument PODs (filled by stage_ops.cpp, consumed by kernels/*.cu) --------------------------------

struct GemmLaunchArgs {
    const void* weight = nullptr;      // device row blocks [out_dim][in_dim]
    QuantFormat fmt = QuantFormat::Unknown;
    int64_t out_dim = 0;
    int64_t in_dim = 0;
    int64_t row_bytes = 0;             // bytes per weight row (0: tur_format_row_bytes)
    const float* scales = nullptr;     // device: row scales [out_dim] for I8/F8, else optional global scale [1]
    const float* x = nullptr;          // device [rows][x_stride]
    int64_t x_stride = 0;              // elements (0: in_dim)
    float* out = nullptr;              // device [rows][out_stride] float or bf16 bits when out_bf16
    int64_t out_stride = 0;            // elements (0: out_dim)
    const float* bias = nullptr;       // device [out_dim]
    const float* residual = nullptr;   // device [rows][out_stride] added before epilogue (optional)
    float out_scale = 1.0f;
    float softcap = 0.0f;
    bool out_bf16 = false;
    int rows = 0;
};

struct NormLaunchArgs {
    const float* x = nullptr;
    const float* weight = nullptr;     // device [cols]
    float* out = nullptr;              // may alias x when in_place
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t x_stride = 0;
    int64_t out_stride = 0;
    float eps = 1e-6f;
};

struct ActivationLaunchArgs {
    const float* gate = nullptr;       // device [rows][n_ff] (stride n_ff)
    const float* up = nullptr;         // device [rows][n_ff]
    float* out = nullptr;              // device [rows][n_ff] (may alias gate)
    int64_t count = 0;
    ActivationKind act = ActivationKind::SwiGLU;
    float clamp = 0.0f;
    float gate_softcap = 0.0f;
    float up_softcap = 0.0f;
    bool ungated = false;              // single-input activation(up): ReLU2 etc.; gate is ignored/not read
};

struct RouterLaunchArgs {
    const void* weight = nullptr;
    QuantFormat fmt = QuantFormat::Unknown;
    int64_t row_bytes = 0;
    const float* scales = nullptr;
    int64_t n_embd = 0;
    int64_t n_expert = 0;
    int top_k = 0;
    RouterScore score = RouterScore::Softmax;
    bool normalize = true;
    float routed_scale = 1.0f;
    float softcap = 0.0f;
    const float* bias = nullptr;
    uint32_t route_flags = 0;          // RouterPlan.route_flags (kRouteBiasSelectionOnly)
    const float* x = nullptr;
    int64_t x_stride = 0;
    float* logits = nullptr;           // device [rows][n_expert] raw logits (provided by caller/scratch)
    float* scores_work = nullptr;      // device [n_expert] scratch for scores; null => kernel uses dynamic shared
    int32_t* ids = nullptr;            // device [rows][top_k]
    float* weights = nullptr;          // device [rows][top_k]
    uint32_t* status = nullptr;        // optional device [rows]: kRouterStatusOk / kRouterStatusDegenerate
    int rows = 0;
    uint64_t shared_scores_bytes = 0;  // dynamic shared bytes when scores_work == null
};

// One routed-expert matrix blob view (per-expert stride in bytes).
struct ExpertMatLaunch {
    const void* data = nullptr;        // device blob base
    QuantFormat fmt = QuantFormat::Unknown;
    int64_t row_bytes = 0;             // per-row bytes inside one expert matrix
    int64_t expert_stride = 0;         // bytes between experts
    const float* scales = nullptr;     // I8/F8_E4M3: must be null (per-expert scales unsupported/refused)
    bool unit_scale = false;           // explicit kWeightFlagUnitScale declaration for I8/F8_E4M3 expert blobs
};

struct MoeExpertLaunchArgs {
    int n_embd = 0;
    int n_ff = 0;
    int n_expert = 0;
    int top_k = 0;
    int rows = 0;
    bool fused_gate_up = false;
    bool gated = true;                 // false: ungated up+down only (ReLU2 etc.), gate/gate_up unused
    ExpertMatLaunch gate_up;
    ExpertMatLaunch gate;
    ExpertMatLaunch up;
    ExpertMatLaunch down;
    ActivationKind act = ActivationKind::SwiGLU;
    float clamp = 0.0f;
    float gate_softcap = 0.0f;
    float up_softcap = 0.0f;
    const float* x = nullptr;
    int64_t x_stride = 0;
    const int32_t* ids = nullptr;
    const float* weights = nullptr;
    float* out = nullptr;              // device [rows][out_stride], accumulated into
    int64_t out_stride = 0;
    float* intermediate = nullptr;     // device [rows][n_ff]
};

struct AttentionKernelArgs {
    // shape
    int n_embd = 0;
    int n_head = 0;
    int n_kv = 0;
    int head_dim = 0;
    float scale = 0.0f;
    int64_t sliding_window = 0;
    bool gated_output = false;
    bool output_bf16 = false;
    RopeDesc rope;
    // weights (device-resident)
    const void* q_w = nullptr;
    QuantFormat q_fmt = QuantFormat::Unknown;
    int64_t q_row_bytes = 0;
    int64_t q_rows = 0;
    int64_t q_cols = 0;
    const float* q_scales = nullptr;
    const void* k_w = nullptr;
    QuantFormat k_fmt = QuantFormat::Unknown;
    int64_t k_row_bytes = 0;
    int64_t k_rows = 0;
    int64_t k_cols = 0;
    const float* k_scales = nullptr;
    const void* v_w = nullptr;
    QuantFormat v_fmt = QuantFormat::Unknown;
    int64_t v_row_bytes = 0;
    int64_t v_rows = 0;
    int64_t v_cols = 0;
    const float* v_scales = nullptr;
    const void* o_w = nullptr;
    QuantFormat o_fmt = QuantFormat::Unknown;
    int64_t o_row_bytes = 0;
    int64_t o_rows = 0;
    int64_t o_cols = 0;
    const float* o_scales = nullptr;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    const float* out_gate_bias = nullptr;
    // call
    const float* x = nullptr;          // [rows][n_embd]
    float* out = nullptr;              // [rows][n_embd] float or bf16 bits
    int rows = 0;
    int64_t pos0 = 0;
    const int32_t* pos_dev = nullptr;
    KvCacheView kv;
    // scratch partitions (device pointers, sized by stage_ops.cpp)
    float* q_work = nullptr;           // rows * n_head * (gated?2:1) * head_dim
    float* k_work = nullptr;           // rows * n_kv * head_dim
    float* v_work = nullptr;           // rows * n_kv * head_dim
    float* attn_out = nullptr;         // rows * n_head * head_dim
};

struct MixerLaunchArgs {
    MixerShape shape;
    // weights
    const void* qkv_w = nullptr;
    QuantFormat qkv_fmt = QuantFormat::Unknown;
    int64_t qkv_row_bytes = 0;
    int64_t qkv_rows = 0;
    int64_t qkv_cols = 0;
    const float* qkv_scales = nullptr;
    const void* z_w = nullptr;         // gate projection (z) weight
    QuantFormat z_fmt = QuantFormat::Unknown;
    int64_t z_row_bytes = 0;
    int64_t z_rows = 0;
    int64_t z_cols = 0;
    const float* z_scales = nullptr;
    const void* a_w = nullptr;         // alpha weight [n_head][n_embd]
    QuantFormat a_fmt = QuantFormat::Unknown;
    int64_t a_row_bytes = 0;
    int64_t a_rows = 0;
    int64_t a_cols = 0;
    const float* a_scales = nullptr;
    const void* b_w = nullptr;         // beta weight [n_head][n_embd]
    QuantFormat b_fmt = QuantFormat::Unknown;
    int64_t b_row_bytes = 0;
    int64_t b_rows = 0;
    int64_t b_cols = 0;
    const float* b_scales = nullptr;
    const void* conv_w = nullptr;      // device [channels][conv_width]
    QuantFormat conv_fmt = QuantFormat::Unknown;
    int64_t conv_row_bytes = 0;
    int64_t conv_rows = 0;
    int64_t conv_cols = 0;
    const float* conv_scales = nullptr;
    const void* out_w = nullptr;       // out projection [n_embd][value_dim]
    QuantFormat out_fmt = QuantFormat::Unknown;
    int64_t out_row_bytes = 0;
    int64_t out_rows = 0;
    int64_t out_cols = 0;
    const float* out_scales = nullptr;
    const float* dt_bias = nullptr;    // device [h_v]
    const float* a_log = nullptr;      // device [h_v]
    const float* norm_w = nullptr;     // device [head_dim] fp32 (takes precedence when non-null)
    const void* norm_data = nullptr;   // MixerPlan.norm WeightPlan device buffer (F32/F16/BF16 flat [head_dim])
    QuantFormat norm_fmt = QuantFormat::Unknown;
    // Mamba-2 fields (kind == Mamba): in_proj is qkv_w [in_proj_width][n_embd], conv is conv_w [conv_dim][conv_width],
    // out is out_w [n_embd][inner_size]
    const float* conv_bias = nullptr;  // optional device [conv_dim]
    const float* ssm_a = nullptr;      // device [n_head], raw A = -exp(A_log)
    const float* ssm_d = nullptr;      // device [n_head]
    const float* ssm_norm = nullptr;   // device [inner_size] group-major fp32 (takes precedence over norm_data)
    int group_count = 0;               // Mamba-2 B/C groups G
    int dt_width = 0;                  // Mamba-2 dt width (== n_head)
    int conv_dim = 0;                  // Mamba-2 inner_size + 2*group_count*state_size
    int in_proj_width = 0;             // Mamba-2 inner_size + conv_dim + dt_width
    float norm_eps = 1e-5f;            // Mamba-2 grouped RMSNorm epsilon
    uint32_t flags = 0;                // MixerPlan.flags (kMixerFlagNoDtClamp etc.)
    // state and IO
    void* state = nullptr;             // device state region: conv history then recurrence state
    int64_t state_bytes = 0;
    const float* x = nullptr;
    float* out = nullptr;
    int rows = 0;
    int64_t pos0 = 0;
    float* qkv_work = nullptr;         // rows * channels
    float* z_work = nullptr;           // rows * value_dim
    float* gate_work = nullptr;        // rows * h_v
    float* beta_work = nullptr;        // rows * h_v
    float* o_work = nullptr;           // rows * value_dim
    float* xbc_work = nullptr;         // Mamba-2: rows * conv_dim (conv+silu output: x | B | C)
    float* y_work = nullptr;           // Mamba-2: rows * inner_size (scan output, then gated norm output)
};

struct SampleKernelArgs {
    const float* logits = nullptr;     // device [rows][n_vocab]
    int n_vocab = 0;
    int rows = 0;
    bool greedy = true;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float temperature = 0.0f;
    float repetition_penalty = 1.0f;
    int penalty_last_n = 0;
    uint64_t seed = 0;
    const float* logit_bias = nullptr;
    const uint32_t* allow_mask = nullptr;
    int32_t* tokens = nullptr;
    const int32_t* history = nullptr;
    int history_len = 0;
    const uint64_t* row_seeds = nullptr;
    const uint64_t* row_counters = nullptr;
    int* top_ids = nullptr;
    int n_top = 0;
    float* scratch = nullptr;          // rows * n_vocab floats (optional for pure greedy)
};

struct QuantizeKernelArgs {
    const float* x = nullptr;
    void* out = nullptr;
    int64_t rows = 0;
    int64_t cols = 0;
    QuantFormat dst_fmt = QuantFormat::Q8_0;
    float* row_scales = nullptr;
};

struct DequantizeKernelArgs {
    const void* src = nullptr;
    QuantFormat src_fmt = QuantFormat::Unknown;
    float* out = nullptr;
    int64_t rows = 0;
    int64_t cols = 0;
    const float* scales = nullptr;     // optional device scales (row/global) applied by the kernel
};

struct KvEncodeKernelArgs {
    KvCacheView kv;
    const float* src = nullptr;        // [cells][cell_stride_floats] float rows (n_kv*head_dim values per tensor)
    int64_t cells = 0;
    bool is_key = true;
    int64_t cell0 = 0;                 // logical first position
    int64_t cell_stride_floats = 0;    // 0 => n_kv*head_dim
};

struct KvDecodeKernelArgs {
    KvCacheView kv;
    float* dst = nullptr;              // [cells][cell_stride_floats]
    int64_t cells = 0;
    bool is_key = true;
    int64_t cell0 = 0;
    int64_t cell_stride_floats = 0;    // 0 => n_kv*head_dim
};

// ---- runtime *_supported gating / sm120a-only target stubs (capabilities.cpp) --------------------------------
// Fast-path predicates used by model adapters/drivers, all explicit runtime checks over DeviceCaps (no compile-time
// single-CC constant), so a mixed sm86/sm75 process gets consistent per-card answers.
bool fp4_dense_supported(const DeviceCaps& caps);
bool moe_fp4_supported(const DeviceCaps& caps);
bool mxfp8_prompt_supported(const DeviceCaps& caps);
bool hc_fp8_mix_supported(const DeviceCaps& caps);
bool dense_tc_supported(const DeviceCaps& caps);
bool hc_fused_supported(const DeviceCaps& caps);
bool qsa_block_scores_bf16_ready(const DeviceCaps& caps);
bool cluster_kernels_supported(const DeviceCaps& caps);
/// Warp `__reduce_*_sync` intrinsics (sm_80+): false on sm_75; Turing kernels use `__shfl_*_sync` butterflies.
bool warp_reduce_intrinsics_supported(const DeviceCaps& caps);
/// Turing IMMA m8n8k16 path (Q8_0/I8 GEMM lowering + dp4a GEMV) is available for cc 7.5 only.
bool q8_i8_mma_supported(const DeviceCaps& caps);
/// Turing HMMA m16n8k8 path (F16 GEMM) is available for cc 7.5 only.
bool hmma_f16_supported(const DeviceCaps& caps);
/// `__dp4a` int8 dot product is available on sm_75 (Turing) only for this backend.
bool dp4a_supported(const DeviceCaps& caps);
/// `cp.async` (sm_80+): false on sm_75; kernels use synchronous shared-memory staging.
bool cp_async_supported(const DeviceCaps& caps);
/// Hardware BF16 tensor cores / FP8 tensor cores / FP4 tensor cores: all false on sm_75.
bool bf16_tensor_supported(const DeviceCaps& caps);
bool fp8_tensor_supported(const DeviceCaps& caps);
bool fp4_tensor_supported(const DeviceCaps& caps);

// ---- CUDA launchers (implemented in kernels/*.cu) ------------------------------------------------------------
Result launch_gemm(void* stream, const GemmLaunchArgs& args);
Result launch_rmsnorm(void* stream, const NormLaunchArgs& args);
Result launch_activation(void* stream, const ActivationLaunchArgs& args);
Result launch_gate_mul(void* stream, const float* attn, const float* gate, float* out, int rows, int n_head,
                       int head_dim, int gate_stride, const float* gate_bias = nullptr);
Result warm_kernels(Device& device);
Result launch_zero(void* stream, void* ptr, int64_t bytes);
Result launch_router(void* stream, const RouterLaunchArgs& args);
Result launch_moe_experts(void* stream, const MoeExpertLaunchArgs& args);
Result launch_attention(void* stream, const AttentionKernelArgs& args);
Result launch_gdn_mixer(void* stream, const MixerLaunchArgs& args);
Result launch_mamba_mixer(void* stream, const MixerLaunchArgs& args);
Result launch_sample(void* stream, const SampleKernelArgs& args);
Result launch_quantize_act(void* stream, const QuantizeKernelArgs& args, float* scratch);
Result launch_dequantize_rows(void* stream, const DequantizeKernelArgs& args);
Result launch_kv_encode(void* stream, const KvEncodeKernelArgs& args);
Result launch_kv_decode(void* stream, const KvDecodeKernelArgs& args);

// Kernel-launch helper used by host callbacks: records/getlast error without synchronising.
Result check_launch(void* stream, const char* what);

// ---- host-side ops (stage_ops.cpp / cpu_expert.cpp) ----------------------------------------------------------
Result attention_decode_op(Device& device, const AttentionPlan& plan, const AttentionDecodeArgs& args);
Result attention_prompt_op(Device& device, const AttentionPlan& plan, const AttentionPromptArgs& args);
Result attention_batch_op(Device& device, const AttentionPlan& plan, const AttentionBatchArgs& args);
Result router_topk_op(Device& device, const RouterPlan& plan, const float* x, int rows, RouterOut& out, Scratch scratch,
                      Stream stream);
Result moe_decode_op(Device& device, const MoePlan& plan, const MoeDecodeArgs& args);
Result moe_prompt_op(Device& device, const MoePlan& plan, const MoePromptArgs& args);
Result ffn_decode_op(Device& device, const FfnPlan& plan, const FfnDecodeArgs& args);
Result ffn_prompt_op(Device& device, const FfnPlan& plan, const FfnPromptArgs& args);
Result mixer_step_op(Device& device, const MixerPlan& plan, const MixerArgs& args);
Result mixer_chunk_op(Device& device, const MixerPlan& plan, const MixerArgs& args);
Result head_logits_op(Device& device, const HeadPlan& plan, const HeadArgs& args);
Result sample_draw_op(Device& device, const SamplePlan& plan, const SampleArgs& args);
Result cpu_expert_decode_op(Device& device, const CpuExpertArgs& args);
Result cpu_expert_prompt_op(Device& device, const CpuExpertArgs& args);
Result codec_quantize_act(Device& device, const QuantizeArgs& args);
Result codec_dequantize_rows(Device& device, const DequantizeArgs& args);
Result codec_kv_encode(Device& device, const KvCacheView& kv, const float* src, int64_t cells, Stream stream);
Result codec_kv_decode(Device& device, const KvCacheView& kv, float* dst, int64_t cells, Stream stream);

// ---- scratch requirement helpers (bytes; host-visible for T5 planning and tests) -----------------------------

inline uint64_t tur_align(uint64_t v, uint64_t a = 256) { return (v + a - 1) / a * a; }

uint64_t ffn_scratch_bytes(const FfnPlan& plan, int rows);
uint64_t attention_scratch_bytes(const AttentionPlan& plan, int rows);
uint64_t router_scratch_bytes(const RouterPlan& plan, int rows);
uint64_t moe_scratch_bytes(const MoePlan& plan, int rows);
uint64_t mixer_scratch_bytes(const MixerPlan& plan, int rows);
uint64_t head_scratch_bytes(const HeadPlan& plan, int rows);
uint64_t sample_scratch_bytes(const SamplePlan& plan, int rows);

}  // namespace basalt::backend::arch::turing
