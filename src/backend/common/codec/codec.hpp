// src/backend/common/codec/codec.hpp - common quant codec: format metadata, old-GPU form policy, scalar reference
// decoders/quantizers/repack and the CodecOps installer shared by every Inferrum arch backend.
//
// This is fork-owned host code (no CUDA headers) shared by all old-GPU backends (pascal/volta/turing/ampere) and
// usable by host tests. T4/T6/T7 can install the common CodecOps with install_codec(); device kernels that implement
// quantize_act/dequantize_rows/kv_encode/kv_decode can replace those function pointers afterwards.
//
// Division of responsibility:
//   * common codec owns format ids -> block geometry, supports_format/supports_kv policy per device capability,
//     load-time form resolution/refusal, scalar reference block decoders, reference quantizers and load-time repack.
//   * arch backends own real device kernels (they may override any callback; their supports_format wrapper may also
//     promote a Decode/Repack format to Native once a tuned kernel exists).
//
// WeightView conventions used by the scalar decoders (pack weights are host-accessible):
//   * block formats (Q4_0 .. Q6_K, IQ4_NL/XL, Q2_0, MXFP4, NVFP4, MXFP8): data is a row-major stream of quant_block_
//     geometry blocks; row_bytes defaults to (cols / elems) * bytes, cols must be a multiple of elems.
//   * NVFP4 (type 40): each 64-value block carries its four UE4M3 scales; an optional external tensor_scale (FP32
//     scalar) multiplies the decoded values (expert tail scales are outside the block in the pack).
//   * NVFP4_PLANES (type 45): data is the whole-matrix plane buffer (codes then tiled UE4M3 scales, rows % 128 == 0,
//     cols % 64 == 0, 36 bytes per 64 values); tensor_scale multiplies the decoded values.
//   * I8: data is rows x cols signed bytes; scales points at rows row scales (FP32 by default; see the WeightView
//     scale dtype flags below), or tensor_scale is one scalar for the whole matrix (both null: scale 1).
//   * F8_E4M3: data is rows x cols E4M3FN codes; scales/tensor_scale as for I8 (both null: scale 1). When both
//     are present, per-row scales take precedence; a global tensor_scale alone multiplies all rows (scalar
//     dequantize_weight_rows and repack_to_host both apply it).
//   * F32/F16/BF16: element stream, no external scale.
//
// QuantFormat enum values and quant_block_geometry live in include/basalt/backend/types.hpp + codec_common.cpp
// (T0 API). This file adds the policy, reference codec and form-resolution implementation (T3).
//
// T0 API gaps documented by T3 (worked around here, no T0 header edits):
//   1. supports_format has no policy argument and returns one SupportLevel per (fmt, role), so a format that could
//      be both software-decoded and load-time repacked can only advertise one level. Pascal reports Repack for
//      NVFP4/NVFP4_PLANES/MXFP8 and every old-card family reports Repack for the scalar-only IQ1/IQ2/IQ3 formats
//      (explicit policy.allow_repack required; clear refusal otherwise); Decode-level formats report Decode. The T0
//      resolve_weight order is Native -> Alternative -> Decode -> Repack -> Refuse, so a Decode-level format is not
//      auto-repacked when allow_decode=false. C7 extension: form_capabilities() reports decode and repack
//      independently, and resolve_weight_ex() accepts an explicit repack target and falls back to Repack for
//      Decode-level formats. T0 resolve_weight/FormRequest are unchanged.
//   2. FormRequest has no repack target format; the common codec uses CodecProfile::repack_target (Q8_0). The C7
//      extension FormRequestEx::repack_target overrides it for resolve_weight_ex/repack_to_host; backends that
//      want another target in the T0 path can override resolve_weight/repack_weight or call repack_to_host.
//   3. DequantizeArgs carries only src/fmt/out/rows/cols (no scales, tensor_scale or row_bytes), so common
//      CodecOps::dequantize_rows handles self-contained packed formats only and refuses I8/F8_E4M3 (row scales
//      needed; a global F8 tensor_scale cannot be passed either); use dequantize_weight_rows(WeightView) when
//      row/tensor scales or padded row strides are involved — it applies F8/I8 row scales (view.scales +
//      scale-dtype flags) and falls back to the single global view.tensor_scale scalar when scales is null, and
//      repack_to_host preserves that scaling by baking it into the decoded/repacked values. WeightPlan has no
//      tensor_scale field: common resolve_weight copies data/scales/aux only, so a global tensor_scale is not
//      carried in a Native/Decode WeightPlan (device backends such as T4/T6/T7 upload it themselves in their
//      device codecs; T5 currently refuses device-resident F8 global scale rather than dropping it). Its pointer
//      contract says device pointers, while the common implementation is a host scalar reference: arch backends
//      replace quantize_act/dequantize_rows/kv_encode/kv_decode with their device kernels when needed.
//   4. CodecOps kv_encode/kv_decode take one src/dst pointer for both K and V; the common host reference uses the
//      convention "K cells first, then V cells" (2 * cells * n_kv * head_dim floats) and only supports linear
//      caches (cell_stride == 0, no far split). Attention backends own the real KV path.
//   5. resolve_weight/repack_weight/repack_to_host allocate host memory with new[]; release_weight frees it when
//      WeightPlan::backend_tag == kWeightTagRepack and repacked != null. A backend using its own
//      allocation must set its own tag/release_weight. A caller-provided RepackArgs::dst is never freed here.
//   6. OpInfo::capturable is false on the common codec (plan-time host paths + scalar host references); a backend
//      whose replacement device callbacks are capture-safe can set ops.codec.info.capturable = true.
#pragma once

#include "basalt/backend/device.hpp"
#include "basalt/backend/ops.hpp"
#include "basalt/backend/result.hpp"
#include "basalt/backend/stages/quant.hpp"
#include "basalt/backend/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::backend::codec {

// ---- arch profile and support policy ---------------------------------------------------------------------------

/// CUDA generation families targeted by Inferrum (Pascal through Ampere). A future HIP backend maps to Unknown and
/// gets the capability-driven policy.
enum class ArchFamily : uint8_t { Unknown = 0, Pascal, Volta, Turing, Ampere };

const char* arch_family_name(ArchFamily family);

/// Old-GPU capability profile derived from DeviceCaps. Generic capability flags are authoritative where they exist;
/// CUDA CC fills in physical facts old cards always have (dp4a on sm_61/70/72/75/80/86, none on sm_60; no FP8/FP4
/// tensor cores on sm_80/86). `repack_target` is the device form chosen for FormAction::Repack (Q8_0 by default).
struct CodecProfile {
    ArchFamily family = ArchFamily::Unknown;
    bool tensor_f16 = false;
    bool tensor_i8 = false;
    bool tensor_fp8 = false;
    bool tensor_fp4 = false;
    bool dp4a = false;
    /// Explicit KV format policy (default legacy F32/F16/INT8; opt-in formats such as Zha are absent unless
    /// advertised by a backend/model extension). supports_kv() consults this set; parsing a name alone never
    /// enables a format.
    KvFormatCaps kv_formats = KvFormatCaps::legacy();
    QuantFormat repack_target = QuantFormat::Q8_0;
};

CodecProfile profile_from_caps(const DeviceCaps& caps);
inline CodecProfile profile_from_device(const Device& device) { return profile_from_caps(device.caps()); }

/// SupportLevel for (fmt, role) on `profile`. Ordering: Native > Decode > Repack > None.
/// Policy summary for old cards (Pascal through Ampere), aligned exactly with the backend codecs
/// (src/backend/arch/{ampere,turing,volta,pascal}/codec_*.cpp):
///   * F32/F16/BF16: Native for every role except Vision.
///   * Norm: only F32/F16/BF16 -> Native; every quantized format is None (refused, never silently dequantized).
///   * Vision: None on every old-card family (no GPU vision stage in these generic backends; CPU vision only).
///   * Q8_0 and I8 (dense_i8/head_i8 rows): Native on Ampere/Turing and on Volta/sm_61 (dedicated int8 paths);
///     Decode on sm_60 (no dp4a).
///   * Other supported quantized formats (Q4_0/Q4_1/Q5_0/Q5_1/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K, IQ4_NL/IQ4_XS, Q2_0,
///     F8_E4M3, MXFP4): Decode on Ampere/Turing/Volta/Pascal — on-the-fly software decode, never claimed Native.
///   * NVFP4: Decode on Ampere/Turing/Volta (no FP4 tensor cores on sm_80/sm_86); Repack to Q8_0 on Pascal
///     (load-time, explicit allow_repack).
///   * MXFP8: Decode on Ampere/Turing/Volta; Repack to Q8_0 on Pascal (load-time, explicit allow_repack).
///   * NVFP4_PLANES: None on Ampere/Turing (no whole-matrix plane decoder; refused), Repack to Q8_0 on Volta and
///     Pascal (explicit allow_repack).
///   * IQ2_XXS/XS/S, IQ3_XXS/S: Decode on every old-card family (scalar on-the-fly device decoder in
///     src/backend/common/lowbit_decode.hpp); see the legacy Q8_0 repack tier below.
///   * IQ1_S/IQ1_M: Repack to Q8_0 on every old-card family through the exact scalar decoders in reference.cpp
///     (load-time, explicit allow_repack required); never Native or Decode on device.
///   * Unknown family (future/other backends): capability-driven from DeviceCaps flags (F32/F16/BF16 Native,
///     Norm float Native, Vision None, dp4a/tensor flags may promote formats to Native, FP8/FP4 flags may promote
///     the corresponding formats).
///   * None (device backends do not decode/consume them; clear refusal on the T0 path): TQ1_0/TQ2_0, Q1_0,
///     Q8_1/Q8_K (activation-only formats), Q8P (engine-only planes) and tensor-dependent EXL3*/STQ_PAIR1 trellis
///     formats (no scalar decoder; convert the pack).
SupportLevel support_level(const CodecProfile& profile, QuantFormat fmt, TensorRole role);

/// ---- C7 extension: separate decode/repack capabilities and explicit repack target -----------------------------
//
// T0's SupportLevel returns one level per (fmt, role), and T0's FormRequest has no repack target. A format that is
// consumed by on-the-fly software decode (Decode level) is still load-time repackable by the common scalar codec,
// but T0's resolver refuses it when allow_decode=false even if allow_repack=true. These fork-owned helpers expose
// the two fallback capabilities independently without changing any T0 header or the existing CodecOps policy.

/// True when the common scalar reference codec can repack `fmt` (for `role`) to `target`. Requires a
/// non-Norm/non-Vision role, a scalar weight decoder for the source format, a target supported by repack_to_host
/// (Q8_0, F16, BF16, F32), and either a non-None SupportLevel or scalar_repack_fallback_format(fmt) (IQ1/IQ2/IQ3
/// Repack-only load path, also usable from profiles that report SupportLevel::Repack or None).
bool can_repack_to(const CodecProfile& profile, QuantFormat fmt, TensorRole role, QuantFormat target);

/// Chosen repack target for (fmt, role): profile.repack_target when can_repack_to holds, else Unknown.
QuantFormat repack_target_for(const CodecProfile& profile, QuantFormat fmt, TensorRole role);

/// Independent capability view for one (fmt, role):
///   native  - level == Native (backend-native kernel path)
///   decode  - level == Native or Decode (usable with allow_decode; software decode fallback)
///   repack  - load-time scalar repack to repack_target is available: true for Decode/Repack levels, and for the
///             IQ1/IQ2/IQ3 scalar-repack fallback formats even when a profile reports level == None (explicit
///             allow_repack required)
struct FormCapabilities {
    SupportLevel level = SupportLevel::None;
    bool native = false;
    bool decode = false;
    bool repack = false;
    QuantFormat repack_target = QuantFormat::Unknown;
};
FormCapabilities form_capabilities(const CodecProfile& profile, QuantFormat fmt, TensorRole role);

/// Extended form request (fork-owned C7 extension; wraps T0 FormRequest unchanged):
///   repack_target == Unknown uses CodecProfile::repack_target (Q8_0); otherwise the explicit target
///   (Q8_0/F16/BF16/F32) is used when the common codec performs the repack.
struct FormRequestEx {
    FormRequest request;
    QuantFormat repack_target = QuantFormat::Unknown;
};

/// Extended resolver with the separate capabilities above. Policy order:
///   Native -> Alternative Native -> Decode (allow_decode) -> Repack (allow_repack, independent of whether the
///   single SupportLevel is Decode or Repack) -> Refuse. Native/Alternative/Decode delegate to T0 resolve_weight
///   (preserving backend resolve_weight hooks). Repack with the profile-default target calls the device codec's
///   resolve_weight hook when present (all four old-GPU backends upload the repacked Q8_0 device form); an explicit
///   repack_target override (or a device without resolve_weight) uses the common scalar repack_to_host, yielding a
///   host-owned WeightPlan (kWeightTagRepack) that a backend prepare/ensure_weight_device can upload.
Result resolve_weight_ex(Device& device, const FormRequestEx& request, FormChoice& out);

/// Releases a WeightPlan produced by resolve_weight_ex/repack_weight/resolve_weight. Owned common host repack
/// buffers (backend_tag == kWeightTagRepack with repacked != null and kWeightFlagRepacked) are freed directly even
/// on backends whose own release_weight expects device allocations; every other plan (including backend device
/// uploads from resolve_weight/repack_weight) goes through T0 release_weight(device, plan) so the owning backend
/// frees it (T4/T6/T7 high-bit flags are not disturbed by common tags).
void release_weight_ex(Device& device, WeightPlan& plan);

/// KV formats consumed by the old-card attention backends: f32/fp16/int8 on every target by default (the
/// CodecProfile::kv_formats capability set). Opt-in formats (KvFormat::Zha) are refused unless a backend/model
/// explicitly advertises them in that set; name parsing alone never grants support.
/// fp8/nvfp4/k8v4/k8v5 are refused on Pascal through Ampere (no old-card backend implements the k8v5 donor layout
/// yet; use fp16 or int8). INT8 layout matches the scalar reference: int8 codes [cell][n_kv][head_dim] with fp16
/// scales [cell][n_kv][head_dim/64] (one amax/127 scale per 64 values).
bool supports_kv(const CodecProfile& profile, KvFormat fmt);

/// True when the common scalar reference codec has a decoder for `fmt` (fixed-block or whole-matrix layout).
/// Includes the activation-only Q8_1/Q8_K and the IQ1/IQ2/IQ3 families.
bool scalar_decoder_available(QuantFormat fmt);
/// True for a weight format the scalar codec can decode (scalar_decoder_available minus activation-only Q8_1/Q8_K;
/// Q8P has no decoder). Repack/dequantize paths use this instead of accepting activation-only formats as weights.
bool scalar_weight_decoder_available(QuantFormat fmt);
/// True for IQ1_S/IQ1_M: scalar-only formats with no device decoder, reported as
/// SupportLevel::Repack on old-card profiles and load-time repackable through the exact scalar codec when the
/// caller explicitly allows repack (FormRequestEx/resolve_weight_ex or repack_to_host directly).
bool scalar_repack_fallback_format(QuantFormat fmt);

/// Human-readable per-role support matrix for diagnostics (`basalt doctor`, `--gpu-plan --print-forms`).
std::string matrix_string(const CodecProfile& profile);

/// Every QuantFormat value this build knows (for diagnostics/tests).
std::vector<QuantFormat> all_formats();

// ---- WeightView / WeightPlan conventions ----------------------------------------------------------------------

/// Bits 0..1 of WeightView::flags select the element type of `scales` for I8/F8_E4M3 row scales:
///   0 = FP32 (pack dense_i8/head_i8/F8 rows), 1 = BF16 (pack hc_fp8 rows), 2 = FP16.
constexpr uint32_t kWeightFlagScaleShift = 0;
constexpr uint32_t kWeightFlagScaleMask = 0x3u;
constexpr uint32_t kWeightFlagScaleF32 = 0u;
constexpr uint32_t kWeightFlagScaleBF16 = 1u;
constexpr uint32_t kWeightFlagScaleF16 = 2u;
/// Set by the common codec on a load-time repacked plan.
constexpr uint32_t kWeightFlagRepacked = 1u << 8;
inline uint32_t weight_scale_dtype(uint32_t flags) { return (flags >> kWeightFlagScaleShift) & kWeightFlagScaleMask; }

/// WeightPlan::backend_tag values used by the common codec (other tags are backend-private). Kept in the low
/// bits: T4/T6/T7 use high bits 16..19 of backend_tag for device-resident/uploaded/scale flags, so common tags must
/// never set those bits (previously 0x434f000x collided with them; fixed to 1..4).
constexpr uint32_t kWeightTagNone = 0;
constexpr uint32_t kWeightTagNative = 1u;
constexpr uint32_t kWeightTagAlternative = 2u;
constexpr uint32_t kWeightTagDecode = 3u;
constexpr uint32_t kWeightTagRepack = 4u;
inline bool is_common_weight_tag(uint32_t tag) { return tag >= kWeightTagNative && tag <= kWeightTagRepack; }

/// Derives the byte stride between rows for a WeightView (view.row_bytes when set and large enough). Validates that
/// cols matches the format's block geometry where the format has fixed geometry. Returns the row stride in bytes.
Result weight_row_bytes(const WeightView& view, int64_t& out_row_bytes);

/// Bytes needed by repack_to_host for rows x cols in dst_fmt (Q8_0, F16, BF16 or F32).
Result repacked_bytes(QuantFormat dst_fmt, int64_t rows, int64_t cols, uint64_t& out_bytes);

// ---- scalar reference codecs ----------------------------------------------------------------------------------

float fp16_to_f32(uint16_t bits);
uint16_t f32_to_fp16(float v);
float bf16_to_f32(uint16_t bits);
uint16_t f32_to_bf16(float v);

/// E2M1 (NVFP4/MXFP4 code): magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}, bit 3 sign.
float e2m1_to_f32(uint8_t code);
uint8_t f32_to_e2m1_rn(float v);

/// Unsigned E4M3 (NVFP4 block scale): bit 7 ignored/NaN as ggml decodes it, 0x7f and 0x00 -> 0, else
/// 2^(e-7) * (1 + m/8) (subnormal: m * 2^-9). Max finite 448. `f32_to_ue4m3_rn` rounds nearest with ties to even.
float ue4m3_to_f32(uint8_t byte);
uint8_t f32_to_ue4m3_rn(float v);

/// OCP E4M3FN code (F8_E4M3 weights/MXFP8 codes): 0x7f/0xff NaN decode as 0 (ggml convention); max finite 448.
float e4m3_to_f32(uint8_t byte);
uint8_t f32_to_e4m3_rn(float v);

/// Unsigned E8M0 (MXFP4/MXFP8 block scale): 2^(x-127), x=0 -> 2^-127, x=255 NaN decodes as 0 (ggml convention).
float ue8m0_to_f32(uint8_t byte);
/// Ceil-to-power-of-two UE8M0 byte (MXFP8 quantizer rule); non-positive/NaN -> 0.
uint8_t f32_to_ue8m0_ceil(float v);

/// Decodes one fixed-geometry block (quant_block_geometry elements/bytes) into `out[elems]`. External per-tensor
/// scales (NVFP4 tensor_scale, F8/I8 row scales) are NOT applied. Returns Error for Unknown, Q8P, EXL3*/STQ*.
Result dequantize_block(QuantFormat fmt, const uint8_t* block, float* out);

/// Decodes rows [row_begin, row_begin + row_count) of a WeightView into row-major fp32 (`out` holds
/// row_count * cols floats). row_count < 0 means to the end. Applies row/tensor scales per the conventions above.
/// Returns Refused (before touching `out`) when the format has no scalar decoder; Error for malformed views.
Result dequantize_weight_rows(const WeightView& view, float* out, int64_t row_begin = 0, int64_t row_count = -1);

/// ggml-reference block quantizers (host, deterministic; used by repack and tests).
/// quantize_q8_0_row: cols % 32 == 0, output (cols / 32) * 34 bytes.
void quantize_q8_0_row(const float* x, uint8_t* out, int64_t cols);
/// quantize_q8_1_row: cols % 32 == 0, output (cols / 32) * 36 bytes ({fp16 d, fp16 s, int8 qs[32]}).
void quantize_q8_1_row(const float* x, uint8_t* out, int64_t cols);
/// quantize_q8_K_row: cols % 256 == 0, output (cols / 256) * 292 bytes ({f32 d, int8 qs, int16 bsums[16]}).
void quantize_q8_K_row(const float* x, uint8_t* out, int64_t cols);
/// Quantizes one 64-value NVFP4 block (no external tensor scale) using nearest UE4M3/E2M1, matching ggml's
/// quantize_row_nvfp4_ref rule. Output 36 bytes.
void quantize_nvfp4_block_ref(const float* x, uint8_t* block);

/// Load-time repack of `src` to Q8_0/F16/BF16/F32 in host memory. If `dst` is null the buffer is allocated with
/// new[] (`*allocated` receives it; free with free_repacked/delete[]). If `dst` is given, `dst_bytes` must hold the
/// repacked matrix and `*allocated` is null. When `out_plan` is non-null it is filled with the repacked WeightPlan
/// (backend_tag kWeightTagRepack, repacked set only when this function allocated the buffer).
Result repack_to_host(const WeightView& src, QuantFormat dst_fmt, void* dst, uint64_t dst_bytes, void** allocated,
                      uint64_t* out_bytes, WeightPlan* out_plan);
void free_repacked(void* p);

// ---- KV cache scalar reference --------------------------------------------------------------------------------

/// Scalar reference KV cell encode/decode for KvFormat::F32, F16 and INT8.
/// Layout (cell_stride == 0, linear cache):
///   F32:  k/v cells [cell][n_kv][head_dim] float
///   F16:  k/v cells [cell][n_kv][head_dim] fp16 bits
///   INT8: k/v codes [cell][n_kv][head_dim] int8; k_scales/v_scales [cell][n_kv][head_dim/64] fp16 bits
///         (one amax/127 scale per 64 values; head_dim must be a multiple of 64)
/// `src`/`dst` hold cells [cells][n_kv][head_dim] floats each (separate K/V pointers in the pair helpers; the
/// CodecOps callbacks use one buffer with K first then V). Only linear caches (cell_stride == 0, cell0+cells <=
/// capacity when capacity > 0, no far split) are handled; other formats/views return Refused/NotImplemented.
Result kv_encode_pair_host(const KvCacheView& kv, const float* k_src, const float* v_src, int64_t cells);
Result kv_decode_pair_host(const KvCacheView& kv, float* k_dst, float* v_dst, int64_t cells);

// ---- CodecOps implementation -----------------------------------------------------------------------------------

/// Common CodecOps. Host/plan-time callbacks: supports_format, supports_kv, resolve_weight, repack_weight,
/// release_weight. Scalar host-reference callbacks (replace in arch backends with device kernels when needed):
/// quantize_act, dequantize_rows, kv_encode, kv_decode (the latter expects K then V in one buffer).
/// info: available=true, capturable=false (host paths allocate/read host memory), deterministic=true.
CodecOps make_codec_ops();

/// Replaces ops.codec with make_codec_ops().
/// NOTE (T4/T6/T7 canonical paths): the per-arch backends keep their own device-upload CodecOps (src/backend/arch/
/// {ampere,turing,volta,pascal}/codec_*.cpp) on their OpTables as the canonical paths; install_codec() is not called
/// there because the common quantize_act/dequantize_rows/kv_encode/kv_decode callbacks are host scalar references.
/// profile.cpp is kept in lockstep with those codecs (support_matrix exhaustive host test + per-arch host tests), and
/// the scalar reference helpers here (e.g. repack_to_host, dequantize_weight_rows) are used by Volta/Pascal load-time
/// repack. Do not replace a backend's codec table with the host-reference callbacks unless the device kernels are
/// overridden and proven capture-safe.
void install_codec(OpTable& ops);

}  // namespace basalt::backend::codec
