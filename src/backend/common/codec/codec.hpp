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
//   * F8_E4M3: data is rows x cols E4M3FN codes; scales/tensor_scale as for I8 (both null: scale 1).
//   * F32/F16/BF16: element stream, no external scale.
//
// QuantFormat enum values and quant_block_geometry live in include/basalt/backend/types.hpp + codec_common.cpp
// (T0 API). This file adds the policy, reference codec and form-resolution implementation (T3).
//
// T0 API gaps documented by T3 (worked around here, no T0 header edits):
//   1. supports_format has no policy argument and returns one SupportLevel per (fmt, role), so a format that could
//      be both software-decoded and load-time repacked can only advertise one level. Pascal reports Repack for
//      NVFP4/NVFP4_PLANES/MXFP8 (explicit policy.allow_repack required; clear refusal otherwise); all other
//      old-card formats report Decode. The T0 resolve_weight order is Native -> Alternative -> Decode -> Repack ->
//      Refuse, so a Decode-level format is not auto-repacked when allow_decode=false.
//   2. FormRequest has no repack target format; the common codec uses CodecProfile::repack_target (Q8_0). Backends
//      that want another target can override resolve_weight/repack_weight or call repack_to_host directly.
//   3. DequantizeArgs carries only src/fmt/out/rows/cols (no scales, tensor_scale or row_bytes), so common
//      CodecOps::dequantize_rows handles self-contained packed formats only and refuses I8/F8_E4M3 (scales needed);
//      use dequantize_weight_rows(WeightView) when row/tensor scales or padded row strides are involved. Its
//      pointer contract says device pointers, while the common implementation is a host scalar reference: arch
//      backends replace quantize_act/dequantize_rows/kv_encode/kv_decode with their device kernels when needed.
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
    QuantFormat repack_target = QuantFormat::Q8_0;
};

CodecProfile profile_from_caps(const DeviceCaps& caps);
inline CodecProfile profile_from_device(const Device& device) { return profile_from_caps(device.caps()); }

/// SupportLevel for (fmt, role) on `profile`. Ordering: Native > Decode > Repack > None.
/// Policy summary for old cards:
///   * F32/F16/BF16: Native for every role (including Norm).
///   * Norm: only F32/F16/BF16; every quantized format is None (refused, never silently dequantized).
///   * Standard GGUF block formats (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K, IQ4_NL/IQ4_XS, Q2_0):
///     Native on Turing/Volta/sm_61; on sm_60 Decode (software fallback); on Ampere only Q8_0 is Native (dedicated
///     sm86 mma.m16n8k32 prompt path), every other GGUF block is Decode (generic software decoder in the Ampere
///     backend; matches src/backend/arch/ampere/codec_ampere.cpp).
///   * I8 (dense_i8/head_i8 rows): Native when int8 tensor cores or dp4a exist, Decode otherwise.
///   * F8_E4M3: Decode on every old card (software E4M3 LUT; no FP8 tensor cores on sm_60..86).
///   * MXFP8: Decode on Ampere/Turing/Volta (software decode), Repack to Q8_0 on Pascal (explicit allow_repack).
///   * MXFP4: Decode on every old card (E2M1/UE8M0 block decode).
///   * NVFP4: Decode on Ampere/Turing/Volta (no FP4 tensor cores on sm_80/sm_86 — software decode only); Pascal
///     Repack to Q8_0 (load-time, explicit allow_repack). NVFP4_PLANES: None on Ampere (not implemented by the
///     Ampere backend), Decode on Turing/Volta, Repack on Pascal.
///   * Vision role: None on Ampere (generic backend has no GPU vision stage; CPU vision only).
///   * Not supported on old cards (None -> clear refusal): IQ1_S/IQ1_M, IQ2_XXS/XXS/XS/S, IQ3_XXS/XXS/S, TQ1_0/TQ2_0,
///     Q1_0, Q8_1/Q8_K (activation-only formats), Q8P (engine-only planes) and tensor-dependent EXL3*/STQ_PAIR1
///     trellis formats (no scalar decoder; convert the pack).
SupportLevel support_level(const CodecProfile& profile, QuantFormat fmt, TensorRole role);

/// KV formats consumed by the old-card attention backends: f32/fp16/int8 on every target.
/// fp8/nvfp4/k8v4/k8v5 are refused on Pascal through Ampere (no old-card backend implements the k8v5 donor layout
/// yet; use fp16 or int8). INT8 layout matches the scalar reference: int8 codes [cell][n_kv][head_dim] with fp16
/// scales [cell][n_kv][head_dim/64] (one amax/127 scale per 64 values).
bool supports_kv(const CodecProfile& profile, KvFormat fmt);

/// True when the scalar reference codec has a decoder for `fmt` (fixed-block or whole-matrix layout).
bool scalar_decoder_available(QuantFormat fmt);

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

/// WeightPlan::backend_tag values used by the common codec (other tags are backend-private).
constexpr uint32_t kWeightTagNone = 0;
constexpr uint32_t kWeightTagNative = 0x434f0001u;
constexpr uint32_t kWeightTagAlternative = 0x434f0002u;
constexpr uint32_t kWeightTagDecode = 0x434f0003u;
constexpr uint32_t kWeightTagRepack = 0x434f0004u;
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
/// NOTE (T4/Ampere): the Ampere backend keeps its own device-upload CodecOps (src/backend/arch/ampere/
/// codec_ampere.cpp) as the canonical Ampere path; install_codec() is not called on its OpTable. The shared policy in
/// profile.cpp is kept in lockstep with that codec (the T4 host test asserts format/role/KV parity). Use the scalar
/// reference helpers here (e.g. repack_to_host) at load time and upload the resulting WeightView through the Ampere
/// resolve_weight/prepare hook rather than replacing the Ampere codec table.
void install_codec(OpTable& ops);

}  // namespace basalt::backend::codec
