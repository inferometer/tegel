// include/basalt/backend/types.hpp - backend-agnostic value types at the stage boundary.
//
// Public headers under include/basalt/backend/ never include CUDA headers, model headers, or kernel headers. Device
// memory is represented by plain pointers (the caller owns the allocation and lifetime); streams are opaque handles so a
// future HIP backend can reuse the same contract (D7). All pointers to floats/buffers in stage descriptors are DEVICE
// pointers unless a comment says otherwise.
#pragma once

#include <cstdint>
#include <cstddef>
#include <optional>
#include <string_view>

namespace basalt::backend {

// ---- opaque stream handle -------------------------------------------------------------------------------------

/// A backend-owned execution stream. The handle is opaque to models and plans: CUDA passes `cudaStream_t`, a future
/// HIP backend passes its own stream; `nullptr` is the backend's default stream (or a host-only fake stream in tests).
struct Stream {
    void* handle = nullptr;

    static constexpr Stream from_native(void* native) { return Stream{native}; }
    constexpr void* native() const { return handle; }
    constexpr bool valid() const { return true; }  // a null handle is the default stream
    constexpr bool operator==(const Stream& o) const { return handle == o.handle; }
    constexpr bool operator!=(const Stream& o) const { return handle != o.handle; }
};

/// A pre-planned device scratch region. Backends size it during plan/attach from DeviceCaps; stage calls only borrow it.
struct Scratch {
    void* data = nullptr;
    uint64_t bytes = 0;

    constexpr bool empty() const { return data == nullptr || bytes == 0; }
};

/// Data types of activations, KV cells and packed weight elements at the boundary.
enum class DType : uint8_t { F32 = 0, F16, BF16, I8, U8, E4M3, E2M1 };

/// Nonlinearity of dense/shared expert blocks.
enum class ActivationKind : uint8_t { SwiGLU = 0, GELU, GELUApprox, ReLU2, SiLU, Identity };

/// Where a tensor is used; format support is queried per role (a backend may support Q8_0 for dense projections but
/// decode it for heads, etc.).
enum class TensorRole : uint8_t {
    Dense = 0,        ///< dense projection matrix (attention/FFN projections, router)
    ExpertGateUp,     ///< routed expert gate/up blob (possibly fused)
    ExpertDown,       ///< routed expert down blob
    Router,           ///< router gate matrix
    Head,             ///< output vocabulary projection
    Embedding,        ///< token embedding table
    Norm,             ///< norm weights
    SideTable,        ///< PLE / Engram / per-position side tables
    Vision,           ///< vision tower / projector weights
};

// ---- quantization formats -------------------------------------------------------------------------------------
//
// Numeric values are stable pack/GGUF type ids (include/basalt/artifact/gguf_reader.hpp, src/dense/internal.hpp):
// a QuantFormat can be converted to/from the pack's raw type id without a translation table hidden in a model. Values
// without a GGUF id use the engine-form ids below. Unknown is 0xFFFF so it can never collide with a real pack type.

enum class QuantFormat : uint16_t {
    Unknown = 0xFFFF,

    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
    NVFP4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
    F8_E4M3 = 44,
    NVFP4_PLANES = 45,
    MXFP8 = 46,

    /// Engine-form Q8_0 planes built at load for window GEMM (src/dense/internal.hpp kTypeQ8P = 108).
    Q8P = 108,

    /// EXL3 mul1 experts (pack ids 160 + 2 K for K = 1 .. 8 in half steps).
    EXL3_1 = 162,
    EXL3_1_5 = 163,
    EXL3_2 = 164,
    EXL3_2_5 = 165,
    EXL3_3 = 166,
    EXL3_3_5 = 167,
    EXL3_4 = 168,
    EXL3_5 = 170,
    EXL3_6 = 172,
    EXL3_7 = 174,
    EXL3_8 = 176,

    /// EXL3 n-gram rows (pack ids 180 + K for K = 1 .. 8).
    EXL3R_1 = 181,
    EXL3R_2 = 182,
    EXL3R_3 = 183,
    EXL3R_4 = 184,
    EXL3R_5 = 185,
    EXL3R_6 = 186,
    EXL3R_7 = 187,
    EXL3R_8 = 188,

    /// STQ-Trellis PAIR1 experts (pack ids 192 + (n - 24) / 2, widths 24 .. 64).
    STQ_P1_N24 = 192,
    STQ_P1_N26 = 193,
    STQ_P1_N28 = 194,
    STQ_P1_N30 = 195,
    STQ_P1_N32 = 196,
    STQ_P1_N34 = 197,
    STQ_P1_N36 = 198,
    STQ_P1_N38 = 199,
    STQ_P1_N40 = 200,
    STQ_P1_N42 = 201,
    STQ_P1_N44 = 202,
    STQ_P1_N46 = 203,
    STQ_P1_N48 = 204,
    STQ_P1_N50 = 205,
    STQ_P1_N52 = 206,
    STQ_P1_N54 = 207,
    STQ_P1_N56 = 208,
    STQ_P1_N58 = 209,
    STQ_P1_N60 = 210,
    STQ_P1_N62 = 211,
    STQ_P1_N64 = 212,
};

/// The GGUF/pack id of a format (0xFFFF for Unknown).
constexpr uint16_t quant_format_type(QuantFormat fmt) { return static_cast<uint16_t>(fmt); }

/// The format for a raw pack type id; `Unknown` when this build has no enum entry for it.
QuantFormat quant_format_from_type(uint16_t pack_type);
/// Stable human-readable name (matches the GGUF reader's spelling where it exists; "Unknown" for unknown ids).
const char* quant_format_name(QuantFormat fmt);
/// True for a concrete format (not Unknown).
constexpr bool quant_format_known(QuantFormat fmt) { return fmt != QuantFormat::Unknown; }
/// True when the format stores quantized weights (anything other than F32/F16/BF16/I8/F8_E4M3 raw).
bool quant_format_is_quantized(QuantFormat fmt);
/// True for the ggml K-quant family (Q2_K .. Q6_K, Q8_K).
bool quant_format_is_k_quant(QuantFormat fmt);
/// True for EXL3 / EXL3R / STQ-Trellis formats whose block geometry is tensor-dependent.
bool quant_format_is_exl3_family(QuantFormat fmt);
bool quant_format_is_stq_family(QuantFormat fmt);

/// Fixed elements/bytes per block for formats with a fixed block geometry (mirrors gguf_reader block_geometry).
/// Returns false for Unknown, engine-only layouts (Q8P) and tensor-dependent EXL3/STQ blobs; `elems`/`bytes` unchanged.
bool quant_block_geometry(QuantFormat fmt, int& elems, int& bytes);

// ---- KV cache formats -----------------------------------------------------------------------------------------

/// KV cache storage formats accepted by `--kv` across models; a backend advertises which it consumes via
/// CodecOps::supports_kv. Names match model::KvFormat strings ("fp16", "int8", ...). Zha (ZHA long-context
/// layout) is opt-in: generic old-GPU profiles/codecs never advertise it and must explicitly add it through
/// KvFormatCaps / CodecProfile::kv_formats plus a backend implementation; parsing its name alone never enables it.
enum class KvFormat : uint8_t { F32 = 0, F16, FP8, INT8, NVFP4, K8V4, K8V5, Zha };

/// One-hot bit for a KV format (KvFormat::F32 bit 0 .. KvFormat::Zha bit 7).
constexpr uint32_t kv_format_bit(KvFormat fmt) { return uint32_t{1} << static_cast<uint8_t>(fmt); }

/// True for formats that require explicit opt-in advertisement (currently Zha): generic baseline profiles refuse
/// them, and only a model/backend that explicitly advertises the bit may accept them.
constexpr bool kv_format_is_opt_in(KvFormat fmt) { return fmt == KvFormat::Zha; }

/// Explicit set of KV formats supported by a model/backend. Default-constructed caps support nothing (default
/// refusal). `legacy()` is the old-GPU baseline F32/F16/INT8 set and deliberately omits opt-in formats such as Zha.
/// Parsing a name (`kv_format_from_name`) does not grant support; validate against a KvFormatCaps.
struct KvFormatCaps {
    uint32_t supported = 0;

    constexpr bool supports(KvFormat fmt) const { return (supported & kv_format_bit(fmt)) != 0; }
    constexpr bool any() const { return supported != 0; }
    constexpr void advertise(KvFormat fmt) { supported |= kv_format_bit(fmt); }
    constexpr void withdraw(KvFormat fmt) { supported &= ~kv_format_bit(fmt); }

    static constexpr KvFormatCaps none() { return {}; }
    static constexpr KvFormatCaps legacy() {
        KvFormatCaps c;
        c.supported = kv_format_bit(KvFormat::F32) | kv_format_bit(KvFormat::F16) | kv_format_bit(KvFormat::INT8);
        return c;
    }
    static constexpr KvFormatCaps all() {
        KvFormatCaps c;
        c.supported = (uint32_t{1} << (static_cast<uint8_t>(KvFormat::Zha) + 1)) - 1u;
        return c;
    }
};

const char* kv_format_name(KvFormat fmt);
std::optional<KvFormat> kv_format_from_name(std::string_view name);

/// Parses a KV name and requires that `caps` explicitly advertises it. Unknown names and known-but-unadvertised
/// formats (including Zha under any legacy/default caps) return nullopt.
inline std::optional<KvFormat> kv_format_from_name_advertised(std::string_view name, const KvFormatCaps& caps) {
    const std::optional<KvFormat> fmt = kv_format_from_name(name);
    if (!fmt || !caps.supports(*fmt)) return std::nullopt;
    return fmt;
}

// ---- weights --------------------------------------------------------------------------------------------------

/// Read-only description of a source weight tensor/expert blob (from a pack or host memory), before backend form
/// resolution. `rows` x `cols` is the logical matrix shape; `data` points at the pack's block-layout bytes of type
/// `fmt`, `scales`/`aux` at format-specific planes. All pointers are host-accessible for pack weights; a backend may
/// resolve them to device views or repacked memory in WeightPlan.
struct WeightView {
    const void* data = nullptr;
    const void* scales = nullptr;       ///< format-specific scales (fp32/bf16/fp8/ue4m3/plane)
    const void* aux = nullptr;          ///< optional row scales, per-expert type table, tensor_scale
    QuantFormat fmt = QuantFormat::Unknown;
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t row_bytes = 0;              ///< byte stride between rows (0: derived from fmt/cols)
    const float* tensor_scale = nullptr;///< NVFP4/F8E4M3 weight_scale_2 when separate from scales
    int64_t bytes = 0;                  ///< total source bytes for this view (0: unspecified)
    uint32_t flags = 0;
};

/// What a backend resolved a WeightView to at plan/prepare time. `repacked` is owned by the backend/plan and freed
/// through CodecOps::release_weight (if provided) when the plan is torn down.
struct WeightPlan {
    QuantFormat source_fmt = QuantFormat::Unknown;
    QuantFormat device_fmt = QuantFormat::Unknown;
    const void* data = nullptr;
    const void* scales = nullptr;
    const void* aux = nullptr;
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t row_bytes = 0;
    uint32_t backend_tag = 0;           ///< private to the backend (kernel variant / packed handle id)
    void* repacked = nullptr;           ///< backend-owned load-time repacked buffer (optional)
    uint64_t repacked_bytes = 0;
    uint32_t flags = 0;
};

// ---- attention / KV views -------------------------------------------------------------------------------------

/// Rotary embedding description: rotate `rot_dim` leading head dims, pairs (i, i + rot_dim/2), theta^(-2i/rot_dim),
/// optionally scaled (linear / YaRN-style). Backends derive frequency tables at prepare time; no host table is carried.
struct RopeDesc {
    enum class Scaling : uint8_t { None = 0, Linear, YaRN, Dynamic };
    int rot_dim = 0;
    float theta = 0.0f;
    Scaling scaling = Scaling::None;
    float scale = 1.0f;                 ///< linear/dynamic position scale (logical_pos / scale)
    float factor = 1.0f;                ///< yarn extension factor
    float mscale = 1.0f;                ///< yaRN magnitude correction
    float beta_fast = 32.0f;
    float beta_slow = 1.0f;
    int original_context = 0;
};

/// A view of one attention layer's KV cache. `k`/`v` point at cell storage (layout defined by `format` and the
/// backend's head stride); `cell_stride` is the byte stride between cells in the buffers (0: packed `n_kv * head_dim`
/// codes per cell). `cell0` is the first cell for the rows, or `cell0_dev` a device pointer to it for captured windows.
/// `far` optionally splits the cache: cells from `from` on live in the second pair of buffers (streamed KV).
struct KvCacheView {
    struct Far {
        int64_t from = INT64_MAX;
        void* k = nullptr;
        void* v = nullptr;
        void* k_scales = nullptr;
        void* v_scales = nullptr;
    };

    KvFormat format = KvFormat::F16;
    void* k = nullptr;
    void* v = nullptr;
    void* k_scales = nullptr;
    void* v_scales = nullptr;
    int64_t capacity = 0;               ///< cells in the ring (0: unbounded/linear)
    int64_t cell_stride = 0;            ///< bytes between consecutive cells (0: default packed layout)
    int64_t cell0 = 0;                  ///< first cell index for row 0
    const int32_t* cell0_dev = nullptr; ///< device-resident cell0 for captured graphs (optional)
    int n_kv = 0;
    int head_dim = 0;
    Far far;
};

}  // namespace basalt::backend
