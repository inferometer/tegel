// include/basalt/backend/stages/zha.hpp - opt-in ZHA hierarchical long-context attention extension API.
//
// Fork-owned old-GPU port of the shared ZHA implementation in Basalt-Ada commit c9a6803ac
// (https://github.com/KurrynDev13/Basalt-Ada, MIT License, Copyright (c) 2026 Jesus Gulfo):
// include/basalt/kernels/zha.hpp, src/kernels/cuda/zha.cu and tests/kernels/zha_test.cpp.
// See THIRD_PARTY_LICENSES and docs/oldgpu/ZHA.md for attribution, memory/PCIe formulas and limits.
//
// This is a public backend header: no CUDA headers or CUDA types are included. Pointers named "device" point to
// device memory; the mapped host leaves are device-visible mapped pinned memory allocated by ZhaCache::init. The
// implementation is compiled into basalt_backend_common for every old-GPU profile architecture (sm_60/61/70/72/75/80/86
// in legacy, sm_75/80/86 in modern) with plain scalar/warp CUDA only (no TMA/mbarrier, no tensor-core intrinsics and no
// bf16 intrinsic dependency). Errors are returned through backend::Result; the public API never throws.
//
// ZHA is an approximate, output-changing, explicit opt-in KV/attention mode for dense causal GQA layers with
// head_dim=128:
//   * the first recent=1024 positions are attended exactly;
//   * older positions are grouped into chunks of 64; completed chunks store an FP16 mean K/V summary computed from
//     the native INT8 leaves; each group of 16 far chunks attends the highest-scoring chunk's 64 INT8 rows exactly
//     (from mapped host leaves) and all other chunks as their mean K/V summary with weight ln(64) (reference score
//     plus ln 64);
//   * optional relative bias applies to the recent window only (donor semantics); attention sink and output gate
//     are supported.
// Restrictions (enforced by validate_config/validate_rows/validate_query/validate_positions and ZhaCache): one GPU,
// one session/slot owner, no speculative/verify rows (spec 0), heads 1..8, context 1024..1048576, rows 1..8192 per
// call. Prompts longer than max_rows require caller-side chunking into sequential attend calls of <= kMaxRows rows
// (aligned to the same position run). Safety rules added after round-4 audit:
//   * one CUDA stream per cache: the first rebuild/attend fixes the stream handle; a different stream returns an
//     explicit error (shared staging buffer is single-stream); concurrent same-stream calls are serialized by an
//     internal mutex so one call's four kernels enqueue contiguously;
//   * active CUDA device must match the cache's allocation device in bind/rebuild/attend (release temporarily
//     switches to the allocation device to synchronize and free);
//   * device positions are read back and validated as a contiguous causal run in 0..context-1 before any kernel
//     launch (this synchronizes the stream; CUDA graph capture of ZHA calls is therefore unsupported);
//   * each bound ZhaLayer carries an owner_generation; attend through ZhaCache or ZhaOps refuses foreign, modified,
//     unowned or stale (post-release) layers;
//   * release synchronizes the allocation device before freeing leaves/scratch and reports CUDA errors.
// See docs/oldgpu/ZHA.md.
#pragma once

#include "basalt/backend/ext.hpp"
#include "basalt/backend/result.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace basalt::backend::zha {

// ---- constants and donor-compatible layout/size formulas ---------------------------------------------------------

inline constexpr int kChunk = 64;              ///< chunk size for far summaries and refinement
inline constexpr int kRecent = 1024;           ///< exact recent window
inline constexpr int kRing = kRecent + kChunk; ///< device recent-tail ring rows = 1088
inline constexpr int kMaxRows = 8192;          ///< max rows per attend call (explicit Result error above it)
inline constexpr int kSummaryGroup = 16;       ///< far chunks grouped per summary selection/refinement decision
inline constexpr int kHeadDim = 128;           ///< implicit head width of both native INT8 layouts
inline constexpr int kMaxHeads = 8;            ///< max KV heads
inline constexpr int kMinContext = 1024;       ///< min configured context
inline constexpr int kMaxContext = 1 << 20;    ///< max configured context (1,048,576)
inline constexpr float kSummaryLogWeight = 4.15888308336f;  ///< ln(64), virtual weight of a 64-token chunk summary
inline constexpr uint32_t kExtensionVersion = 1;
inline constexpr char kInklingArch[] = "inkling2";
inline constexpr char kMuseArch[] = "museglimmer";

/// summary_step(heads): bytes reserved per position per summary array (K or V). One completed chunk occupies
/// summary_step(heads) * kChunk bytes; the kernel writes heads*kHeadDim FP16 values (heads*256 bytes) at its start.
/// Formula matches Basalt-Ada: ((heads * 128 * 2 / 64) + 15) & ~15 -> heads=8: 32, heads=2: 16.
constexpr int summary_step(int heads) {
    return ((heads * kHeadDim * 2 / kChunk) + 15) & ~15;
}

/// row_bytes(ink, heads): bytes of one K (or V) token row in each model's native INT8 leaf layout:
///   ink=true  (Inkling):  [head 0: 128 int8 codes, 2 fp16 scales][12 pad] ... = heads*144 bytes;
///   ink=false (Muse):     [all heads: heads*128 int8 codes][heads: 2 fp16 scales (4 bytes/head)][pad to 16]
///                         = round_up(heads*132, 16) bytes.
constexpr int row_bytes(bool ink, int heads) {
    return ink ? heads * 144 : ((heads * 132 + 15) & ~15);
}

/// Device scratch bytes: one shared staging buffer for max_rows + ring rows plus one recent tail ring and int32 tag
/// array per bound layer. Matches Basalt-Ada scratch_bytes().
constexpr uint64_t scratch_bytes(bool ink, int heads, int layers) {
    const uint64_t row = static_cast<uint64_t>(row_bytes(ink, heads));
    const uint64_t staging = 2ull * static_cast<uint64_t>(kMaxRows + kRing) * row;
    const uint64_t per_layer = static_cast<uint64_t>(kRing) * (2ull * row + sizeof(int32_t));
    return staging + static_cast<uint64_t>(layers) * per_layer;
}

/// Host pinned-mapped leaf bytes: 2 (K and V) * layers * context * row_bytes. Allocated for the whole configured
/// context at init; leaves use each model's native layout and are budgeted outside GPU weight/expert memory.
constexpr uint64_t leaf_bytes(bool ink, int heads, int layers, int64_t context) {
    return 2ull * static_cast<uint64_t>(layers) * static_cast<uint64_t>(context) *
           static_cast<uint64_t>(row_bytes(ink, heads));
}

/// Bytes per completed-chunk summary for one array (K or V).
constexpr uint64_t summary_chunk_bytes(int heads) {
    return static_cast<uint64_t>(summary_step(heads)) * kChunk;
}

/// Bytes of one summary array (K or V) for one layer over a full context; the two arrays together use
/// summary_pool_bytes(heads, layers, context) = 2 * summary_step(heads) * context * layers.
constexpr uint64_t summary_array_bytes(int heads, int context) {
    return static_cast<uint64_t>(summary_step(heads)) * static_cast<uint64_t>(context);
}

constexpr uint64_t summary_pool_bytes(int heads, int layers, int64_t context) {
    return 2ull * static_cast<uint64_t>(layers) * static_cast<uint64_t>(summary_step(heads)) *
           static_cast<uint64_t>(context);
}

/// Completed chunks rebuilt/available at `positions` (0 for positions < kChunk).
constexpr int64_t completed_chunks(int64_t positions) {
    return positions >= kChunk ? positions / kChunk : 0;
}

/// Leaf placement for the bind_index-th bound layer (bind order, 0-based):
///   ink=true:  k = base + 2*context*row*bind, v = k + context*row, stride between tokens = row;
///   ink=false: k = base + 2*row*bind,        v = k + row,        stride between tokens = 2*layers*row (all layers'
///              K/V rows interleaved per token).
struct LeafLayout {
    int row = 0;
    int stride = 0;
    int64_t span = 0;
    int64_t k_offset = 0;
    int64_t v_offset = 0;
};

inline LeafLayout leaf_layout(bool ink, int heads, int layers, int64_t context, int bind_index) {
    LeafLayout out;
    out.row = row_bytes(ink, heads);
    out.stride = ink ? out.row : 2 * layers * out.row;
    out.span = ink ? context * static_cast<int64_t>(out.row) : static_cast<int64_t>(out.row);
    out.k_offset = 2 * out.span * static_cast<int64_t>(bind_index);
    out.v_offset = out.k_offset + out.span;
    return out;
}

// ---- capability descriptor --------------------------------------------------------------------------------------

enum class ZhaCap : uint32_t {
    Available = 1u << 0,            ///< runtime probe found mapped host/UVA support
    Implementation = 1u << 1,       ///< implementation compiled into this build
    OptIn = 1u << 2,                ///< explicit opt-in required (never a lossless default)
    Lossy = 1u << 3,                ///< approximate far attention changes outputs
    MappedHostRequired = 1u << 4,   ///< requires cudaHostAllocMapped/UVA mapped pinned host memory
    MappedHostSupported = 1u << 5,  ///< runtime probe confirmed mapped host/UVA support
    SingleGpu = 1u << 6,            ///< one GPU/card only (no split/peer/tensor)
    SingleSession = 1u << 7,        ///< one session only
    SingleSlot = 1u << 8,           ///< one KV owner/slot; bind once per layer
    RequiresSpecZero = 1u << 9,     ///< speculative decoding/verify rows unsupported (--spec 0)
    SupportsRebuild = 1u << 10,     ///< rebuild(positions) after restore recomputes summaries and clears tags
    CallerPromptChunking = 1u << 11,///< rows > max_rows require caller-side chunking (attend rejects >8192)
    SupportsBf16Output = 1u << 12,  ///< optional bf16 output buffer (explicit RNE conversion, no bf16 intrinsic)
    SupportsRelativeBias = 1u << 13,///< recent-window relative bias table support
    SupportsSink = 1u << 14,        ///< attention sink support
    SupportsGate = 1u << 15,        ///< sigmoid output gate support
    Portable = 1u << 16,            ///< runtime probe: mapped host memory + UVA supported on this card, so ZHA can run;
                                    ///< never set by base_caps() and never claimed on unsupported cards/devices
};

constexpr uint32_t zha_cap_bit(ZhaCap c) { return static_cast<uint32_t>(c); }

struct ZhaCaps {
    uint32_t flags = 0;
    int max_rows = kMaxRows;
    int max_heads = kMaxHeads;
    int head_dim = kHeadDim;
    int chunk = kChunk;
    int recent = kRecent;
    int ring = kRing;
    int summary_group = kSummaryGroup;
    int min_context = kMinContext;
    int max_context = kMaxContext;

    constexpr bool has(ZhaCap c) const { return (flags & zha_cap_bit(c)) != 0; }
};

/// Static capability/restriction descriptor for the compiled implementation. Truthfulness: base_caps() only reports
/// compiled implementation/restriction flags; Available, MappedHostSupported and Portable are runtime-only and are
/// set by ZhaOps::caps/ZhaCache::init only after probing cudaDevAttrCanMapHostMemory and
/// cudaDevAttrUnifiedAddressing on the target device (never claimed on an unsupported card or missing device).
inline constexpr ZhaCaps base_caps() {
    ZhaCaps c;
    c.flags = zha_cap_bit(ZhaCap::Implementation) | zha_cap_bit(ZhaCap::OptIn) | zha_cap_bit(ZhaCap::Lossy) |
              zha_cap_bit(ZhaCap::MappedHostRequired) | zha_cap_bit(ZhaCap::SingleGpu) |
              zha_cap_bit(ZhaCap::SingleSession) | zha_cap_bit(ZhaCap::SingleSlot) |
              zha_cap_bit(ZhaCap::RequiresSpecZero) | zha_cap_bit(ZhaCap::SupportsRebuild) |
              zha_cap_bit(ZhaCap::CallerPromptChunking) | zha_cap_bit(ZhaCap::SupportsBf16Output) |
              zha_cap_bit(ZhaCap::SupportsRelativeBias) | zha_cap_bit(ZhaCap::SupportsSink) |
              zha_cap_bit(ZhaCap::SupportsGate);
    return c;
}

// ---- configuration, layer, query and operations ---------------------------------------------------------------

struct ZhaConfig {
    bool ink = false;                 ///< true = Inkling native row layout, false = Muse Glimmer layout
    int heads = 2;                    ///< KV heads, 1..8
    int slots = 1;                    ///< addressable visit-layer slots (>= layers)
    int layers = 1;                   ///< number of bound global layers (leaf owner count)
    int64_t context = 0;              ///< configured positions, 1024..1048576
    uint64_t available = std::numeric_limits<uint64_t>::max();  ///< pinned host budget check (bytes)
};

struct ZhaLayer {
    uint8_t* k = nullptr;             ///< mapped host leaf K base (device-visible address; native layout)
    uint8_t* v = nullptr;             ///< mapped host leaf V base
    uint8_t* ks = nullptr;            ///< device summary K array for this layer (summary_array_bytes)
    uint8_t* vs = nullptr;            ///< device summary V array for this layer
    uint8_t* stage = nullptr;         ///< device shared staging buffer (owned by ZhaCache)
    uint8_t* tail = nullptr;          ///< device recent-tail ring for this layer (owned by ZhaCache)
    int32_t* tags = nullptr;          ///< device ring tags (owned by ZhaCache)
    int row = 0;                      ///< row_bytes(ink, heads)
    int stride = 0;                   ///< leaf byte stride between token rows
    int summary_stride = 0;           ///< summary_step(heads) * kChunk bytes between chunk summaries
    int heads = 0;                    ///< KV heads
    bool ink = false;
    // Ownership metadata appended (source-compatible default; bind populates it). ZhaCache::attend and ZhaOps::attend
    // compare every layer field + generation against an active cache's bound layer record; zero/stale/foreign
    // generations are refused (including layers kept after ZhaCache::release()).
    uint64_t owner_generation = 0;    ///< ZhaCache init generation that bound this layer (0 = unowned)
};

struct ZhaQuery {
    const int32_t* pos = nullptr;     ///< device [rows] positions in 0..context-1, consecutive pos[0]..pos[0]+rows-1
    const float* q = nullptr;         ///< device [rows][heads][128] FP32 queries
    int heads = 0;                    ///< query heads (must be a positive multiple of layer.heads)
    float scale = 1.0f;               ///< applied to QK scores (caller supplies 1/sqrt(128) etc.)
    float* out = nullptr;             ///< device [rows][heads][128] FP32 output (unless bf16 is set)
    const float* rel = nullptr;       ///< optional device [rows][heads][16] recent relative-bias basis
    const float* table = nullptr;     ///< optional device [16][1024] relative-bias table (required when rel set)
    const float* sink = nullptr;      ///< optional device [rows][heads] attention sink logits
    const float* gate = nullptr;      ///< optional device output gate [rows][ld], sigmoid applied per channel
    int64_t ld = 0;                   ///< gate row stride in floats (>= heads*128 when gate is set)
    void* bf16 = nullptr;             ///< optional device [rows][heads][128] uint16 BF16 output; takes precedence
};

class ZhaCache;
struct ZhaOps;

/// Version-1 model extension table (pure POD function pointers, no CUDA types). Register it with a model arch string
/// through the per-arch extension registries (ExtensionEntry{kInklingArch/kMuseArch, kExtensionVersion, ops()}) or
/// call the table functions directly. All calls return Result; none throw.
struct ZhaOps {
    uint32_t abi_version = kExtensionVersion;
    Result (*caps)(int device_index, ZhaCaps* out) = nullptr;  ///< device_index < 0 queries cudaGetDevice
    Result (*init)(ZhaCache* cache, const ZhaConfig& cfg) = nullptr;
    Result (*bind)(ZhaCache* cache, int slot, void* ks, void* vs, int summary_step_bytes,
                   ZhaLayer* out_layer) = nullptr;
    Result (*rebuild)(const ZhaCache* cache, int64_t positions, void* stream) = nullptr;
    Result (*attend)(const ZhaLayer& layer, const ZhaQuery& query, int rows, void* stream) = nullptr;
    Result (*release)(ZhaCache* cache) = nullptr;
};

/// Returns the static version-1 extension table implemented in src/backend/common/zha/zha.cu.
const ZhaOps* ops();

/// Convenience ExtensionEntry builder for model-owned registration tables.
inline ExtensionEntry extension_entry(const char* model_arch, uint32_t version = kExtensionVersion) {
    return ExtensionEntry{model_arch, version, ops()};
}

/// ZHA cache: owns the mapped pinned host leaves, device staging scratch, per-layer tail rings/tags and slot table.
/// Public API mirrors Basalt-Ada's Cache/Layer/Query/attend but returns Result instead of throwing:
///   init(config) -> bind(slot, ks, vs, summary_step(heads), layer) for each global layer -> rebuild after restore
///   -> attend(layer, query, rows, stream) per layer/step. release() (or the destructor) frees allocations; init may
///   be called again after release.
class ZhaCache {
public:
    ZhaCache() noexcept;
    ~ZhaCache();
    ZhaCache(const ZhaCache&) = delete;
    ZhaCache& operator=(const ZhaCache&) = delete;
    ZhaCache(ZhaCache&&) = delete;
    ZhaCache& operator=(ZhaCache&&) = delete;

    Result init(const ZhaConfig& cfg);
    Result bind(int slot, void* ks, void* vs, int summary_step_bytes, ZhaLayer& out_layer);
    Result rebuild(int64_t positions, void* stream) const;
    Result attend(const ZhaLayer& layer, const ZhaQuery& query, int rows, void* stream) const;
    Result release();

    bool initialized() const;
    bool ink() const;
    int heads() const;
    int layers() const;
    int slots() const;
    int bound() const;
    int64_t context() const;
    uint64_t leaf_bytes() const;
    uint64_t scratch_bytes() const;
    /// Cached capability descriptor from init (includes Available/MappedHostSupported/Portable when active; base
    /// capabilities without runtime claims when not initialized/released).
    ZhaCaps capabilities() const;
    uint8_t* leaf_host();
    const uint8_t* leaf_host() const;
    uint8_t* leaf_device();
    const uint8_t* leaf_device() const;
    uint8_t* scratch_device();
    const uint8_t* scratch_device() const;
    const ZhaLayer* slot_layer(int slot) const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// ---- host validation helpers (implemented in src/backend/common/zha/zha_host.cpp) --------------------------------

/// Validates ZhaConfig (context 1024..1048576, heads 1..8, layers>0, slots>=layers, leaf bytes <= available).
Result validate_config(const ZhaConfig& cfg);
/// Validates rows per attend call: 1..kMaxRows, explicit error instead of the donor throw.
Result validate_rows(int rows);
/// Validates bind summary_step (must equal summary_step(heads)) and non-null summary pointers.
Result validate_bind(int heads, const void* ks, const void* vs, int summary_step_bytes);
/// Validates rebuild positions in 0..context.
Result validate_rebuild(int64_t positions, int64_t context);
/// Validates a layer/query pair for one attend call (rows 1..8192, geometry, pointers, query head divisibility,
/// rel/table pairing, gate stride). Does not inspect device memory or ownership metadata.
Result validate_query(const ZhaLayer& layer, const ZhaQuery& query, int rows);
/// Validates host-visible device positions readback: rows 1..8192, every position in 0..context-1 and exactly
/// consecutive pos[r] == pos[0] + r (so staged/refined leaf and summary ranges stay in bounds). attend reads the
/// device positions through this function before launching any kernel.
Result validate_positions(const int32_t* positions, int rows, int64_t context);

}  // namespace basalt::backend::zha
