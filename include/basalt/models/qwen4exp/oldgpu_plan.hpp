// include/basalt/models/qwen4exp/oldgpu_plan.hpp - host-testable planning/gating survey for Qwen4 on old GPUs.
//
// Qwen4-Exp has its own engine (src/models/qwen4exp/load/*, decode/*, prefill/*) which never goes through the
// generic backend StagePlan.  Before any old-GPU forward path can run, the model must answer two questions from
// pure host data:
//   1. can the per-device old-GPU backends supply every required stage (generic T0 Router/Moe/CpuExpert/Head/Sample
//      plus the Qwen4 model extension ops of include/basalt/models/qwen4exp/backend_ext.hpp) and decode every
//      weight/KV format in the pack?
//   2. how do the pack's bytes divide between VRAM (dense weights first, then expert cache) and host RAM (PLE table
//      page cache + expert spill/RAM tier)?
// This header carries the survey inputs and the planner.  It includes no CUDA or model-runtime headers, so CPU
// tests (tests/models/qwen4exp/oldgpu_plan_test.cpp) and the loader gate in load/engine_run.cpp share one code path.
//
// The planner never invents support: missing ops/formats/stages produce a refused plan with a multi-line reason
// naming each missing item per card.  A plan is `supported` only when every card passes the capability checks and
// the main card's VRAM budget covers its dense load.  The planner being supported is necessary but not sufficient:
// the old-GPU Qwen4 forward loop itself is a later workstream (recorded in the research note), so the loader gate
// still refuses until that loop is wired.
#pragma once

#include "basalt/backend/device.hpp"
#include "basalt/backend/result.hpp"
#include "basalt/backend/types.hpp"
#include "basalt/models/qwen4exp/backend_ext.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::oldgpu {

/// Parsed `experts.layout` section (v5: `# experts v5: layer gu_type d_type offset blob_bytes (n_expert N, total B)`
/// then one `layer gu_type d_type offset blob_bytes` line per layer; types are GGUF type ids).  In v6 an NVFP4 blob ends
/// in its scales; v7 adds the type of the up rows, v8 lines for experts of one layer with types of their own.
struct ExpertsLayoutSummary {
    int64_t n_layers = 0;
    int64_t n_expert = 0;
    uint64_t total_bytes = 0;
    std::vector<backend::QuantFormat> gate_up_fmt;   ///< of a layer's up rows, and of its gate rows unless gate_fmt has them
    std::vector<backend::QuantFormat> gate_fmt;
    std::vector<backend::QuantFormat> down_fmt;
    std::vector<uint64_t> blob_bytes;
    std::vector<uint64_t> offsets;   ///< of each layer in the section, each at the end of the one before

    /// True when every layer has the same expert formats and blob size (the local UD-IQ4_XS pack: IQ4_XS / Q4_K,
    /// 1,703,936 B).
    bool uniform(backend::QuantFormat* gu = nullptr, backend::QuantFormat* down = nullptr,
                 uint64_t* blob = nullptr) const;
    uint64_t expert_count() const;
    backend::QuantFormat gate(size_t layer) const { return gate_fmt.empty() ? gate_up_fmt[layer] : gate_fmt[layer]; }
};

/// Parses experts.layout text.  False with `err` when the header/lines are malformed, layers are not `first`, `first` + 1
/// and so on, types are unknown, the totals disagree, or the experts of one layer differ in type.
bool parse_experts_layout(const std::string& text, ExpertsLayoutSummary& out, std::string& err, int64_t first = 0);

/// Format roles and byte census of a Qwen4 pack needed by the old-GPU planner.  Populated from a `.basalt`
/// pack's meta/sections by the loader gate; synthetic values are used by host tests.
struct PackSurvey {
    backend_ext::Geometry geo;

    // Section bytes (actual `.basalt` section sizes; 0 when a section is absent).
    uint64_t dense_bytes = 0;
    uint64_t gguf_bytes = 0;        ///< includes the PLE table (`gguf` section holds non-expert source tensors)
    uint64_t ple_table_bytes = 0;   ///< per_layer_token_embd.weight bytes inside `gguf` (host-read n-gram table)
    uint64_t host_tensor_bytes = 0; ///< other `gguf` bytes no card loads: the token embedding, tensors `dense` holds converted
    uint64_t experts_bytes = 0;
    uint64_t hc8_bytes = 0;
    uint64_t vision_bytes = 0;

    // Distinct weight forms used by each role.  Empty entries are skipped by the planner.
    std::vector<backend::QuantFormat> dense_formats;   ///< forms in the `dense` section (BF16/F16/F32)
    std::vector<backend::QuantFormat> gguf_formats;    ///< native GGUF forms read from `gguf` for dense projections
    backend::QuantFormat hc_fmt = backend::QuantFormat::Unknown;
    backend::QuantFormat router_fmt = backend::QuantFormat::Unknown;
    backend::QuantFormat norm_fmt = backend::QuantFormat::Unknown;
    backend::QuantFormat embedding_fmt = backend::QuantFormat::Unknown;
    backend::QuantFormat head_fmt = backend::QuantFormat::Unknown;
    backend::QuantFormat ple_table_fmt = backend::QuantFormat::Unknown;

    ExpertsLayoutSummary experts_layout;
    uint64_t expert_count = 0;       ///< n_layers * n_expert (0 for dense)
    uint64_t expert_blob_bytes = 0;  ///< per-expert blob size (uniform pack); 0 => derived from experts_bytes/count

    bool has_ple_table = false;
    bool has_dense_section = true;
    bool has_vision_pack = false;
    bool has_hc8_section = false;

    /// Bytes of active dense weights (dense section + the gguf tensors read in their own form) the cards load.
    uint64_t dense_load_bytes() const;
    uint64_t gguf_dense_bytes() const;
    uint64_t largest_expert_bytes() const;
};

/// One target card's backend view.  `device` is the process-opened backend::Device (backend::cuda::open_cuda_device
/// in the loader gate; fake/fixture devices in host tests).  `extension` is backend::extension_for<Ops>(*device,
/// "qwen4exp", kVersion); null when no backend registered the Qwen4 extension.  `free_bytes` is the card's usable
/// VRAM budget at start (0: fall back to DeviceCaps::mem_bytes).
struct DeviceSurvey {
    backend::Device* device = nullptr;  ///< backend public queries take a non-const Device&
    const backend_ext::Ops* extension = nullptr;
    uint64_t free_bytes = 0;
    double link_bytes = 0;              ///< a second from the host; 0: not known
};


struct PlanOptions {
    /// Requested KV format name (Qwen4 `--kv`); only fp16 and int8 are accepted by the old-GPU QSA v1 path.
    std::string kv = "fp16";
    bool split = false;               ///< the layers are divided over the cards, and the dense weights with them
    bool drafter_requested = false;   ///< MTP/DFlash2/DMTP requested; v1 starts without drafters
    uint64_t vram_reserve_bytes = 512ull << 20;  ///< kept free on every card (desktop/driver/workspace)
    uint64_t pin_table_bytes = 0;     ///< what page-locking the experts takes on every card
    int64_t context = 0;              ///< tokens a conversation may have (0: its memory is not counted)
    int64_t kv_resident = 0;          ///< cells of a layer's K/V on the card, the history in RAM; 0: history_in_ram() decides
    uint64_t history_ram_bytes = 0;   ///< what the K/V takes there
    bool copies_state = false;        ///< the recurrent states lie on the card twice (checkpoints, drafts)
    uint64_t drafter_bytes = 0;       ///< the draft layer's file, all of it on the last card
    bool ram_known = false;
    uint64_t host_ram_bytes = 0;      ///< RAM the experts may take
    uint64_t page_cache_bytes = 0;    ///< experts off the cards up to this are read through the page cache when they are not held
    uint64_t conversation_ram_bytes = 0;  ///< what was set aside before that for a server's conversations
};

/// What the runtime allocates by, for the plan to count the same.
namespace shape {
inline constexpr int64_t kChunkRows = 8192, kSplitChunkRows = 2048;   ///< the most rows of a prompt chunk, on one card and on two
inline constexpr int64_t kPieceRows = 512;    ///< rows the dense stages take at a time
/// The same inside a chunk whose buffers lie in lent expert places, where the stages' own buffers lie too
inline constexpr int64_t kLongPieceRows = 2048;
/// Whether a long prompt's dense products take their rows in 8-bit codes: the 35B-A3B (32 GDN value heads), whose outputs
/// it left where they were (docs/precision/qwen4-35b-a3b.md). Flash-Next keeps 16-bit codes until its own outputs are
/// measured with 8.
inline constexpr bool dense_rows_8bit(int64_t gdn_value_heads) { return gdn_value_heads == 32; }
/// Whether a long prompt's GDN recurrence takes 16 rows at once on RTX cards: the 35B-A3B, for the same reason. Flash-Next
/// keeps a row after the other until its own outputs are measured.
inline constexpr bool gdn_in_chunks(int64_t gdn_value_heads) { return gdn_value_heads == 32; }
/// Whether --prompt-attention fast exists for the model: a long prompt's attention then rounds queries and softmax weights
/// to FP16 once on RTX cards, where it keeps two halves. The 35B-A3B, as a choice with a measured price: against the exact
/// arithmetic it held at 16,000 and 32,000 tokens and not at 60,000. Flash-Next did not hold at 32,000
/// (docs/oldgpu/TECHNIQUES.md) and has no such choice.
inline constexpr bool attention_once_offered(int64_t gdn_value_heads) { return gdn_value_heads == 32; }
/// Whether --prompt-attention accurate-fp16 exists for the model: its prompt attention then sums the second halves'
/// products in FP16 (QsaAttnPlan::half_sums). The 35B-A3B, as a choice. Flash-Next's outputs are not measured with it.
inline constexpr bool attention_half_sums_offered(int64_t gdn_value_heads) { return gdn_value_heads == 32; }
/// Whether --prompt-attention accurate takes those sums where the cards' rates say they are the faster ones
/// (sums_at_half_rate): no model, as none's outputs with them have passed the project's limits against the exact
/// arithmetic; accurate keeps FP32 sums on every card.
inline constexpr bool attention_sums_by_rate(int64_t) { return false; }
/// Whether a card's tensor cores sum in FP32 at half the rate of FP16 sums. `ratios`: the first rate over the second,
/// each pair timed in turn. The cards measured lie near 0.5 (RTX 3070, RTX 2070 SUPER) or near 1 (RTX 3060, RTX A4000);
/// the median decides, so that one disturbed pair does not, and a median that is near neither says no: the form changes
/// bits and must not follow what else the card was doing.
inline bool sums_at_half_rate(std::vector<double> ratios) {
    if (ratios.empty()) return false;
    const auto mid = ratios.begin() + static_cast<std::ptrdiff_t>(ratios.size() / 2);
    std::nth_element(ratios.begin(), mid, ratios.end());
    return *mid >= 0.4 && *mid <= 0.6;
}
/// Whether no FP16 sum of QsaAttnPlan::half_sums can pass FP16's range. `q_weight` and `k_weight`: the largest norm weights
/// of the attention's queries and keys, which are rows of RMS 1 times those weights, so no longer than sqrt(head_dim)
/// times them. A second half is at most 2^-11 of its value: a run of a score sums at most 2^-11 |q| |k| with FP16 keys and
/// 2^-11 * 8 |q| with 64 INT8 codes below 1. A run of a value sums 32 weights of at most 2^-11 times values in range, by
/// its form.
inline bool half_sums_in_range(double q_weight, double k_weight, int64_t head_dim) {
    constexpr double kMost = 65504.0;
    const double q = std::sqrt(static_cast<double>(head_dim)) * q_weight, k = std::sqrt(static_cast<double>(head_dim)) * k_weight;
    return std::isfinite(q) && std::isfinite(k) && q <= kMost && k <= kMost && std::ldexp(q * std::max(k, 8.0), -11) <= 0.5 * kMost;
}
/// Whether a long prompt's hyper-connection products run on the FP16 tensor cores of RTX cards: the 35B-A3B, whose
/// outputs came closer to the reference with them. Flash-Next keeps the integer products until measured.
inline constexpr bool hc_on_cores(int64_t gdn_value_heads) { return gdn_value_heads == 32; }
/// Whether a long prompt's products with BF16 matrices (router, GDN gates, indexer, n-gram embedding) run on those cores
/// too: the 35B-A3B. Flash-Next keeps FP32 until measured.
inline constexpr bool bf16_on_cores(int64_t gdn_value_heads) { return gdn_value_heads == 32; }
inline constexpr int kStreamBlobs = 16;       ///< experts in a part of an upload or read buffer
inline constexpr int kOwnParts = 3;           ///< parts of the upload buffer beside the experts' places
inline constexpr int64_t kHistoryCells = 20480;   ///< of a layer's K/V on the card at least when the history lies in RAM
inline constexpr int kFileParts = 6;          ///< parts of the page-locked buffer for experts read from the file
}  // namespace shape
/// Page-locked bytes of a chunk's row: its embeddings, its routing and its experts' tables.
uint64_t host_row_bytes(int64_t n_embd, int64_t n_expert, int64_t used, bool ngrams);
/// Page-locked bytes the run takes beside the experts: a chunk's tables, and with `from_file` the read buffer.
uint64_t host_bytes(const backend_ext::Geometry& g, int64_t context, uint64_t expert_bytes, bool from_file);

/// Device bytes of a run beside the weights and the experts.
struct RunBytes {
    uint64_t conversation = 0;        ///< the KV cache, its index and the recurrent states: with the context
    uint64_t buffers = 0;             ///< of a chunk
    uint64_t total() const { return conversation + buffers; }
};
/// For `layers` of the model's layers on one card. `expert_bytes`: the largest expert's.
/// `resident`: the cells of a layer's K/V on the card, 0 for all.
RunBytes run_bytes(const backend_ext::Geometry& g, int64_t layers, int64_t context, bool int8_kv, bool copies_state, uint64_t expert_bytes, int64_t resident = 0);
/// The longest context whose run fits `room` bytes, a multiple of 1024 tokens, at most the model's; 0: none does.
int64_t longest_context(const backend_ext::Geometry& g, int64_t layers, bool int8_kv, bool copies_state, uint64_t expert_bytes, uint64_t room, int64_t resident = 0);

/// The bytes of the K/V of `options.context` tokens.
uint64_t history_bytes(const backend_ext::Geometry& g, const PlanOptions& options);

/// The RAM that the K/V takes: all of it where --kv-resident says so, or by itself where a card cannot hold it (calculated with even
/// shares for a split, whose runtime decides by the real ones); 0: it stays in VRAM. `most`: the longest context whose K/V one card holds.
uint64_t history_in_ram(const PackSurvey& pack, const std::vector<DeviceSurvey>& cards, const PlanOptions& options, int64_t& most);

/// Bytes a generated token reads from the SSD, estimated, when `share` of the `expert_bytes` experts of `layers` layers are neither
/// on a card nor in RAM.
uint64_t file_bytes_per_token(int64_t layers, int64_t n_expert, int64_t n_expert_used, uint64_t expert_bytes, double share);

struct CardPlan {
    std::string label;                ///< "NVIDIA GeForce RTX 3070 (sm_86)"
    uint64_t vram_budget_bytes = 0;   ///< memory budget after reserve
    uint64_t dense_required_bytes = 0;///< dense load placed on this card (the main card's, or an even share of a split)
    RunBytes run;
    uint64_t expert_slots = 0;        ///< expert blobs this card's remaining VRAM holds
    uint64_t expert_bytes_in_vram = 0;
    std::vector<std::string> refusals;
};

struct OldGpuPlan {
    bool supported = false;
    backend::Status status = backend::Status::Refused;
    std::string reason;               ///< complete multi-line diagnostic (also valid when supported)
    std::string warning;               ///< for the user, of a start that goes on; empty: none
    std::vector<CardPlan> cards;
    uint64_t expert_count = 0;
    uint64_t expert_blob_bytes = 0;
    uint64_t expert_slots_vram = 0;
    uint64_t expert_slots_host = 0;   ///< off the cards
    uint64_t expert_slots_ram = 0;    ///< of those, held in RAM; the others are read from the file
    uint64_t file_bytes_per_token = 0;///< estimated reads from the SSD for a decoded token
    uint64_t expert_bytes_vram = 0;
    uint64_t expert_bytes_host = 0;
    uint64_t ple_table_bytes_host = 0;
};

/// Plans/validates one Qwen4 pack against one or more target cards.  Pure host function: calls only the backend
/// public queries (codec support levels, KV caps, available generic stages) through each DeviceSurvey::device.
OldGpuPlan plan_oldgpu(const PackSurvey& pack, const std::vector<DeviceSurvey>& cards,
                       const PlanOptions& options = {});

}  // namespace basalt::models::qwen4exp::oldgpu
