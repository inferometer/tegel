// src/models/qwen4exp/oldgpu_plan.cpp - host-side Qwen4 old-GPU capability/format/memory planner.
#include "basalt/models/qwen4exp/oldgpu_plan.hpp"

#include "basalt/models/qwen4exp/backend_ext.hpp"

#include "basalt/backend/ext.hpp"
#include "basalt/backend/plan.hpp"
#include "basalt/backend/stages/quant.hpp"
#include "models/qwen4exp/oldgpu_history_rule.hpp"
#include "oldgpu/fit.hpp"
#include "oldgpu/row_types.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::oldgpu {
namespace {

using backend::QuantFormat;
using backend::SupportLevel;
using backend::TensorRole;

std::string gib(uint64_t bytes) {
    char buf[48];
    std::snprintf(buf, sizeof buf, "%.2f GiB", static_cast<double>(bytes) / 1073741824.0);
    return std::string(buf);
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

/// Parses "<key> N" from a layout header line ("n_expert 256", "total 17448304640").
bool header_number(const std::string& line, const char* key, uint64_t& out) {
    const size_t at = line.find(key);
    if (at == std::string::npos) return false;
    size_t p = at + std::char_traits<char>::length(key);
    while (p < line.size() && (line[p] == ' ' || line[p] == '\t' || line[p] == ':' || line[p] == '=')) ++p;
    if (p >= line.size() || !std::isdigit(static_cast<unsigned char>(line[p]))) return false;
    uint64_t value = 0;
    while (p < line.size() && std::isdigit(static_cast<unsigned char>(line[p]))) {
        const uint64_t digit = static_cast<uint64_t>(line[p] - '0');
        if (value > (UINT64_MAX - digit) / 10) return false;
        value = value * 10 + digit;
        ++p;
    }
    out = value;
    return true;
}

bool add_refusal(std::vector<std::string>& out, const std::string& msg) {
    if (std::find(out.begin(), out.end(), msg) == out.end()) out.push_back(msg);
    return false;
}

void add_refusal(CardPlan& card, const std::string& msg) { add_refusal(card.refusals, msg); }

std::string format_list(const std::vector<QuantFormat>& formats) {
    std::string out;
    std::set<QuantFormat> seen;
    for (QuantFormat f : formats) {
        if (f == QuantFormat::Unknown || !seen.insert(f).second) continue;
        if (!out.empty()) out += ", ";
        out += backend::quant_format_name(f);
    }
    return out;
}

std::string card_label(const DeviceSurvey& survey) {
    if (survey.device == nullptr) return "unconnected card";
    const backend::DeviceCaps& caps = survey.device->caps();
    std::string label = caps.name.empty() ? std::string("CUDA device") : caps.name;
    label += " [";
    const char* family = survey.device->backend_name();
    label += family != nullptr ? family : "backend";
    label += ", sm_" + std::to_string(caps.cc_major * 10 + caps.cc_minor) + "]";
    return label;
}

void check_format(const DeviceSurvey& survey, QuantFormat fmt, TensorRole role, const char* what, CardPlan& card) {
    if (fmt == QuantFormat::Unknown) return;
    if (survey.device == nullptr) return;  // the missing device is already reported once
    const SupportLevel level = backend::device_support_level(*survey.device, fmt, role);
    if (level == SupportLevel::Native || level == SupportLevel::Decode) return;
    std::string msg = std::string("weight format ") + backend::quant_format_name(fmt) + " for " + what + ": ";
    if (level == SupportLevel::Repack) {
        msg += "only load-time Repack to Q8_0 is available (not wired into the old-GPU Qwen4 loader in v1)";
    } else {
        msg += "unsupported by this backend (SupportLevel none)";
    }
    add_refusal(card, msg);
}

void check_generic_stages(const DeviceSurvey& survey, bool has_experts, CardPlan& card) {
    if (survey.device == nullptr) return;
    const backend::OpTable& ops = survey.device->ops();
    if (ops.api_version != backend::kStageApiVersion) {
        add_refusal(card, "backend OpTable api_version " + std::to_string(ops.api_version) + " differs from the " +
                              std::to_string(backend::kStageApiVersion) + " this build expects");
    }
    const backend::StageMask required =
        backend::stage_bit(backend::StageId::Head) | backend::stage_bit(backend::StageId::Sample) |
        (has_experts ? (backend::stage_bit(backend::StageId::Router) | backend::stage_bit(backend::StageId::Moe) |
                        backend::stage_bit(backend::StageId::CpuExpert))
                     : 0u);
    const backend::StageMask have = backend::available_stages(ops);
    const backend::StageMask missing = required & ~have;
    if (missing != 0) {
        std::string names;
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t bit = uint32_t{1} << i;
            if ((missing & bit) == 0) continue;
            if (!names.empty()) names += ", ";
            names += backend::stage_name(static_cast<backend::StageId>(bit));
        }
        add_refusal(card, "missing generic T0 backend stages: " + names);
    }
    if (!ops.codec.info.available || ops.codec.supports_format == nullptr) {
        add_refusal(card, "backend CodecOps stage unavailable (weight formats cannot be resolved)");
    }
}

}  // namespace

bool ExpertsLayoutSummary::uniform(QuantFormat* gu, QuantFormat* down, uint64_t* blob) const {
    if (n_layers <= 0 || gate_up_fmt.size() != static_cast<size_t>(n_layers) ||
        down_fmt.size() != static_cast<size_t>(n_layers) || blob_bytes.size() != static_cast<size_t>(n_layers))
        return false;
    for (int64_t l = 1; l < n_layers; ++l) {
        if (gate_up_fmt[0] != gate_up_fmt[static_cast<size_t>(l)] ||
            down_fmt[0] != down_fmt[static_cast<size_t>(l)] ||
            blob_bytes[0] != blob_bytes[static_cast<size_t>(l)])
            return false;
    }
    if (gu != nullptr) *gu = gate_up_fmt[0];
    if (down != nullptr) *down = down_fmt[0];
    if (blob != nullptr) *blob = blob_bytes[0];
    return true;
}

uint64_t ExpertsLayoutSummary::expert_count() const {
    if (n_layers <= 0 || n_expert <= 0) return 0;
    return static_cast<uint64_t>(n_layers) * static_cast<uint64_t>(n_expert);
}

bool parse_experts_layout(const std::string& text, ExpertsLayoutSummary& out, std::string& err, int64_t first) {
    out = ExpertsLayoutSummary{};
    err.clear();
    std::istringstream in(text);
    std::string raw;
    bool header = false;
    uint64_t header_total = 0, version = 0, next_offset = 0;
    int64_t expected_layer = first;
    while (std::getline(in, raw)) {
        const std::string line = trim(raw);
        if (line.empty()) continue;
        if (line[0] == '#') {
            if (header_number(line, "experts v", version)) {
                header = true;
                if (version < 5 || version > 8) {
                    err = "experts.layout version " + std::to_string(version) + " is not supported (5 to 8 are)";
                    return false;
                }
                uint64_t n_expert = 0;
                if (!header_number(line, "n_expert", n_expert) || n_expert == 0 || n_expert > 65536) {
                    err = "experts.layout header has no valid n_expert";
                    return false;
                }
                out.n_expert = static_cast<int64_t>(n_expert);
                uint64_t total = 0;
                if (header_number(line, "total", total)) header_total = total;
            }
            continue;
        }
        if (!header) {
            err = "experts.layout has a layer line before the '# experts v5' header";
            return false;
        }
        const auto type_name = [](int64_t type) { return std::string(backend::quant_format_name(backend::quant_format_from_type(static_cast<uint16_t>(type)))); };
        std::istringstream ls(line);
        int64_t layer = 0, gu = 0, down = 0;
        if (version == 8 && line[0] == 'e') {
            err = "experts.layout: the experts of layer " + std::to_string(expected_layer - 1) + " have types of their own, which is not supported";
            return false;
        }
        uint64_t offset = 0, blob = 0;
        if (!(ls >> layer >> gu >> down >> offset >> blob)) {
            err = "experts.layout line is malformed: " + line;
            return false;
        }
        int64_t up = gu;
        if (version >= 7 && !(ls >> up)) {
            err = "experts.layout line lacks the up rows' type: " + line;
            return false;
        }
        std::string extra;
        if (ls >> extra) {
            err = "experts.layout line has extra fields: " + line;
            return false;
        }
        if (layer != expected_layer) {
            err = "experts.layout layer " + std::to_string(layer) + " out of order (expected " +
                  std::to_string(expected_layer) + ")";
            return false;
        }
        if (gu < 0 || gu > 65535 || down < 0 || down > 65535 || up < 0 || up > 65535) {
            err = "experts.layout layer " + std::to_string(layer) + " has an out-of-range ggml type id";
            return false;
        }
        const QuantFormat gu_fmt = backend::quant_format_from_type(static_cast<uint16_t>(gu));
        const QuantFormat d_fmt = backend::quant_format_from_type(static_cast<uint16_t>(down));
        if (gu_fmt == QuantFormat::Unknown || d_fmt == QuantFormat::Unknown) {
            err = "experts.layout layer " + std::to_string(layer) + " uses unknown ggml type ids " +
                  std::to_string(gu) + "/" + std::to_string(down);
            return false;
        }
        if (up != gu) {
            err = "experts.layout: the gate rows of layer " + std::to_string(layer) + " are in " + type_name(gu) + " and its up rows in " + type_name(up) +
                  "; gate and up rows of different types are not supported";
            return false;
        }
        if (offset != next_offset || (blob != 0 && static_cast<uint64_t>(out.n_expert) > (UINT64_MAX - offset) / blob)) {
            err = "experts.layout layer " + std::to_string(layer) + " offset " + std::to_string(offset) + " disagrees with the layers before it (" +
                  std::to_string(next_offset) + ") or its bytes overflow";
            return false;
        }
        out.gate_up_fmt.push_back(gu_fmt);
        out.down_fmt.push_back(d_fmt);
        out.blob_bytes.push_back(blob);
        out.offsets.push_back(offset);
        next_offset = offset + blob * static_cast<uint64_t>(out.n_expert);
        ++expected_layer;
    }
    if (!header || out.gate_up_fmt.empty()) {
        err = "experts.layout has no layer entries";
        return false;
    }
    out.n_layers = expected_layer - first;
    out.total_bytes = next_offset;
    if (header_total != 0 && header_total != out.total_bytes) {
        err = "experts.layout header total " + std::to_string(header_total) + " disagrees with the layer sum " +
              std::to_string(out.total_bytes);
        return false;
    }
    return true;
}

/// A cell's K/V in one layer.
static uint64_t cell_bytes(const backend_ext::Geometry& g, bool int8_kv) {
    return static_cast<uint64_t>(2 * g.n_head_kv * (int8_kv ? g.head_dim + g.head_dim / 64 * 2 : 2 * g.head_dim));
}

RunBytes run_bytes(const backend_ext::Geometry& g, int64_t layers, int64_t context, bool int8_kv, bool copies_state, uint64_t expert_bytes, int64_t resident) {
    constexpr int64_t kPiece = shape::kPieceRows, kChunk = shape::kChunkRows, kExpertsAtOnce = shape::kOwnParts * shape::kStreamBlobs, kPair = 36, kLogitRows = 8;
    const auto u = [](int64_t n) { return static_cast<uint64_t>(std::max<int64_t>(n, 0)); };
    const int64_t rows = std::min(kPiece, context), chunk = std::min(kChunk, context), N = g.n_embd;
    const int64_t qsa = g.qsa_interval > 0 ? layers / g.qsa_interval : 0, gdn = layers - qsa;
    const int64_t pooled = g.idx_block > 0 ? context / g.idx_block + 2 : 0;
    const int64_t selected = std::min(context, g.idx_top_k + g.idx_block - 1);
    RunBytes b;
    const uint64_t state = u(g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size + g.ssm_conv_channels * (g.ssm_d_conv - 1)) * 4;
    b.conversation = u(qsa) * (u(resident > 0 ? std::min(resident, context) : context) * cell_bytes(g, int8_kv) + u((pooled + g.idx_block) * g.idx_key_dim) * 4) + u(gdn) * state * (copies_state ? 2 : 1) +
                     u(context) * (u(g.n_rot) * 4 + 1);   // the rotations' tables, the pages' table
    const uint64_t scratch = std::max({backend_ext::gdn_scratch_bytes(rows, g.ssm_conv_channels, g.ssm_v_heads, g.ssm_state_size),
                                       backend_ext::hc_scratch_bytes(rows, g.hc, N), backend_ext::qsa_select_scratch_bytes(rows, pooled)});
    const int64_t floats = rows * (g.hc * N + 4 * N + 2 * g.hc + g.n_expert) + std::min<int64_t>(rows * g.n_expert_used, 16384) * N +
                           backend_ext::kFewRows * N * (1 + g.n_expert_used) + rows * g.n_head * g.head_dim * 5 +
                           rows * (2 * g.n_head_kv * g.head_dim + (g.idx_q_heads + 1) * g.idx_key_dim + selected) + kLogitRows * g.n_vocab;
    b.buffers = u(floats) * 4 + u(chunk * g.n_expert_used * kPair) + scratch + u(kExpertsAtOnce) * expert_bytes;
    return b;
}

uint64_t host_bytes(const backend_ext::Geometry& g, int64_t context, bool split, uint64_t expert_bytes, bool from_file) {
    const int64_t rows = std::min((split ? shape::kSplitChunkRows : shape::kChunkRows) + shape::kPieceRows, context);
    const int64_t embeddings = g.has_ple ? 2 : 1, pair = 36;   // a row's tokens and n-grams; a (row, expert) pair's tables
    const uint64_t page = 4096, staging = 32 * ((1ull << 20) + page);
    return static_cast<uint64_t>(rows * (4 * (embeddings * g.n_embd + g.n_expert) + g.n_expert_used * pair)) +
           (from_file ? static_cast<uint64_t>(shape::kFileParts * shape::kStreamBlobs) * ((expert_bytes + page - 1) / page * page) + staging : 0);
}

int64_t longest_context(const backend_ext::Geometry& g, int64_t layers, bool int8_kv, bool copies_state, uint64_t expert_bytes, uint64_t room, int64_t resident) {
    return basalt::oldgpu::largest_to_fit(1024, g.context_length > 0 ? g.context_length : int64_t{1} << 20, [&](int64_t context) {
        return run_bytes(g, layers, context, int8_kv, copies_state, expert_bytes, resident).total() <= room;
    });
}

uint64_t history_bytes(const backend_ext::Geometry& g, const PlanOptions& options) {
    return g.qsa_interval > 0 ? static_cast<uint64_t>(g.n_layers / g.qsa_interval * options.context) * cell_bytes(g, options.kv == "int8") : 0;
}

uint64_t history_in_ram(const PackSurvey& pack, const std::vector<DeviceSurvey>& cards, const PlanOptions& options, const HistoryRam& ram, HistoryPlace* place) {
    const backend_ext::Geometry& g = pack.geo;
    const int64_t kept = std::max(options.kv_resident, shape::kHistoryCells);
    if (kept >= options.context || cards.empty() || g.qsa_interval <= 0) return 0;
    const uint64_t all = history_bytes(g, options);
    if (options.kv_resident > 0) return all;   // or the start fails
    if (options.context <= 2 * kept) return 0;
    const int64_t shares = options.split ? static_cast<int64_t>(cards.size()) : 1, layers = g.n_layers / shares;
    const bool int8 = options.kv == "int8";
    const uint64_t blob = pack.largest_expert_bytes();
    const auto kv = [&](int64_t cells) { return static_cast<double>(static_cast<uint64_t>(layers / g.qsa_interval * cells) * cell_bytes(g, int8)); };
    // what plan_oldgpu() counts beside the K/V, so that what it would refuse does not fit here either
    const double run = static_cast<double>(run_bytes(g, layers, options.context, int8, options.copies_state, blob, kept).total()) - kv(kept);
    std::vector<HistoryCard> weighed;
    for (size_t i = 0; i < static_cast<size_t>(shares); ++i) {
        const bool last = i + 1 == static_cast<size_t>(shares);
        HistoryCard c;
        c.room = static_cast<double>(cards[i].free_bytes) - static_cast<double>(options.vram_reserve_bytes + (last ? options.drafter_bytes : 0)) -
                 static_cast<double>(pack.dense_load_bytes()) / static_cast<double>(shares) - run;
        c.kv = kv(options.context), c.kept = kv(kept), c.picked = kv(std::min<int64_t>(options.context, g.idx_top_k + g.idx_block - 1));
        c.experts = static_cast<double>(pack.experts_bytes) / static_cast<double>(shares);
        c.used = c.experts * static_cast<double>(g.n_expert_used) / static_cast<double>(std::max<int64_t>(g.n_expert, 1));
        c.link = cards[i].link_bytes;
        weighed.push_back(c);
    }
    HistoryPlace p = choose_history(weighed, ram, options.context, kept, options.history_moves);
    if (const HistoryCard& c = weighed.front(); !options.split && c.kv > c.room) {
        p.needs_ram = true;
        p.most = longest_context(g, layers, int8, options.copies_state, blob, static_cast<uint64_t>(std::max(0.0, c.room + run)));
    }
    if (place != nullptr) *place = p;
    return p.in_ram ? all : 0;
}

// From the experts that recorded answers used, with places changing hands as the runtime does it: the share of a token's uses
// that go to the file is this power of the file's share of the experts, times what code, which uses the most, gives.
uint64_t file_bytes_per_token(int64_t layers, int64_t n_expert, int64_t n_expert_used, uint64_t expert_bytes, double share) {
    const double uses = static_cast<double>(layers * n_expert_used) * std::pow(share, 1.6) * (n_expert > 256 ? 0.53 : 0.28);
    return static_cast<uint64_t>(uses * static_cast<double>(expert_bytes));
}

uint64_t PackSurvey::gguf_dense_bytes() const {
    const uint64_t host = ple_table_bytes + host_tensor_bytes;
    return gguf_bytes > host ? gguf_bytes - host : 0;
}

uint64_t PackSurvey::dense_load_bytes() const { return dense_bytes + gguf_dense_bytes(); }

uint64_t PackSurvey::largest_expert_bytes() const {
    return experts_layout.blob_bytes.empty() ? expert_blob_bytes : *std::max_element(experts_layout.blob_bytes.begin(), experts_layout.blob_bytes.end());
}

OldGpuPlan plan_oldgpu(const PackSurvey& pack, const std::vector<DeviceSurvey>& cards, const PlanOptions& options) {
    OldGpuPlan plan;
    std::vector<std::string> global_refusals;

    // ---- global request-level gates ---------------------------------------------------------------------------
    if (options.vision_requested) {
        add_refusal(global_refusals,
                    "vision/image input is not implemented in the old-GPU Qwen4 v1 path (text-only; M-RoPE tables, "
                    "vision tower and image embeddings are deferred)");
    }
    if (options.drafter_requested) {
        add_refusal(global_refusals,
                    "MTP/DFlash2/DMTP drafters are not implemented in the old-GPU Qwen4 v1 path (start without a "
                    "drafter; drafter ops are a later phase)");
    }
    if (pack.geo.has_ple && !pack.has_ple_table) {
        add_refusal(global_refusals,
                    "geometry declares PLE layers but the pack has no per_layer_token_embd n-gram table");
    }
    if (cards.empty()) add_refusal(global_refusals, "no target GPU was provided");
    // The experts' types are row_experts' to judge, not the codec's.
    for (size_t l = 0; l < pack.experts_layout.gate_up_fmt.size(); ++l)
        if (const std::string why = basalt::oldgpu::experts_refused(static_cast<int>(pack.experts_layout.gate_up_fmt[l]), static_cast<int>(pack.experts_layout.down_fmt[l]), true); !why.empty())
            add_refusal(global_refusals, "experts: " + why);

    // ---- KV format --------------------------------------------------------------------------------------------
    std::optional<backend::KvFormat> kv_format = backend::kv_format_from_name(options.kv);
    if (!kv_format) {
        add_refusal(global_refusals, "unknown --kv format '" + options.kv + "'");
    } else if (*kv_format != backend::KvFormat::F16 && *kv_format != backend::KvFormat::INT8) {
        add_refusal(global_refusals, "QSA KV format '" + std::string(backend::kv_format_name(*kv_format)) +
                                         "' is not supported by old-GPU Qwen4 v1 (only fp16 and int8 pools are "
                                         "in the extension ABI)");
    }

    // ---- expert / dense memory figures ------------------------------------------------------------------------
    plan.expert_count = pack.expert_count;
    if (plan.expert_count == 0) plan.expert_count = pack.experts_layout.expert_count();
    uint64_t total_expert_bytes = pack.experts_bytes;
    if (total_expert_bytes == 0 && plan.expert_count > 0) {
        uint64_t sum = 0;
        for (uint64_t b : pack.experts_layout.blob_bytes) sum += b * static_cast<uint64_t>(pack.experts_layout.n_expert);
        total_expert_bytes = sum;
    }
    plan.expert_blob_bytes = pack.expert_blob_bytes;
    if (plan.expert_blob_bytes == 0) {
        uint64_t b = 0;
        if (pack.experts_layout.uniform(nullptr, nullptr, &b) && b != 0) plan.expert_blob_bytes = b;
        else if (plan.expert_count > 0) plan.expert_blob_bytes = total_expert_bytes / plan.expert_count;
    }
    if (pack.geo.has_experts() && (plan.expert_count == 0 || plan.expert_blob_bytes == 0 || total_expert_bytes == 0)) {
        add_refusal(global_refusals,
                    "expert pack survey is incomplete (needs expert count, per-expert blob size and section bytes)");
    }
    const uint64_t dense_load = pack.dense_load_bytes();

    // ---- per-card capability, format, stage and memory checks ------------------------------------------------
    uint64_t remaining_experts = plan.expert_count, need_all = 0, have_all = 0;
    plan.cards.reserve(cards.size());
    for (size_t ci = 0; ci < cards.size(); ++ci) {
        const DeviceSurvey& survey = cards[ci];
        CardPlan card;
        card.label = card_label(survey);
        card.dense_required_bytes = options.split ? dense_load / cards.size() : ci == 0 ? dense_load : 0;
        if (ci + 1 == cards.size()) card.dense_required_bytes += options.drafter_bytes;

        if (survey.device == nullptr) {
            add_refusal(card, "no backend::Device attached/opened for this card");
        } else {
            // Extension ops.
            const uint32_t required = backend_ext::required_ops(pack.geo);
            const uint32_t have = backend_ext::implemented_ops(survey.extension);
            const uint32_t missing = required & ~have;
            if (missing != 0) {
                std::string names;
                backend_ext::append_op_names(missing, names);
                if (survey.extension == nullptr) {
                    add_refusal(card, "no qwen4exp backend extension v1 registered on this device; missing Qwen4 ops: " +
                                          names);
                } else {
                    add_refusal(card, "qwen4exp backend extension v1 is missing ops: " + names);
                }
            }
            // Extension linear format contract: the Phase 1 decoder only consumes these formats (the backend
            // codec may advertise more; refuse here instead of failing at the first projection).
            auto check_ext_linear = [&](QuantFormat f, const char* what) {
                if (f == QuantFormat::Unknown || backend_ext::linear_format_supported(f)) return;
                add_refusal(card, std::string("dense weight format ") + backend::quant_format_name(f) + " for " +
                                      what + " is not supported by the Qwen4 extension linear decoder (supported: " +
                                      backend_ext::linear_supported_formats() + ")");
            };
            for (QuantFormat f : pack.dense_formats) check_ext_linear(f, "dense section weights");
            check_ext_linear(pack.hc_fmt, "hyper-connection weights (hc_fmt)");
            for (QuantFormat f : pack.gguf_formats) check_ext_linear(f, "gguf dense projections (gguf_formats)");
            // Generic T0 stages.
            check_generic_stages(survey, pack.geo.has_experts(), card);
            // Weight formats.
            for (QuantFormat f : pack.dense_formats) check_format(survey, f, TensorRole::Dense, "dense section weights", card);
            check_format(survey, pack.hc_fmt, TensorRole::Dense, "hyper-connection weights (hc_fmt)", card);
            check_format(survey, pack.router_fmt, TensorRole::Router, "router gate (router_fmt)", card);
            check_format(survey, pack.norm_fmt, TensorRole::Norm, "RMS/norm weights (norm_fmt)", card);
            check_format(survey, pack.embedding_fmt, TensorRole::Embedding, "token embedding (embedding_fmt)", card);
            check_format(survey, pack.head_fmt, TensorRole::Head, "output head (head_fmt)", card);
            if (pack.has_ple_table) {
                check_format(survey, pack.ple_table_fmt, TensorRole::SideTable, "PLE n-gram table (ple_table_fmt)", card);
            }
            for (QuantFormat f : pack.gguf_formats) {
                check_format(survey, f, TensorRole::Dense, "gguf dense projections (gguf_formats)", card);
            }
            // KV format advertised by the backend codec.
            if (kv_format && (*kv_format == backend::KvFormat::F16 || *kv_format == backend::KvFormat::INT8)) {
                const backend::KvFormatCaps kv_caps = backend::device_kv_format_caps(*survey.device);
                if (!kv_caps.supports(*kv_format)) {
                    add_refusal(card, std::string("backend does not advertise KV format '") +
                                          backend::kv_format_name(*kv_format) + "' (needs fp16 or int8)");
                }
            }
        }

        // Memory budget: dense weights, then expert slots.
        const uint64_t raw = survey.free_bytes != 0 ? survey.free_bytes
                                                     : (survey.device != nullptr ? survey.device->caps().mem_bytes : 0);
        card.vram_budget_bytes =
            raw > options.vram_reserve_bytes ? raw - options.vram_reserve_bytes : 0;
        // the runtime cuts the layers by the cards, not evenly: an even share that is too large refuses nothing
        if (!options.split && survey.device != nullptr && card.dense_required_bytes > card.vram_budget_bytes) {
            add_refusal(card, "dense weights " + gib(card.dense_required_bytes) + " exceed this card's VRAM budget " +
                                  gib(card.vram_budget_bytes) + " after the " + gib(options.vram_reserve_bytes) +
                                  " reserve (dense host offload is not part of v1)");
        }
        uint64_t room = card.vram_budget_bytes > card.dense_required_bytes
                                  ? card.vram_budget_bytes - card.dense_required_bytes
                                  : 0;
        const int64_t layers = options.split ? pack.geo.n_layers / static_cast<int64_t>(cards.size()) : pack.geo.n_layers;
        const uint64_t largest = pack.largest_expert_bytes();
        const int64_t resident = options.history_ram_bytes > 0 ? std::max(options.kv_resident, shape::kHistoryCells) : 0;
        if (options.context > 0) card.run = run_bytes(pack.geo, layers, options.context, options.kv == "int8", options.copies_state, largest, resident);
        need_all += card.dense_required_bytes + card.run.total();
        have_all += card.vram_budget_bytes;
        if (!options.split && survey.device != nullptr && room > 0 && card.run.total() > room) {
            const int64_t fp16 = longest_context(pack.geo, layers, false, options.copies_state, largest, room, resident);
            const int64_t int8 = longest_context(pack.geo, layers, true, options.copies_state, largest, room, resident);
            add_refusal(card, "a context of " + std::to_string(options.context) + " tokens takes " + gib(card.run.total()) + " beside " +
                                  gib(card.dense_required_bytes) + " of weights, and the card has " + gib(card.vram_budget_bytes) +
                                  " after the " + gib(options.vram_reserve_bytes) + " reserve: " +
                                  (int8 == 0 ? std::string("too little for any context")
                                             : "--max-context " + std::to_string(fp16) + " is the most with --kv fp16, " + std::to_string(int8) +
                                                   " with --kv int8, and no expert is on the card then" +
                                                   (resident > 0 ? "" : "; --kv-resident " + std::to_string(shape::kHistoryCells) + " keeps the K/V in RAM")));
        }
        const uint64_t beside = card.run.total() + options.pin_table_bytes;
        room = room > beside ? room - beside : 0;
        uint64_t slots = plan.expert_blob_bytes != 0 ? room / plan.expert_blob_bytes : 0;
        if (slots > remaining_experts) slots = remaining_experts;
        card.expert_slots = slots;
        card.expert_bytes_in_vram = slots * plan.expert_blob_bytes;
        remaining_experts -= slots;

        if (!card.refusals.empty()) plan.supported = false;
        plan.cards.push_back(std::move(card));
    }

    if (options.split && need_all > have_all)
        plan.warning = "a context of " + std::to_string(options.context) + " tokens and the weights take about " + gib(need_all) + ", and the cards have " +
                       gib(have_all) + " together after their reserves: if the start fails, a smaller --max-context" + (options.kv == "int8" ? "" : " or --kv int8") + " takes less";
    plan.expert_slots_vram = plan.expert_count - remaining_experts;
    plan.expert_slots_host = remaining_experts;
    plan.expert_bytes_vram = plan.expert_slots_vram * plan.expert_blob_bytes;
    plan.expert_bytes_host = plan.expert_slots_host * plan.expert_blob_bytes;
    plan.ple_table_bytes_host = pack.ple_table_bytes;
    // no refusal for want of RAM: what it does not hold is read from the file
    plan.expert_slots_ram = remaining_experts;
    if (plan.expert_bytes_host > options.host_ram_bytes && plan.expert_blob_bytes > 0) {
        const uint64_t beside = host_bytes(pack.geo, options.context, options.split, plan.expert_blob_bytes, true);
        plan.expert_slots_ram = options.host_ram_bytes > beside ? (options.host_ram_bytes - beside) / plan.expert_blob_bytes : 0;
    }
    const bool cached = plan.expert_bytes_host <= options.page_cache_bytes;
    if (plan.expert_count > 0 && !cached) {
        const uint64_t in_ram = plan.expert_slots_ram * plan.expert_blob_bytes;
        const double share = static_cast<double>(plan.expert_bytes_host - in_ram) / static_cast<double>(plan.expert_count * plan.expert_blob_bytes);
        plan.file_bytes_per_token = file_bytes_per_token(pack.geo.n_layers, pack.geo.n_expert, pack.geo.n_expert_used, plan.expert_blob_bytes, share);
    }

    if (options.ram_known && !cached && plan.expert_slots_ram == 0 && plan.expert_slots_host > 0)
        plan.warning += (plan.warning.empty() ? "" : "; ") + ("RAM has no room for experts beside the reserve: every prompt or turn longer than " + std::to_string(backend_ext::kFewRows) + " tokens reads " +
                        gib(plan.expert_bytes_host) + " from the SSD, and the start itself still needs RAM. Close other programs, or lower --ram-reserve-mib");

    bool any_card_refusal = false;
    for (const CardPlan& c : plan.cards) any_card_refusal = any_card_refusal || !c.refusals.empty();
    plan.supported = global_refusals.empty() && !any_card_refusal && !plan.cards.empty();
    plan.status = plan.supported ? backend::Status::Ok : backend::Status::Refused;

    // ---- diagnostic text --------------------------------------------------------------------------------------
    std::string first;   // the server's terminal shows a failed start's first line alone
    for (const CardPlan& c : plan.cards)
        if (first.empty() && !c.refusals.empty()) first = "card " + c.label + ": " + c.refusals.front();
    if (first.empty() && !global_refusals.empty()) first = global_refusals.front();
    std::ostringstream out;
    out << "old-GPU Qwen4 plan: " << (plan.supported ? "supported" : "REFUSED: " + first) << "\n";
    out << "  pack: qwen4exp " << pack.geo.n_layers << " layers, n_embd " << pack.geo.n_embd << ", ";
    if (pack.geo.has_experts()) {
        out << pack.geo.n_expert << " experts top-" << pack.geo.n_expert_used << ", ff " << pack.geo.n_ff
            << ", experts " << gib(total_expert_bytes) << " (" << plan.expert_count << " blobs x "
            << plan.expert_blob_bytes << " B";
        const std::string ef = format_list(pack.experts_layout.gate_up_fmt) + " / " +
                               format_list(pack.experts_layout.down_fmt);
        if (!ef.empty() && ef != " / ") out << ", " << ef;
        out << ")";
    } else {
        out << "dense MLP ff " << pack.geo.n_ff;
    }
    out << "\n";
    out << "  weights: dense section " << gib(pack.dense_bytes) << " + gguf dense " << gib(pack.gguf_dense_bytes())
        << " = " << gib(dense_load) << (options.split ? " divided over the cards" : " on the main card") << "; PLE table " << gib(pack.ple_table_bytes)
        << (pack.has_ple_table ? " (host n-gram table)" : " (none)");
    if (pack.has_vision_pack) out << "; vision pack " << gib(pack.vision_bytes) << " (unused by v1)";
    if (pack.has_hc8_section) out << "; hc8 copies " << gib(pack.hc8_bytes) << " (optional)";
    out << "\n";
    out << "  KV format: " << options.kv << "\n";
    for (const CardPlan& card : plan.cards) {
        out << "  card " << card.label << ": VRAM budget " << gib(card.vram_budget_bytes) << " (reserve "
            << gib(options.vram_reserve_bytes) << "), dense " << gib(card.dense_required_bytes) << ", conversation " << gib(card.run.conversation)
            << ", buffers " << gib(card.run.buffers) << ", expert slots "
            << card.expert_slots << " (" << gib(card.expert_bytes_in_vram) << ")" << "\n";
        for (const std::string& r : card.refusals) out << "    - " << r << "\n";
    }
    if (plan.expert_slots_host > 0) {
        const uint64_t from_file = (plan.expert_slots_host - plan.expert_slots_ram) * plan.expert_blob_bytes;
        out << "  experts off the cards: " << gib(plan.expert_bytes_host) << ", " << gib(plan.expert_bytes_host - from_file) << " of them held in RAM";
        if (!options.ram_known) out << " (the free RAM cannot be read)";
        else out << " (room for " << gib(options.host_ram_bytes) << ")";
        if (from_file > 0 && cached) out << "; the other " << gib(from_file) << " are read through the page cache";
        else if (from_file > 0)
            out << "; the other " << gib(from_file) << " come from the SSD for every prompt or turn longer than " << backend_ext::kFewRows << " tokens, again after each " << (options.split ? shape::kSplitChunkRows : shape::kChunkRows)
                << " of them, and about "
                << (plan.file_bytes_per_token + 500000) / 1000000 << " MB for a generated token";
        if (options.history_ram_bytes > 0) out << "; the K/V takes " << gib(options.history_ram_bytes) << " of RAM before them";
        if (options.conversation_ram_bytes > 0) out << "; " << gib(options.conversation_ram_bytes) << " of RAM are set aside for conversations";
        out << "\n";
    }
    for (const std::string& r : global_refusals) out << "  - " << r << "\n";
    plan.reason = out.str();
    return plan;
}

}  // namespace basalt::models::qwen4exp::oldgpu
