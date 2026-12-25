// src/models/qwen4exp/oldgpu_plan.cpp - host-side Qwen4 old-GPU capability/format/memory planner.
#include "basalt/models/qwen4exp/oldgpu_plan.hpp"

#include "basalt/models/qwen4exp/backend_ext.hpp"

#include "basalt/backend/ext.hpp"
#include "basalt/backend/plan.hpp"
#include "basalt/backend/stages/quant.hpp"
#include "oldgpu/row_types.hpp"

#include <algorithm>
#include <cctype>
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

uint64_t PackSurvey::gguf_dense_bytes() const {
    const uint64_t host = ple_table_bytes + host_tensor_bytes;
    return gguf_bytes > host ? gguf_bytes - host : 0;
}

uint64_t PackSurvey::dense_load_bytes() const { return dense_bytes + gguf_dense_bytes(); }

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
    uint64_t remaining_experts = plan.expert_count;
    plan.cards.reserve(cards.size());
    for (size_t ci = 0; ci < cards.size(); ++ci) {
        const DeviceSurvey& survey = cards[ci];
        CardPlan card;
        card.label = card_label(survey);
        card.dense_required_bytes = options.split ? dense_load / cards.size() : ci == 0 ? dense_load : 0;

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
        if (survey.device != nullptr && card.dense_required_bytes > card.vram_budget_bytes) {
            add_refusal(card, "dense weights " + gib(card.dense_required_bytes) + " exceed this card's VRAM budget " +
                                  gib(card.vram_budget_bytes) + " after the " + gib(options.vram_reserve_bytes) +
                                  " reserve (dense host offload is not part of v1)");
        }
        const uint64_t room = card.vram_budget_bytes > card.dense_required_bytes
                                  ? card.vram_budget_bytes - card.dense_required_bytes
                                  : 0;
        uint64_t slots = plan.expert_blob_bytes != 0 ? room / plan.expert_blob_bytes : 0;
        if (slots > remaining_experts) slots = remaining_experts;
        card.expert_slots = slots;
        card.expert_bytes_in_vram = slots * plan.expert_blob_bytes;
        remaining_experts -= slots;

        if (!card.refusals.empty()) plan.supported = false;
        plan.cards.push_back(std::move(card));
    }

    plan.expert_slots_vram = plan.expert_count - remaining_experts;
    plan.expert_slots_host = remaining_experts;
    plan.expert_bytes_vram = plan.expert_slots_vram * plan.expert_blob_bytes;
    plan.expert_bytes_host = plan.expert_slots_host * plan.expert_blob_bytes;
    plan.ple_table_bytes_host = pack.ple_table_bytes;
    // Experts and the PLE n-gram table are both read through the read-only mmap; only the expert spill is a
    // resident working-set requirement here.  PLE rows are touched lazily through the page cache (26.82 GiB on
    // QFN), so counting the whole table as resident would refuse packs that fit comfortably.
    plan.host_bytes_required = plan.expert_bytes_host;
    plan.host_ram_fits = options.host_ram_bytes == 0 || plan.host_bytes_required <= options.host_ram_bytes;
    if (!plan.host_ram_fits) {
        add_refusal(global_refusals,
                    "host RAM requirement " + gib(plan.host_bytes_required) + " (expert spill " +
                        gib(plan.expert_bytes_host) + "; PLE table " + gib(plan.ple_table_bytes_host) +
                        " is lazy mmap/page-cache) exceeds the " + gib(options.host_ram_bytes) +
                        " host RAM budget");
    }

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
            << gib(options.vram_reserve_bytes) << "), dense " << gib(card.dense_required_bytes) << ", expert slots "
            << card.expert_slots << " (" << gib(card.expert_bytes_in_vram) << ")" << "\n";
        for (const std::string& r : card.refusals) out << "    - " << r << "\n";
    }
    out << "  host tier: " << plan.expert_slots_host << " experts spilled " << gib(plan.expert_bytes_host)
        << " (PLE table " << gib(plan.ple_table_bytes_host) << " lazy mmap/page-cache, not counted)";
    if (options.host_ram_bytes > 0) {
        out << " vs " << gib(options.host_ram_bytes) << " host RAM (" << (plan.host_ram_fits ? "fits" : "DOES NOT FIT")
            << ")";
    }
    out << "\n";
    for (const std::string& r : global_refusals) out << "  - " << r << "\n";
    plan.reason = out.str();
    return plan;
}

}  // namespace basalt::models::qwen4exp::oldgpu
