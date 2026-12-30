// src/models/hy4flash/oldgpu/model.cpp - see model.hpp.
#include "models/hy4flash/oldgpu/model.hpp"

#include "backend/common/cpu_expert_run.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/layer_cut.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/system.hpp"
#include "models/hy4flash/engram.hpp"
#include "models/hy4flash/meta.hpp"
#include "models/hy4flash/oldgpu/kernels.hpp"
#include "oldgpu/card_rates.hpp"
#include "oldgpu/cells.hpp"
#include "oldgpu/expert_ranking.hpp"
#include "oldgpu/lay.hpp"
#include "oldgpu/token_rows.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <numeric>
#include <thread>
#include <utility>

namespace basalt::models::hy4flash::oldgpu {

namespace {

constexpr int64_t kContext = 32768;   // without --max-context
constexpr int kLeastChunk = 512;      // a card too small for this many rows of a prompt at a time is refused
constexpr int kBf16 = 30;             // the type id of BF16 weights
constexpr int kReserveMib = 512;      // the room the expert tier never grows into; NemoChonk's figure, not measured for this model
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

std::string gib(uint64_t b) {
    char t[32];
    std::snprintf(t, sizeof t, "%.2f GiB", static_cast<double>(b) / kGiB);
    return t;
}

/// `why` stays empty when the card holds the stage for this context, and the helper, if there is one, a layer's experts.
bool fits(const Stage::Setup& s, std::string& why, std::string& err) {
    Stage::Need need;
    if (!Stage::need(s, need, err)) return false;
    const auto room = [&](int device, uint64_t& free) {
        const core::OnDevice on(device);
        size_t f = 0, all = 0;
        const cudaError_t e = core::gpu_mem_info(&f, &all);
        free = f;
        if (e != cudaSuccess) err = std::string("free memory: ") + cudaGetErrorString(e);
        return e == cudaSuccess;
    };
    uint64_t main = 0, helper = 0;
    if (!room(s.device, main) || (s.helper >= 0 && !room(s.helper, helper))) return false;
    uint64_t experts = 0;
    for (const ExpertLayer& l : s.pack->experts) experts = std::max(experts, static_cast<uint64_t>(s.pack->geo.n_expert) * l.blob_bytes);
    if (need.main + s.keep_free > main)
        why = "layers " + std::to_string(s.first) + " to " + std::to_string(s.last - 1) + " take " + gib(need.main + s.keep_free) + " on card " + std::to_string(s.device) +
              " with a context of " + std::to_string(s.context) + " and " + std::to_string(s.chunk) + " rows of a prompt at a time, and " + gib(main) + " are free";
    else if (s.helper >= 0 && need.helper + s.keep_free + experts > helper)
        why = "the helper has room for less than a layer's experts, " + gib(helper) + " free";
    return true;
}

/// The routers and the indexer's head weights that are stored as FP32 and hold BF16 values only. Every value is read, once a start.
std::set<std::string> exact_matrices(const Pack& pack, const uint8_t* file) {
    std::set<std::string> exact;
    for (int l = 0; l < pack.geo.n_layers; ++l)
        for (const char* name : {"ffn_gate_inp.weight", "indexer.proj.weight"}) {
            const TensorRef* t = pack.find(l, name);
            if (t != nullptr && t->type == 0 && basalt::oldgpu::exact_bf16(reinterpret_cast<const float*>(file + t->offset), t->bytes / 4))
                exact.insert("blk." + std::to_string(l) + "." + name);
        }
    return exact;
}

/// The weights a prompt's row meets in layer `l`, by their type. The products per head and the router, whose kernels are their
/// own, count as BF16 matrices. `experts`: with the routed ones a row takes.
std::map<int, double> layer_weights(const Pack& p, int l, bool experts) {
    const Geometry& g = p.geo;
    const std::string b = "blk." + std::to_string(l) + ".";
    std::map<int, double> n;
    for (const auto& [name, t] : p.tensors) {
        if (name.rfind(b, 0) != 0 || t.shape.size() < 2 || (name.compare(b.size(), 5, "attn_") != 0 && name.compare(b.size(), 4, "ffn_") != 0)) continue;
        n[t.type == 0 ? kBf16 : t.type] += std::accumulate(t.shape.begin(), t.shape.end(), 1.0, [](double a, uint64_t d) { return a * static_cast<double>(d); });
    }
    if (const ExpertLayer& e = p.experts[static_cast<size_t>(l)]; experts && e.present) {
        const double matrix = static_cast<double>(g.n_used) * g.n_latent * g.n_ff_exp;
        n[e.gu_type] += 2.0 * matrix, n[e.d_type] += matrix;
    }
    return n;
}

/// What a card does with a long prompt, timed at the start (oldgpu/card_rates.hpp).
struct Pace {
    double link = 0.0;                    ///< bytes a second from the host
    std::map<int, double> product;        ///< weights times rows a second, by the weights' type
    double window = 0.0, sparse = 0.0;    ///< rows a second through a window layer's and a sparse layer's attention
    bool known = false;                   ///< every rate
};
Pace pace_of(const Pack& p, const uint8_t* file, int device, bool half_cores) {
    const Geometry& g = p.geo;
    const core::OnDevice on(device);
    Pace r;
    r.link = basalt::oldgpu::link_rate(nullptr);
    double warm = basalt::oldgpu::kClockWait;   // once
    const auto time = [&](int type, uint64_t offset, int n_out, int n_in) {
        double& rate = r.product[type];
        if (rate == 0.0) rate = basalt::oldgpu::product_rate(nullptr, type, file + offset, n_out, n_in, true, half_cores, std::exchange(warm, 0.0));
    };
    for (int l = 0; l < g.n_layers; ++l) {
        for (const char* name : {"attn_output.weight", "attn_gate.weight", "attn_q_b.weight", "attn_q_a.weight"})
            if (const TensorRef* t = p.find(l, name); t != nullptr && t->shape.size() == 2) time(t->type, t->offset, static_cast<int>(t->shape[1]), static_cast<int>(t->shape[0]));
        if (const ExpertLayer& e = p.experts[static_cast<size_t>(l)]; e.present) time(e.gu_type, p.experts_range.offset + e.offset, g.n_ff_exp, g.n_latent);   // an expert begins with its gate matrix
    }
    for (const ExpertLayer& e : p.experts)   // a type that only down matrices have
        if (e.present && r.product.count(e.d_type) == 0) r.product[e.d_type] = r.product[e.gu_type];
    for (int l = 0; l < g.n_layers; ++l) {
        const bool window = g.swa[static_cast<size_t>(l)];
        double& rate = window ? r.window : r.sparse;
        if (rate > 0.0) continue;
        basalt::oldgpu::mla::Shape s;
        s.heads = g.heads[static_cast<size_t>(l)], s.plain = g.qk_dim - g.rope_dim, s.rot = g.rope_dim, s.rank = g.kv_lora, s.eps = g.rms_eps;
        rate = basalt::oldgpu::attention_rate(nullptr, s, window ? g.window : Stage::sparse_cells(g), Stage::kAttend, half_cores);
    }
    r.known = r.link > 0.0 && r.window > 0.0 && r.sparse > 0.0 && std::all_of(r.product.begin(), r.product.end(), [](const auto& t) { return t.second > 0.0; });
    return r;
}

/// Seconds a card of pace `on` computes for a prompt's row in layer `l`, with or without the routed experts.
/// kBeside: with the norms, the streams, the indexer, the experts' gathering and their smaller launches. A trace had 120 and 172 ms a
/// layer and 4,096 rows on an RTX 3070 and an RTX 2070 SUPER, 1.44 and 1.46 times what the rates alone give.
constexpr double kBeside = 1.45;
double row_seconds(const Pack& p, int l, const Pace& on, bool experts) {
    double row = 1.0 / (p.geo.swa[static_cast<size_t>(l)] ? on.window : on.sparse);
    for (const auto& [type, n] : layer_weights(p, l, experts))
        if (const auto rate = on.product.find(type); rate != on.product.end()) row += n / rate->second;
    return kBeside * row;
}

/// Parts of the upload ring for a long chunk on a card with the layers [first, last): what its link brings while a layer computes
/// beside its experts, at most a layer's experts. A shorter ring is full before that, and the experts' products then wait.
int ring_parts(const Pack& p, int first, int last, const Pace& on, int chunk) {
    double seconds = 0.0, part = 0.0;
    int layers = 0;
    for (int l = first; l < last; ++l)
        if (const ExpertLayer& e = p.experts[static_cast<size_t>(l)]; e.present) {
            seconds += chunk * row_seconds(p, l, on, false), part += static_cast<double>(core::ExpertCard::kPartExperts * e.blob_bytes);
            ++layers;
        }
    if (!on.known || layers == 0) return RoutedExperts::kRing;
    const int all = (p.geo.n_expert + core::ExpertCard::kPartExperts - 1) / core::ExpertCard::kPartExperts;
    return std::clamp(static_cast<int>(std::ceil(on.link * seconds / part)), std::min(RoutedExperts::kRing, all), all);
}

/// A split's layers for core::layer_cut(): bytes, and as `work` the seconds a chunk takes on a card of pace `on`.
std::vector<core::CutLayer> cut_layers(const Pack& p, const Stage::Setup& s, const Pace& on) {
    const Geometry& g = p.geo;
    std::vector<core::CutLayer> layers(static_cast<size_t>(g.n_layers));
    for (const auto& [name, t] : p.tensors)
        if (const int l = name.rfind("blk.", 0) == 0 ? std::atoi(name.c_str() + 4) : -1; l >= 0 && l < g.n_layers) layers[static_cast<size_t>(l)].dense += static_cast<double>(t.bytes);
    for (int l = 0; l < g.n_layers; ++l) {
        core::CutLayer& c = layers[static_cast<size_t>(l)];
        if (!g.swa[static_cast<size_t>(l)]) c.grows = static_cast<double>(Stage::sparse_kv_bytes(g, s.fp8_kv, s.context));
        if (const ExpertLayer& e = p.experts[static_cast<size_t>(l)]; e.present) c.experts = static_cast<double>(e.blob_bytes) * g.n_expert;
        c.work = s.chunk * row_seconds(p, l, on, true);
    }
    return layers;
}

/// Where the slower card takes the least time for a prompt's chunk, by what each does in a second, and what each takes there.
/// `even`: the cut by free memory or, `given`, by --gpu-share, which stays; without times where a rate is not known or a count fails.
core::LayerCut quickest_cut(const Stage::Setup& all, int even, bool given, const std::vector<model::GpuCards::Card>& cards, const std::vector<Pace>& paces) {
    const core::LayerCut plain{even, 0.0, 0.0, 0.0, 0.0, 0, 0.0, {}, {}};
    const Pack& p = *all.pack;
    const Geometry& g = p.geo;
    const Pace &here = paces[0], &there = paces[1];
    if (!here.known || !there.known) return plain;
    const std::vector<core::CutLayer> layers = cut_layers(p, all, here), beyond = cut_layers(p, all, there);
    const auto total = [](const std::vector<core::CutLayer>& v) { return std::accumulate(v.begin(), v.end(), 0.0, [](double t, const core::CutLayer& l) { return t + l.work; }); };
    // a card's room for its layers: without its buffers, the long chunk's among them, which lie in experts' places
    core::CutCard card[2];
    for (int i = 0; i < 2; ++i) {
        Stage::Setup s = all;
        (i == 0 ? s.last : s.first) = even;
        s.device = cards[static_cast<size_t>(i)].device, s.lends = s.chunk > Stage::kPiece, s.long_ring = ring_parts(p, s.first, s.last, paces[static_cast<size_t>(i)], s.chunk);
        Stage::Need need;
        std::string none;
        if (!Stage::need(s, need, none)) return plain;
        double beside = static_cast<double>(need.main - need.lent) + static_cast<double>(need.later) + static_cast<double>(s.keep_free);
        for (int l = s.first; l < s.last; ++l) beside -= layers[static_cast<size_t>(l)].dense + layers[static_cast<size_t>(l)].grows;
        card[i].room = static_cast<double>(cards[static_cast<size_t>(i)].free) - beside, card[i].lent = card[i].keeps = static_cast<double>(need.lent);
        card[i].speed = i == 0 ? 1.0 : total(layers) / total(beyond), card[i].link = i == 0 ? here.link : there.link;
    }
    const core::LayerCut c = core::layer_cut(layers, card[0], card[1], given ? even : g.n_dense + 1, given ? even + 1 : g.n_layers, core::kCutNear);
    std::string rates;
    for (const auto& [type, rate] : here.product) {
        char t[64];
        std::snprintf(t, sizeof t, "%s%.1f and %.1f (type %d)", rates.empty() ? "" : ", ", 1e-12 * rate, 1e-12 * there.product.at(type), type);
        rates += t;
    }
    basalt::log::info("basalt hy4flash", "the cards' products run at %s T weights a second, their attention at %.0f and %.0f thousand rows, their links at %.2f and %.2f GB/s",
                      rates.c_str(), 1e-3 * here.window, 1e-3 * there.window, 1e-9 * here.link, 1e-9 * there.link);
    basalt::log::info("basalt hy4flash", "with layers below %d on card %d, %d prompt rows take %.0f and %.0f ms there, their experts arrive in %.0f and %.0f ms (--gpu-share A,B sets the cut)", c.first,
                      cards[0].device, all.chunk, 1e3 * c.here.computing, 1e3 * c.there.computing, 1e3 * c.here.uploading, 1e3 * c.there.uploading);
    return c;
}

}  // namespace

model::Result Model::plan(const model::LoadRequest& req, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    const auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "hy4flash: " + e}; };
    if (req.paths.empty()) return fail("no model path");
    if (req.sessions > 1) return {model::Status::Refused, "hy4flash: one slot only on this card"};
    if (req.vision) return {model::Status::NotImplemented, "hy4flash: this card's runtime reads no images yet"};
    if (!req.kv.empty() && req.kv != "fp16" && req.kv != "fp8") return {model::Status::Refused, "hy4flash: --kv " + req.kv + ": this card's runtime keeps fp16 rows (the default) or fp8"};
    if (req.ple_io != "direct") return {model::Status::NotImplemented, "hy4flash: --ple-io " + req.ple_io + ": this card's runtime reads the Engram table from the file (direct)"};
    if (req.route.tail_skip != 0) return {model::Status::Refused, "hy4flash: this runtime skips no experts"};
    if (req.route.prior != 0.0f) return {model::Status::NotImplemented, "hy4flash: --route-prior is not on this card's runtime yet"};
    if (!open_pack(req.paths.front(), pack_, err_)) return fail(err_);
    const Geometry& g = pack_.geo;
    desc_.arch = kArch;
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd, desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert, desc_.n_expert_used = g.n_used, desc_.n_ff_exp = g.n_ff_exp, desc_.n_expert_shared = g.n_shared;
    desc_.context_length = g.context_length;
    context_ = req.max_context > 0 ? req.max_context : kContext;
    if (g.context_length > 0 && context_ > g.context_length) return fail("--max-context " + std::to_string(context_) + " is over the model's " + std::to_string(g.context_length));
    if (g.n_dense != 1 || g.n_layers < 3) return fail("a layout this card's runtime does not run: one leading dense block, then layers with experts");
    auto map = platform::MappedFile::open_ro(req.paths.front(), &err_);
    if (!map) return fail(err_);
    map_ = std::move(*map);

    // the Engram table: its rows as the file has them, and each layer's norm weights
    const EngramInfo& en = pack_.engram;
    if (en.present) {
        // 43 is the GGUF's id of E4M3 rows, 44 the pack's; the rows are the same bytes
        engram_type_ = en.type == 43 ? static_cast<int>(backend::QuantFormat::F8_E4M3) : en.type;
        const bool typed = en.type == 43 || en.type == 44 || en.type == 30 || en.type == 20;
        if (!typed || en.row_values != Stage::kEngramValues || basalt::oldgpu::TokenRows{engram_type_, nullptr, 1, en.row_values}.row_bytes() != en.row_bytes)
            return fail("the Engram table's rows (type " + std::to_string(en.type) + ", " + std::to_string(en.row_bytes) + " bytes) are not E4M3, BF16 or IQ4_NL rows of 96 values");
        for (const int l : en.layers) {
            const TensorRef* t = pack_.find(l, "engram_lookup_norm.weight");
            if (t == nullptr || t->type != 0 || t->bytes != static_cast<uint64_t>(en.n_cols()) * en.row_values * 4) return fail("layer " + std::to_string(l) + " has no engram_lookup_norm.weight in F32");
            lookup_norm_.push_back(reinterpret_cast<const float*>(map_.data() + t->offset));
        }
        engram_ = std::make_unique<ngram::PleReader>();
        if (!engram_->open(en.path.empty() ? req.paths.front() : en.path, en.file_offset, en.rows, 256, uint64_t{1} << 20, err_, en.row_bytes)) return fail("the Engram table: " + err_);
        basalt::log::info("basalt hy4flash", "Engram table: %llu rows of %d values as %s, read from %s", static_cast<unsigned long long>(en.rows), en.row_values,
                          en.type == 30 ? "BF16 (the checkpoint's)" : en.type == 20 ? "IQ4_NL (the GGUF's rounding)" : "E4M3 (Basalt's rounding)",
                          en.path.empty() ? "the pack" : en.path.c_str());
    }

    Stage::Setup s;
    s.pack = &pack_;
    s.file = map_.data();
    s.device = req.gpus.cards.empty() ? 0 : req.gpus.cards.front().device;
    s.last = g.n_layers;
    s.context = context_;
    s.fp8_kv = req.kv == "fp8";
    s.exact_bf16 = exact_matrices(pack_, map_.data());
    s.window = window_ = std::clamp(req.spec, 1, kWindow);
    // A window verifies drafts whoever makes them: the program's, copied from the context (--suffix-draft), work here. The
    // model's own drafters do not: DFly2 and DFly2.1 are not ported.
    if (req.draft) basalt::log::warn("basalt hy4flash", "this card's runtime has no DFly drafter yet: windows of %d verify only the drafts copied from the context", window_);
    const int reserve = req.vram_reserve_given ? req.vram_reserve_mib : models::old_gpu_reserve_mib(kReserveMib, platform::gpu_memory_pages());
    s.cpu_share = req.prefill_cpu_share;
    backend::common::set_cpu_threads(req.pool_workers);
    s.keep_free = static_cast<uint64_t>(std::max(0, reserve)) << 20;
    s.keep_free += core::pin_mapping_bytes(pack_.experts_range.bytes);   // the tables of the experts held in page-locked RAM
    if (!basalt::oldgpu::rank_experts(req.expert_profile, pack_.geo.n_layers - pack_.geo.n_dense, pack_.geo.n_expert, s.ranked, err_)) return fail(err_);
    s.engram = [this](const int32_t* tokens, int rows, int64_t pos0, float* out, std::string& err) { return engram_rows(tokens, rows, pos0, out, err); };
    std::vector<int> devices;
    for (const model::GpuCards::Card& c : req.gpus.cards) devices.push_back(c.device);
    if (devices.empty()) devices.push_back(s.device);
    s.half_cores = core::devices_tensor_cores(devices);

    // what the cards do in a second, all at once: each waits for its clock
    std::vector<Pace> paces(devices.size());
    {
        std::vector<std::thread> timers;
        for (size_t i = 0; i < devices.size(); ++i) timers.emplace_back([&, i] { paces[i] = pace_of(pack_, map_.data(), devices[i], s.half_cores); });
        for (std::thread& t : timers) t.join();
    }

    basalt::oldgpu::LayAsk ask;
    ask.chunk = static_cast<int>(std::min<int64_t>(req.prompt_chunk > 0 ? req.prompt_chunk : kChunk, context_));   // --prefill
    ask.least_chunk = std::min(kLeastChunk, ask.chunk);
    ask.context = context_;
    ask.two = req.gpus.cards.size() > 1;
    ask.helper_device = ask.two ? req.gpus.cards[1].device : -1;
    ask.mode = req.gpus.mode == program::GpuMode::Peer ? basalt::oldgpu::LayAsk::Mode::peer
               : req.gpus.mode == program::GpuMode::Split ? basalt::oldgpu::LayAsk::Mode::split : basalt::oldgpu::LayAsk::Mode::automatic;
    ask.share_given = !req.gpus.given.empty();
    // The dense layers alone are about 6 GiB: on two 8 GB cards only a split leaves room for experts, so the split is tried
    // first. The helper's shortest chunk is NemoChonk's measured rule, borrowed until this model has its own.
    ask.helper_first = false;
    const auto cut = [&](Stage::Setup& first, Stage::Setup& later) {
        const std::vector<model::GpuCards::Card>& c = req.gpus.cards;
        const double share = req.gpus.given.size() == 2 ? req.gpus.given[0] : static_cast<double>(c[0].free) / static_cast<double>(c[0].free + c[1].free);
        // the last card also holds the output matrix: the layers divide by the shares, a layer with experts on each side
        later.first = first.last = std::clamp(static_cast<int>(share * g.n_layers + 0.5), g.n_dense + 1, g.n_layers - 1);
        Stage::Setup s = first;
        cut_rows_ = s.chunk = ask.chunk;
        cut_ = quickest_cut(s, first.last, !req.gpus.given.empty(), c, paces);
        later.first = first.last = cut_.first;
        later.device = c[1].device;
        later.engram = nullptr;   // its rows come with the streams
    };
    basalt::oldgpu::Laid laid;
    Stage::Setup later;
    if (!basalt::oldgpu::lay(ask, s, later, fits, cut, laid, err_)) return fail(err_);
    if (!laid.refusal.empty()) return fail(laid.refusal);
    for (const std::string& l : laid.told) basalt::log::info("basalt hy4flash", "%s", l.c_str());
    for (const std::string& l : laid.warned) basalt::log::warn("basalt hy4flash", "%s", l.c_str());
    chunk_ = laid.chunk;
    const bool split = laid.cards == basalt::oldgpu::Laid::Cards::split;
    s.link = paces[0].link, s.long_ring = ring_parts(pack_, s.first, s.last, paces[0], chunk_);
    if (split) later.link = paces[1].link, later.long_ring = ring_parts(pack_, later.first, later.last, paces[1], chunk_);
    two_cards_ = split ? "split:" + std::to_string(later.first) + "/" + std::to_string(g.n_layers) : laid.cards == basalt::oldgpu::Laid::Cards::peer ? "peer" : "";
    if (const TensorRef* t = pack_.find("token_embd.weight")) trunk_host_ = t->bytes;
    if (req.hold_checkpoints) {
        const core::OnDevice on(s.device);
        // the window layers' rings and the indexer's open groups (Stage::running_state), about 25 MiB
        const uint64_t ring = static_cast<uint64_t>(g.window + Stage::kAttend) * static_cast<uint64_t>(g.kv_lora + g.rope_dim) * 2;
        uint64_t state = 0;
        for (int l = 0; l < g.n_layers; ++l) state += g.swa[static_cast<size_t>(l)] ? ring : uint64_t{2} * (Stage::kAttend + 8) * static_cast<uint64_t>(g.idx_dim) * 4;
        req.hold_checkpoints(state, context_);
    }
    if (!open_stages(s, split ? &later : nullptr, Stage::across_floats(pack_, chunk_), err_)) return fail(err_);
    for (const Stage* t : stages_)
        basalt::log::info("basalt hy4flash", "card %d: %d layers, experts: %lld of %lld in VRAM (%.2f GiB), %.2f GiB held in RAM, context %lld, %s KV %.2f of %.2f GiB, prompt chunks of %d, %d parts of the upload ring",
                          t->device(), t->layers(), static_cast<long long>(t->experts().slots()), static_cast<long long>(t->experts().total()),
                          static_cast<double>(t->experts().bytes()) / kGiB, static_cast<double>(t->experts().held_bytes()) / kGiB, static_cast<long long>(context_),
                          t->fp8_kv() ? "fp8" : "fp16", static_cast<double>(t->kv_bytes()) / kGiB, static_cast<double>(t->most_kv_bytes()) / kGiB, chunk_,
                          t->experts().sides().empty() ? 0 : t->experts().sides().front()->ring());
    return {};
}

model::Result Model::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (stages_.empty()) return {model::Status::Error, "hy4flash: the model is not planned"};
    sessions.push_back(model::make_conversation_session(*this, first_->fp8_kv() ? "fp8" : "fp16"));
    return {};
}

/// The chunks a prompt of `tokens` is read in on two cards, by the times taken at the start. One card waits through the first
/// chunk and the other through the last, so a prompt of a few chunks is read sooner in shorter ones; but every chunk uploads
/// the missing experts again. Part of that is never hidden behind the kernels, and a chunk takes no less than most of it.
/// Both shares come from 14 reads of 2,048 to 32,768 tokens in chunks of 1,024 to 4,096 (RTX 3070 with RTX 2070 SUPER).
void Model::reading(int64_t tokens, bool rounded) {
    constexpr double kWaits = 0.2, kLeast = 0.7;   // of the seconds the uploads of a layer's experts take
    Staged<Stage>::reading(tokens, rounded);
    plan_ = {};
    if (stages_.size() < 2 || cut_rows_ == 0 || !(cut_.here.computing > 0.0) || !(cut_.there.computing > 0.0) || chunk_ < kLeastPlanned) return;
    const auto seconds = [this](const core::CutPart& part) {
        return [this, part](int64_t rows) { return std::max(part.computing * static_cast<double>(rows) / cut_rows_ + kWaits * part.uploading, kLeast * part.uploading); };
    };
    plan_ = core::chunk_plan(tokens, Stage::kPiece, kLeastPlanned, chunk_ / Stage::kPiece * Stage::kPiece, seconds(cut_.here), seconds(cut_.there));
}

int Model::next_rows(int64_t left) const { return static_cast<int>(plan_.rows > 0 ? plan_.next(left) : std::min<int64_t>(left, chunk_)); }

bool Model::reset() {
    history_.clear();
    return Staged<Stage>::reset();
}

bool Model::engram_rows(const int32_t* tokens, int rows, int64_t pos0, float* out, std::string& err) {
    const EngramInfo& en = pack_.engram;
    if (!en.present) return true;
    if (pos0 < 0 || static_cast<int64_t>(history_.size()) < pos0)
        return err = "the tokens before position " + std::to_string(pos0) + " are not known here: a row's Engram rows are hashed from it and the two before it", false;
    history_.resize(static_cast<size_t>(pos0));   // a window kept short, or a state that came back: what follows is fed again
    history_.insert(history_.end(), tokens, tokens + rows);
    const size_t cols = static_cast<size_t>(en.n_cols()), W = static_cast<size_t>(en.row_values), layers = en.layers.size(), R = static_cast<size_t>(rows);
    const size_t block = static_cast<size_t>(chunk_) * (cols * W + 1);   // Stage::engram_floats: a layer's values, then its rows' validity
    ids_.resize(layers * R * cols);
    raw_.resize(ids_.size() * en.row_bytes);
    for (size_t e = 0; e < layers; ++e) {
        float* valid = out + e * block + static_cast<size_t>(chunk_) * cols * W;
        for (size_t r = 0; r < R; ++r) {
            const int64_t p = pos0 + static_cast<int64_t>(r);
            const int32_t prev1 = p >= 1 ? history_[static_cast<size_t>(p - 1)] : -1, prev2 = p >= 2 ? history_[static_cast<size_t>(p - 2)] : -1;
            engram_ids(en, static_cast<int>(e), tokens[r], prev1, prev2, p, false, ids_.data() + (e * R + r) * cols, valid[r]);
            if (valid[r] == 0.0f) std::fill_n(ids_.data() + (e * R + r) * cols, cols, 0u);   // a row without an n-gram: its values are masked
        }
    }
    // every layer's rows at once: the ids need the tokens only, so no layer waits for the table
    const ngram::PleReader::Ticket t = engram_->issue(ids_.data(), ids_.size(), raw_.data());
    if (!engram_->collect(t, err)) return err = "the Engram table: " + err, false;
    const basalt::oldgpu::TokenRows read{engram_type_, raw_.data(), static_cast<int64_t>(ids_.size()), static_cast<int>(W)};
    float v[Stage::kEngramValues];
    for (size_t e = 0; e < layers; ++e) {
        const float* valid = out + e * block + static_cast<size_t>(chunk_) * cols * W;
        for (size_t r = 0; r < R; ++r)
            for (size_t c = 0; c < cols; ++c) {
                const size_t i = (e * R + r) * cols + c;
                read.row(static_cast<int64_t>(i), 1.0f, v);
                engram_norm_row(v, lookup_norm_[e] + c * W, valid[r], static_cast<int>(W), out + e * block + (r * cols + c) * W);
            }
    }
    return true;
}

std::vector<model::ConversationCells> Model::cells(int64_t positions) const {
    std::vector<model::ConversationCells> all;
    const Geometry& g = pack_.geo;
    for (const Stage* s : stages_)
        for (int l = 0; l < s->n_caches(); ++l) {
            const Stage::Cache c = s->cache(l);
            all.push_back(basalt::oldgpu::cells_of(s->device(), positions, 1, g.kv_lora + g.rope_dim, {{c.kv, s->kv_row_bytes()}, {c.pooled, Stage::kPooledBytes}}, s->fp8_kv() ? 2 : 0));
        }
    return all;
}

}  // namespace basalt::models::hy4flash::oldgpu
