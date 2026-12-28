// src/models/qwen35/oldgpu/model_experts.cpp - the model's part for the routed-expert variant (qwen35moe, Qwen3.6-35B-A3B):
// the pack's experts, how the layers and the experts lie on one card or two, and the K/V's room before a feed. See model.hpp.
//
// Two cards (oldgpu/lay.hpp): `peer`, every layer on the first card and the second one a helper that holds and computes
// experts, or `split`, the layers divided and each card with the experts of its own layers. Without --gpu-mode the split is
// taken when both cards then hold every expert of their layers beside the K/V of the whole context (no expert crosses the
// link, and a pass hands its rows over once), else the helper. That rule is calculated from bytes, not measured; the
// shortest chunk a helper is still taken with (1,024 rows) is NemoChonk's measured one, borrowed. --gpu-mode decides otherwise.
#include "models/qwen35/oldgpu/model.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/log.hpp"
#include "oldgpu/expert_ranking.hpp"
#include "oldgpu/experts_layout.hpp"
#include "oldgpu/lay.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace basalt::models::qwen35::oldgpu {
namespace {

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
/// The room the expert tier never grows into (the kernels loaded at their first launch, the prompt products' pools), unless
/// --vram-reserve-mib names another: the 512 MiB of the other old-card expert runtimes (models/vram_reserve.hpp), not
/// measured for this model. The dense model's default stays 0.
constexpr int kReserveMib = 512;
constexpr int kLeastChunk = 512;      ///< a card too small for this many rows of a prompt at a time is refused
constexpr int kHelperChunk = 1024;    ///< NemoChonk's measured rule (src/models/mistral5/oldgpu/model.cpp), not measured for this model

std::string gib(uint64_t b) {
    char t[32];
    std::snprintf(t, sizeof t, "%.2f GiB", static_cast<double>(b) / kGiB);
    return t;
}

bool free_on(int device, uint64_t& free, std::string& err) {
    const core::OnDevice on(device);
    size_t f = 0, all = 0;
    const cudaError_t e = core::gpu_mem_info(&f, &all);
    free = f;
    if (e != cudaSuccess) err = std::string("free memory: ") + cudaGetErrorString(e);
    return e == cudaSuccess;
}

/// 61 for sm_61; 0 when the card does not say.
int capability(int device) {
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess)
        return 0;
    return major * 10 + minor;
}

}  // namespace

bool Model::open_experts(const std::string& path) {
    const dense::Geometry& g = pack_.geo;
    core::ModelFile file;
    if (!file.open(path, err_)) return false;
    if (file.find("experts") == nullptr || file.find("experts.layout") == nullptr)
        return err_ = "the pack has no experts section: a routed-expert model is converted with tools/convert/convert.py from its GGUF", false;
    pack_.experts_range = file.range("experts");
    std::vector<uint8_t> bytes;
    if (!file.read("experts.layout", bytes, err_)) return false;
    const std::string text(bytes.begin(), bytes.end());
    // a line a layer; the drafter's layer, if the pack has its experts, is the one behind the model's
    int lines = 0;
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) lines += !line.empty() && line[0] != '#';
    if (lines != g.n_layers && lines != g.n_layers + 1)
        return err_ = "experts.layout lists " + std::to_string(lines) + " layers; the model has " + std::to_string(g.n_layers) + ", and one more with a drafter", false;
    basalt::oldgpu::LayoutAsk ask;
    ask.layers = lines, ask.n_in = g.n_embd, ask.n_ff = g.moe_ff, ask.n_expert = g.moe_experts, ask.n_used = g.moe_used, ask.gated = true;
    ask.section_bytes = pack_.experts_range.bytes;
    if (!basalt::oldgpu::read_experts_layout(text, ask, pack_.experts, err_)) return false;
    auto map = platform::MappedFile::open_ro(path, &err_);
    if (!map) return false;
    map_ = std::move(*map);
    return true;
}

bool Model::lay_experts(const model::LoadRequest& req, std::vector<Stage::Setup>& setups) {
    const dense::Geometry& g = pack_.geo;
    const int layers = g.n_layers;
    const std::vector<model::GpuCards::Card>& cards = req.gpus.cards;
    const bool two = cards.size() > 1;
    Stage::Setup first;
    first.pack = &pack_;
    first.file = map_.data();
    first.device = cards.empty() ? 0 : cards[0].device;
    first.last = layers;
    first.context = context_, first.window = window_;
    first.threads = req.pool_workers;
    first.cpu_share = req.prefill_cpu_share;
    const uint64_t reserve = static_cast<uint64_t>(std::max(0, req.vram_reserve_given ? req.vram_reserve_mib : kReserveMib)) << 20;
    first.keep_free = reserve + core::pin_mapping_bytes(pack_.experts_range.bytes);   // the last: the tables of the experts held in page-locked RAM
    // the start order: the profile's, of the model's layers alone or with the drafter's behind them. A profile without the
    // drafter's layer puts its experts last; they take places by their use as the others do.
    const int tier = static_cast<int>(pack_.experts.layers.size());
    std::string with;
    if (!basalt::oldgpu::rank_experts(req.expert_profile, tier, g.moe_experts, first.ranked, with)) {
        first.ranked.clear();
        if (tier == layers) return err_ = with, false;
        if (!basalt::oldgpu::rank_experts(req.expert_profile, layers, g.moe_experts, first.ranked, err_)) return false;
        for (int32_t e = 0; e < g.moe_experts; ++e) first.ranked.emplace_back(layers, e);
    }
    std::vector<int> devices{first.device};
    if (two) devices.push_back(cards[1].device);
    first.least_cc = capability(devices.front());
    for (const int d : devices) first.least_cc = std::min(first.least_cc, capability(d));
    first.half_cores = core::devices_tensor_cores(devices);

    const auto fits = [&](const Stage::Setup& s, std::string& why, std::string& err) {
        Stage::Need need;
        uint64_t main = 0, helper = 0;
        if (!Stage::need(s, need, err) || !free_on(s.device, main, err) || (s.helper >= 0 && !free_on(s.helper, helper, err))) return false;
        const uint64_t takes = need.main + need.later + s.keep_free;
        const uint64_t layer_experts = static_cast<uint64_t>(g.moe_experts) * pack_.experts.largest(true);
        if (takes > main)
            why = "layers " + std::to_string(s.first) + " to " + std::to_string(s.last - 1) + " take " + gib(takes) + " on card " + std::to_string(s.device) + " with a context of " +
                  std::to_string(s.context) + " and " + std::to_string(s.chunk) + " rows of a prompt at a time, and " + gib(main) + " are free";
        else if (s.helper >= 0 && need.helper + s.keep_free + layer_experts > helper)
            why = "the helper has room for less than a layer's experts, " + gib(helper) + " free";
        return true;
    };
    uint64_t free[2] = {0, 0};
    for (size_t i = 0; i < devices.size(); ++i)
        if (!free_on(devices[i], free[i], err_)) return false;
    const auto cut = [&](Stage::Setup& a, Stage::Setup& b) {
        const double share = req.gpus.given.size() == 2 ? req.gpus.given[0] : static_cast<double>(free[0]) / static_cast<double>(free[0] + free[1]);
        a.last = b.first = std::clamp(static_cast<int>(std::lround(share * layers)), 1, layers - 1);
        b.device = devices.back(), b.helper = -1;
    };

    basalt::oldgpu::LayAsk ask;
    ask.chunk = static_cast<int>(std::min<int64_t>(kLongChunk, context_));
    ask.least_chunk = static_cast<int>(std::min<int64_t>(kLeastChunk, context_));
    ask.helper_chunk = kHelperChunk;
    ask.context = context_;
    ask.two = two;
    ask.helper_device = two ? devices.back() : -1;
    ask.mode = req.gpus.mode == program::GpuMode::Peer ? basalt::oldgpu::LayAsk::Mode::peer : req.gpus.mode == program::GpuMode::Split ? basalt::oldgpu::LayAsk::Mode::split : basalt::oldgpu::LayAsk::Mode::automatic;
    ask.share_given = !req.gpus.given.empty();
    if (two && ask.mode == basalt::oldgpu::LayAsk::Mode::automatic && !ask.share_given) {
        // a split whose cards hold every expert of their layers beside everything else goes before the helper
        Stage::Setup a = first, b = first;
        a.context = b.context = context_, a.chunk = b.chunk = ask.chunk;
        cut(a, b);
        Stage::Need na, nb;
        if (!Stage::need(a, na, err_) || !Stage::need(b, nb, err_)) return false;
        const bool all = na.main + na.later + a.keep_free + na.expert_bytes <= free[0] && nb.main + nb.later + b.keep_free + nb.expert_bytes <= free[1];
        ask.helper_first = !all;
        if (all) basalt::log::info("basalt qwen35", "gpu-mode auto: split, both cards hold every expert of their layers (%s and %s)", gib(na.expert_bytes).c_str(), gib(nb.expert_bytes).c_str());
    }
    basalt::oldgpu::Laid laid;
    Stage::Setup later;
    if (!basalt::oldgpu::lay(ask, first, later, fits, cut, laid, err_)) return false;
    if (!laid.refusal.empty()) return err_ = laid.refusal, false;
    for (const std::string& l : laid.told) basalt::log::info("basalt qwen35", "%s", l.c_str());
    for (const std::string& l : laid.warned) basalt::log::warn("basalt qwen35", "%s", l.c_str());
    chunk_ = laid.chunk;
    setups.push_back(first);
    if (laid.cards == basalt::oldgpu::Laid::Cards::split) {
        setups.push_back(later);
        two_cards_ = "split:" + std::to_string(first.last) + "/" + std::to_string(layers);
    } else if (laid.cards == basalt::oldgpu::Laid::Cards::peer) {
        two_cards_ = "peer";
    }
    return true;
}

bool Model::hold_kv(int64_t positions, bool give_back) {
    refused_ = false;
    for (const auto& s : stages_) {
        if (!s->moves_kv(positions, give_back)) continue;
        if (!settle() || !s->hold_kv(positions, give_back, refused_, err_)) return false;   // a card before it may keep the cells it has grown
    }
    return true;
}

double Model::off_card_expert_share() const {
    int64_t places = 0, all = 0;
    for (const auto& s : stages_) {
        const basalt::oldgpu::ExpertTally t = s->tally();
        places += t.places, all += t.total;
    }
    return all > 0 ? 1.0 - static_cast<double>(std::min(places, all)) / static_cast<double>(all) : 0.0;
}

model::ModelSession::ExpertCounts Model::expert_counts() const {
    model::ModelSession::ExpertCounts c;
    for (const auto& s : stages_) {
        const basalt::oldgpu::ExpertTally t = s->tally();
        c.hits += t.hits, c.lookups += t.lookups;
    }
    return c;
}

std::vector<model::ModelSession::CardExperts> Model::card_experts() const {
    std::vector<model::ModelSession::CardExperts> v;
    for (const auto& s : stages_)
        for (const model::ModelSession::CardExperts& c : s->tally().cards) v.push_back(c);
    return v;
}

}  // namespace basalt::models::qwen35::oldgpu
