// src/models/mistral5/oldgpu/model.cpp - see model.hpp.
#include "models/mistral5/oldgpu/model.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/layer_cut.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/system.hpp"
#include "models/mistral5/meta.hpp"
#include "models/mistral5/oldgpu/attend_part.hpp"
#include "oldgpu/card_rates.hpp"
#include "oldgpu/cells.hpp"
#include "oldgpu/fit.hpp"
#include "oldgpu/window.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <utility>

namespace basalt::models::mistral5::oldgpu {

namespace {

constexpr int64_t kContext = 32768;   // without --max-context
constexpr int kLeastChunk = 512;      // a card too small for this many rows of a prompt at a time is refused
// The shortest chunk with which `--gpu-mode auto` still takes a helper card. A chat pays for a turn and for writing every time
// and for a cold read once: with 1,024 rows at a context of 196,608 the helper read turns of 285 and 601 tokens 11 and 40 %
// faster than the split and wrote 7 to 11 % faster, and a cold 12,000-token prompt 26 % slower; with 4,096 rows at 131,072 and
// with 2,048 rows at 175,000 it was faster in all three (RTX 3070 + RTX 2070 SUPER, c9582208d and this commit's parent).
constexpr int kHelperChunk = 1024;
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

/// Every (MoE layer, expert), the profile's order first. The profile counts the drafter's layer, which this runtime lacks.
bool rank_experts(const std::string& profile, const Pack& p, std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err) {
    const int64_t layers = p.geo.n_moe + 1, experts = p.geo.n_expert;
    std::vector<std::pair<int32_t, int32_t>> listed;
    int64_t slots = 0;
    if (!profile.empty() && !core::read_expert_profile(core::FileRange(profile), layers, experts, listed, slots, err)) return false;
    std::vector<uint8_t> seen(static_cast<size_t>(layers * experts), 0);
    const auto add = [&](int32_t l, int32_t e) {
        uint8_t& s = seen[static_cast<size_t>(l * experts + e)];
        if (s == 0 && l < p.geo.n_moe) ranked.emplace_back(l, e);
        s = 1;
    };
    for (const auto& [l, e] : listed) add(l, e);
    for (int32_t e = 0; e < experts; ++e)
        for (int32_t l = 0; l < layers; ++l) add(l, e);
    return true;
}

/// The pack's output matrix, for the card that takes its last rows.
HeadPart::Head output_matrix(const Pack& p, const uint8_t* file) {
    HeadPart::Head h;
    h.n_vocab = p.geo.n_vocab, h.n_embd = p.geo.n_embd;
    if (const TensorRef* t = p.find("output"); t != nullptr) h.type = t->type, h.host = file + t->offset, h.bytes = t->bytes;
    return h;
}

std::string gib(uint64_t b) {
    char t[32];
    std::snprintf(t, sizeof t, "%.2f GiB", static_cast<double>(b) / kGiB);
    return t;
}

/// `why` stays empty when the card holds the stage for this context, and the helper, if there is one, enough experts to be worth it.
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
    const uint64_t experts = static_cast<uint64_t>(s.pack->geo.n_expert) * s.pack->experts.front().blob_bytes;
    if (need.main + s.keep_free > main)
        why = "blocks " + std::to_string(s.first) + " to " + std::to_string(s.last - 1) + " take " + gib(need.main + s.keep_free) + " on card " + std::to_string(s.device) +
              " with a context of " + std::to_string(s.context) + " and " + std::to_string(s.chunk) + " rows of a prompt at a time, and " + gib(main) + " are free";
    else if (s.helper >= 0 && need.helper + HeadPart::bytes(output_matrix(*s.pack, s.file)) + s.keep_free + experts > helper)
        why = "the helper has room for less than a layer's experts, " + gib(helper) + " free";
    return true;
}

/// Gives the stages the longest prompt chunk with which each fits its card, halves of `chunk` down to `least`. `why` is
/// empty when there is one.
bool fit_chunk(const std::vector<Stage::Setup*>& stages, int chunk, int least, std::string& why, std::string& err) {
    bool read = true;
    (void) basalt::oldgpu::halve_to_fit(chunk, least, [&](int rows) {
        why.clear();
        for (Stage::Setup* s : stages) {
            s->chunk = rows;
            read = read && fits(*s, why, err);
            if (!read || !why.empty()) break;
        }
        return !read || why.empty();
    });
    return read;
}

/// The longest context up to `most` that fits with prompt chunks of `rows`, 0 for none.
int64_t longest_context(std::vector<Stage::Setup> stages, int64_t most, int rows) {
    return basalt::oldgpu::largest_to_fit(1024, most, [&](int64_t context) {
        std::string why, err;
        std::vector<Stage::Setup*> v;
        for (Stage::Setup& s : stages) s.context = context, v.push_back(&s);
        return fit_chunk(v, rows, kLeastChunk, why, err) && why.empty() && v.front()->chunk == rows;
    });
}

/// The first block of the second card: the MoE layers divide as the shares do.
int cut_blocks(const Geometry& g, double first_share) {
    const int moe = std::clamp(static_cast<int>(first_share * g.n_moe + 0.5), 1, g.n_moe - 1);
    int b = 0;
    while (g.blocks[static_cast<size_t>(b)].moe < moe) ++b;
    return b;
}

/// What a card does in a second (oldgpu/card_rates.hpp), with a chunk's products as every card of the run computes them.
struct Rates {
    double product = 0.0, link = 0.0;
};
Rates rates_of(const Pack& p, const uint8_t* file, int device, bool half_cores) {
    const Geometry& g = p.geo;
    const core::OnDevice on(device);
    Rates r;
    r.link = basalt::oldgpu::link_rate(nullptr);
    for (const Block& b : g.blocks)
        if (const TensorRef* t = b.moe < 0 ? nullptr : p.find("blk." + std::to_string(b.layer) + ".shexp_up")) {
            r.product = basalt::oldgpu::product_rate(nullptr, t->type, file + t->offset, g.n_ff_exp, g.n_embd, true, half_cores, basalt::oldgpu::kClockWait);
            break;
        }
    return r;
}

/// The second card's first block by what the cards do in a second: core::layer_cut() over the MoE layers, each with the
/// blocks up to the next one, so that the slower card of the two takes a chunk the least time. `even`, the cut by free
/// memory, stays where a rate is not known, where layer_cut() finds no room, or where the stages would not hold `chunk`
/// rows at this context as they do with `even`.
int measured_cut(const Pack& p, const uint8_t* file, const Stage::Setup& first, const Stage::Setup& later, const std::vector<model::GpuCards::Card>& cards,
                 int chunk, int even, std::string& err) {
    const Geometry& g = p.geo;
    const int n = static_cast<int>(g.blocks.size());
    std::vector<int> begins(static_cast<size_t>(g.n_moe) + 1, n);   // of each MoE layer's blocks; the first has those before it too
    begins[0] = 0;
    for (int b = 0; b < n; ++b)
        if (const int m = g.blocks[static_cast<size_t>(b)].moe; m > 0 && m < g.n_moe) begins[static_cast<size_t>(m)] = b;
    // a stage's bytes without its experts (Stage::need: weights, the K/V of this context, a chunk's buffers), by the layers it has
    const auto bytes = [&](Stage::Setup s, int a, int b, double& out) {
        Stage::Need need;
        s.first = a, s.last = b, s.chunk = chunk;
        const bool read = Stage::need(s, need, err);
        out = static_cast<double>(need.main + need.later);
        return read;
    };
    std::vector<core::CutLayer> layers(static_cast<size_t>(g.n_moe));
    double before = 0.0, last_alone = 0.0;
    for (int m = 0; m < g.n_moe; ++m) {
        core::CutLayer& l = layers[static_cast<size_t>(m)];
        double upto = 0.0;
        if (!bytes(first, 0, begins[static_cast<size_t>(m) + 1], upto)) return even;
        l.dense = upto - before, before = upto;
        l.experts = static_cast<double>(p.experts[static_cast<size_t>(m)].blob_bytes) * g.n_expert;
        l.work = static_cast<double>(g.n_used) * 2.0 * g.n_ff_exp * g.n_latent;   // the routed experts of a row; its matrices follow
    }
    for (const auto& [name, t] : p.tensors) {
        if (name.rfind("blk.", 0) != 0 || t.shape.size() != 2) continue;
        const int layer = std::atoi(name.c_str() + 4);
        for (int b = 0; b < n; ++b)
            if (g.blocks[static_cast<size_t>(b)].layer == layer) {
                const int m = static_cast<int>(std::upper_bound(begins.begin(), begins.end(), b) - begins.begin()) - 1;
                layers[static_cast<size_t>(std::clamp(m, 0, g.n_moe - 1))].work += static_cast<double>(t.shape[0]) * static_cast<double>(t.shape[1]);
            }
    }
    // what a stage takes beside its layers: the second card's, from its last layer alone
    if (!bytes(later, begins[static_cast<size_t>(g.n_moe) - 1], n, last_alone)) return even;
    const double beside = std::max(0.0, last_alone - layers.back().dense);
    Rates here, there;   // both at once: each waits for its card's clock
    {
        std::thread other([&] { there = rates_of(p, file, cards[1].device, first.half_cores); });
        here = rates_of(p, file, cards[0].device, first.half_cores);
        other.join();
    }
    if (!(here.product > 0.0) || !(there.product > 0.0) || !(here.link > 0.0) || !(there.link > 0.0)) {
        basalt::log::info("basalt mistral5", "a card's rates were not timed: the layers divide as the cards' free memory does");
        return even;
    }
    const auto room = [&](const model::GpuCards::Card& c, double more) {   // as fits() reads it
        const core::OnDevice on(c.device);
        size_t free = 0, all = 0;
        if (core::gpu_mem_info(&free, &all) != cudaSuccess) return 0.0;
        return std::max(0.0, static_cast<double>(free) - static_cast<double>(first.keep_free) - more);
    };
    // A chunk's experts off the card are uploaded once, beside the card's kernels (a trace of three chunks had over half of
    // the uploads' time under kernels on either card). Every share of its experts may go for speed (kKeeps): the places of
    // both cards are filled by one ranking, and a turn's speed follows what they hold together, which a cut leaves as it is.
    constexpr double kKeeps = 0.0;
    const core::LayerCut c = core::layer_cut(layers, {room(cards[0], 0.0), here.product / chunk, here.link}, {room(cards[1], beside), there.product / chunk, there.link},
                                             1, g.n_moe, core::kCutNear, kKeeps);
    const int cut = begins[static_cast<size_t>(c.first)];
    if (!(c.share > 0.0) || !(c.pace > 0.0)) return even;
    if (cut != even) {   // the count above adds layers up; the stages as they would open decide
        Stage::Setup a = first, b = later;
        a.last = b.first = cut;
        std::string why;
        if (!fit_chunk({&a, &b}, chunk, chunk, why, err) || !why.empty()) {
            basalt::log::info("basalt mistral5", "the cards' rates ask for blocks below %d on card %d, which lacks the room at this context: the layers divide as the free memory does", cut, cards[0].device);
            return even;
        }
    }
    basalt::log::info("basalt mistral5", "the cards' products run at %.0f and %.0f G weights a second, their links at %.1f and %.1f GB/s: with blocks below %d on card %d, "
                      "%d prompt rows compute in %.0f ms and their experts arrive in %.0f ms (by free memory: blocks below %d)", 1e-9 * here.product, 1e-9 * there.product,
                      1e-9 * here.link, 1e-9 * there.link, cut, cards[0].device, chunk, 1e3 * c.computing, 1e3 * c.uploading, even);
    return cut;
}

}  // namespace

SecondStage::~SecondStage() {
    if (worker_.joinable()) {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        worker_.join();
    }
    for (float* p : streams_) cudaFreeHost(p);
}

bool SecondStage::open(const Stage::Setup& s, std::string& err) {
    for (float*& p : streams_)
        if (const cudaError_t e = cudaHostAlloc(reinterpret_cast<void**>(&p), static_cast<size_t>(s.chunk) * kStreams * s.pack->geo.n_embd * 4, cudaHostAllocPortable);
            e != cudaSuccess)
            return err = std::string("the cards' exchange buffers: ") + cudaGetErrorString(e), false;
    if (!stage.open(s, err)) return false;
    worker_ = std::thread([this] { work(); });
    return true;
}

float* SecondStage::buffer(std::string& err) {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [&] { return queued_ - done_ < 2; });
    if (!failed_.empty()) return err = failed_, nullptr;
    return streams_[queued_ % 2];
}

int64_t SecondStage::queue(int rows, int64_t pos, bool cores, int aside) {
    int64_t job = 0;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        jobs_[queued_ % 2] = {rows, pos, cores, aside};
        job = queued_++;
    }
    cv_.notify_all();
    return job;
}

void SecondStage::settle_through(int64_t job) {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [&] { return done_ > job; });
}

bool SecondStage::settle(std::string& err) {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [&] { return queued_ == done_; });
    if (failed_.empty()) return true;
    err = std::exchange(failed_, {});
    return false;
}

void SecondStage::work() {
    std::unique_lock<std::mutex> lock(mu_);
    for (;;) {
        cv_.wait(lock, [&] { return stop_ || done_ < queued_; });
        if (stop_) return;
        const Job j = jobs_[done_ % 2];
        const float* in = streams_[done_ % 2];
        const bool skip = !failed_.empty();
        lock.unlock();
        std::string err;
        const bool ok = skip || (stage.take_streams(in, j.rows, err) && stage.forward(j.rows, j.pos, true, j.cores, err) && (j.aside < 0 || stage.set_aside(j.aside, err)) && stage.drain(err));
        lock.lock();
        if (!ok) failed_ = err;
        ++done_;
        cv_.notify_all();
    }
}

model::Result Model::plan(const model::LoadRequest& req, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    const auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "mistral5: " + e}; };
    if (req.paths.empty()) return fail("no model path");
    if (req.sessions > 1) return {model::Status::Refused, "mistral5: one slot only on this card"};
    if (req.vision) return {model::Status::NotImplemented, "mistral5: this card's runtime reads no images"};
    if (!open_pack(req.paths.front(), pack_, err_) || !check_experts(pack_, err_)) return fail(err_);
    const Geometry& g = pack_.geo;
    desc_.arch = kArch;
    desc_.n_layers = static_cast<int64_t>(g.blocks.size());
    desc_.n_embd = g.n_embd, desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert, desc_.n_expert_used = g.n_used, desc_.n_ff_exp = g.n_ff_exp, desc_.n_expert_shared = 1;
    desc_.context_length = g.context_length;
    context_ = req.max_context > 0 ? req.max_context : kContext;
    if (g.context_length > 0 && context_ > g.context_length)
        return fail("--max-context " + std::to_string(context_) + " is over the model's " + std::to_string(g.context_length));
    auto map = platform::MappedFile::open_ro(req.paths.front(), &err_);
    if (!map) return fail(err_);
    map_ = std::move(*map);

    Stage::Setup s;
    s.pack = &pack_;
    s.file = map_.data();
    s.device = req.gpus.cards.empty() ? 0 : req.gpus.cards.front().device;
    s.last = static_cast<int>(g.blocks.size());
    s.context = context_;
    s.window = window_ = std::clamp(req.spec, 1, kWindow);
    // every chunk brings up most of the experts off the card, so a long prompt goes in fewer; a short context keeps the room
    const int chunk = static_cast<int>(std::min<int64_t>(context_ > kLongChunk ? kLongChunk : kChunk, context_));
    const int reserve = req.vram_reserve_given ? req.vram_reserve_mib : models::old_gpu_reserve_mib(models::kMistral5Reserve.mib, platform::gpu_memory_pages());
    s.cpu_share = req.prefill_cpu_share;
    s.keep_free = static_cast<uint64_t>(std::max(0, reserve)) << 20;
    s.keep_free += core::pin_mapping_bytes(pack_.experts_range.bytes);   // the tables of the experts held in page-locked RAM
    if (!rank_experts(req.expert_profile, pack_, s.ranked, err_)) return fail(err_);
    const bool two = req.gpus.cards.size() > 1;
    std::vector<int> devices{s.device};
    for (const model::GpuCards::Card& c : req.gpus.cards) devices.push_back(c.device);
    s.half_cores = core::devices_tensor_cores(devices);
    if (two) s.head_rows = HeadPart::first(g.n_vocab);
    bool helper = req.gpus.mode == program::GpuMode::Peer || (req.gpus.mode == program::GpuMode::Auto && req.gpus.given.empty());
    if (helper) {
        if (!req.gpus.given.empty()) return fail("--gpu-share divides a split's layers; a helper card takes the experts its link brings");
        s.helper = req.gpus.cards.at(1).device;
        std::string why;
        // on its own a card that would need chunks shorter than kHelperChunk is better off sharing the layers
        if (!fit_chunk({&s}, chunk, req.gpus.mode == program::GpuMode::Peer ? kLeastChunk : kHelperChunk, why, err_)) return fail(err_);
        if (!why.empty() && req.gpus.mode == program::GpuMode::Peer) return fail("--gpu-mode peer: " + why + "; use --gpu-mode split or a smaller --max-context");
        helper = why.empty();
        if (req.gpus.mode == program::GpuMode::Auto) basalt::log::info("basalt mistral5", "gpu-mode auto: %s", helper ? "peer" : ("split, " + why).c_str());
        if (helper && s.chunk <= kHelperChunk)
            basalt::log::warn("basalt mistral5", "a context of %lld tokens leaves the main card VRAM for %d tokens of a prompt at a time, not %d: a long new prompt is read "
                              "in short chunks and takes longer; --gpu-mode split reads it faster, and reads short turns and writes slower",
                              static_cast<long long>(context_), s.chunk, chunk);
        else if (helper && s.chunk < chunk)
            basalt::log::info("basalt mistral5", "a context of %lld tokens leaves the main card VRAM for %d tokens of a prompt at a time, not %d",
                              static_cast<long long>(context_), s.chunk, chunk);
        if (!helper) s.helper = -1;
    }
    const bool split = two && !helper;
    Stage::Setup later = s;
    if (split) {
        const std::vector<model::GpuCards::Card>& c = req.gpus.cards;
        const double share = req.gpus.given.size() == 2 ? req.gpus.given[0] : static_cast<double>(c[0].free) / static_cast<double>(c[0].free + c[1].free);
        later.first = s.last = cut_blocks(g, share);
        later.device = c[1].device;
    }
    if (two) {   // before the free memory is read
        head_rest_ = std::make_unique<HeadPart>();
        if (!head_rest_->open(output_matrix(pack_, map_.data()), helper ? s.helper : s.device, err_)) return fail(err_);
    }
    if (split && req.gpus.given.size() != 2) {
        // by what the cards do in a second, where both hold the rows of a chunk that the cut by free memory gives them
        std::string why;
        Stage::Setup a = s, b = later;
        if (!fit_chunk({&a, &b}, chunk, kLeastChunk, why, err_)) return fail(err_);
        if (why.empty()) later.first = s.last = measured_cut(pack_, map_.data(), s, later, req.gpus.cards, a.chunk, s.last, err_);
    }
    if (!helper) {
        std::string why;
        std::vector<Stage::Setup> setups = {s};
        std::vector<Stage::Setup*> stages = {&s};
        if (split) setups.push_back(later), stages.push_back(&later);
        if (!fit_chunk(stages, chunk, kLeastChunk, why, err_)) return fail(err_);
        if (!why.empty()) {
            const int64_t longest = longest_context(setups, context_, kLeastChunk);
            const int64_t quick = longest_context(setups, context_, chunk);
            const std::string slow = quick > 0 && quick < longest ? " (above " + std::to_string(quick) + " long prompts are read in shorter chunks and take longer)" : "";
            return fail(why + (longest > 0 ? ": --max-context " + std::to_string(longest) + " is the most that fits" + slow : ": no context fits") +
                        ", or free some of the card's memory" + (two ? "" : ", or add a card with --gpu 0,1"));
        }
        if (s.chunk < chunk) {
            const int64_t longest = longest_context(setups, context_, chunk);
            const std::string better = longest > 0 ? "; --max-context " + std::to_string(longest) + " gives up the longer context and keeps the speed" : "";
            basalt::log::warn("basalt mistral5", "a context of %lld tokens leaves VRAM for %d tokens of a prompt at a time, not %d: a longer prompt can take several times as long%s",
                              static_cast<long long>(context_), s.chunk, chunk, better.c_str());
        }
    }
    chunk_ = s.chunk;
    if (req.hold_checkpoints) {
        const core::OnDevice on(s.device);
        req.hold_checkpoints(static_cast<uint64_t>(g.gdp_layers()) * state_layout(g.gdp).block() * sizeof(float), context_);
    }
    first_ = std::make_unique<Stage>();
    if (!first_->open(s, err_)) return fail(err_);
    stages_ = {first_.get()};
    if (split) {
        second_ = std::make_unique<SecondStage>();
        if (!second_->open(later, err_)) return fail(err_);
        stages_.push_back(&second_->stage);
    }
    for (const Stage* t : stages_)
        basalt::log::info("basalt mistral5", "card %d: %d blocks, experts: %lld of %lld in VRAM (%.2f GiB), %.2f GiB held in RAM, context %lld, fp16 KV %.2f GiB, %lld of the experts' places lent to prompt chunks over %d tokens",
                          t->device(), t->blocks(), static_cast<long long>(t->experts().slots()), static_cast<long long>(t->experts().total()),
                          static_cast<double>(t->experts().bytes()) / kGiB, static_cast<double>(t->experts().held_bytes()) / kGiB, static_cast<long long>(context_), static_cast<double>(t->kv_bytes()) / kGiB,
                          static_cast<long long>(t->experts().lendable()), Stage::kPiece);
    if (helper)
        for (const auto& side : first_->experts().sides())
            basalt::log::info("basalt mistral5", "card %d%s: %lld experts, %.0f%% of a prompt's uploads", side->device(), side->helper() ? " (experts only)" : "",
                              static_cast<long long>(side->card.places()), 100.0 * side->link);
    return {};
}

model::Result Model::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (stages_.empty()) return {model::Status::Error, "mistral5: the model is not planned"};
    sessions.push_back(model::make_conversation_session(*this, "fp16"));
    return {};
}

bool Model::reset() {
    std::string dropped;   // a failed prompt's state goes with it
    if (second_) (void) second_->settle(dropped);
    pos_ = last_rows_ = decoded_ = 0;
    for (Stage* s : stages_)
        if (!s->reset(err_)) return false;
    return true;
}

bool Model::feed(const int32_t* tokens, int n, bool prompt) {
    last_rows_ = decoded_ = 0;
    if (!advance(tokens, n, prompt)) {
        aside_next_ = -1;
        // the second card may still be at an earlier chunk, and a checkpoint that comes back next must not meet its writes
        std::string dropped;
        if (second_) (void) second_->settle(dropped);
        return false;
    }
    pos_ += n;
    last_rows_ = n;
    decoded_ = prompt ? 0 : n;
    return true;
}

bool Model::advance(const int32_t* tokens, int n, bool prompt) {
    if (n < 1 || n > chunk_ || pos_ + n > context_) return err_ = "a feed outside the chunk or the context", false;
    if (!prompt && n > window_) return err_ = "this runtime decodes up to " + std::to_string(window_) + " tokens at a time", false;
    Stage& s = *first_;
    const bool cores = prompt && std::max<int64_t>(n, reading_) > Stage::kFewRows;
    const int aside = prompt ? std::exchange(aside_next_, -1) : -1;
    if (!s.embed(tokens, n, err_) || !s.forward(n, pos_, prompt, cores, err_) || (aside >= 0 && !s.set_aside(aside, err_))) return false;
    if (second_) {
        float* across = second_->buffer(err_);
        if (across == nullptr || !s.give_streams(across, n, err_)) return false;
        if (prompt) {
            const int64_t job = second_->queue(n, pos_, cores, aside);
            if (aside >= 0) aside_job_[aside] = job;
        }
        else if (!second_->settle(err_) || !second_->stage.take_streams(across, n, err_) || !second_->stage.forward(n, pos_, false, false, err_)) return false;
    }
    return true;
}

bool Model::keep(int64_t position) {
    if (position == pos_) return true;
    const int kept = basalt::oldgpu::kept_rows(pos_, decoded_, position);
    if (kept < 1) return err_ = "position " + std::to_string(position) + " is not in the last window, which ends at " + std::to_string(pos_), false;
    for (Stage* s : stages_)
        if (!s->keep(kept, err_)) return false;
    pos_ = position;
    last_rows_ = decoded_ = kept;
    return true;
}

double Model::off_card_expert_share() const { return basalt::oldgpu::off_card_share(stages_); }

bool Model::logits(int row, std::vector<float>& out) {
    if (row < 0 || row >= last_rows_) return err_ = "logits of a row that was not fed", false;
    out.resize(static_cast<size_t>(pack_.geo.n_vocab));
    return stages_.back()->logits(row, head_rest_.get(), out.data(), err_);
}

bool Model::shortlist(int row, int n, float temperature, model::ShortList& out) {
    if (row < 0 || row >= last_rows_) return err_ = "logits of a row that was not fed", false;
    return stages_.back()->shortlist(row, head_rest_.get(), n, temperature, out, err_);
}

void Model::running_state(core::RunningState& s) const {
    first_->running_state(s.regions);
    s.stream = first_->stream();
    if (!second_) return;
    second_->stage.running_state(s.peer_regions);
    s.peer_stream = second_->stage.stream();
    s.peer_device = second_->stage.device();
}

void Model::aside_state(int copy, core::RunningState& s) const {
    second_->settle_through(aside_job_[copy]);   // the second card's copy is made; a chunk that failed there fails the next settle()
    first_->aside_state(copy, s.regions);
    s.stream = first_->stream();
    second_->stage.aside_state(copy, s.peer_regions);
    s.peer_stream = second_->stage.stream();
    s.peer_device = second_->stage.device();
}

std::vector<model::ConversationCells> Model::cells(int64_t positions) const {
    std::vector<model::ConversationCells> all;
    for (const Stage* s : stages_)
        for (int l = 0; l < s->n_caches(); ++l) {
            const Cache c = s->cache(l);
            all.push_back(basalt::oldgpu::cells_of(s->device(), positions, 2, kSdsaHeadDim, {{c.kv, kKvRowBytes}, {c.idx, kIdxRowBytes}}));
        }
    return all;
}

bool Model::copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) {
    for (const Stage* s : stages_)
        if (s->device() == device) return basalt::oldgpu::copy_cells(device, s->stream(), to, from, bytes, to_host);
    return false;
}

uint64_t Model::weights_in_file() const {
    uint64_t n = 0;
    for (const Stage* s : stages_) n += s->experts().in_file_bytes();
    return n;
}

model::ModelSession::ExpertCounts Model::expert_counts() const {
    model::ModelSession::ExpertCounts c;
    for (const Stage* s : stages_) c.hits += s->experts().hits(), c.lookups += s->experts().lookups();
    return c;
}

std::vector<model::ModelSession::CardExperts> Model::card_experts() const {
    std::vector<model::ModelSession::CardExperts> v;
    for (const Stage* s : stages_)
        for (const auto& side : s->experts().sides()) v.push_back({side->device(), side->card.places(), static_cast<uint64_t>(side->card.bytes())});
    return v;
}

std::vector<model::ModelSession::CardKv> Model::card_kv() const {
    std::vector<model::ModelSession::CardKv> v;
    for (const Stage* s : stages_) v.push_back({s->device(), s->kv_bytes()});
    return v;
}

model::WeightPlaces Model::weight_places() const {
    model::WeightPlaces w;
    for (const Stage* s : stages_) {
        w.experts_vram += static_cast<uint64_t>(s->experts().bytes());
        w.experts_ram += s->experts().held_bytes();
        w.experts_file += s->experts().in_file_bytes();
    }
    if (const TensorRef* t = pack_.find("token_embd")) w.trunk_host = t->bytes;
    return w;
}

}  // namespace basalt::models::mistral5::oldgpu
