// src/models/mistral5/oldgpu/model.cpp - see model.hpp.
#include "models/mistral5/oldgpu/model.hpp"

#include "backend/common/cpu_expert_run.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/system.hpp"
#include "models/mistral5/meta.hpp"
#include "models/mistral5/oldgpu/attend_part.hpp"
#include "models/mistral5/vision.hpp"
#include "oldgpu/cells.hpp"
#include "oldgpu/fit.hpp"
#include "oldgpu/window.hpp"

#include <algorithm>
#include <cstdio>
#include <utility>

namespace basalt::models::mistral5 {

// --draft-vocab, as Basalt's model.cpp has it: that file is left out here (cmake/oldgpu_kept.cmake), and nothing reads the list yet
std::string& draft_vocab_file() {
    static std::string path;
    return path;
}

}  // namespace basalt::models::mistral5

namespace basalt::models::mistral5::oldgpu {

namespace {

constexpr int64_t kContext = 32768;   // without --max-context
constexpr int kLeastChunk = 512;      // a card too small for this many rows of a prompt at a time is refused
// The shortest chunk with which `--gpu-mode auto` still takes a helper card. A chat pays for a turn and for writing every time
// and for a cold read once: with 1,024 rows at a context of 196,608 the helper read turns of 285 and 601 tokens 11 and 40 %
// faster than the split and wrote 7 to 11 % faster, and a cold 12,000-token prompt 26 % slower; with 4,096 rows at 131,072 and
// with 2,048 rows at 175,000 it was faster in all three (RTX 3070 + RTX 2070 SUPER, c9582208d and this commit's parent).
constexpr int kHelperChunk = 1024;
constexpr int64_t kContextStep = 1024;   // a context named in a message is a multiple of it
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

bool free_on(int device, uint64_t& free, std::string& err) {
    const core::OnDevice on(device);
    size_t f = 0, all = 0;
    const cudaError_t e = core::gpu_mem_info(&f, &all);
    free = f;
    if (e != cudaSuccess) err = std::string("free memory: ") + cudaGetErrorString(e);
    return e == cudaSuccess;
}

/// `why` stays empty when the card holds the stage for this context, and the helper, if there is one, enough experts to be worth it.
bool fits(const Stage::Setup& s, std::string& why, std::string& err) {
    Stage::Need need;
    uint64_t main = 0, helper = 0;
    if (!Stage::need(s, need, err) || !free_on(s.device, main, err) || (s.helper >= 0 && !free_on(s.helper, helper, err))) return false;
    const uint64_t experts = static_cast<uint64_t>(s.pack->geo.n_expert) * s.pack->experts.front().blob_bytes;
    if (need.main + s.keep_free > main)
        why = "blocks " + std::to_string(s.first) + " to " + std::to_string(s.last - 1) + " take " + gib(need.main + s.keep_free) + " on card " + std::to_string(s.device) +
              " with a context of " + std::to_string(s.context) + " and " + std::to_string(s.chunk) + " rows of a prompt at a time, and " + gib(main) + " are free";
    else if (s.helper >= 0 && need.helper + HeadPart::bytes(output_matrix(*s.pack, s.file)) + s.keep_free + experts > helper)
        why = "the helper has room for less than a layer's experts, " + gib(helper) + " free";
    return true;
}

/// Gives the stages the longest prompt chunk with which each fits its card, halves of `chunk` down to `least`. `why` is empty
/// when there is one. A chunk borrows where its card has room for that, too, which takes a little more; a shorter one would
/// borrow sooner, but every chunk uploads the experts off the card again, and that costs a prompt more than they bring.
bool fit_chunk(const std::vector<Stage::Setup*>& stages, int chunk, int least, std::string& why, std::string& err) {
    bool read = true;
    (void) basalt::oldgpu::halve_to_fit(chunk, least, [&](int rows) {
        why.clear();
        for (Stage::Setup* s : stages) {
            s->chunk = rows, s->lends = false;
            read = read && fits(*s, why, err);
            if (!read || !why.empty()) break;
        }
        return !read || why.empty();
    });
    if (!read || !why.empty()) return read;
    for (Stage::Setup* s : stages) {
        std::string no;
        s->lends = s->chunk > Stage::kPiece;
        if (s->lends && !fits(*s, no, err)) return false;
        s->lends = s->lends && no.empty();
    }
    return true;
}

/// The line of a start that says which chunk a card has and why: on a card near its limit a few dozen MiB decide it.
bool say_chunk(const Stage::Setup& s, int asked, std::string& err) {
    const auto mib = [](uint64_t b) { return static_cast<long long>((b + (1 << 20) - 1) >> 20); };
    uint64_t free = 0;
    const auto needs = [&](int rows, bool lends, uint64_t& n) {
        Stage::Setup t = s;
        Stage::Need need;
        t.chunk = rows, t.lends = lends;
        if (!Stage::need(t, need, err)) return false;
        n = need.main + s.keep_free;
        return true;
    };
    uint64_t own = 0, lent = 0, longer = 0;
    const bool may = s.chunk > Stage::kPiece, more = s.chunk < asked;
    const int next = std::min(asked, 2 * s.chunk);
    if (!free_on(s.device, free, err) || !needs(s.chunk, false, own) || (may && !needs(s.chunk, true, lent)) || (more && !needs(next, false, longer))) return false;
    std::string why = s.lends ? "borrowed from the experts, " + std::to_string(mib(lent)) + " MiB needed" : "memory of its own, " + std::to_string(mib(own)) + " MiB needed";
    if (may && !s.lends) why += " (borrowing needs " + std::to_string(mib(lent)) + ")";
    if (more) why += "; " + std::to_string(next) + " tokens need " + std::to_string(mib(longer));
    basalt::log::info("basalt mistral5", "card %d: prompt chunks of %d tokens, %s, %lld MiB free, with the whole K/V and the reserve", s.device, s.chunk, why.c_str(), static_cast<long long>(free >> 20));
    return true;
}

/// Whether `context` fits with prompt chunks of `rows`.
bool holds_context(std::vector<Stage::Setup> stages, int64_t context, int rows) {
    std::string why, err;
    std::vector<Stage::Setup*> v;
    for (Stage::Setup& s : stages) s.context = context, v.push_back(&s);
    return fit_chunk(v, rows, kLeastChunk, why, err) && why.empty() && v.front()->chunk == rows;
}

/// The longest context up to `most` that fits with prompt chunks of `rows`, 0 for none.
int64_t longest_context(const std::vector<Stage::Setup>& stages, int64_t most, int rows) {
    return basalt::oldgpu::largest_to_fit(kContextStep, most, [&](int64_t context) { return holds_context(stages, context, rows); });
}

/// The first block of the second card: the MoE layers divide as the shares do.
int cut_blocks(const Geometry& g, double first_share) {
    const int moe = std::clamp(static_cast<int>(first_share * g.n_moe + 0.5), 1, g.n_moe - 1);
    int b = 0;
    while (g.blocks[static_cast<size_t>(b)].moe < moe) ++b;
    return b;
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
        // the first card's thread takes a copy set aside without asking how its chunk ended: a stopped read does not cut that one short
        const bool ok = skip || (stage.take_streams(in, j.rows, err) && stage.forward(j.rows, j.pos, true, j.cores, err, j.aside < 0) && (j.aside < 0 || stage.set_aside(j.aside, err)) && stage.drain(err));
        lock.lock();
        if (!ok) failed_ = err;
        ++done_;
        cv_.notify_all();
    }
}

model::Result Model::plan(const model::LoadRequest& req, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    const auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "mistral5: " + e}; };
    if (req.paths.empty()) return fail("no model path");
    if (req.sessions > kMostChats) return {model::Status::Refused, "mistral5: at most " + std::to_string(kMostChats) + " slots on these cards"};
    if (req.vision && req.sessions > 1) return {model::Status::Refused, "mistral5: pictures are read with one conversation: --max-running 1, or without --vision"};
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
    s.fp8_kv = req.kv == "fp8";
    s.chats = std::max(1, req.sessions);
    s.window = window_ = std::clamp(req.spec, 1, kWindow);
    // every chunk brings up most of the experts off the card, so a long prompt goes in fewer; a short context keeps the room
    const bool given = req.prompt_chunk > 0;
    const int chunk = static_cast<int>(std::min<int64_t>(given ? req.prompt_chunk : context_ > kLongChunk ? kLongChunk : kChunk, context_));
    const int reserve = req.vram_reserve_given ? req.vram_reserve_mib : models::old_gpu_reserve_mib(models::kMistral5Reserve.mib, platform::gpu_memory_pages());
    s.cpu_share = req.prefill_cpu_share;
    backend::common::set_cpu_threads(req.pool_workers);
    s.keep_free = static_cast<uint64_t>(std::max(0, reserve)) << 20;
    s.keep_free += core::pin_mapping_bytes(pack_.experts_range.bytes);   // the tables of the experts held in page-locked RAM
    if (!rank_experts(req.expert_profile, pack_, s.ranked, err_)) return fail(err_);
    if (req.vision) {
        // the tower waits in RAM; the first card's last expert places are what a picture borrows
        const core::OnDevice on(s.device);
        std::string why;
        if (!pictures_.open(pack_.file.range("vision/mmproj"), g.n_embd, static_cast<int>(std::max(1u, std::thread::hardware_concurrency() / 2)), why))
            return fail("--vision: " + why);
        basalt::log::warn("basalt mistral5", "pictures: untested, no picture was read with this model on an old-GPU build yet; its answers about pictures may be wrong");
    }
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
        if (req.gpus.mode == program::GpuMode::Auto) {
            const int64_t shorter = helper ? 0 : basalt::oldgpu::shorter_context(kContextStep, context_, [&](int64_t c) { return holds_context({s}, c, kChunk); });
            const std::string hint = shorter > 0 ? "; --max-context " + std::to_string(shorter) + " or less leaves room for the second card as a helper, which reads follow-up turns faster" : "";
            basalt::log::info("basalt mistral5", "gpu-mode auto: %s%s", helper ? "peer" : ("split, " + why).c_str(), hint.c_str());
        }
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
        if (s.chunk < std::min(chunk, kChunk)) {
            const int64_t longest = longest_context(setups, context_, chunk);
            const std::string better = longest > 0 ? "; --max-context " + std::to_string(longest) + " gives up the longer context and keeps the speed" : "";
            basalt::log::warn("basalt mistral5", "a context of %lld tokens leaves VRAM for %d tokens of a prompt at a time, not %d: a longer prompt can take several times as long%s",
                              static_cast<long long>(context_), s.chunk, chunk, better.c_str());
        }
    }
    chunk_ = s.chunk;
    if (given && chunk_ < chunk) basalt::log::warn("basalt mistral5", "--prefill %d does not fit: prompt chunks of %d tokens", chunk, chunk_);
    if (!say_chunk(s, chunk, err_) || (split && !say_chunk(later, chunk, err_))) return fail(err_);
    if (split) two_cards_ = "split:" + std::to_string(g.blocks[static_cast<size_t>(s.last)].moe) + "/" + std::to_string(g.n_moe);
    else if (helper) two_cards_ = "peer";
    if (req.hold_checkpoints) {
        const core::OnDevice on(s.device);
        req.hold_checkpoints(static_cast<uint64_t>(g.gdp_layers()) * state_layout(g.gdp).block() * sizeof(float), context_);
    }
    if (pictures_.opened()) {
        const int side = pictures_.image_size();
        s.picture_bytes = pictures_.region_bytes(plan_image(side, side, side));
        basalt::log::info("basalt mistral5", "pictures: the vision tower waits in RAM (%.2f GiB); a picture borrows up to %.0f MiB of card %d from the experts",
                          static_cast<double>(pictures_.host_bytes()) / kGiB, static_cast<double>(s.picture_bytes) / 1048576.0, s.device);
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
        basalt::log::info("basalt mistral5", "card %d: %d blocks, experts: %lld of %lld in VRAM (%.2f GiB), %.2f GiB held in RAM, context %lld, %s KV %.2f of %.2f GiB, %lld of the experts' places lent to prompt chunks over %d tokens",
                          t->device(), t->blocks(), static_cast<long long>(t->experts().slots()), static_cast<long long>(t->experts().total()),
                          static_cast<double>(t->experts().bytes()) / kGiB, static_cast<double>(t->experts().held_bytes()) / kGiB, static_cast<long long>(context_), t->fp8_kv() ? "fp8" : "fp16",
                          static_cast<double>(t->kv_bytes()) / kGiB, static_cast<double>(t->most_kv_bytes()) / kGiB,
                          static_cast<long long>(t->experts().lendable()), Stage::kPiece);
    if (s.chats > 1)
        basalt::log::info("basalt mistral5", "%d conversations: a recurrent state of %.0f MiB each on the cards and as much kept free for its checkpoint; their K/V share one context's room; "
                          "while several write, each writes a token a pass%s",
                          s.chats, static_cast<double>(static_cast<uint64_t>(g.gdp_layers()) * state_layout(g.gdp).block() * sizeof(float)) / 1048576.0,
                          window_ > 1 ? ", and the lookup windows of --spec are for one that writes alone" : "");
    if (helper)
        for (const auto& side : first_->experts().sides())
            basalt::log::info("basalt mistral5", "card %d%s: %lld experts, %.0f%% of a prompt's uploads", side->device(), side->helper() ? " (experts only)" : "",
                              static_cast<long long>(side->card.places()), 100.0 * side->link);
    return {};
}

model::Result Model::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (stages_.empty()) return {model::Status::Error, "mistral5: the model is not planned"};
    const char* kv = first_->fp8_kv() ? "fp8" : "fp16";
    if (req.sessions <= 1) {   // one conversation: the model itself, and nothing ever selects
        sessions.push_back(model::make_conversation_session(*this, kv));
        return {};
    }
    chats_.assign(static_cast<size_t>(req.sessions), Chat{});
    for (int i = 0; i < req.sessions; ++i) {
        slots_.push_back(model::conversation_slot(*this, *this, i));
        sessions.push_back(model::make_slot_session(*slots_.back(), *this, i, kv));
    }
    return {};
}

bool Model::select(int slot) {
    if (slot == chat_) return true;
    if (slot < 0 || slot >= static_cast<int>(chats_.size())) return err_ = "no such conversation", false;
    if (!settle()) return false;   // a second card runs a chunk behind
    chats_[static_cast<size_t>(chat_)] = {pos_, read_to_, written_, reading_, rounded_};
    for (Stage* s : stages_) s->select(slot);
    const Chat& c = chats_[static_cast<size_t>(slot)];
    pos_ = c.pos, read_to_ = c.read_to, written_ = c.written, reading_ = c.reading, rounded_ = c.rounded;
    chat_ = slot;
    last_rows_ = decoded_ = 0;   // the chunk's buffers hold another conversation's rows by now
    aside_next_ = -1;
    return true;
}

bool Model::feed_slots(std::span<const model::SlotRows> rows) {
    if (chats_.empty()) return err_ = "this start feeds one conversation at a time", false;
    if (!end_pictures()) return false;
    pieces_.clear(), pieces_tokens_.clear();
    for (const model::SlotRows& r : rows) {
        const bool twice = std::any_of(pieces_.begin(), pieces_.end(), [&](const Stage::ChatRows& p) { return p.chat == r.slot; });
        if (r.n != 1 || twice) return err_ = "a feed of several conversations has one written token of each", false;
        if (!select(r.slot)) return false;
        if (pos_ + 1 > context_) return err_ = "a feed outside the context", false;
        read_to_ = 0, ++written_;
        if (!hold_kv(pos_ + 1, written_ >= kLongAnswer)) return false;   // its room before anything of the feed is computed
        pieces_.push_back({r.slot, pos_, 1});
        pieces_tokens_.push_back(r.tokens[0]);
    }
    const int n = static_cast<int>(pieces_.size());
    if (n < 1 || n > kMostChats) return err_ = "a feed of several conversations outside its rows", false;
    Stage& s = *first_;
    if (!s.embed(pieces_tokens_.data(), n, 0, err_) || !s.forward(n, 0, false, false, err_, true, pieces_)) return false;
    if (second_) {   // the rows of all conversations cross in one transfer
        float* across = second_->buffer(err_);
        if (across == nullptr || !s.give_streams(across, n, err_)) return false;
        if (!second_->settle(err_) || !second_->stage.take_streams(across, n, err_) || !second_->stage.forward(n, 0, false, false, err_, true, pieces_)) return false;
    }
    together_.assign(chats_.size(), -1);
    for (int row = 0; const Stage::ChatRows& p : pieces_) {
        if (!select(p.chat)) return false;   // the stages are on the last conversation, as this is at the end
        ++pos_;
        together_[static_cast<size_t>(p.chat)] = row++;
    }
    return true;
}

void Model::trim(int64_t positions) {
    // one conversation keeps its room until a shorter one has written kLongAnswer tokens (feed): nobody else wants it.
    // With several, what this one has past `positions` is another's room at once; one that left the cards keeps its first step.
    if (!chats_.empty()) (void) hold_kv(std::max<int64_t>(positions, 1), true, true);
}

bool Model::reset() {
    std::string dropped;   // a failed prompt's state goes with it
    if (second_) (void) second_->settle(dropped);
    if (!end_pictures()) return false;
    pos_ = read_to_ = last_rows_ = decoded_ = 0;
    for (Stage* s : stages_)
        if (!s->reset(err_)) return false;
    return true;
}

bool Model::hold_kv(int64_t positions, bool give_back, bool left) {
    refused_ = false;
    for (Stage* s : stages_) {
        if (!s->moves_kv(positions, give_back, left)) continue;
        if (!settle() || !s->hold_kv(positions, give_back, refused_, err_, left)) return false;   // a card before it may keep the cells it has grown
    }
    return true;
}

bool Model::encode_picture(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    namespace vision = basalt::vision;
    const size_t E = static_cast<size_t>(pack_.geo.n_embd);
    vision::Image img;
    std::vector<uint8_t> alpha;
    if (!vision::decode_image(data, bytes, img, err_, vision::kMaxImagePixels, &alpha)) return false;
    vision::over_white(img, alpha);
    const ImagePlan p = plan_image(img.w, img.h, pictures_.image_size());
    std::vector<float> planar, cells, line(E), last(E);
    preprocess(img, p, planar);
    // [IMG_BREAK]'s row as the projector has it, the release's own (llama.cpp reads it there), else the pack's token row as [IMG_END]'s
    if (pictures_.img_break().size() == E) line = pictures_.img_break();
    else if (!first_->token_row(pack_.geo.img_break, line.data(), err_)) return false;
    if (!first_->token_row(pack_.geo.img_end, last.data(), err_) || !settle()) return false;
    const core::OnDevice on(first_->device());
    const auto room = [this](uint64_t want) {
        std::string why;
        picture_loan_ = true;
        uint8_t* at = first_->lend_pictures(want, why);
        if (at == nullptr && !why.empty()) basalt::log::warn("basalt mistral5", "pictures: the experts' places were not lent (%s)", why.c_str());
        return at;
    };
    std::string why;
    if (!pictures_.encode(planar, p, room, cells, why)) {
        (void) end_pictures();
        return err_ = why, false;
    }
    if (cells.size() != static_cast<size_t>(p.rows) * static_cast<size_t>(p.cols) * E) return err_ = "the vision tower's rows are not the model's width", false;
    // the block: a line of cells, then the break's row, the end's after the last line
    n_rows = p.block_rows();
    rows.resize(static_cast<size_t>(n_rows) * E);
    float* o = rows.data();
    for (int y = 0; y < p.rows; ++y) {
        o = std::copy_n(cells.data() + static_cast<size_t>(y) * static_cast<size_t>(p.cols) * E, static_cast<size_t>(p.cols) * E, o);
        o = std::copy_n(y + 1 == p.rows ? last.data() : line.data(), E, o);
    }
    grid = {};
    return true;
}

bool Model::end_pictures() {
    if (!picture_loan_) return true;
    picture_loan_ = false;
    const core::OnDevice on(first_->device());
    pictures_.done();
    return first_->end_pictures(err_);
}

bool Model::feed(const int32_t* tokens, int n, bool prompt) {
    if (!end_pictures()) return false;
    if (!prompt) read_to_ = 0;
    written_ = prompt ? 0 : written_ + n;
    refused_ = false;
    if (n > 0 && pos_ + n <= context_ && !hold_kv(std::min(std::max(pos_ + n, read_to_), context_), written_ >= kLongAnswer)) return aside_next_ = -1, false;
    last_rows_ = decoded_ = 0;
    if (!advance(tokens, n, prompt)) {
        aside_next_ = -1;
        // the second card may still be at an earlier chunk, and a checkpoint that comes back next must not meet its writes
        std::string dropped;
        if (second_ && !second_->settle(dropped) && err_ == model::kReadStopped) err_ = dropped;   // a fault there outweighs the stop here
        return false;
    }
    together_.clear();
    pos_ += n;
    last_rows_ = n;
    decoded_ = prompt ? 0 : n;
    return true;
}

bool Model::advance(const int32_t* tokens, int n, bool prompt) {
    if (n < 1 || n > chunk_ || pos_ + n > context_) return err_ = "a feed outside the chunk or the context", false;
    if (!prompt && n > window_) return err_ = "this runtime decodes up to " + std::to_string(window_) + " tokens at a time", false;
    Stage& s = *first_;
    const bool cores = prompt && (rounded_ || n > Stage::kFewRows);
    const int aside = prompt ? std::exchange(aside_next_, -1) : -1;
    if (!s.embed(tokens, n, pos_, err_) || !s.forward(n, pos_, prompt, cores, err_) || (aside >= 0 && !s.set_aside(aside, err_))) return false;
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

int Model::fed_row(int row) {
    // after a feed of several conversations this one's token is one row among theirs
    const int mine = together_.empty() ? -1 : together_[static_cast<size_t>(chat_)];
    if (mine >= 0 && row == 0) return mine;
    if (together_.empty() && row >= 0 && row < last_rows_) return row;
    return err_ = "logits of a row that was not fed", -1;
}

bool Model::logits(int row, std::vector<float>& out) {
    if ((row = fed_row(row)) < 0) return false;
    out.resize(static_cast<size_t>(pack_.geo.n_vocab));
    return stages_.back()->logits(row, head_rest_.get(), out.data(), err_);
}

bool Model::shortlist(int row, int n, float temperature, model::ShortList& out) {
    if ((row = fed_row(row)) < 0) return false;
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
            all.push_back(basalt::oldgpu::cells_of(s->device(), positions, 2, kSdsaHeadDim, {{c.kv, kv_row_bytes(c.fp8)}, {c.idx, kIdxRowBytes}}, c.fp8 ? 2 : 0));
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
