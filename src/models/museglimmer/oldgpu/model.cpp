// src/models/museglimmer/oldgpu/model.cpp - see model.hpp.
#include "models/museglimmer/oldgpu/model.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/vision/preprocess.hpp"
#include "basalt/vision/video.hpp"
#include "models/museglimmer/meta.hpp"
#include "oldgpu/cells.hpp"
#include "oldgpu/pack_form.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <thread>
#include <utility>

namespace basalt::models::museglimmer::oldgpu {

namespace {

constexpr int64_t kContext = 32768;   // without --max-context
constexpr int kReserveMib = 256;      // a card leaves free without --vram-reserve-mib
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr int kUsualPatches = 4096;   // a picture of 1,024 cells (896 x 896 pixels): what a start with --vision keeps room for
constexpr uint64_t kTowerSpare = 64ull << 20;   // free beside the tower's region while it works

std::string gib(uint64_t b) {
    char t[32];
    std::snprintf(t, sizeof t, "%.2f GiB", static_cast<double>(b) / kGiB);
    return t;
}

/// Whether two cards are of one kind, and so equally fast.
bool alike(int a, int b) {
    cudaDeviceProp p, q;
    return cudaGetDeviceProperties(&p, a) == cudaSuccess && cudaGetDeviceProperties(&q, b) == cudaSuccess && std::strcmp(p.name, q.name) == 0 &&
           p.multiProcessorCount == q.multiProcessorCount && p.memoryBusWidth == q.memoryBusWidth;
}

bool free_bytes(int device, uint64_t& bytes, std::string& err) {
    const core::OnDevice on(device);
    size_t f = 0, all = 0;
    if (!good(cudaMemGetInfo(&f, &all), "free memory", err)) return false;
    bytes = f;
    return true;
}

}  // namespace

Model::~Model() {
    end_region();
    for (const auto& s : stages_) cudaStreamSynchronize(s->stream());
    for (Crossing& c : crossing_) {
        if (c.rows) cudaFreeHost(c.rows);
        if (c.given) cudaEventDestroy(c.given);
        if (c.taken) cudaEventDestroy(c.taken);
    }
}

std::vector<Stage::Setup> Model::stages_of(const Cut& cut, const model::LoadRequest& req) const {
    Stage::Setup s;
    s.pack = &pack_, s.file = map_.data();
    s.context = context_;
    s.chunk = static_cast<int>(std::min<int64_t>(cut.hosted > 0 ? kLongChunk : kChunk, context_));
    s.threads = req.pool_workers;
    s.half_cores = half_cores_;
    s.few_cores = half_cores_ && req.written_attention_cores;
    using basalt::oldgpu::RowInputs;   // --row-inputs
    const RowInputs inputs = basalt::oldgpu::choose_row_inputs(req.row_inputs, cards_, cut.hosted, row_file_).form;
    s.few_codes = inputs != RowInputs::Fp32, s.few_fine = inputs == RowInputs::Int16;
    s.window = windows(cut.draft ? std::clamp(req.spec, 1, kRows) : 1, s.chunk).copies;
    std::vector<Stage::Setup> v;
    for (int first = 0; first < pack_.geo.n_layers; first = s.last) {
        const size_t card = v.size();
        s.device = req.gpus.cards.empty() ? 0 : req.gpus.cards[card].device;
        s.first = first, s.last = card == 0 ? cut.first : pack_.geo.n_layers;
        s.hosted = card == 0 ? cut.hosted : 0;
        v.push_back(s);
    }
    return v;
}

basalt::oldgpu::Dflash2::Setup Model::drafter(int chunk, const Stage* last) const {
    const DraftGeometry& g = pack_.geo.draft;
    basalt::oldgpu::Dflash2::Setup d;
    basalt::oldgpu::Dflash2Shape& sh = d.shape;
    sh.layers = g.layers, sh.block = g.block, sh.mask_id = g.mask_id, sh.n_head = g.n_head, sh.n_kv = g.n_kv, sh.hd = g.hd, sh.n_ff = g.n_ff, sh.window = g.window;
    sh.conv_group = g.conv_group, sh.rank = g.rank, sh.top_k = g.top_k, sh.taps = kTaps, sh.eps = g.eps, sh.rope_base = g.rope_base;
    sh.width = pack_.geo.n_embd, sh.vocab = pack_.geo.n_vocab;
    d.pack = [all = tensors(pack_, map_.data())](const std::string& name, basalt::oldgpu::PackTensor& out) { return all("dflash." + name, out); };
    d.context = context_, d.chunk = chunk, d.half_cores = half_cores_;
    d.embed = [this](const int32_t* tokens, int rows, float* out, std::string& err) { return embedding_rows(pack_, map_.data(), tokens, rows, out, err); };
    if (last == nullptr) return d;
    d.device = last->device(), d.stream = last->stream(), d.head = &last->head_matrix();
    for (int j = 0; j < kTaps; ++j) d.crossing += kTapLayers[j] < last->first();
    return d;
}

bool Model::choose(const model::LoadRequest& req, Cut& cut) {
    const int layers = pack_.geo.n_layers;
    const auto& cards = req.gpus.cards;
    const uint64_t keep = static_cast<uint64_t>(std::max(0, req.vram_reserve_given ? req.vram_reserve_mib : kReserveMib)) << 20;
    uint64_t room[2] = {}, need[2] = {};
    for (size_t i = 0; i < std::clamp<size_t>(cards.size(), 1, 2); ++i) {
        if (!free_bytes(cards.empty() ? 0 : cards[i].device, room[i], err_)) return false;
        room[i] -= std::min(room[i], keep + (i == 0 ? tower_room_ : 0));
    }
    const auto fits = [&](const Cut& c, bool& yes) {
        const auto stages = stages_of(c, req);
        yes = true;
        for (size_t i = 0; i < stages.size(); ++i) {
            if (!Stage::need(stages[i], need[i], err_)) return false;
            if (c.draft && i + 1 == stages.size()) {
                uint64_t bytes = 0, context = 0;   // the context once more: the server's copy, which a checkpoint leaves by
                if (!basalt::oldgpu::Dflash2::need(drafter(stages[i].chunk, nullptr), bytes, err_, &context)) return false;
                need[i] += bytes + context;
            }
            yes = yes && need[i] <= room[i];
        }
        return true;
    };
    const bool wanted = req.draft && pack_.geo.draft.layers > 0, split = cards.size() > 1;
    int most = split ? layers - 1 : layers, least = split ? 1 : layers;
    if (split && req.gpus.given.size() == 2) most = least = std::clamp(static_cast<int>(req.gpus.given[0] * layers + 0.5), 1, layers - 1);
    // The first card takes all it has room for. Two of a kind share evenly: they take turns with a token wherever the cut is,
    // but read a prompt at the same time.
    const int from = split && least < most && alike(cards[0].device, cards[1].device) ? layers / 2 : most;
    std::vector<int> firsts(static_cast<size_t>(most - least + 1));   // the cuts, best first
    std::iota(firsts.rbegin(), firsts.rend(), least);
    std::stable_sort(firsts.begin(), firsts.end(), [&](int a, int b) { return std::abs(a - from) < std::abs(b - from); });
    for (const bool draft : {true, false}) {
        if (draft && !wanted) continue;
        for (int hosted = 0; hosted <= most; ++hosted)
            for (const int first : firsts) {
                if (first < hosted) continue;
                bool yes = false;
                if (!fits({first, hosted, draft}, yes)) return false;
                if (!yes) continue;
                cut = {first, hosted, draft};
                if (wanted && !draft) basalt::log::warn("basalt museglimmer", "no room for the drafter beside the model: decoding without it");
                return true;
            }
    }
    err_ = "a context of " + std::to_string(context_) + " needs " + gib(need[0] + need[1]) + " even with every MLP in host memory, and " + gib(room[0] + room[1]) +
           " are free; use a smaller --max-context";
    return false;
}

model::Result Model::plan(const model::LoadRequest& req, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    const auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "museglimmer: " + e}; };
    if (req.paths.empty()) return fail("no model path");
    if (req.sessions > 1) return {model::Status::Refused, "museglimmer: one slot only on this card"};
    if (!open_pack(req.paths.front(), pack_, err_)) return fail(err_);
    const Geometry& g = pack_.geo;
    desc_.arch = kArch;
    desc_.n_layers = g.n_layers, desc_.n_embd = g.n_embd, desc_.n_vocab = g.n_vocab;
    desc_.context_length = g.context_length;
    context_ = req.max_context > 0 ? req.max_context : kContext;
    if (g.context_length > 0 && context_ > g.context_length)
        return fail("--max-context " + std::to_string(context_) + " is over the model's " + std::to_string(g.context_length));
    auto map = platform::MappedFile::open_ro(req.paths.front(), &err_);
    if (!map) return fail(err_);
    map_ = std::move(*map);

    if (!embedding_known(pack_, map_.data(), err_)) return fail(err_);

    std::vector<int> devices{0};
    if (!req.gpus.cards.empty()) devices.clear();
    for (const model::GpuCards::Card& c : req.gpus.cards) devices.push_back(c.device);
    half_cores_ = core::devices_tensor_cores(devices);
    cards_ = {half_cores_, core::devices_least_cc(devices)};
    row_file_ = {};
    for (const auto& [name, t] : pack_.tensors)   // what rounded rows read: --row-inputs auto
        if (t.shape.size() >= 2 && (name.rfind("blk.", 0) == 0 || name == "output.weight")) basalt::oldgpu::add_matrix(row_file_, basalt::oldgpu::block_type(t.type), t.bytes);
    if (req.vision && !open_pictures(req, devices.front())) return fail(err_);
    Cut cut;
    if (!choose(req, cut)) return fail(err_);
    const basalt::oldgpu::RowChoice rows = basalt::oldgpu::choose_row_inputs(req.row_inputs, cards_, cut.hosted, row_file_);
    for (const Stage::Setup& s : stages_of(cut, req)) {
        chunk_ = s.chunk, lookup_ = s.window, window_ = std::clamp(req.spec, 1, std::min(kRows, lookup_));
        stages_.push_back(std::make_unique<Stage>());
        if (!stages_.back()->open(s, err_)) return fail(err_);
        const std::string hosted = s.hosted > 0 ? ", " + std::to_string(s.hosted) + " of their MLPs in host memory" : "";
        basalt::log::info("basalt museglimmer", "card %d: layers %d-%d%s%s, context %lld, fp16 KV %s, written attention %s, row inputs %s", s.device, s.first, s.last - 1, hosted.c_str(),
                          s.last == g.n_layers ? " and the head" : "", static_cast<long long>(context_), gib(stages_.back()->kv_bytes()).c_str(), s.few_cores ? "cores" : "fp32",
                          basalt::oldgpu::row_inputs_text(rows.form, stages_.back()->dense_room().rounded(), stages_.back()->dense_room().matrices, basalt::oldgpu::few_names(stages_.back()->dense_room().few_types), rows.why).c_str());
    }
    if (stages_.size() > 1) two_cards_ = "split:" + std::to_string(cut.first) + "/" + std::to_string(g.n_layers);
    if (half_cores_ && req.written_attention_cores) { rounding_ = "written-attention"; }   // as the stages take it (stages_of)
    if (rows.form != basalt::oldgpu::RowInputs::Fp32) { rounding_ += rounding_.empty() ? "row-inputs" : ",row-inputs"; }
    if (stages_.size() > 1)
        for (Crossing& c : crossing_) {
            if (!good(cudaHostAlloc(reinterpret_cast<void**>(&c.rows), static_cast<size_t>(chunk_) * static_cast<size_t>(g.n_embd) * 8, cudaHostAllocPortable), "the cards' exchange", err_)) return fail(err_);
            const core::OnDevice first(stages_[0]->device());
            if (!good(cudaEventCreateWithFlags(&c.given, cudaEventDisableTiming), "an event", err_)) return fail(err_);
            const core::OnDevice second(stages_[1]->device());
            if (!good(cudaEventCreateWithFlags(&c.taken, cudaEventDisableTiming), "an event", err_)) return fail(err_);
        }
    if (cut.draft) {
        drafter_ = std::make_unique<basalt::oldgpu::Dflash2>();
        if (!drafter_->open(drafter(chunk_, stages_.back().get()), err_)) return fail(err_);
        works_ahead_ = stages_.size() > 1 && cut.hosted == 0;   // the CPU's part of a forward would hold up the window
        basalt::log::info("basalt museglimmer", "drafter: DFlash 2 on card %d, %d layers, blocks of %d, %s", stages_.back()->device(), g.draft.layers, g.draft.block, gib(drafter_->bytes()).c_str());
    }
    // What a window costs depends on the file's types, the cards, where they divide the layers and the form of a row's inputs:
    // it is timed, not written down, and kept for the next start of the same.
    if (drafter_ && window_ > 1 && !req.reproducible) {
        const std::string placed = "museglimmer " + std::to_string(cut.first) + "/" + std::to_string(g.n_layers) + " hosted " + std::to_string(cut.hosted) + " chunk " + std::to_string(chunk_) +
                                   " row inputs " + std::to_string(static_cast<int>(rows.form)) + (req.written_attention_cores ? " attention cores; " : "; ");
        const auto learned = [this](std::vector<double>& times, bool read) {   // the first card's work ahead goes by the same windows
            if (read) return plan_.times(times);
            read_clocks(), times = plan_.times();
            return true;
        };
        if (!model::window_prices(*this, window_, req.window_prices, placed + req.timed_on, prices_, learned)) return fail(err_);
        basalt::log::info("basalt museglimmer", "window prices: %s", model::prices_text(prices_, req.window_prices).c_str());
    }
    return {};
}

model::Result Model::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (stages_.empty()) return {model::Status::Error, "museglimmer: the model is not planned"};
    sessions.push_back(model::make_conversation_session(*this, "fp16"));
    return {};
}

bool Model::reset() {
    end_region();
    if (!settle()) return false;
    restored(0);
    return true;
}

void Model::restored(int64_t position) {
    pos_ = position, last_rows_ = head_rows_ = 0;
    block_ = {}, ahead_ = {};
}

bool Model::keep(int64_t position) {
    if (position == pos_) return true;
    if (position > pos_ || position <= pos_ - last_rows_) return err_ = "position " + std::to_string(position) + " is not in the last window, which ends at " + std::to_string(pos_), false;
    last_rows_ -= static_cast<int>(pos_ - position);
    pos_ = position;
    return true;
}

bool Model::settle() {
    for (const auto& s : stages_)
        if (!s->drain(err_)) return false;
    return true;
}

Stage::Tap Model::taps(const Stage& s, bool cores, int slot) {
    if (!drafter_) return {};
    return [this, cores, slot, from = &s == stages_.back().get() ? nullptr : s.stream()](int l, const float* x, int rows, std::string& err) {
        const int* at = std::find(std::begin(kTapLayers), std::end(kTapLayers), l);
        return at == std::end(kTapLayers) || drafter_->tap(static_cast<int>(at - kTapLayers), x, 0, rows, cores, from, slot, err);
    };
}

bool Model::first_part(const int32_t* tokens, int n, int64_t pos, bool cores, int slot, bool timed, bool pictures) {
    Stage& a = *stages_.front();
    Crossing& c = crossing_[slot];
    if (!a.embed(tokens, n, err_, pictures ? Stage::PictureRow([this, pos](int row) { return picture_row(pos + row); }) : Stage::PictureRow()) || !good(cudaEventSynchronize(c.taken), "the second card's work", err_)) return false;
    const core::OnDevice on(a.device());
    if (timed && !good(clocks_[0].begin(a.stream()), "a window's time", err_)) return false;
    if (!a.forward(n, pos, cores, taps(a, cores, slot), false, err_)) return false;
    return (!timed || good(clocks_[0].end(a.stream(), 0, n), "a window's time", err_)) && a.give(c.rows, n, c.given, err_);
}

// Every step only queues work, so the second card reads one chunk while the first reads the next.
bool Model::feed(const int32_t* tokens, int n, bool prompt) {
    if (n < 1 || n > chunk_ || pos_ + n > context_ || (!prompt && n > lookup_)) return err_ = "a feed outside the chunk or the context", false;
    Stage &a = *stages_.front(), &b = *stages_.back();
    const bool cores = prompt && long_, window = works_ahead_ && !prompt && n <= basalt::oldgpu::WorkAhead::kRows;
    end_region();   // a request's pictures are read: the tower's memory is the model's again
    const bool seen = prompt && !spans_.empty();
    // the drafter's taps end before the last layer, or its rows are read
    const bool unread = std::exchange(no_logits_, false) && prompt &&
                        (!drafter_ || std::find(std::begin(kTapLayers), std::end(kTapLayers), pack_.geo.n_layers - 1) == std::end(kTapLayers));
    if (window) judge(tokens[0]);
    const Ahead ready = std::exchange(ahead_, {});
    const bool done = window && ready.pos == pos_ && static_cast<size_t>(n) <= ready.tokens.size() && std::equal(tokens, tokens + n, ready.tokens.begin());
    const int slot = done ? ready.slot : static_cast<int>(crossed_++ % 2);   // of the rows on their way between the cards
    if (&a != &b) {
        Crossing& c = crossing_[slot];
        if (!done && !first_part(tokens, n, pos_, cores, slot, window, seen)) return false;
        const core::OnDevice on(b.device());
        if (!good(cudaStreamWaitEvent(b.stream(), c.given, 0), "the residual", err_) || (window && !good(clocks_[1].begin(b.stream()), "a window's time", err_)) ||
            (drafter_ && !drafter_->begin(n, cores, c.given, b.spare_rows(), slot, err_)) ||
            !b.take(c.rows, n, done ? static_cast<int>(ready.tokens.size()) : n, c.given, err_) || !good(cudaEventRecord(c.taken, b.stream()), "the second card's work", err_))
            return false;
    } else if (!a.embed(tokens, n, err_, seen ? Stage::PictureRow([&](int row) { return picture_row(pos_ + row); }) : Stage::PictureRow()) || (drafter_ && !drafter_->begin(n, cores, nullptr, nullptr, slot, err_))) {
        return false;
    }
    if (!b.forward(n, pos_, cores, taps(b, cores, slot), unread, err_) || (drafter_ && !drafter_->commit(n, pos_, cores, err_))) return false;
    const bool from_block = window && block_.has(tokens, n, pos_);
    if (!from_block) block_ = {};
    pos_ += n;
    last_rows_ = n, unread_ = unread;
    head_row_ = head_rows_ = 0;
    if (prompt) return true;
    head_rows_ = n;
    if (!b.head(0, n, err_)) return false;
    if (window) {
        const core::OnDevice on(b.device());
        if (!good(clocks_[1].end(b.stream(), 0, n), "a window's time", err_)) return false;
    }
    return !from_block || go_ahead(n, done);
}

bool Model::go_ahead(int n, bool done) {
    const size_t next = static_cast<size_t>(pos_ - block_.pos), first = next - static_cast<size_t>(n);   // in the block
    const int rows = static_cast<int>(std::min<int64_t>(
        plan_.ahead(block_.chance.data() + first + 1, static_cast<int>(block_.tokens.size() - first) - 1, n, done), context_ - pos_));
    if (rows < 1) return true;
    ahead_.pos = pos_, ahead_.slot = static_cast<int>(crossed_++ % 2);
    ahead_.tokens.assign(block_.tokens.begin() + static_cast<std::ptrdiff_t>(next), block_.tokens.begin() + static_cast<std::ptrdiff_t>(next) + rows);
    return first_part(ahead_.tokens.data(), rows, pos_, false, ahead_.slot, false);
}

void Model::read_clocks() {
    for (int card = 0; card < 2; ++card)
        clocks_[card].read([&](int64_t, int64_t rows, double us) { plan_.took(static_cast<basalt::oldgpu::WorkAhead::Card>(card), static_cast<int>(rows), us / 1e3); });
}

void Model::judge(int32_t token) {
    read_clocks();   // the last window has ended: its times are there
    const size_t at = static_cast<size_t>(std::max<int64_t>(pos_ - block_.pos, 0));
    while (block_.judged < at && block_.judged + 1 < block_.tokens.size()) {
        const size_t i = ++block_.judged;
        const bool held = i < at || token == block_.tokens[i];   // the window's drafts before pos_ were kept
        plan_.judged(block_.chance[i], held);
        if (!held) block_ = {};
    }
}

bool Model::have_head(int row) {
    if (row < 0 || row >= last_rows_) return err_ = "logits of a row that was not fed", false;
    if (unread_) return err_ = "logits of a prompt's rows that were read without them", false;
    if (row >= head_row_ && row < head_row_ + head_rows_) return true;
    head_row_ = row, head_rows_ = 1;
    return stages_.back()->head(row, 1, err_);
}

bool Model::logits(int row, std::vector<float>& out) {
    out.resize(static_cast<size_t>(pack_.geo.n_vocab));
    return have_head(row) && stages_.back()->logits(row - head_row_, out.data(), err_);
}

bool Model::likeliest(int row, int32_t& token) { return have_head(row) && stages_.back()->likeliest(row - head_row_, token, err_); }

bool Model::draft(int32_t anchor, int n, const std::function<bool(int, int)>&, int32_t* ids, float* chance, int& made) {
    const int room = static_cast<int>(std::clamp<int64_t>(context_ - pos_ - 1, 0, drafter_->drafts()));
    n = std::clamp(n, 0, room);
    if (!works_ahead_) return drafter_->draft(anchor, pos_, n, ids, chance, made, err_);
    judge(anchor);
    made = 0;
    if (ahead_.pos == pos_ && !ahead_.tokens.empty() && ahead_.tokens[0] == anchor) {   // the first card has the next window's rows
        made = std::min(n, static_cast<int>(ahead_.tokens.size()) - 1);
    } else {
        const int all = std::min(room, n + basalt::oldgpu::WorkAhead::kAhead);
        block_ = {pos_, std::vector<int32_t>(static_cast<size_t>(all) + 1, anchor), std::vector<float>(static_cast<size_t>(all) + 1, 1.0f), 0};
        const auto from = std::chrono::steady_clock::now();
        int got = 0;
        if (!drafter_->draft(anchor, pos_, all, block_.tokens.data() + 1, block_.chance.data() + 1, got, err_)) return false;
        if (got > 0) plan_.drafting_took(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count());
        block_.tokens.resize(static_cast<size_t>(got) + 1), block_.chance.resize(static_cast<size_t>(got) + 1);
        made = std::min(n, plan_.choose(block_.chance.data() + 1, got, n + 1).window - 1);
    }
    const auto at = static_cast<std::ptrdiff_t>(pos_ - block_.pos) + 1;
    std::copy_n(block_.tokens.begin() + at, made, ids);
    std::copy_n(block_.chance.begin() + at, made, chance);
    return true;
}

void Model::running_state(core::RunningState& s) const {
    const bool one = stages_.size() == 1;
    // the drafter's behind all layers', so that a saved state has the same bytes wherever the cards divide the layers
    stages_.front()->rings(s.regions);
    if (!one) stages_.back()->rings(s.peer_regions);
    if (drafter_) drafter_->rings(one ? s.regions : s.peer_regions);
    s.stream = stages_.front()->stream();
    if (one) return;
    s.peer_stream = stages_.back()->stream();
    s.peer_device = stages_.back()->device();
}

std::vector<model::ConversationCells> Model::cells(int64_t positions) const {
    std::vector<model::ConversationCells> all;
    const Geometry& g = pack_.geo;
    const size_t row = static_cast<size_t>(g.n_kv) * static_cast<size_t>(g.hd) * sizeof(uint16_t);
    for (const auto& s : stages_)
        for (const SegKv& c : s->full_cells()) all.push_back(basalt::oldgpu::cells_of(s->device(), positions, g.n_kv, g.hd, {{c.k, row}, {c.v, row}}));
    return all;
}

bool Model::copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) {
    for (const auto& s : stages_)
        if (s->device() == device) return basalt::oldgpu::copy_cells(device, s->stream(), to, from, bytes, to_host);
    return false;
}

std::vector<model::ModelSession::CardKv> Model::card_kv() const {
    std::vector<model::ModelSession::CardKv> v;
    for (const auto& s : stages_) v.push_back({s->device(), s->kv_bytes()});
    return v;
}

model::WeightPlaces Model::weight_places() const {
    model::WeightPlaces w;
    for (const auto& s : stages_) w.trunk_host += s->hosted_bytes();
    if (const TensorRef* t = pack_.find("token_embd.weight")) w.trunk_host += t->bytes;
    return w;
}

// ---- pictures and video ----------------------------------------------------------------------------------------------------

bool Model::open_pictures(const model::LoadRequest& req, int device) {
    const std::string& path = req.paths.front();
    const std::string how = "; attach one with tools/convert/convert.py --mmproj FILE --into PACK";
    core::ModelFile file;
    std::string why;
    if (!file.open(path, why)) return err_ = "--vision: " + path + " is no pack with a vision tower (" + why + ")" + how, false;
    const core::FileRange range = file.range("vision/mmproj");
    if (range.empty() || range.bytes == 0) return err_ = "--vision: the pack has no vision tower" + how, false;
    try {
        tower_file_ = std::make_unique<GgufFile>(range.path, range.offset, range.bytes);
    } catch (const std::exception& e) {
        return err_ = std::string("--vision: the pack's vision tower: ") + e.what(), false;
    }
    const GgufFile& f = *tower_file_;
    const MetaValue* kind = f.get("clip.vision.projector_type");
    if (kind == nullptr) kind = f.get("clip.projector_type");
    if (kind == nullptr || kind->s.rfind("muse-glimmer", 0) != 0)
        return err_ = "--vision: the pack's projector is " + (kind ? "'" + kind->s + "'" : std::string("of no named type")) + ", not Muse Glimmer's", false;
    const basalt::oldgpu::Tensors tensors = [&f](const std::string& name, basalt::oldgpu::PackTensor& out) {
        const TensorInfo* t = f.find(name);
        if (t == nullptr) return false;
        out.type = static_cast<int>(t->type), out.at = f.tensor_data(*t), out.bytes = tensor_payload_bytes(*t);
        return out.bytes != 0;
    };
    const auto number = [&f](const std::string& key) {
        const MetaValue* v = f.get(key);
        return v != nullptr && v->is_num() ? v->num() : 0.0;
    };
    Tower::Geometry g;
    if (!Tower::geometry(tensors, number, pack_.geo.n_embd, pack_.geo.rms_eps, g, why)) return err_ = "--vision: " + why, false;
    const core::OnDevice on(device);
    const unsigned cores = std::thread::hardware_concurrency();
    if (!tower_.open(g, tensors, true, true, half_cores_, static_cast<int>(std::max(1u, cores / 2)), why)) return err_ = "--vision: " + why, false;
    // The plan leaves a usual picture's region free, unless the start names what to leave free itself. A larger picture takes
    // what is free when it comes, and the CPU otherwise.
    const uint64_t usual = tower_.region_bytes(kUsualPatches) + tower_.beside_bytes() + kTowerSpare, most = tower_.region_bytes(g.max_patches()) + tower_.beside_bytes() + kTowerSpare;
    tower_room_ = req.vram_reserve_given ? 0 : usual;
    basalt::log::info("basalt museglimmer", "pictures: the vision tower waits in RAM (%s); a picture of %d cells takes %s of card %d while it is read, the largest %s%s",
                      gib(tower_.host_bytes()).c_str(), kUsualPatches / 4, gib(usual).c_str(), device, gib(most).c_str(),
                      req.vram_reserve_given ? "; --vram-reserve-mib says what stays free for it" : "; the plan keeps the first free");
    return true;
}

uint8_t* Model::region(uint64_t bytes) {
    end_region();
    return region_.plain(bytes, tower_.beside_bytes() + kTowerSpare);
}

void Model::end_region() {
    if (!region_.lent()) return;
    const core::OnDevice on(stages_.empty() ? 0 : stages_.front()->device());
    tower_.done();
    std::string why;
    (void) region_.give_back(nullptr, why);   // free memory: nothing of the conversation waited
}

const float* Model::picture_row(int64_t position) const {
    for (const model::PrefillImageSpan& sp : spans_)
        if (position >= sp.pos && position < sp.pos + sp.n_rows && sp.rows != nullptr) return sp.rows + (position - sp.pos) * pack_.geo.n_embd;
    return nullptr;
}

// A picture as the release's image processor reads it: over white, resized with Lanczos to whole cells of 28 pixels, at most
// max_image_tokens of them (the steps are Basalt's, models/museglimmer/vision).
bool Model::encode_picture(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    err_.clear();
    if (!tower_.opened()) return err_ = "started without --vision", false;
    basalt::vision::Image img;
    std::vector<uint8_t> alpha;
    if (!basalt::vision::decode_image(data, bytes, img, err_, basalt::vision::kMaxImagePixels, &alpha)) return false;
    vision::Rgb src;
    src.w = img.w, src.h = img.h, src.px = std::move(img.rgb);
    vision::composite_white(src, alpha);
    const vision::ImagePlan p = vision::plan_image(src.w, src.h, tower_.shape().max_image_tokens);
    const vision::Rgb pic = vision::resize_lanczos(src, p.w(), p.h());
    if (!settle()) return false;
    const core::OnDevice on(stages_.front()->device());
    if (!tower_.encode(pic, nullptr, 1, [this](uint64_t want) { return region(want); }, rows, err_)) return end_region(), false;
    n_rows = p.cells();
    grid = {};
    return true;
}

// A video as the release's video processor reads it: frames sampled at `fps` (at most max_frames, an even count), each pair
// resized to the video plan and encoded as one group whose time is its first frame's (Basalt's Session::encode_video).
bool Model::encode_video(const std::string& path, double fps, int max_frames, const std::function<bool(const std::vector<float>& rows, int n)>& group, int& groups,
                         model::ImageGrid& grid, std::vector<double>& times) {
    err_.clear();
    if (!tower_.opened()) return err_ = "started without --vision", false;
    const vision::Geometry& vg = tower_.shape();
    basalt::vision::VideoOptions vo;
    const int most = std::min(max_frames, vg.video_max_frames);
    const double rate = vision::sample_rate(fps, vg);
    vo.sample = [&](int64_t total, double src_fps) { return vision::sample_frames(total, src_fps, rate, most); };
    vo.source_size = true;
    vo.max_held_pixels = 1ll << 30;   // the frames at their own size, 3 GiB of RGB at most
    basalt::vision::Video v;
    if (!basalt::vision::read_video(path, vo, v, err_)) return false;
    const int n = static_cast<int>(v.indices.size()), w = v.canvas.w, h = v.canvas.h;
    const size_t frame_bytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3;
    if (n < 1 || v.frames.size() < frame_bytes * static_cast<size_t>(n)) return err_ = "a video of no frames", false;
    const vision::ImagePlan p = vision::plan_video(w, h, vg);
    const auto frame = [&](int i) {
        vision::Rgb f;
        f.w = w, f.h = h;
        f.px.assign(v.frames.begin() + static_cast<ptrdiff_t>(frame_bytes * static_cast<size_t>(i)), v.frames.begin() + static_cast<ptrdiff_t>(frame_bytes * static_cast<size_t>(i + 1)));
        return vision::resize_lanczos(f, p.w(vg.video_cell()), p.h(vg.video_cell()), vision::Lanczos::Pillow);
    };
    if (!settle()) return false;
    const core::OnDevice on(stages_.front()->device());
    std::vector<float> rows;
    for (int i = 0; i < n; i += 2) {
        const vision::Rgb a = frame(i), b = frame(std::min(i + 1, n - 1));
        if (!tower_.encode(a, &b, vg.video_pool, [this](uint64_t want) { return region(want); }, rows, err_)) return end_region(), false;
        if (!group(rows, p.cells())) return end_region(), err_ = "the video's rows could not be written", false;
    }
    groups = (n + 1) / 2;
    grid = {p.cols, p.rows};
    times.clear();
    for (int g = 0; g < groups; ++g) times.push_back(static_cast<double>(v.indices[static_cast<size_t>(2 * g)]) / (v.fps > 0 ? v.fps : 24.0));
    return true;
}

}  // namespace basalt::models::museglimmer::oldgpu
