// src/models/mistral5/oldgpu/drafter.cpp - see drafter.hpp.
#include "models/mistral5/oldgpu/drafter.hpp"

#include "backend/common/weight_memory.hpp"
#include "basalt/core/conversation_store.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/on_device.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

namespace basalt::models::mistral5::oldgpu {

using basalt::oldgpu::good;

namespace {

constexpr int kPieceRows = 512;    // of a chunk that are projected at once
constexpr int kHeldBlocks = 8;     // while no draft is asked for, written rows wait on the card for so many blocks' worth

}  // namespace

Drafter::~Drafter() {
    if (!apart_) return;   // (the stage is gone by now)
    const core::OnDevice on(device_);
    cudaStreamSynchronize(stream_);
    for (cudaEvent_t* of : {given_, taken_})
        for (int i = 0; i < 2; ++i)
            if (of[i] != nullptr) cudaEventDestroy(of[i]);
    cudaStreamDestroy(stream_);
}

bool Drafter::find(const std::string& path, const Pack& pack, std::string& err) {
    const Geometry& g = pack.geo;
    pack_ = &pack;
    const auto no = [&](const std::string& why) { return err = path + ": " + why, false; };
    core::ModelFile file;
    std::string why;
    if (!file.open(path, why) || !file.load_meta(why)) return no(why);
    const core::ModelFile::Section *section = file.find("dflash2"), *list = file.find("mtp/draft_vocab");
    if (section == nullptr) return no("no DFlash 2 block drafter (convert.py --drafter DIR --out FILE makes one)");
    auto map = platform::MappedFile::open_ro(path, &why);
    if (!map) return no(why);
    map_ = std::move(*map);
    if (section->offset > map_.size() || section->bytes > map_.size() - section->offset) return no("its dflash2 section lies outside the file");
    if (!block_.open(file.meta(), map_.data() + section->offset, section->bytes, static_cast<int64_t>(g.pattern.size()), g.n_embd, g.n_vocab, why, true)) return no(why);
    for (const int layer : block_.layers()) {
        const auto b = std::find_if(g.blocks.begin(), g.blocks.end(), [&](const mistral5::Block& x) { return x.layer == layer; });
        if (layer != static_cast<int>(g.pattern.size()) && (b == g.blocks.end() || b->kind == Kind::Mlp)) return no("its target layer " + std::to_string(layer) + " has no mixer");
    }
    output_ = pack.find("output");
    if (output_ == nullptr || output_->bytes != matrix_bytes(output_->type, g.n_vocab, g.n_embd)) return no("the model's output matrix has a type or a size without products here");
    row_.assign(static_cast<size_t>(g.n_vocab), -1);
    std::vector<uint8_t> words;
    if (list == nullptr) return no("no list of the tokens it may propose (mtp/draft_vocab)");
    if (!file.read("mtp/draft_vocab", words, why)) return no(why);
    ids_.resize(words.size() / sizeof(int32_t));
    std::memcpy(ids_.data(), words.data(), ids_.size() * sizeof(int32_t));
    listed_ = static_cast<int>(ids_.size());
    for (int i = 0; i < listed_; ++i) {
        const int32_t t = ids_[static_cast<size_t>(i)];
        if (t < 0 || t >= g.n_vocab) return no("mtp/draft_vocab names token " + std::to_string(t));
        row_[static_cast<size_t>(t)] = i;
    }
    ids_.resize((ids_.size() + kNoted + 127) / 128 * 128, -1);   // the int8 products take rows by 128
    form_ = "drafter " + std::to_string(core::conversation_store_hash_file(path, 1));
    return true;
}

basalt::oldgpu::Dflash2::Setup Drafter::setup(int chunk, int64_t context) const {
    basalt::oldgpu::Dflash2::Setup s;
    s.shape = block_.shape(), s.pack = block_.tensors(), s.context = context;
    s.chunk = static_cast<int>(std::min<int64_t>({chunk, s.shape.window, context})), s.piece = std::min(kPieceRows, s.chunk);
    s.hold = std::min(s.piece, kHeldBlocks * s.shape.block);
    s.head_rows = static_cast<int64_t>(ids_.size());
    return s;
}

bool Drafter::need(int chunk, int64_t context, uint64_t& bytes, uint64_t& context_bytes, std::string& err) {
    if (!basalt::oldgpu::Dflash2::need(setup(chunk, context), bytes, err, &context_bytes)) return false;
    mem_.counting = true;
    const bool counted = head(err);
    mem_.counting = false;
    bytes += mem_.counted() + mem_.room.bytes();
    return counted;
}

bool Drafter::head(std::string& err) {
    const int E = pack_->geo.n_embd;
    const size_t row = matrix_bytes(output_->type, 1, E), n = ids_.size();
    head_.type = output_->type, head_.n_out = static_cast<int>(n), head_.n_in = E, head_.tail = matrix_tail(head_.type, E);
    mem_.room.rows = block_.shape().block;
    mem_.room.need(head_.type, E);
    if (!mem_.take(rows_, n * row + head_.tail, "the drafter's head", err) || !mem_.take_host(rows_h_, static_cast<size_t>(kNoted) * row, err)) return false;
    if (mem_.counting) return true;
    std::vector<uint8_t> rows(n * row + head_.tail, 0);
    for (size_t i = 0; i < static_cast<size_t>(listed_); ++i) std::memcpy(rows.data() + i * row, file_ + output_->offset + static_cast<size_t>(ids_[i]) * row, row);
    head_.w = rows_;
    if (!good(cudaMemcpy(rows_, rows.data(), rows.size(), cudaMemcpyHostToDevice), "the drafter's head", err) || !dense_.open(mem_.room, err)) return false;
    dense_.load(head_);
    return true;
}

bool Drafter::open(const Stage& last, int device, const uint8_t* file, int chunk, int64_t context, bool half_cores, std::string& err) {
    apart_ = device != last.device();
    if (apart_) {
        for (const int d : {last.device(), device}) {   // an event is recorded on the card it was made on
            const core::OnDevice on(d);
            for (cudaEvent_t& e : d == device ? taken_ : given_)
                if (!good(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "an event", err)) return false;
            if (d == device && !good(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "a stream", err)) return false;
        }
    } else {
        stream_ = last.stream();
    }
    leaving_ = apart_ ? &own_leaving_ : last.leaving();
    last_ = &last, file_ = file, half_cores_ = half_cores, device_ = mem_.device = device;
    const core::OnDevice on(device);
    size_t before = 0, after = 0, all = 0;
    cudaMemGetInfo(&before, &all);
    if (!head(err)) return false;
    cudaMemGetInfo(&after, &all);
    head_bytes_ = before > after ? before - after : 0;
    basalt::oldgpu::Dflash2::Setup s = setup(chunk, context);
    most_ = s.chunk;
    s.half_cores = half_cores, s.device = device_, s.stream = stream_, s.leaving = leaving_;
    for (const int layer : block_.layers()) s.crossing += apart_ || layer < last.first_layer();
    s.score = [this](const float* x, int rows, float* logits, int64_t& n, const int32_t*& ids, std::string& e) {
        n = head_.n_out, ids = ids_.data();
        return dense_.run(stream_, head_, x, logits, rows, half_cores_ && head_.int8, e);
    };
    s.embed = [this](const int32_t* tokens, int rows, float* out, std::string& e) {
        for (int r = 0; r < rows; ++r)
            if (!last_->token_row(tokens[r], out + static_cast<size_t>(r) * static_cast<size_t>(pack_->geo.n_embd), e)) return false;
        return true;
    };
    if (!drafter_.open(s, err)) return false;
    span_.open(s.shape.block, drafter_.cells());
    return true;
}

Stage::Tap Drafter::taps(int rows, int slot, cudaStream_t from) {
    // a long chunk's first rows lie before the drafter's window
    return [this, skip = std::max(0, rows - most_), slot, from](int layer, const float* x, int n, std::string& err) {
        const std::vector<int>& of = block_.layers();
        const auto j = std::find(of.begin(), of.end(), layer);
        return j == of.end() || drafter_.tap(static_cast<int>(j - of.begin()), x + static_cast<size_t>(skip) * static_cast<size_t>(pack_->geo.n_embd), 0, n - skip, half_cores_, from, slot, err);
    };
}

bool Drafter::forward_first(Stage& s, int rows, int64_t pos, bool prompt, bool cores, int slot, std::string& err) {
    return s.forward(rows, pos, prompt, cores, err, true, {}, taps(rows, slot, s.stream()));
}

bool Drafter::forward_apart(Stage& s, int rows, int64_t pos, bool prompt, bool cores, std::string& err) {
    const int n = std::min(rows, most_), slot = std::exchange(turn_, 1 - turn_);
    const int64_t first = pos + rows - n;
    const char* what = "the drafter's rows";
    if (!good(cudaEventSynchronize(taken_[slot]), what, err) || !s.forward(rows, pos, prompt, cores, err, true, {}, taps(rows, slot, s.stream()))) return false;
    if (const core::OnDevice on(s.device()); !good(cudaEventRecord(given_[slot], s.stream()), what, err)) return false;
    const core::OnDevice on(device_);
    if (!drafter_.begin(n, half_cores_, given_[slot], nullptr, slot, err) || !good(cudaEventRecord(taken_[slot], stream_), what, err)) return false;
    span_.follow(first, n);
    drafter_.forget(span_.from());
    // while drafts are asked for, the rows join beside the output head, which runs on the other card
    return drafter_.commit(n, first, half_cores_, err) && (!std::exchange(asked_, false) || prompt || drafter_.settle(err));
}

bool Drafter::forward_last(Stage& s, int rows, int64_t pos, bool prompt, bool cores, int slot, std::string& err, bool stops) {
    if (apart_) return forward_apart(s, rows, pos, prompt, cores, err);
    const int n = std::min(rows, most_);
    const int64_t first = pos + rows - n;
    if (!drafter_.begin(n, half_cores_, nullptr, s.spare_rows(), slot, err) || !s.forward(rows, pos, prompt, cores, err, stops, {}, taps(rows, slot, nullptr))) return false;
    span_.follow(first, n);
    drafter_.forget(span_.from());
    return drafter_.commit(n, first, half_cores_, err);   // a written window's rows wait for a draft: before the output head they would hold up its picks
}

bool Drafter::draft(int32_t anchor, int64_t pos, int n, int32_t* ids, float* chance, int& made, std::string& err) {
    made = 0;
    if (n < 1 || !span_.drafts_at(pos)) return true;
    asked_ = true;
    const core::OnDevice on(device_);
    note(&anchor, 1);
    drafter_.drop(pos);   // rows of the last window that did not hold
    return take_noted(err) && drafter_.draft(anchor, pos, n, ids, chance, made, err);
}

void Drafter::note(const int32_t* tokens, int64_t n) {
    if (n > kNoted) tokens += n - kNoted, n = kNoted;
    const auto old = static_cast<int64_t>(waiting_.size()) + n - kNoted;
    if (old > 0) waiting_.erase(waiting_.begin(), waiting_.begin() + old);
    waiting_.insert(waiting_.end(), tokens, tokens + n);
}

bool Drafter::take_noted(std::string& err) {
    const size_t row = matrix_bytes(output_->type, 1, pack_->geo.n_embd);
    for (const int32_t t : waiting_) {
        if (t < 0 || t >= pack_->geo.n_vocab || row_[static_cast<size_t>(t)] >= 0) continue;
        const size_t k = static_cast<size_t>(noted_++ % kNoted), at = static_cast<size_t>(listed_) + k;
        if (k == 0 && !good(cudaStreamSynchronize(stream_), "the drafter's head", err)) return false;   // the copies of a round before may be under way
        if (ids_[at] >= 0) row_[static_cast<size_t>(ids_[at])] = -1;
        ids_[at] = t, row_[static_cast<size_t>(t)] = static_cast<int32_t>(at);
        // from the output matrix on this card: a copy from host memory waits behind the experts on their way to it
        const bool here = !apart_ && t < last_->head_matrix().n_out;
        const uint8_t* from = here ? last_->head_matrix().w + static_cast<size_t>(t) * row : rows_h_ + k * row;
        if (!here) std::memcpy(rows_h_ + k * row, file_ + output_->offset + static_cast<size_t>(t) * row, row);
        if (!good(cudaMemcpyAsync(rows_ + at * row, from, row, here ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, stream_), "the drafter's head", err)) return false;
    }
    waiting_.clear();
    return true;
}

void Drafter::forget() {
    span_.forget(0);
    drafter_.drop(0);
}

CardState Drafter::state(int64_t pos, bool aside, std::vector<uint8_t>& head) const {
    const int64_t from = aside ? INT64_MAX : span_.saved_from(pos);
    static_assert(sizeof from == kStateHead);
    head.resize(kStateHead);
    std::memcpy(head.data(), &from, kStateHead);
    CardState s{{}, stream_, device_, leaving_};
    drafter_.rings(s.regions);
    return s;
}

void Drafter::restored(int64_t pos, const uint8_t* head) {
    int64_t from = 0;
    std::memcpy(&from, head, sizeof from);
    span_.restored(pos, from);
    drafter_.drop(0);
    drafter_.forget(span_.from());
}

}  // namespace basalt::models::mistral5::oldgpu
