// tests/model/conversation_session_test.cpp - the logits a prompt read hands out, over a conversation that only counts.
#include "model/conversation_session.hpp"

#include "basalt/core/conversation_memory.hpp"
#include "basalt/kernels/logprobs.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#if defined(__linux__)
#include <sys/resource.h>
#include <unistd.h>
#endif

using namespace basalt::model;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) { ++failures; std::printf("FAIL %s\n", what); }
}

/// Takes three tokens a feed; a row's logits are its position and its token.
class Counting : public Conversation {
public:
    int64_t vocab() const override { return 2; }
    int64_t max_context() const override { return 100; }
    int64_t position() const override { return pos_; }
    bool reset() override { return pos_ = 0, true; }
    int feed_rows() const override { return rows; }
    int checkpoint_rows() const override { return apart; }
    int rows = 3, apart = 1;
    void reading(int64_t tokens) override { left_ = tokens; }
    int64_t unread() const { return left_; }
    void coming(std::span<const int32_t> tokens) override { coming_ = tokens; }
    std::span<const int32_t> coming_;
    bool fed_as_told = true;
    bool feed(const int32_t* t, int n, bool prompt) override {
        fed_.assign(t, t + n);
        if (prompt) left_ -= n;
        if (prompt) fed_as_told &= t >= coming_.data() && t + n <= coming_.data() + coming_.size();
        pos_ += n;
        settled_ = !prompt;
        return true;
    }
    bool settle() override { return settled_ = true; }
    bool logits(int row, std::vector<float>& out) override {
        if (!settled_ || row < 0 || row >= (int) fed_.size()) return false;
        out = {(float) (pos_ - (int64_t) fed_.size() + row), (float) fed_[(size_t) row]};
        return true;
    }
    void running_state(basalt::core::RunningState&) const override {}
    void restored(int64_t position) override { pos_ = position; }
    ModelSession::ExpertCounts expert_counts() const override { return {}; }
    std::vector<ModelSession::CardExperts> card_experts() const override { return {}; }
    std::vector<ModelSession::CardKv> card_kv() const override { return {}; }
    basalt::model::WeightPlaces weight_places() const override { return {.experts_vram = 5, .experts_ram = 7, .experts_file = 0, .trunk_host = 3}; }
    const std::string& error() const override { return error_; }
    int window_rows() const override { return 4; }
    bool keep(int64_t position) override {
        if (position > pos_ || position <= pos_ - (int64_t) fed_.size()) return false;
        pos_ = position;
        return true;
    }
    bool drafter = true;
    double off_card_expert_share() const override { return 0.75; }
    bool drafts() const override { return drafter; }
    bool draft(int32_t anchor, int n, const std::function<bool(int, int)>& need, int32_t* ids, float* chance, int& made) override {
        for (made = 0; made < n && (made == 0 || need(made, n)); ++made) {
            ids[made] = anchor + 1 + made;
            chance[made] = 1.0f - 0.25f * (float) made;
        }
        return true;
    }

private:
    int64_t pos_ = 0, left_ = 0;
    bool settled_ = false;
    std::vector<int32_t> fed_;
    std::string error_ = "counting";
};

/// A window's rows, dropping some of them, and drafts.
static void windows() {
    Counting c;
    const auto s = make_conversation_session(c, "none");
    check(s->max_window() == 4 && s->copy_drafts(), "the session takes the conversation's windows");
    const std::vector<int32_t> tokens = {0, 9, 0, 9, 5};
    int32_t picks[4] = {-1, -1, -1, -1}, next = -1;
    DecodeRequest d;
    d.tokens = tokens.data();
    d.n_tokens = 4;
    d.row_tokens = picks;
    d.next_token = &next;
    check(s->decode_window(d).ok(), "a window decodes");
    check(picks[0] == 0 && picks[1] == 1 && picks[2] == 0 && picks[3] == 1 && next == 1, "each row draws from its own logits");
    float row[2] = {};
    check(s->copy_logits(2, row).ok() && row[0] == 2.0f && row[1] == 0.0f, "a middle row's logits");
    check(!s->copy_logits(4, row).ok(), "no logits past the window");
    const int kept = 2;
    check(s->decode_kept(nullptr, &kept, 1).ok() && c.position() == 2, "the rows past the kept ones are dropped");
    d.pos = 1;
    d.n_tokens = 1;
    check(s->decode_window(d).ok() && c.position() == 2, "a request inside the last window drops what follows it");
    d.pos = 0;
    d.n_tokens = 5;
    check(!s->decode_window(d).ok(), "a window past the conversation's is refused");

    int32_t ids[3] = {};
    float chance[3] = {};
    int n = 0;
    check(s->draft_begin(7, 2, 8).ok() && s->draft_end(ids, chance, 3, n, {}).ok() && n == 3 && ids[0] == 8 && ids[2] == 10,
          "as many drafts as a window has room for");
    const auto need = [](const float* conf, int j, int) { return conf[j] > 0.8f; };
    check(s->draft_begin(7, 2, 3).ok() && s->draft_end(ids, chance, 3, n, need).ok() && n == 2, "the caller stops the drafts by their chance");

    // windows without a draft layer: the engine fills them with its own proposals (lookup in the conversation)
    c.drafter = false;
    d.pos = 2;
    d.n_tokens = 4;
    check(s->copy_drafts() && s->decode_window(d).ok() && c.position() == 6, "a window of the engine's drafts decodes");
    check(s->off_card_expert_share() == 0.75, "the draft policy's first guess of a row's cost sees the experts in RAM");
    check(s->draft_begin(7, 3, 3).status == basalt::model::Status::NotImplemented && c.position() == 6,
          "no drafter: the window's rows stay until the engine says which it keeps");
    check(s->decode_kept(nullptr, &kept, 1).ok() && c.position() == 4, "the refused proposals are dropped");
}

/// A setting the session cannot draw with is named before the window, and the next request draws.
static void refusals() {
    Counting c;
    const auto s = make_conversation_session(c, "none");
    basalt::kernels::SamplerParams p;
    p.think_temperature = 0.4f;
    check(s->sampling_refusal(p).starts_with("thinking_temperature"), "a thinking temperature is refused by name");
    p = {};
    p.think_temperature = 0.4f, p.tfs_z = p.typical_p = p.top_a = p.xtc_prob = 0.5f, p.dyna_high = p.dyna_low + 1.0f, p.smooth_factor = 0.5f;
    for (int named = 0; named < 7; ++named) {
        const std::string why = s->sampling_refusal(p), field = why.substr(0, why.find_first_of(",:"));
        check(!field.empty() && (s->info_words() + ",").find(field + ",") != std::string::npos, "the INFO line names each field that is refused");
        if (field == "thinking_temperature") p.think_temperature = -1.0f;
        else if (field == "tfs") p.tfs_z = 0.0f;
        else if (field == "typical") p.typical_p = 0.0f;
        else if (field == "top_a") p.top_a = 0.0f;
        else if (field == "xtc_probability") p.xtc_prob = 0.0f;
        else if (field == "dynatemp_min") p.dyna_high = p.dyna_low;
        else p.smooth_factor = 0.0f;
    }
    p.penalty_last_n = 64;
    p.penalty_freq = p.penalty_present = 0.5f;
    check(s->sampling_refusal(p).empty(), "the penalties are drawn with");
    const int32_t token = 9, history[2] = {0, 1};
    int32_t next = -1;
    DecodeRequest d;
    d.tokens = &token;
    d.n_tokens = 1;
    d.next_token = &next;
    d.sampling = &p;
    d.history = history;
    d.history_len = 2;
    check(s->decode_window(d).ok() && next >= 0, "the next request draws");
}

/// Finds the likeliest tokens itself, three more than asked for, and counts the rows of logits it hands out.
class Listing final : public Counting {
public:
    static constexpr int kVocab = 400;
    int whole_rows = 0, lists = 0;
    bool finds = true;
    int most = kVocab;   // tokens a list may hold
    static float value(int row, int32_t token, int v) { return (float) ((v * 37 + token * 11 + row * 5) % 101) * 0.1f; }
    int64_t vocab() const override { return kVocab; }
    bool feed(const int32_t* t, int n, bool prompt) override {
        tokens_.assign(t, t + n);
        return Counting::feed(t, n, prompt);
    }
    bool logits(int row, std::vector<float>& out) override {
        ++whole_rows;
        out.resize(kVocab);
        for (int v = 0; v < kVocab; ++v) out[(size_t) v] = value(row, tokens_[(size_t) row], v);
        return true;
    }
    bool shortlist(int row, int n, float temperature, ShortList& out) override {
        out = {};
        if (!finds || n > most) return true;
        ++lists;
        std::vector<int32_t> ids(kVocab);
        for (int v = 0; v < kVocab; ++v) ids[(size_t) v] = v;
        const auto at = [&](int32_t v) { return value(row, tokens_[(size_t) row], v); };
        std::sort(ids.begin(), ids.end(), [&](int32_t a, int32_t b) { return at(a) != at(b) ? at(a) > at(b) : a < b; });
        ids.resize((size_t) std::min(n + 3, kVocab));
        std::sort(ids.begin(), ids.end());
        for (const int32_t v : ids) out.ids.push_back(v), out.logits.push_back(at(v));
        if (temperature <= 0.0f) return true;
        out.sums.push_back({});
        for (int v = 0; v < kVocab; ++v) out.sums[0].weight += std::exp((double) at(v) / temperature);
        return true;
    }

private:
    std::vector<int32_t> tokens_;
};

/// A draw takes a row's likeliest tokens alone where they decide it, and picks what the whole row gives.
static void short_lists() {
    Listing c;
    const auto s = make_conversation_session(c, "none");
    const std::vector<int32_t> tokens = {3, 14, 15, 92};
    std::vector<int32_t> history;
    for (int i = 0; i < 4 * 6; ++i) history.push_back(i * 7 % Listing::kVocab);
    int32_t picks[2][4] = {};
    std::vector<float> chances[2];
    for (auto& l : chances) l.resize(4 * basalt::kernels::kLogprobStride);
    basalt::kernels::SamplerParams p;
    DecodeRequest d;
    d.tokens = tokens.data();
    d.n_tokens = 4;
    d.sampling = &p;
    int unsure = 0;   // rows a list did not decide
    const auto same = [&](const char* what, bool sure = true) {
        for (const bool finds : {true, false}) {
            c.finds = finds;
            c.whole_rows = c.lists = 0;
            d.pos = c.position();
            d.row_tokens = picks[finds ? 0 : 1];
            if (d.pos + 4 > c.max_context()) s->running_restored(0, nullptr), d.pos = 0;
            check(s->decode_window(d).ok() && (c.whole_rows == (finds ? 0 : 4) || !sure) && c.lists == (finds ? 4 : 0), what);
            if (finds) unsure += c.whole_rows;
            check(s->row_logprobs(0, 4, d.row_tokens, 5, chances[finds ? 0 : 1].data()).ok(), "logprobs of the drawn rows");
        }
        check(std::equal(picks[0], picks[0] + 4, picks[1]), what);
        check(chances[0] == chances[1], "logprobs come from the whole row, however its token was drawn");
    };
    for (uint64_t seed = 0; seed < 200; ++seed) {
        p = {};
        p.seed = seed, p.top_k = 1 + (int) (seed % 40), p.temperature = 0.5f + (float) (seed % 7) * 0.2f;
        d.history = nullptr, d.history_len = 0;
        same("a sampled row takes a short list");
        p.top_k = 0, p.top_p = 0.9f, p.temperature *= 0.5f;
        same("without a top_k too, which takes its sum");
        p.top_k = 1 + (int) (seed % 40), p.top_p = 1.0f, p.temperature *= 2.0f;
        p.penalty_last_n = 5, p.penalty_present = 1.5f, p.penalty_repeat = 1.2f;
        d.history = history.data(), d.history_len = 6;
        same("with penalties too");
        p.greedy = true;
        same("and greedy with penalties");
        std::vector<float> bans(Listing::kVocab, 0.0f);
        for (int v = 0; v < Listing::kVocab; ++v)   // the likeliest tokens of every row, and some others
            if (Listing::value(0, tokens[0], v) > 9.8f || v % 50 == (int) (seed % 50)) bans[(size_t) v] = v % 2 == 0 ? -INFINITY : -100.0f;
        check(s->set_logit_bias(bans.data()).ok(), "a bias that lowers");
        same("greedy, with penalties and bans");
        p.greedy = false;
        same("sampled, with penalties and bans");
        p.penalty_last_n = 0;
        same("sampled, with bans alone");
        p.top_k = 0, p.top_p = 0.9f, p.temperature *= 0.5f;
        same("with bans and without a top_k", false);
        check(s->set_logit_bias(nullptr).ok(), "no bias");
    }
    check(unsure < 200 * 4 / 20, "nearly every row with bans is decided by its list");
    // a bias lifts a token from outside the list, beside penalties, for the requests that bring one
    constexpr int32_t kLifted = 7;
    std::vector<float> lift(Listing::kVocab, 0.0f);
    lift[kLifted] = 100.0f;
    for (const bool greedy : {false, true}) {
        p = {};
        p.greedy = greedy, p.top_k = 3, p.seed = 5, p.penalty_last_n = 5, p.penalty_present = 1.5f;
        s->running_restored(0, nullptr);
        d.pos = 0, d.row_tokens = picks[0];
        d.history = history.data(), d.history_len = 6;
        check(s->slot_logit_bias() && s->set_logit_bias(lift.data()).ok() && s->decode_window(d).ok() &&
                  std::count(picks[0], picks[0] + 4, kLifted) == 4, "a bias lifts a token that no list holds");
        s->running_restored(0, nullptr);
        check(s->set_logit_bias(nullptr).ok() && s->decode_window(d).ok() && std::count(picks[0], picks[0] + 4, kLifted) == 0,
              "the next request draws without it");
    }
    std::vector<float> bias(Listing::kVocab, 0.0f);
    c.finds = true;
    for (int v = 0; v < 150; ++v) bias[(size_t) v] = -INFINITY;
    p = {};
    p.top_k = 3, p.seed = 5;
    for (const int most : {100, (int) Listing::kVocab}) {
        c.most = most;
        s->running_restored(0, nullptr);
        d.pos = 0, d.row_tokens = picks[most == 100];
        c.whole_rows = c.lists = 0;
        check(s->set_logit_bias(bias.data()).ok() && s->decode_window(d).ok() && (most == 100 ? c.whole_rows : c.lists) == 4,
              "more bans than a list holds take the whole row");
    }
    check(std::equal(picks[0], picks[0] + 4, picks[1]) && *std::min_element(picks[0], picks[0] + 4) >= 150, "and give the same tokens");
    check(s->set_logit_bias(nullptr).ok(), "no bias");
    s->running_restored(0, nullptr);
    d.pos = 0;
    check(s->decode_window(d).ok(), "a window with short lists");
    c.whole_rows = c.lists = 0;
    int32_t token = -1;
    check(s->resample_row(1, nullptr, bias.data(), token).ok() && c.whole_rows == 1 && c.lists == 0, "a bias takes the whole row");
}

/// Two layers' cells, two bytes a position each and a pooled row for every four, on two devices.
class Parking final : public Counting {
public:
    std::vector<uint8_t> k[2], v[2], pooled[2];
    bool refuse = false;
    Parking() {
        for (int l = 0; l < 2; ++l)
            for (auto* b : {&k[l], &v[l], &pooled[l]}) b->assign(102, 0);
    }
    void fill(int by) {
        for (int l = 0; l < 2; ++l)
            for (size_t i = 0; i < 102; ++i) k[l][i] = (uint8_t) (i * 3 + by + l), v[l][i] = (uint8_t) (i * 5 + by + l), pooled[l][i] = (uint8_t) (i * 7 + by + l);
    }
    int64_t pooled_cells() const override { return 4; }
    std::vector<ConversationCells> cells(int64_t positions) const override {
        std::vector<ConversationCells> all(2);
        for (int l = 0; l < 2; ++l) {
            ConversationCells& c = all[(size_t) l];
            c.device = l;
            c.shape.cells = (positions + 1) / 2 * 2;
            c.shape.page_size = 2;
            c.shape.heads = c.shape.head_dim = c.shape.idx_dim = 1;
            c.shape.pooled_rows = positions / 4 + 1;
            c.parts[0] = {const_cast<uint8_t*>(k[l].data()), (size_t) c.shape.cells};
            c.parts[1] = {const_cast<uint8_t*>(v[l].data()), (size_t) c.shape.cells};
            c.parts[4] = {const_cast<uint8_t*>(pooled[l].data()), (size_t) c.shape.pooled_rows};
        }
        return all;
    }
    int64_t held = 0;   // positions there is room for
    bool full = false, lacks = false;   // no room: an error, or (lacks) for want of room alone
    bool hold(int64_t positions) override { return !full && (held = positions, true); }
    bool refused() const override { return full && lacks; }
    bool copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) override {
        if (refuse || device < 0 || device > 1 || (!to_host && (int64_t) bytes > (held + 1) / 2 * 2)) return false;
        std::memcpy(to, from, bytes);
        return true;
    }
};

/// A stored copy handed over a few bytes at a time.
class Pieces final : public basalt::core::ConversationKvRead {
public:
    explicit Pieces(const std::vector<basalt::core::ConversationKvSource>& from) : from_(from) {}
    size_t layers() const override { return from_.size(); }
    uint64_t bytes(size_t layer, int part) const override { return from_[layer].parts[(size_t) part].size; }
    bool read(const basalt::core::ConversationKvSink& sink, std::string&) override {
        for (size_t l = 0; l < from_.size(); ++l)
            for (int p = 0; p < 5; ++p)
                for (uint64_t at = 0; at < bytes(l, p); at += 3) {
                    uint8_t piece[3];
                    const uint64_t n = std::min<uint64_t>(3, bytes(l, p) - at);
                    if (!from_[l].parts[(size_t) p].read(at, piece, n) || !sink(l, p, at, piece, n)) return false;
                }
        return true;
    }

private:
    const std::vector<basalt::core::ConversationKvSource>& from_;
};

/// A conversation's cells leave and come back, whole, cut shorter, and in pieces.
static void parking() {
    Parking c, d;
    const auto s = make_conversation_session(c, "none"), t = make_conversation_session(d, "none");
    std::vector<basalt::core::ConversationKv> kv;
    check(s->streams_cells() && s->disk_row_cells() == 4 && s->cells_bytes(9) == 2 * (10 + 10 + 3), "the cells below a position are counted");
    c.fill(1);
    check(s->save_cells(kv, 9).ok() && kv.size() == 2 && kv[1].k.size() == 10 && kv[1].pooled.size() == 3, "the cells are copied out");
    check(t->restore_cells(kv, 9).ok(), "and into another session");
    const auto same = [&](size_t cells, size_t rows) {
        bool ok = true;
        for (int l = 0; l < 2; ++l) {
            for (size_t i = 0; i < 102; ++i) ok &= d.k[l][i] == (i < cells ? c.k[l][i] : 0) && d.v[l][i] == (i < cells ? c.v[l][i] : 0);
            for (size_t i = 0; i < 102; ++i) ok &= d.pooled[l][i] == (i < rows ? c.pooled[l][i] : 0);
        }
        return ok;
    };
    check(same(10, 3), "each cell lands in its place and none past them");
    d = Parking();
    check(t->restore_cells(kv, 5).ok() && same(6, 2), "a copy gives the cells below a smaller position");
    check(!t->restore_cells(kv, 20).ok() && !t->restore_cells(kv, 101).ok(), "but not above its own");
    auto other = kv;
    other[0].head_dim = 2;
    check(!t->restore_cells(other, 5).ok(), "another layout is refused");
    other = kv;
    other.pop_back();
    check(!t->restore_cells(other, 5).ok(), "and so is another number of layers");
    std::vector<basalt::core::ConversationKvSource> from;
    d = Parking();
    check(s->cells_source(from, 9).ok(), "the cells are read where they are");
    Pieces pieces(from);
    check(t->restore_cells_read(kv, pieces, 9).ok() && same(10, 3), "and taken in pieces");
    check(!t->restore_cells_read(kv, pieces, 5).ok(), "of the position asked for only");
    d.refuse = true;
    check(!t->restore_cells(kv, 9).ok() && !t->restore_cells_read(kv, pieces, 9).ok() && !t->save_cells(kv, 9).ok(), "a failed copy is an error");
    d = Parking();
    d.full = true;
    check(!t->restore_cells(kv, 9).ok() && !t->restore_cells_read(kv, pieces, 9).ok() && same(0, 0), "and so is no room, before anything is copied");
    std::vector<basalt::core::ConversationKv> whole;
    check(s->save_cells(whole, 9).ok() && t->restore_cells(whole, 9).status == Status::Error && t->kv_back(9).status == Status::Error,
          "a runtime that failed is an error for the request too");
    d.lacks = true;
    check(t->restore_cells(whole, 9).status == Status::Refused && same(0, 0),
          "room that is lacking alone refuses the restore: the parked copy stays");
    check(t->kv_back(9).status == Status::Refused, "and refuses a request before its read or a window");
    d.full = false;
    check(t->kv_back(9).ok() && d.held == 9, "which is asked for its positions when there is room");
    Counting none;
    const auto n = make_conversation_session(none, "none");
    check(!n->streams_cells() && n->cells_bytes(9) == 0 && n->save_cells(kv, 9).status == Status::NotImplemented, "a conversation without cells is not parked");
}

/// Its state is its position; a copy set aside is good from the feed after the copy's own.
class Aside final : public Counting {
public:
    bool sets_aside() const override { return true; }
    void aside() override { next_ = true; }
    void aside_state(basalt::core::RunningState& s) const override { s.head.assign(1, (uint8_t) copy_); }
    int aside_copies() const override { return copies; }
    void aside(int copy) override { next_ = true, slot_ = copy; }
    void aside_state(int copy, basalt::core::RunningState& s) const override { s.head.assign(1, (uint8_t) (copies > 1 ? slots_[copy] : copy_)); }
    bool feed(const int32_t* t, int n, bool prompt) override {
        if (position() == fail_at) return false;
        settled = false;
        ready_ = copy_;
        if (!Counting::feed(t, n, prompt)) return false;
        if (next_) copy_ = slots_[slot_] = position(), next_ = false;
        return true;
    }
    int copies = 1;
    bool settle() override { return settled = true, ready_ = copy_, Counting::settle(); }
    bool ready() const { return ready_ == copy_; }
    bool settled = false;
    int64_t fail_at = -1;

private:
    bool next_ = false;
    int slot_ = 0;
    int64_t copy_ = -1, ready_ = -1, slots_[2] = {-1, -1};
};

/// Checkpoints inside a prompt read: at the ends of the chunks that reach their positions, in order, with the state there.
static void checkpoints() {
    Aside c;
    const auto s = make_conversation_session(c, "none");
    const std::vector<int32_t> tokens(30, 1);
    PrefillRequest r;
    r.tokens = tokens.data();
    r.n_tokens = 30;
    r.keep = {4, 5, 16, 30};
    const std::vector<int64_t> want = {6, 18};
    std::vector<int64_t> got;
    r.kept = [&](int64_t at) {
        basalt::core::RunningState st;
        got.push_back(at);
        return c.ready() && s->running_state(at, true, st).ok() && st.head.size() == 1 && st.head[0] == at;
    };
    check(s->checkpoints_in_read() && s->prefill_chunk(r).ok() && got == want, "each checkpoint inside a read gets its own state");
    check(c.position() == 30, "and the read goes on to its end");
    basalt::core::RunningState st;
    check(!s->running_state(16, true, st).ok(), "the copy is not offered after the read");
    r.pos = 30;
    r.keep = {40};
    r.kept = [](int64_t) { return false; };
    check(!s->prefill_chunk(r).ok(), "one that is not taken ends the read with an error");
    for (const int n : {27, 28, 30}) {   // every end wanted, a copy at every second: the last end inside the read has one
        Aside dense;
        const auto d = make_conversation_session(dense, "none");
        r.pos = 0;
        r.n_tokens = n;
        r.keep = {3, 6, 9, 12, 15, 18, 21, 24, 27};
        got.clear();
        r.kept = [&](int64_t at) { return got.push_back(at), dense.ready(); };
        check(d->prefill_chunk(r).ok() && got == (n == 27 ? std::vector<int64_t>({6, 12, 18, 24}) : std::vector<int64_t>({3, 9, 15, 21, 27})),
              "of ends in a row the last inside the read gets its copy");
    }
    {   // two copies: every end inside the read has one, each with its own state
        Aside two;
        two.copies = 2;
        const auto d = make_conversation_session(two, "none");
        r.pos = 0;
        r.n_tokens = 28;
        r.keep = {3, 6, 9, 12, 15, 18, 21, 24, 27};
        got.clear();
        r.kept = [&](int64_t at) {
            basalt::core::RunningState st;
            got.push_back(at);
            return d->running_state(at, true, st).ok() && st.head.size() == 1 && st.head[0] == at;
        };
        check(d->prefill_chunk(r).ok() && got == std::vector<int64_t>({3, 6, 9, 12, 15, 18, 21, 24, 27}), "with two copies every end in a row gets its own");
    }
    r.n_tokens = 30;
    Aside broken;
    broken.fail_at = 6;
    const auto b = make_conversation_session(broken, "none");
    r.pos = 0;
    r.keep = {4};
    r.kept = [](int64_t) { return true; };
    basalt::core::RunningState now;
    check(!b->prefill_chunk(r).ok() && b->running_state(6, true, now).ok() && now.head.empty(), "a read that failed leaves no copy behind");
    Counting plain;
    const auto t = make_conversation_session(plain, "none");
    r.pos = 0;
    r.keep = {4, 5, 16, 30};
    got.clear();
    r.kept = [&](int64_t at) { return got.push_back(at), plain.position() == at; };
    check(t->prefill_chunk(r).ok() && got == want, "a conversation that sets nothing aside stops at them");
    for (const int rows : {3, 4, 6, 12}) {
        Counting chunked;
        chunked.rows = rows, chunked.apart = 12;
        const auto u = make_conversation_session(chunked, "none");
        r.keep = {4, 13, 20};
        got.clear();
        r.kept = [&](int64_t at) { return got.push_back(at), chunked.position() == at; };
        check(u->prefill_chunk(r).ok() && got == std::vector<int64_t>({12, 24}), "with checkpoint_rows() the chunk size moves no checkpoint");
    }
}

#if defined(__linux__)
/// Cells for which the memory is refused half way: the copy is given up, not the request.
class Large final : public Counting {
public:
    std::vector<ConversationCells> cells(int64_t) const override {
        ConversationCells l;
        l.parts[0] = {reinterpret_cast<uint8_t*>(16), size_t{1} << 30};
        return {l};
    }
    bool copy_cells(int, void*, const void*, size_t, bool) override { return ++copied > 0; }
    int copied = 0;
};

static void refused_memory() {
    Large c;
    const auto s = make_conversation_session(c, "none");
    uint64_t pages = 0;
    std::ifstream("/proc/self/statm") >> pages;
    rlimit old{};
    getrlimit(RLIMIT_AS, &old);
    rlimit few = old;
    few.rlim_cur = pages * static_cast<uint64_t>(sysconf(_SC_PAGESIZE)) + (64u << 20);
    setrlimit(RLIMIT_AS, &few);
    std::vector<basalt::core::ConversationKv> kv;
    bool refused = false;
    std::string err;
    const bool taken = basalt::core::copy_where_memory([&] { return s->save_cells(kv, 1).ok(); }, refused, err);
    setrlimit(RLIMIT_AS, &old);
    check(!taken && refused && err == "out of memory" && c.copied == 0, "a copy whose memory is refused is given up");
    kv.clear();
    const int32_t t = 1;
    PrefillRequest r;
    r.tokens = &t;
    r.n_tokens = 1;
    check(s->prefill_chunk(r).ok() && c.position() == 1, "and the session reads on");
}
#endif

int main() {
    refusals();
    short_lists();
    Counting c;
    const auto s = make_conversation_session(c, "none");
    const std::vector<int32_t> tokens = {10, 11, 12, 13, 14, 15, 16, 17};
    check(s->prefill_row_logits(), "the session says it hands out logits");
    check(s->info_words().find(" experts_vram_bytes=5 experts_ram_bytes=7 experts_file_bytes=0 trunk_host_bytes=3 ") != std::string::npos,
          "the session says where the weights are");
    for (int from = 0; from <= 8; ++from) {
        std::vector<int> rows;
        bool right = true;
        PrefillRequest r;
        r.tokens = tokens.data();
        r.n_tokens = (int) tokens.size();
        r.logits_from = from;
        r.row_logits = [&](int row, std::vector<float>&& l) {
            rows.push_back(row);
            right &= l.size() == 2 && l[0] == (float) row && l[1] == (float) (10 + row);
            return true;
        };
        check(s->prefill_chunk(r).ok() && right, "each row has its own logits");
        bool order = rows.size() == (size_t) (8 - from);
        for (size_t i = 0; i < rows.size(); ++i) order &= rows[i] == from + (int) i;
        check(order, "the rows from logits_from on, once each and in order");
        check(c.unread() == 0, "the conversation hears how much is read together");
        check(c.fed_as_told && c.coming_.empty(), "and which tokens, until the read ends");
    }
    PrefillRequest r;
    r.tokens = tokens.data();
    r.n_tokens = (int) tokens.size();
    r.row_logits = [](int row, std::vector<float>&&) { return row < 4; };
    check(!s->prefill_chunk(r).ok() && c.coming_.empty(), "a refused row ends the read with an error");
    int fed = 0;
    r.row_logits = nullptr;
    r.progress = [&](int n) { fed = n; };
    r.stop = [&] { return fed > 0; };
    check(s->prefill_chunk(r).ok() && fed == 3 && c.coming_.empty(), "a read that is stopped has no tokens to come");
    windows();
    parking();
    checkpoints();
#if defined(__linux__)
    refused_memory();
#endif
    std::printf("conversation_session_test: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
