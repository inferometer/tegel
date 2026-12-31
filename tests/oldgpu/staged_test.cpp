// tests/oldgpu/staged_test.cpp - the shared conversation of staged runtimes (src/oldgpu/staged.hpp) and the laying of
// stages on cards (lay.hpp), on the host: a stage whose "layers" add its number to every row, one card and two, with the
// second stage behind a thread as on the cards. A prompt fed in chunks, in pieces and token by token must end in the same
// rows, a kept window in the rows of the shorter one, and the arithmetic a feed gets must follow the read, not the call.
#include "fake_stage.hpp"
#include "oldgpu/lay.hpp"
#include "oldgpu/staged.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <memory>
#include <mutex>
#include <thread>

using namespace basalt;
using namespace basalt::oldgpu;
using basalt::oldgpu::test::FakeStage, basalt::oldgpu::test::kWidth;
namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) ++failures;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

/// SecondStage's interface over ordinary memory.
class FakeSecond {
public:
    ~FakeSecond() {
        if (!worker_.joinable()) return;
        {
            const std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        worker_.join();
    }
    bool open(const FakeStage::Setup& s, size_t floats, std::string& err) {
        for (auto& b : rows_) b.resize(floats);
        if (!stage.open(s, err)) return false;
        worker_ = std::thread([this] { work(); });
        return true;
    }
    float* buffer(std::string& err) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] { return queued_ - done_ < 2; });
        if (!failed_.empty()) return err = failed_, nullptr;
        return rows_[queued_ % 2].data();
    }
    int64_t queue(int rows, int64_t pos, Feed how) {
        const std::lock_guard<std::mutex> lock(mu_);
        jobs_[queued_ % 2] = {rows, pos, how};
        cv_.notify_all();
        return queued_++;
    }
    bool settle(std::string& err) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] { return queued_ == done_; });
        if (failed_.empty()) return true;
        return err = std::exchange(failed_, {}), false;
    }
    FakeStage stage;

private:
    struct Job {
        int rows = 0;
        int64_t pos = 0;
        Feed how = Feed::prompt;
    };
    void work() {
        std::unique_lock<std::mutex> lock(mu_);
        for (;;) {
            cv_.wait(lock, [&] { return stop_ || done_ < queued_; });
            if (stop_) return;
            const Job j = jobs_[done_ % 2];
            const float* in = rows_[done_ % 2].data();
            const bool skip = !failed_.empty();
            lock.unlock();
            std::string err;
            const bool ok = skip || (stage.take_rows(in, j.rows, err) && stage.forward(j.rows, j.pos, j.how, err) && stage.drain(err));
            lock.lock();
            if (!ok) failed_ = err;
            ++done_;
            cv_.notify_all();
        }
    }
    std::vector<float> rows_[2];
    int64_t queued_ = 0, done_ = 0;
    Job jobs_[2];
    bool stop_ = false;
    std::string failed_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread worker_;
};

class Model final : public StagedOn<FakeStage, FakeSecond> {
public:
    bool open(bool two, int chunk, int window, int64_t context, int64_t kv_room = 0, int chats = 1) {
        FakeStage::Setup a, b;
        a.first = 0, a.last = two ? 2 : 5, a.context = context, a.kv_room = kv_room, a.chats = chats;
        b = a, b.device = 1, b.first = 2, b.last = 5;
        context_ = context, chunk_ = chunk, window_ = window;
        if (!open_stages(a, two ? &b : nullptr, static_cast<size_t>(chunk) * kWidth, err_)) return false;
        open_chats(chats);
        return true;
    }
    int64_t vocab() const override { return kWidth; }
    FakeStage& first() const { return *first_; }
    const FakeStage& last() const { return *stages_.back(); }
};

std::vector<int32_t> tokens(int n) {
    std::vector<int32_t> t(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) t[static_cast<size_t>(i)] = (i * 37 + 11) % 101;
    return t;
}

/// Reads `t` in feeds of `step` as one read and returns the last row's logits and the states.
bool read(Model& m, const std::vector<int32_t>& t, int step, bool rounded, std::vector<float>& out, int64_t state[2]) {
    m.reading(static_cast<int64_t>(t.size()), rounded);
    for (size_t at = 0; at < t.size(); at += static_cast<size_t>(step)) {
        const int n = static_cast<int>(std::min(t.size() - at, static_cast<size_t>(step)));
        if (!m.feed(t.data() + at, n, true)) return false;
    }
    if (!m.settle()) return false;
    const int last = static_cast<int>((t.size() - 1) % static_cast<size_t>(step));
    if (!m.logits(last, out)) return false;
    state[0] = m.first().state_, state[1] = m.last().state_;
    return true;
}

void conversation(bool two) {
    const std::string cards = two ? "two cards: " : "one card: ";
    const std::vector<int32_t> t = tokens(300);
    std::vector<float> whole, pieces, single;
    int64_t sw[2], sp[2], ss[2];
    Model a, b, c;
    expect(a.open(two, 512, 8, 4096) && read(a, t, 512, true, whole, sw), cards + "a prompt in one chunk");
    expect(b.open(two, 512, 8, 4096) && read(b, t, 100, true, pieces, sp), cards + "the same in chunks of 100");
    expect(c.open(two, 512, 8, 4096) && read(c, t, 1, true, single, ss), cards + "the same token by token");
    expect(whole == pieces && whole == single && sw[0] == sp[0] && sw[1] == sp[1] && sw[1] == ss[1], cards + "the rows and states do not depend on the feeds");
    expect(a.position() == 300 && a.first().hows[2] == 300 && a.first().hows[1] == 0 && c.last().hows[2] == 300, cards + "every row of a long read is rounded, however few a feed has");
    expect(a.first().holds == 1 && c.first().holds == 1, cards + "the read's room is asked for once");

    // a chunk whose logits nobody asks for: the stages hear it, for that feed alone
    Model u;
    std::vector<float> none, rest;
    expect(u.open(two, 512, 8, 4096), cards + "open");
    u.reading(300, true), u.no_logits();
    expect(u.feed(t.data(), 200, true) && u.settle() && u.last().hows[3] == 200 && !u.logits(199, none), cards + "a chunk without logits, and none are given");
    expect(u.feed(t.data() + 200, 100, true) && u.settle() && u.last().hows[2] == 100 && u.logits(99, rest) && rest == whole && u.last().state_ == sw[1], cards + "the next chunk has them again");
    u.no_logits();
    expect(u.feed(t.data(), 1, false) && u.last().hows[0] == 1 && u.logits(0, none), cards + "a decoded row always has its logits");
    u.first().refuse_room = true, u.reading(100, true), u.no_logits();
    expect(!u.feed(t.data(), 100, true), cards + "a chunk without room is refused");
    u.first().refuse_room = false;
    expect(u.feed(t.data(), 100, true) && u.settle() && u.last().hows[3] == 200 && u.logits(99, rest), cards + "a refused chunk takes the wish for no logits with it");

    // a short read is exact, a decoded window too
    Model d;
    std::vector<float> few;
    int64_t sd[2];
    const std::vector<int32_t> s(t.begin(), t.begin() + 40);
    expect(d.open(two, 512, 8, 4096) && read(d, s, 40, false, few, sd) && d.first().hows[1] == 40 && d.first().hows[2] == 0, cards + "a read of 40 tokens is exact");
    // a window of 8 of which 3 stay equals a window of 3
    Model e;
    std::vector<float> kept, three;
    expect(e.open(two, 512, 8, 4096) && read(e, s, 40, false, few, sd), cards + "a second model at the same place");
    const std::vector<int32_t> w = {5, 6, 7, 8, 9, 10, 11, 12};
    expect(d.feed(w.data(), 8, false) && d.keep(43) && d.position() == 43 && d.logits(2, kept), cards + "a window of 8, kept to 3");
    expect(!d.logits(3, kept), cards + "no logits of a dropped row");
    expect(d.logits(2, kept) && e.feed(w.data(), 3, false) && e.logits(2, three) && kept == three && d.last().state_ == e.last().state_ && d.first().state_ == e.first().state_,
           cards + "the kept window is the shorter one");
    expect(!d.keep(30) && d.feed(w.data(), 8, true) && d.position() == 51, cards + "a position before the window is refused, and the conversation goes on");
    expect(!e.feed(t.data(), 9, false) && e.position() == 43, cards + "a window over --spec is refused");

    // the counts
    const model::WeightPlaces p = a.weight_places();
    const uint64_t n = two ? 2 : 1;
    expect(p.experts_vram == 300 * n && p.experts_ram == 200 * n && p.experts_file == 100 * n && a.weights_in_file() == 100 * n, cards + "the weights' places are the stages' sums");
    expect(a.expert_counts().hits == static_cast<int64_t>(5 * n) && a.card_experts().size() == n && a.card_kv().size() == n, cards + "counts by card");
    expect(std::abs(a.off_card_expert_share() - 0.75) < 1e-12, cards + "the share off the cards");
    core::RunningState rs;
    a.running_state(rs);
    expect(rs.regions.size() == 1 && rs.peer_regions.size() == (two ? 1u : 0u) && rs.peer_device == (two ? 1 : -1), cards + "the running state by card");
    expect(rs.leaving != nullptr && (rs.peer_leaving != nullptr) == two && rs.leaving != rs.peer_leaving, cards + "each card's part leaves by its own stage");

    // no room: refused, and nothing has moved
    Model f;
    expect(f.open(two, 512, 8, 200) && !f.feed(t.data(), 201, true) && f.position() == 0, cards + "a feed past the context");
    // a stopped read fails with the stop's error
    Model g;
    expect(g.open(two, 512, 8, 4096), cards + "open");
    g.stop_when([] { return true; });
    g.reading(300, true);
    const bool fed = g.feed(t.data(), 300, true);
    expect((!fed || !g.settle()) && g.error() == model::kReadStopped, cards + "a stopped read ends with its error");
    g.stop_when({});
    expect(g.reset() && g.position() == 0 && read(g, t, 512, true, single, ss) && single == whole, cards + "and the next read after a reset is whole");
}

/// Several conversations in one runtime: each writes what it writes in a runtime of its own, whoever shares its passes.
void chats(bool two) {
    const std::string cards = two ? "two cards: " : "one card: ";
    constexpr int kChats = 3;
    const int prompt[kChats] = {300, 40, 130};
    Model m, alone[kChats];
    std::vector<float> out, want;
    int64_t state[2];
    bool ok = m.open(two, 512, 8, 4096, 0, kChats) && m.slots_rows() == kChats;
    // the prompts in turn, the long one in two reads with another conversation's between them
    const std::vector<int32_t> t = tokens(300);
    const auto part = [&](int c, int from, int n) {
        const std::vector<int32_t> p(t.begin() + from, t.begin() + from + n);
        ok = ok && m.select(c) && read(m, p, 100, true, out, state) && read(alone[c], p, 100, true, want, state) && out == want;
    };
    for (Model& a : alone) ok = ok && a.open(two, 512, 8, 4096);
    part(0, 0, 200), part(1, 0, prompt[1]), part(0, 200, 100), part(2, 0, prompt[2]);
    expect(ok, cards + "prompts of three conversations in turn give the rows of each alone");

    // passes of two and three of them, in any order
    int64_t written[kChats] = {};
    const auto pass = [&](const std::vector<int>& who) {
        std::vector<int32_t> tok;
        std::vector<model::SlotRows> rows;
        for (const int c : who) tok.push_back(static_cast<int32_t>((c * 31 + written[c]++ * 17) % 101));
        for (size_t i = 0; i < who.size(); ++i) rows.push_back({who[i], &tok[i], 1});
        ok = ok && m.feed_slots(rows);
        for (size_t i = who.size(); i-- > 0;)   // read in another order than fed
            ok = ok && m.select(who[i]) && m.logits(0, out) && !m.logits(1, want) && alone[who[i]].feed(&tok[i], 1, false) && alone[who[i]].logits(0, want) && out == want &&
                 m.position() == alone[who[i]].position();
    };
    pass({0, 1, 2}), pass({2, 0}), pass({1, 2}), pass({2, 1, 0});
    expect(ok && m.first().together == 4 && m.last().together == 4, cards + "written tokens of several in one pass have the rows of each alone");
    for (int c = 0; c < kChats; ++c) ok = ok && m.select(c) && m.first().state_ == alone[c].first().state_ && m.last().state_ == alone[c].last().state_;
    expect(ok, cards + "and leave each one's state");

    // rows that another conversation's have replaced are refused, and so is a window of them
    pass({0, 1});
    expect(ok && m.select(2) && !m.logits(0, out) && m.select(1) && m.logits(0, out), cards + "a conversation outside the last pass has no logits");
    const std::vector<int32_t> w = {5, 6, 7, 8};
    expect(m.select(0) && m.feed(w.data(), 4, false) && m.select(1) && !m.logits(0, out) && m.select(0) && m.logits(3, out) && m.keep(m.position() - 2) && m.logits(1, out) && !m.logits(2, out),
           cards + "a window of one is its own, also after a look at another one");
    expect(alone[0].feed(w.data(), 2, false) && alone[0].logits(1, want) && m.logits(1, out) && out == want, cards + "and is kept as alone");
    const int64_t end = m.position();
    expect(m.feed(w.data(), 4, false) && m.select(1) && m.feed(w.data(), 1, false) && m.select(0) && !m.keep(end + 1) && m.keep(end + 4), cards + "a window that another feed has replaced is not cut");

    // a read that pauses behind a chunk without logits
    m.reading(200, true), m.no_logits();
    const model::SlotRows both[] = {{1, w.data(), 1}, {2, w.data() + 1, 1}};
    ok = m.feed(t.data(), 100, true) && m.feed_slots(both) && m.select(1) && m.logits(0, out) && m.select(2) && m.logits(0, out) && m.select(0) && !m.logits(99, out);
    expect(ok, cards + "a chunk without logits is that conversation's alone");
    const model::SlotRows twice[] = {{1, w.data(), 1}, {1, w.data(), 1}}, wide[] = {{1, w.data(), 2}}, none[] = {{3, w.data(), 1}};
    expect(!m.feed_slots(twice) && !m.feed_slots(wide) && !m.feed_slots(none) && !m.select(3), cards + "a pass takes one row of each of its conversations");

    // together they have one context's room; one that leaves the cards gives its part back at once
    Model r;
    ok = r.open(two, 512, 1, 1000, 0, 2) && read(r, tokens(700), 512, true, out, state) && r.select(1);
    expect(ok && !r.hold(400) && r.refused(), cards + "room that another conversation has is refused");
    expect(r.select(0) && (r.trim(0), r.select(1)) && r.hold(400) && read(r, tokens(400), 512, true, out, state), cards + "and is there once that one has left");
    Model one;
    ok = one.open(two, 512, 1, 1000) && read(one, tokens(700), 512, true, out, state);
    const int holds = one.first().holds;
    one.trim(0);
    const model::SlotRows lone[] = {{0, w.data(), 1}};
    expect(ok && one.first().holds == holds && one.slots_rows() == 0 && !one.feed_slots(lone), cards + "a runtime of one conversation keeps its room and has no such pass");
}

void laying() {
    using Setup = FakeStage::Setup;
    // bytes: fixed + rows * per_row + context * per_position <= free; a helper is worth it when the helper card is there
    const auto fits = [](const Setup& s, std::string& why, std::string&) {
        const uint64_t need = s.fixed + static_cast<uint64_t>(s.chunk) * s.per_row + static_cast<uint64_t>(s.context) * s.per_position;
        if (need > s.free) why = "the layers take " + std::to_string(need) + " and " + std::to_string(s.free) + " are free";
        return true;
    };
    const auto cut = [](Setup& a, Setup& b) { a.last = b.first = 2, b.device = 1, a.fixed /= 2, b.fixed /= 2; };
    const auto run = [&](LayAsk ask, uint64_t free, Laid& out, Setup& a, Setup& b) {
        a = {}, b = {};
        a.last = 5, a.free = free, a.per_row = 100, a.fixed = 400000, a.per_position = 4;
        std::string err;
        return lay(ask, a, b, fits, cut, out, err);
    };
    LayAsk ask;
    ask.context = 131072;
    Laid out;
    Setup a, b;
    expect(run(ask, 2000000, out, a, b) && out.refusal.empty() && out.cards == Laid::Cards::one && out.chunk == 4096, "lay: one card with room takes the long chunk");
    expect(run(ask, 1150000, out, a, b) && out.refusal.empty() && out.chunk == 2048 && out.warned.size() == 1, "lay: less room halves the chunk and warns");
    expect(run(ask, 900000, out, a, b) && out.refusal.find("--max-context 111616 is the most that fits") != std::string::npos && out.refusal.find("--gpu 0,1") != std::string::npos,
           "lay: no room is refused with the context that fits");
    ask.two = true, ask.helper_device = 1;
    expect(run(ask, 2000000, out, a, b) && out.cards == Laid::Cards::peer && a.helper == 1 && out.chunk == 4096, "lay: two cards with room take the helper");
    expect(run(ask, 1000000, out, a, b) && out.cards == Laid::Cards::split && a.helper == -1 && a.last == 2 && b.first == 2 && b.device == 1 && out.chunk == b.chunk,
           "lay: a main card too small for the helper's chunk divides the layers");
    expect(!out.told.empty() && out.told.front().find("gpu-mode auto: split") == 0, "lay: and says why");
    // a main card with room for every expert leaves a helper nothing to compute: automatic divides the layers, a forced helper stays
    bool every = true;
    int asked = 0;
    ask.helper_idle = [&](std::string& why, std::string&) {
        ++asked;
        if (every) why = "card 0 has room for every expert and a helper card none to compute";
        return true;
    };
    expect(run(ask, 2000000, out, a, b) && out.cards == Laid::Cards::split && a.helper == -1 && b.device == 1 && asked == 1 && out.told.size() == 1 &&
               out.told.front() == "gpu-mode auto: split, card 0 has room for every expert and a helper card none to compute",
           "lay: a helper with nothing to compute gives way to the split, and the line says so without a context to shorten");
    every = false;
    expect(run(ask, 2000000, out, a, b) && out.cards == Laid::Cards::peer && a.helper == 1 && asked == 2, "lay: with experts left for the helper the pair stays main card and helper");
    every = true;
    expect(run(ask, 1000000, out, a, b) && out.cards == Laid::Cards::split && asked == 2, "lay: a helper that does not fit is not asked what it would compute");
    ask.mode = LayAsk::Mode::peer;
    expect(run(ask, 2000000, out, a, b) && out.cards == Laid::Cards::peer && a.helper == 1 && asked == 2, "lay: a forced helper is not asked either");
    ask.helper_idle = nullptr;
    expect(run(ask, 900000, out, a, b) && out.refusal.find("--gpu-mode peer:") == 0, "lay: a forced helper that does not fit is refused");
    ask.mode = LayAsk::Mode::split;
    expect(run(ask, 2000000, out, a, b) && out.cards == Laid::Cards::split, "lay: a forced split");
    ask.mode = LayAsk::Mode::peer, ask.share_given = true;
    expect(run(ask, 2000000, out, a, b) && !out.refusal.empty(), "lay: --gpu-share with a helper is refused");
    // a model that reads in longer chunks where it can: the shorter one it calls enough is no warning, and the hint names its context
    ask = {}, ask.context = 131072, ask.chunk = 8192;
    expect(run(ask, 1500000, out, a, b) && out.chunk == 4096 && out.warned.size() == 1, "lay: half the asked chunk warns");
    ask.enough = 4096;
    expect(run(ask, 1500000, out, a, b) && out.chunk == 4096 && out.warned.empty() && run(ask, 1150000, out, a, b) && out.chunk == 2048 && out.warned.size() == 1,
           "lay: and does not where it is enough, only below that");
    ask.two = true, ask.helper_device = 1, ask.helper_chunk = 4096, ask.turns_faster = true;
    expect(run(ask, 1200000, out, a, b) && out.cards == Laid::Cards::split && out.told.size() == 1 &&
               out.told.front().find("--max-context 97280 or less leaves room for the second card as a helper, which reads follow-up turns faster") != std::string::npos,
           "lay: the context that leaves the helper a chunk that is enough");
    // a model's own choice of a chunk
    a = {}, b = {};
    std::string err;
    const auto thirds = [](const std::vector<Setup*>& stages, int chunk, int least, std::string& why, std::string&) {
        for (Setup* t : stages) t->chunk = std::max(chunk / 3, least);
        why.clear();
        return true;
    };
    expect(lay_chunks(ask, a, b, thirds, cut, out, err) && out.cards == Laid::Cards::peer && out.chunk == 4096 && a.chunk == 4096, "lay: a chunk by a rule of the model's");
}

/// The lines a Model with a conversation of its own takes (qwen35's): the same answers as StagedOn's.
void shared_lines() {
    std::printf("the free functions\n");
    std::string err;
    FakeStage::Setup setup;
    setup.context = 100, setup.kv_room = 10;
    std::vector<std::unique_ptr<FakeStage>> stages;
    for (int i = 0; i < 2; ++i) {
        stages.push_back(std::make_unique<FakeStage>());
        setup.device = i;
        if (!stages.back()->open(setup, err)) return expect(false, "the fake stages open: " + err);
    }
    expect(off_card_expert_share(stages) == 0.75, "two stages with 3 of 12 experts on a card each: three quarters off the cards");
    expect(expert_counts(stages).hits == 10 && expert_counts(stages).lookups == 20, "the counts of both stages");
    expect(card_experts(stages).size() == 2 && card_experts(stages)[1].device == 1, "a line a card");
    int64_t read_to = 0, written = 0;
    FeedRoom r = feed_room(0, 8, true, 100, read_to = 40, written = 5);
    expect(r.positions == 40 && !r.give_back && written == 0, "a prompt's first chunk asks for the whole read's room");
    r = feed_room(40, 4, false, 100, read_to, written);
    expect(r.positions == 44 && read_to == 0 && written == 4 && !r.give_back, "a window asks for its own rows");
    written = kLongAnswer - 1;
    r = feed_room(98, 4, false, 100, read_to, written);
    expect(r.positions == 100 && r.give_back, "never past the context; a long answer gives the experts' room back");
    bool refused = true;
    int settled = 0;
    const auto settle = [&] { return ++settled, true; };
    expect(hold_kv(stages, 5, false, settle, refused, err) && settled == 0 && !refused, "room that is there moves nothing and waits for nothing");
    expect(hold_kv(stages, 50, false, settle, refused, err) && settled == 2, "each stage that grows waits for the card behind the first");
    expect(!hold_kv(stages, 101, false, settle, refused, err) && refused, "past the context: refused, with the reason");
}

/// A model whose stages have two ways for decoded rows: what the driver asks of it.
class Trying final : public StagedOn<FakeStage, FakeSecond> {
public:
    bool open(int window, int64_t kv_room) {
        FakeStage::Setup a;
        a.first = 0, a.last = 5, a.context = 8192, a.kv_room = kv_room;
        context_ = 8192, chunk_ = 512, window_ = window;
        if (!open_stages(a, nullptr, static_cast<size_t>(512) * kWidth, err_)) return false;
        try_side_ways(true, true);
        return true;
    }
    int64_t vocab() const override { return kWidth; }
    bool write(int rows, bool ask) {
        const std::vector<int32_t> t = tokens(rows);
        std::vector<float> out;
        return feed(t.data(), rows, false) && (!ask || logits(rows - 1, out));
    }
    std::vector<int> ways[2];   ///< the ways asked for: single rows, windows
    int decided[2] = {0, 0};
    int kept[2] = {-1, -1};

private:
    void side_way(bool window, int way) override { ways[window ? 1 : 0].push_back(way); }
    void side_decided(bool window, const basalt::oldgpu::SideTrial& t) override { ++decided[window ? 1 : 0], kept[window ? 1 : 0] = t.way(); }
};

void trial() {
    const auto turns = [](const std::vector<int>& w, size_t from) { return w.size() >= from + 8 && w[from] == 0 && w[from + 1] == 1 && w[from + 2] == 1 && w[from + 3] == 0 && w[from + 4] == 0 && w[from + 5] == 1; };
    Trying a;
    const std::vector<int32_t> prompt = tokens(40);
    expect(a.open(4, 8192) && a.window_rows() == 4 && a.lookup_rows() == 4 && !a.lookup_held(), "copies are as wide as drafted windows");
    expect(a.feed(prompt.data(), 40, true) && a.settle() && a.ways[0].empty() && a.ways[1].empty(), "the trial: a prompt asks for no way");
    bool ok = true;
    for (int i = 0; i < 6 && ok; ++i) ok = a.write(1, false);
    expect(ok && a.ways[0] == std::vector<int>(6, 0), "the trial: a step whose logits nobody asked for is not counted, and the turn stays");
    a.ways[0].clear();
    for (int i = 0; i < 255 && ok; ++i) ok = a.write(1, true);
    expect(ok && turns(a.ways[0], 0) && a.decided[0] == 0, "the trial: the ways take turns over the written rows, and 255 of them decide nothing");
    int steps = 255;
    for (; steps < 512 && ok && a.decided[0] == 0; ++steps) ok = a.write(1, true);
    expect(ok && a.decided[0] == 1 && steps % 256 == 0, "the trial: decided at a check, 128 steps a way or a doubling of that");
    const size_t at = a.ways[0].size();
    for (int i = 0; i < 40 && ok; ++i) ok = a.write(1, true);
    expect(ok && a.decided[0] == 1 && std::all_of(a.ways[0].begin() + static_cast<std::ptrdiff_t>(at), a.ways[0].end(), [&](int w) { return w == a.kept[0]; }),
           "the trial: the way that was kept is asked for from then on, and the decision is told once");
    for (int i = 0; i < 20 && ok; ++i) ok = a.write(2, true);
    expect(ok && a.ways[1] == std::vector<int>(20, 0) && a.decided[1] == 0, "the trial: a window narrower than the full width runs the plain way and counts for nothing");
    a.ways[1].clear();
    for (int i = 0; i < 8 && ok; ++i) ok = a.write(4, true);
    expect(ok && turns(a.ways[1], 0) && a.decided[0] == 1, "the trial: full windows take turns, apart from the single rows");
    expect(a.reset() && a.write(4, true) && a.ways[1].back() == 0 && a.write(4, true) && a.ways[1].back() == 1, "the trial: its counts last over a new conversation");

    // every step backs K/V here: none is clean, so the trial ends after 512 steps with the prior, one queue
    Trying b;
    ok = b.open(4, 0) && b.feed(prompt.data(), 40, true) && b.settle();
    for (int i = 0; i < 600 && ok; ++i) ok = b.write(1, true);
    expect(ok && b.decided[0] == 1 && b.kept[0] == 0 && turns(b.ways[0], 0) && turns(b.ways[0], 504) &&
               std::all_of(b.ways[0].begin() + 512, b.ways[0].end(), [](int w) { return w == 0; }),
           "the trial: steps in which the K/V grew count for neither way, and the turns end after 512 steps with the prior");
}

}  // namespace

int main() {
    trial();
    conversation(false);
    conversation(true);
    chats(false);
    chats(true);
    laying();
    shared_lines();
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
