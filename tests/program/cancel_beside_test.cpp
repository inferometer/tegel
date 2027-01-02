// tests/program/cancel_beside_test.cpp - one of several chats that write in shared passes is cancelled, as the server does it: the
// others' rows stay those they have alone, no row of the cancelled one is computed after it, and its next turn goes on from
// what its client saw, with the rows it has alone too.
#include "digest_server.hpp"
#include "model/conversation_slots.hpp"

#include <map>
#include <span>

using namespace digest;

namespace {

/// Digest's model for several conversations, which write in one pass.
struct Several final : basalt::model::Conversation, basalt::model::ConversationSlots {
    std::vector<Digest> of;
    std::vector<std::map<int64_t, uint64_t>> written;   // by conversation, its written rows by position
    std::vector<size_t> passes;                         // conversations in each shared pass
    int now = 0;
    explicit Several(int n) : of((size_t) n), written((size_t) n) {}

    Digest& it() { return of[(size_t) now]; }
    const Digest& it() const { return of[(size_t) now]; }
    bool select(int slot) override { return now = slot, true; }
    int slots_rows() const override { return (int) of.size(); }
    bool feed_slots(std::span<const basalt::model::SlotRows> rows) override {
        passes.push_back(rows.size());
        for (const basalt::model::SlotRows& r : rows)
            if (!select(r.slot) || !feed(r.tokens, r.n, false)) return false;
        return true;
    }
    bool feed(const int32_t* tokens, int n, bool prompt) override {
        for (int i = 0; !prompt && i < n; ++i) {
            if (!it().feed(tokens + i, 1, false)) return false;
            written[(size_t) now][it().at - 1] = it().row;
        }
        return !prompt || it().feed(tokens, n, true);
    }
    void stop_when(std::function<bool()> s) override {   // whichever conversation reads
        for (Digest& d : of) d.stop = s;
    }
    int64_t vocab() const override { return it().vocab(); }
    int64_t max_context() const override { return it().max_context(); }
    int64_t position() const override { return it().position(); }
    bool reset() override { return it().reset(); }
    int feed_rows() const override { return it().feed_rows(); }
    int block_rows() const override { return it().block_rows(); }
    void reading(int64_t n, bool r) override { it().reading(n, r); }
    bool settle() override { return true; }
    bool logits(int row, std::vector<float>& l) override { return it().logits(row, l); }
    void running_state(basalt::core::RunningState& s) const override { it().running_state(s); }
    void restored(int64_t p) override { it().restored(p); }
    std::vector<ConversationCells> cells(int64_t n) const override { return it().cells(n); }
    bool copy_cells(int d, void* to, const void* from, size_t bytes, bool host) override { return it().copy_cells(d, to, from, bytes, host); }
    basalt::model::ModelSession::ExpertCounts expert_counts() const override { return {}; }
    std::vector<basalt::model::ModelSession::CardExperts> card_experts() const override { return {}; }
    std::vector<basalt::model::ModelSession::CardKv> card_kv() const override { return {}; }
    basalt::model::WeightPlaces weight_places() const override { return {}; }
    const std::string& error() const override { return it().err; }
};

constexpr int kChats = 3;

/// The server with a slot for each chat (--max-running).
struct Chats : Server {
    Several all{kChats};
    std::vector<std::unique_ptr<basalt::model::Conversation>> views;
    Chats() {
        opts.batch = kChats;
        for (int c = 0; c < kChats; ++c) {
            views.push_back(basalt::model::conversation_slot(all, all, c));
            started.sessions.push_back(basalt::model::make_slot_session(*views.back(), all, c, "none"));
        }
        open(0);
        rt->bs.resize(kChats), rt->slot_sampling.resize(kChats);   // as init_before_input() does
    }
    ~Chats() { rt.reset(); }   // before its sessions' conversations
    void say(const std::string& line) {
        rt->in_lines.push_back(line);
        check(rt->dispatch() == Flow::next, "the server takes " + line.substr(0, 12));
    }
    void begin(int c, const Tokens& prompt, int write) { say(line("BGEN " + std::to_string(c) + " " + std::to_string(write), prompt)); }
    void cancel(int c) { say("BSTOP " + std::to_string(c)); }
    void rounds(int n) {
        for (; n > 0 && rt->batch_on(); --n) check(rt->dispatch() == Flow::next, "a round");
    }
    bool writes(int c) const { return rt->bs[(size_t) c].active; }
    const Tokens& holds(int c) const { return rt->bs[(size_t) c].ids; }
    std::map<int64_t, uint64_t>& rows(int c) { return all.written[(size_t) c]; }
};

constexpr int kWrites = 40, kEnd = 1000;
Tokens first(int c) { return chat(c + 1, 60, 20, c == 0 ? 300 : c == 1 ? 90 : 700); }
/// What a client sends after a reply it stopped: all it saw, and a message of its own.
Tokens next_turn(Tokens t, int c) {
    t.push_back(kTurn), t.push_back(kUser);
    for (int i = 0; i < 70; ++i) t.push_back(8 + (i * 3 + c) % 13);
    t.push_back(kTurn), t.push_back(kReply);
    return t;
}

/// The chats of `who` are cancelled after `n` rounds of all three.
void writing(const std::vector<int>& who, int n) {
    std::string what = "after " + std::to_string(n) + " rounds, without";
    for (const int c : who) what += " " + std::to_string(c);
    const auto cancelled = [&](int c) { return std::find(who.begin(), who.end(), c) != who.end(); };
    Chats s;
    for (int c = 0; c < kChats; ++c) s.begin(c, first(c), kWrites);
    s.rounds(n);
    for (int c = 0; c < kChats; ++c) check(s.writes(c), what + ": all three write");
    check(n == 0 || (!s.all.passes.empty() && s.all.passes.back() == kChats), what + ": in one pass");
    const std::vector<std::map<int64_t, uint64_t>> before = s.all.written;
    const size_t passes = s.all.passes.size();
    for (const int c : who) s.cancel(c);
    s.rounds(1);
    for (int c = 0; c < kChats; ++c) {
        check(s.writes(c) == !cancelled(c), what + ": the cancelled ones end and no other");
        check(s.rows(c).size() == before[(size_t) c].size() + !cancelled(c), what + ": no row of a cancelled one follows, and one of each other");
    }
    check(who.size() > 1 || (s.all.passes.size() == passes + 1 && s.all.passes.back() == kChats - 1), what + ": the others share the next pass");
    // the next turns of the cancelled ones, while the others still write
    std::vector<Tokens> held(kChats);
    for (const int c : who) {
        held[(size_t) c] = s.holds(c), s.all.of[(size_t) c].rows_read = 0;
        s.begin(c, next_turn(s.holds(c), c), kWrites);
        check(s.all.of[(size_t) c].rows_read < 70 + 4 + kBlock, what + ": the next turn reads its message alone");
    }
    s.rounds(kEnd);
    for (int c = 0; c < kChats; ++c) {
        Chats alone;
        alone.begin(c, first(c), kWrites);
        if (cancelled(c)) {
            while (alone.writes(c) && alone.holds(c).size() < held[(size_t) c].size()) alone.rounds(1);
            alone.cancel(c), alone.rounds(1);
            check(alone.holds(c) == held[(size_t) c], what + ": a cancelled one holds what its client saw");
            alone.begin(c, next_turn(alone.holds(c), c), kWrites);
        }
        alone.rounds(kEnd);
        check(alone.all.passes.empty() && !alone.rows(c).empty() && s.rows(c) == alone.rows(c), what + ": the rows of chat " + std::to_string(c) + " are those it has alone");
    }
}

/// A chat is cancelled at its `at`th 64 rows of prompt, while the two others write.
void reading(int at) {
    const std::string what = "in the read's step " + std::to_string(at);
    const Tokens prompt = chat(2, 60, 20, 2500);
    Chats s;
    s.begin(0, first(0), kWrites), s.begin(2, first(2), kWrites);
    s.rounds(3);
    int step = 0;
    s.all.of[1].while_reading = [&] {
        if (++step == at) s.rt->stop_request();
    };
    s.begin(1, prompt, kWrites);
    check(step == at && !s.writes(1) && s.rows(1).empty() && s.writes(0) && s.writes(2), what + ": the read ends there, and no other chat");
    s.rounds(2);
    s.all.of[1].while_reading = {};
    s.begin(1, prompt, kWrites);
    s.rounds(kEnd);
    for (int c = 0; c < kChats; ++c) {
        Chats alone;
        alone.begin(c, c == 1 ? prompt : first(c), kWrites), alone.rounds(kEnd);
        check(!alone.rows(c).empty() && s.rows(c) == alone.rows(c), what + ": the rows of chat " + std::to_string(c) + " are those it has alone");
    }
}

}  // namespace

int main() {
    for (const int n : {0, 1, 7, 30})
        for (const std::vector<int>& who : std::vector<std::vector<int>>{{0}, {1}, {2}, {0, 2}, {2, 1}}) writing(who, n);
    for (const int at : {1, 8, 9, 30}) reading(at);
    std::printf("cancel_beside_test: %s\n", g_fail == 0 ? "ok" : "FAILED");
    return g_fail != 0;
}
