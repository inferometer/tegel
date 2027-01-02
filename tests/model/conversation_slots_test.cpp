// tests/model/conversation_slots_test.cpp - slots of a runtime that works on one conversation at a time: each slot's
// calls reach its own conversation, in any order, and give what the same calls give a runtime that holds only that one.
#include "model/conversation_slots.hpp"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <memory>
#include <vector>

using namespace basalt::model;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) { ++failures; std::printf("FAIL %s\n", what); }
}

/// A runtime whose state is a running sum of its tokens; a row's logits are its position and the sum up to it.
class Summing : public Conversation, public ConversationSlots {
public:
    explicit Summing(int slots) : chats_(static_cast<size_t>(slots)) {}
    void loaded_as(const std::string& two_cards, const std::string& rounding) { two_cards_ = two_cards, rounding_ = rounding; }
    bool select(int slot) override {
        if (slot < 0 || slot >= static_cast<int>(chats_.size())) return err_ = "no such slot", false;
        if (slot != now_) ++switches;
        now_ = slot;
        return true;
    }
    int64_t vocab() const override { return 2; }
    int64_t max_context() const override { return 100; }
    int64_t position() const override { return chat().pos; }
    bool reset() override { return chat() = {}, true; }
    int feed_rows() const override { return 4; }
    void reading(int64_t tokens, bool) override { chat().reading = tokens; }
    bool feed(const int32_t* tokens, int n, bool) override {
        Chat& c = chat();
        c.rows.clear();
        for (int i = 0; i < n; ++i) c.sum += tokens[i], c.rows.push_back(c.sum);
        c.pos += n;
        return true;
    }
    bool settle() override { return true; }
    bool logits(int row, std::vector<float>& out) override {
        const Chat& c = chat();
        if (row < 0 || row >= static_cast<int>(c.rows.size())) return err_ = "no such row", false;
        out = {static_cast<float>(c.pos - static_cast<int64_t>(c.rows.size()) + row), static_cast<float>(c.rows[static_cast<size_t>(row)])};
        return true;
    }
    int window_rows() const override { return 4; }
    bool keep(int64_t position) override {
        Chat& c = chat();
        const int64_t first = c.pos - static_cast<int64_t>(c.rows.size());
        if (position <= first || position > c.pos) return false;
        c.rows.resize(static_cast<size_t>(position - first));
        c.sum = c.rows.back(), c.pos = position;
        return true;
    }
    void running_state(basalt::core::RunningState&) const override {}
    void restored(int64_t position) override { chat().pos = position; }
    ModelSession::ExpertCounts expert_counts() const override { return {}; }
    std::vector<ModelSession::CardExperts> card_experts() const override { return {}; }
    std::vector<ModelSession::CardKv> card_kv() const override { return {{0, 100 * chats_.size()}, {1, 10 * chats_.size()}}; }
    WeightPlaces weight_places() const override { return {}; }
    const std::string& error() const override { return err_; }
    int slots_rows() const override { return 4; }
    int chat_rows() const override { return most; }
    bool windows_in_turn() const override { return in_turn; }
    bool feed_slots(std::span<const SlotRows> rows) override {
        ++passes;
        for (const SlotRows& r : rows)
            if (!select(r.slot) || !feed(r.tokens, r.n, false)) return false;
        return true;
    }
    int64_t reading_of(int slot) const { return chats_[static_cast<size_t>(slot)].reading; }
    int switches = 0, passes = 0, most = 4;   // `most`: rows of one conversation a pass takes
    bool in_turn = false;

private:
    struct Chat {
        int64_t pos = 0, sum = 0, reading = 0;
        std::vector<int64_t> rows;
    };
    Chat& chat() { return chats_[static_cast<size_t>(now_)]; }
    const Chat& chat() const { return chats_[static_cast<size_t>(now_)]; }
    std::vector<Chat> chats_;
    int now_ = 0;
    std::string err_;
};

/// What a conversation gives for a prompt of `n` tokens from `first` on, a window of four of which two stay, and one more.
static std::vector<float> run(Conversation& c, int32_t first, int n, const std::function<void()>& between) {
    std::vector<float> seen, row;
    std::vector<int32_t> t(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) t[static_cast<size_t>(i)] = first + i;
    c.reading(n, false);
    for (int at = 0; at < n; at += c.feed_rows()) {
        const int rows = c.next_rows(n - at);
        check(c.feed(t.data() + at, rows, true), "a prompt feed");
        between();
        check(c.logits(rows - 1, row), "a prompt row's logits");
        seen.insert(seen.end(), row.begin(), row.end());
    }
    const int32_t window[4] = {first, first + 1, first + 2, first + 3};
    check(c.feed(window, 4, false), "a decoded window");
    between();
    check(c.keep(c.position() - 2), "two rows of four stay");
    between();
    check(c.logits(1, row), "the last kept row's logits");
    seen.insert(seen.end(), row.begin(), row.end());
    check(c.feed(window, 1, false), "one more token");
    check(c.logits(0, row), "its logits");
    seen.insert(seen.end(), row.begin(), row.end());
    seen.push_back(static_cast<float>(c.position()));
    return seen;
}

int main() {
    // alone: a runtime of one conversation, driven directly
    Summing one_a(1), one_b(1);
    const std::vector<float> alone_a = run(one_a, 3, 10, [] {}), alone_b = run(one_b, 40, 7, [] {});

    // two slots, the second one's whole run inside the first gap of the first one's, and a call of it in every later gap
    Summing two(2);
    std::unique_ptr<Conversation> a = conversation_slot(two, two, 0), b = conversation_slot(two, two, 1);
    std::vector<float> got_b;
    bool ran_b = false;
    const std::vector<float> got_a = run(*a, 3, 10, [&] {
        if (ran_b) {
            check(b->position() == static_cast<int64_t>(got_b.back()), "the other slot keeps its position");
            return;
        }
        got_b = run(*b, 40, 7, [&] { check(a->position() > 0, "the first slot keeps its position"); });
        ran_b = true;
    });
    check(got_a == alone_a, "the first slot gives what it gives alone");
    check(got_b == alone_b, "the second slot gives what it gives alone");
    check(two.switches > 10, "the runtime changed conversations between the calls");
    check(two.reading_of(0) == 10 && two.reading_of(1) == 7, "each slot keeps the read it was told of");

    // a slot the runtime does not have fails with the runtime's error, and changes nothing
    std::unique_ptr<Conversation> none = conversation_slot(two, two, 2);
    const int32_t t = 1;
    check(!none->feed(&t, 1, false) && none->error() == "no such slot", "a slot that is not there is refused");
    check(a->position() == static_cast<int64_t>(alone_a.back()), "and the others stay as they were");

    // a session over a slot is a session like any other
    std::unique_ptr<ModelSession> s = make_conversation_session(*b, "fp16");
    check(s != nullptr && s->max_window() == 4, "a slot serves through the shared session");

    // what the runtime says of its load stands in a slot's INFO words: the status and `tune` read the cards' way there
    Summing shared(2);
    shared.loaded_as("split:3/8", "prompt-attention");
    std::unique_ptr<Conversation> of_two = conversation_slot(shared, shared, 1);
    const std::string words = make_slot_session(*of_two, shared, 1, "fp16")->info_words() + " ";
    check(words.find(" two_cards=split:3/8 ") != std::string::npos && words.find(" rounding=prompt-attention") != std::string::npos, "a slot's session names the two cards' way and the rounding");
    check(make_slot_session(*b, two, 1, "fp16")->info_words().find("two_cards=") == std::string::npos, "and neither where the runtime set none");

    // the server adds up what its sessions hold on each card (card_kv.hpp): the runtime's figure once
    uint64_t kv[2] = {0, 0};
    for (int i = 0; i < 2; ++i) {
        const std::unique_ptr<Conversation> c = conversation_slot(two, two, i);
        for (const ModelSession::CardKv& k : make_slot_session(*c, two, i, "fp16")->kv_by_card()) kv[k.device] += k.bytes;
    }
    check(kv[0] == 200 && kv[1] == 20, "the K/V of all slots counts once");

    // the windows of two slots' sessions go to the runtime as one pass, and each session has the picks of its own rows:
    // those of the same windows one after the other
    const auto windows = [](Summing& rt, bool together, int32_t* picks, int& passes) {
        std::unique_ptr<Conversation> c[2] = {conversation_slot(rt, rt, 0), conversation_slot(rt, rt, 1)};
        std::unique_ptr<ModelSession> s[2] = {make_slot_session(*c[0], rt, 0, "fp16"), make_slot_session(*c[1], rt, 1, "fp16")};
        const int32_t first[] = {5}, second[] = {1, 0}, third[] = {2, 3, 1}, fourth[] = {7};
        DecodeRequest r[2];
        r[0].tokens = first, r[0].n_tokens = 1, r[0].row_tokens = picks;
        r[1].tokens = second, r[1].n_tokens = 2, r[1].row_tokens = picks + 1;
        ModelSession* both[2] = {s[0].get(), s[1].get()};
        const auto run = [&] {
            if (together) return s[0]->decode_batch(both, r, 2).ok();
            return s[0]->decode_window(r[0]).ok() && s[1]->decode_window(r[1]).ok();
        };
        bool ok = s[0]->batch_rows() == 4 && run();
        const int kept[2] = {1, 1};   // the second slot keeps the first of its two rows
        ok = ok && s[0]->decode_kept(both, kept, 2).ok();
        r[0].tokens = third, r[0].n_tokens = 3, r[0].pos = 1, r[0].row_tokens = picks + 3;
        r[1].tokens = fourth, r[1].n_tokens = 1, r[1].pos = 1, r[1].row_tokens = picks + 6;
        ok = ok && run();
        passes = rt.passes;
        return ok;
    };
    Summing in_turn(2), at_once(2);
    int32_t want[7] = {-1, -1, -1, -1, -1, -1, -1}, got[7] = {-2, -2, -2, -2, -2, -2, -2};
    int turns = 0, passes = 0;
    check(windows(in_turn, false, want, turns) && turns == 0, "windows one after the other are no pass of several");
    check(windows(at_once, true, got, passes) && passes == 2, "two sessions' windows are one pass each time");
    check(std::equal(want, want + 7, got), "and every row has the pick it has in its own window");
    // a runtime whose pass takes one row of a conversation runs the longer windows each in its turn
    Summing single(2);
    single.most = 1;
    int32_t apart[7] = {-3, -3, -3, -3, -3, -3, -3};
    check(windows(single, true, apart, passes) && passes == 0, "windows longer than a pass takes are no pass");
    check(std::equal(want, want + 7, apart), "and have the same picks");
    const auto of_slot = make_slot_session(*b, single, 1, "fp16");
    check(of_slot->batch_session_rows() == 0 && of_slot->round_rows(3) == 3, "a runtime that does not ask for windows in turn has a row of each together");
    single.in_turn = true;
    check(of_slot->batch_session_rows() == 1 && of_slot->max_window() == 4 && of_slot->round_rows(3) == 3, "the server learns that a pass takes one row of a session and its own windows are longer");
    check(s->batch_rows() == 0 && s->batch_session_rows() == 0, "a session that is not a slot's has no batch");

    if (failures) return std::printf("%d failed\n", failures), 1;
    std::printf("conversation_slots_test: all passed\n");
    return 0;
}
