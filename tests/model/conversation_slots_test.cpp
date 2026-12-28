// tests/model/conversation_slots_test.cpp - slots of a runtime that works on one conversation at a time: each slot's
// calls reach its own conversation, in any order, and give what the same calls give a runtime that holds only that one.
#include "model/conversation_slots.hpp"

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
    std::vector<ModelSession::CardKv> card_kv() const override { return {}; }
    WeightPlaces weight_places() const override { return {}; }
    const std::string& error() const override { return err_; }
    int64_t reading_of(int slot) const { return chats_[static_cast<size_t>(slot)].reading; }
    int switches = 0;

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

    if (failures) return std::printf("%d failed\n", failures), 1;
    std::printf("conversation_slots_test: all passed\n");
    return 0;
}
