// tests/model/conversation_session_test.cpp - the logits a prompt read hands out, over a conversation that only counts.
#include "model/conversation_session.hpp"

#include <cstdio>
#include <vector>

using namespace basalt::model;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) { ++failures; std::printf("FAIL %s\n", what); }
}

/// Takes three tokens a feed; a row's logits are its position and its token.
class Counting final : public Conversation {
public:
    int64_t vocab() const override { return 2; }
    int64_t max_context() const override { return 100; }
    int64_t position() const override { return pos_; }
    bool reset() override { return pos_ = 0, true; }
    int feed_rows() const override { return 3; }
    bool feed(const int32_t* t, int n, bool) override {
        fed_.assign(t, t + n);
        pos_ += n;
        settled_ = false;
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
    const std::string& error() const override { return error_; }

private:
    int64_t pos_ = 0;
    bool settled_ = false;
    std::vector<int32_t> fed_;
    std::string error_ = "counting";
};

int main() {
    Counting c;
    const auto s = make_conversation_session(c, "none");
    const std::vector<int32_t> tokens = {10, 11, 12, 13, 14, 15, 16, 17};
    check(s->prefill_row_logits(), "the session says it hands out logits");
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
    }
    PrefillRequest r;
    r.tokens = tokens.data();
    r.n_tokens = (int) tokens.size();
    r.row_logits = [](int row, std::vector<float>&&) { return row < 4; };
    check(!s->prefill_chunk(r).ok(), "a refused row ends the read with an error");
    std::printf("conversation_session_test: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
