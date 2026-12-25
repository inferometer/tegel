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
    void reading(int64_t tokens) override { left_ = tokens; }
    int64_t unread() const { return left_; }
    bool feed(const int32_t* t, int n, bool prompt) override {
        fed_.assign(t, t + n);
        if (prompt) left_ -= n;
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
    bool drafts() const override { return true; }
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
}

int main() {
    Counting c;
    const auto s = make_conversation_session(c, "none");
    const std::vector<int32_t> tokens = {10, 11, 12, 13, 14, 15, 16, 17};
    check(s->prefill_row_logits(), "the session says it hands out logits");
    check(s->info_words().ends_with(" experts_vram_bytes=5 experts_ram_bytes=7 experts_file_bytes=0 trunk_host_bytes=3"),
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
    }
    PrefillRequest r;
    r.tokens = tokens.data();
    r.n_tokens = (int) tokens.size();
    r.row_logits = [](int row, std::vector<float>&&) { return row < 4; };
    check(!s->prefill_chunk(r).ok(), "a refused row ends the read with an error");
    windows();
    std::printf("conversation_session_test: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
