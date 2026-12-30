// tests/model/window_prices_test.cpp - the times a drafting runtime takes of its windows at the load, over a conversation
// that only waits: every width has a price, each row another token and a pick, and the conversation is empty again.
#include "model/window_prices.hpp"

#include <chrono>
#include <cstdio>
#include <set>
#include <thread>

using namespace basalt::model;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) { ++failures; std::printf("FAIL %s\n", what); }
}

class Waiting : public Conversation {
public:
    bool drafter = true, breaks = false;
    std::set<int32_t> seen;
    bool again = false;       // a token came twice
    int slow = 0;             // ms more for the first step that counts
    int fed = 0, picked = 0, drafted = 0, resets = 0;
    int64_t vocab() const override { return 100000; }
    int64_t max_context() const override { return 4096; }
    int64_t position() const override { return pos_; }
    bool reset() override { return pos_ = 0, ++resets, true; }
    int feed_rows() const override { return 512; }
    bool feed(const int32_t* t, int n, bool prompt) override {
        if (breaks && !prompt) return false;
        for (int i = 0; i < n; ++i) again |= !seen.insert(t[i]).second;
        if (!prompt) fed += n, std::this_thread::sleep_for(std::chrono::milliseconds(2 + n + (++steps_ == 2 ? slow : 0)));
        return pos_ += n, true;
    }
    bool settle() override { return true; }
    bool logits(int, std::vector<float>&) override { return false; }
    bool shortlist(int, int, float, ShortList& out) override { return out = {}, ++picked, true; }
    bool keep(int64_t position) override { return pos_ = position, true; }
    bool drafts() const override { return drafter; }
    bool draft(int32_t, int n, const std::function<bool(int, int)>&, int32_t*, float*, int& made) override {
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        return made = n, ++drafted, true;
    }
    void running_state(basalt::core::RunningState&) const override {}
    void restored(int64_t position) override { pos_ = position; }
    ModelSession::ExpertCounts expert_counts() const override { return {}; }
    std::vector<ModelSession::CardExperts> card_experts() const override { return {}; }
    std::vector<ModelSession::CardKv> card_kv() const override { return {}; }
    WeightPlaces weight_places() const override { return {}; }
    const std::string& error() const override { return error_; }

private:
    int64_t pos_ = 0;
    int steps_ = 0;
    std::string error_;
};

int main() {
    WindowPrices p;
    double step[8] = {}, rest[8] = {};
    check(p.shape(step, rest, 8) == 0, "no prices before they are timed");
    {
        Waiting c;
        check(time_windows(c, 8, p, 3) && p.check.size() == 8, "a price for each width");
        bool rises = true;
        for (size_t t = 1; t < p.check.size(); ++t) rises &= p.check[t] >= p.check[0];
        check(rises && p.check[0] >= 3.0 && p.check[7] >= 10.0 && p.draft >= 3.0, "no price is below its wait");
        check(!c.again, "each row has a token of its own");
        check(c.picked == c.fed, "every row of a window is picked from");
        check(c.drafted == 3 * 6 && c.position() == 0 && c.resets == 2, "a draft after every window, and an empty conversation at the end");
        check(p.shape(step, rest, 5) == 5 && step[4] == p.check[4] && rest[0] == 0.0 && rest[1] == p.draft, "a drafted step carries the draft");
    }
    {
        Waiting c;
        c.slow = 40;
        check(time_windows(c, 2, p, 3) && p.check[0] < 20.0 && p.apart > 1.0, "one slow step does not make the price");
    }
    {
        Waiting c;
        c.drafter = false;
        check(time_windows(c, 4, p) && p.check.size() == 4 && p.draft == 0.0 && c.drafted == 0, "windows without a drafter");
        c.breaks = true;
        check(!time_windows(c, 4, p), "a feed that fails ends the timing");
    }
    std::printf("window prices: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
