// tests/program/drafts_beside_test.cpp - chats that write at once on a model whose drafted windows run alone, as the server does it: the chat
// whose drafts hold has windows of its own where they are cheaper than its row in the shared pass, the one whose drafts fail does
// not, and every chat writes what it writes alone without a drafter. The model takes the times it is told to.
#include "digest_server.hpp"
#include "model/conversation_slots.hpp"

#include <chrono>
#include <map>
#include <span>

using namespace digest;

namespace {

constexpr int kChats = 3, kWindow = 8, kWrites = 240;
constexpr int kGood = 0, kBad = 1;   // the chats by their drafts; the third has none worth a window either

struct Times {
    double row, each;       // ms of a window of one row, and of each further one
    double pass, of_pass;   // of a shared pass, and of each of its rows
};

void spend(double ms) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::duration<double, std::milli>(ms);
    while (std::chrono::steady_clock::now() < until) {}
}

int pick_of(uint64_t row) { return 32 + (int) (row % 32); }   // as Digest::logits()

struct Drafting final : basalt::model::Conversation, basalt::model::ConversationSlots {
    std::vector<Digest> of = std::vector<Digest>(kChats);
    std::vector<std::map<int64_t, uint64_t>> written = std::vector<std::map<int64_t, uint64_t>>(kChats);
    std::vector<std::vector<uint64_t>> rows = std::vector<std::vector<uint64_t>>(kChats);   // of each one's last feed
    std::vector<int> alone = std::vector<int>(kChats), shared = std::vector<int>(kChats);   // windows of two rows and more, rows in shared passes
    Times t;
    bool drafter;
    int now = 0;
    Drafting(Times times, bool with) : t(times), drafter(with) {}

    Digest& it() { return of[(size_t) now]; }
    const Digest& it() const { return of[(size_t) now]; }
    bool select(int slot) override { return now = slot, true; }
    int slots_rows() const override { return kChats; }
    bool windows_in_turn() const override { return true; }
    bool write(const int32_t* tokens, int n) {
        rows[(size_t) now].clear();
        for (int i = 0; i < n; ++i) {
            if (!it().feed(tokens + i, 1, false)) return false;
            written[(size_t) now][it().at - 1] = it().row, rows[(size_t) now].push_back(it().row);
        }
        return true;
    }
    bool feed_slots(std::span<const basalt::model::SlotRows> all) override {
        spend(t.pass + t.of_pass * (double) all.size());
        for (const basalt::model::SlotRows& r : all) {
            if (r.n != 1 || !select(r.slot) || !write(r.tokens, 1)) return false;
            ++shared[(size_t) now];
        }
        return true;
    }
    bool feed(const int32_t* tokens, int n, bool prompt) override {
        if (prompt) {
            if (!it().feed(tokens, n, true)) return false;
            return rows[(size_t) now].assign((size_t) n, it().row), true;
        }
        spend(t.row + t.each * (n - 1));
        alone[(size_t) now] += n > 1;
        return write(tokens, n);
    }
    bool keep(int64_t position) override {
        if (position != it().at) it().restored(position);
        return true;
    }
    int window_rows() const override { return drafter ? kWindow : 1; }
    bool drafts() const override { return drafter; }
    /// What the model will write, or never that, both as sure.
    bool draft(int32_t anchor, int n, const std::function<bool(int, int)>&, int32_t* ids, float* chance, int& made) override {
        spend(0.02);
        Digest ahead = it();
        int32_t token = anchor;
        for (made = 0; made < n; ++made) {
            if (!ahead.feed(&token, 1, false)) return false;
            token = pick_of(ahead.row);
            ids[made] = now == kGood ? token : 32 + (token - 31) % 32, chance[made] = 0.97f;
        }
        return true;
    }
    void stop_when(std::function<bool()> s) override {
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
    bool logits(int row, std::vector<float>& l) override {
        l.assign(64, 0.0f);
        l[(size_t) pick_of(rows[(size_t) now][(size_t) row])] = 50.0f;
        return true;
    }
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

struct Chats : Server {
    Drafting all;
    std::vector<std::unique_ptr<basalt::model::Conversation>> views;
    Chats(Times t, bool drafter) : all(t, drafter) {
        opts.batch = kChats;
        for (int c = 0; c < kChats; ++c) {
            views.push_back(basalt::model::conversation_slot(all, all, c));
            started.sessions.push_back(basalt::model::make_slot_session(*views.back(), all, c, "none"));
        }
        open(0);
        // the policies go by the times, as a server's without --reproducible
        rt->policy.emplace(rt->session().policy_window()), rt->bpolicy.emplace(rt->session().policy_window());
        rt->bs.resize(kChats), rt->slot_sampling.resize(kChats);
    }
    ~Chats() { rt.reset(); }
    void begin(int c) {
        rt->in_lines.push_back(line("BGEN " + std::to_string(c) + " " + std::to_string(kWrites), chat(c + 1, 60, 20, 90 + 50 * c)));
        check(rt->dispatch() == Flow::next, "a chat begins");
    }
    void finish() {
        while (rt->batch_on())
            if (rt->dispatch() != Flow::next) return check(false, "a round");
    }
};

void run(const std::string& what, Times t, bool good_alone) {
    Chats s(t, true);
    for (int c = 0; c < kChats; ++c) s.begin(c);
    s.finish();
    for (int c = 0; c < kChats; ++c) {
        Chats one({0, 0, 0, 0}, false);
        one.begin(c), one.finish();
        const Tokens& text = one.rt->bs[(size_t) c].ids;
        bool same = s.rt->bs[(size_t) c].ids == text && !text.empty();
        for (const auto& [at, row] : one.all.written[(size_t) c]) same = same && s.all.written[(size_t) c][at] == row;
        check(same && one.all.written[(size_t) c].size() >= kWrites - 1, what + ": chat " + std::to_string(c) + " writes what it writes alone without a drafter");
    }
    const std::vector<int>&alone = s.all.alone, &shared = s.all.shared;
    std::printf("%s: windows alone %d %d %d, rows shared %d %d %d\n", what.c_str(), alone[0], alone[1], alone[2], shared[0], shared[1], shared[2]);
    if (good_alone) check(shared[kGood] < kWrites / 3 && alone[kGood] > 0, what + ": the chat whose drafts hold writes in windows of its own");
    else check(alone[kGood] < kWrites / 8 && shared[kGood] > kWrites / 2, what + ": the chat whose drafts hold shares the pass, which is cheaper");
    for (int c = kBad; c < kChats; ++c)
        check(alone[(size_t) c] < kWrites / 8 && shared[(size_t) c] > kWrites / 2, what + ": a chat whose drafts fail shares the pass");
}

}  // namespace

int main() {
    run("dear rows", {0.6, 0.1, 0.2, 0.4}, true);
    run("cheap rows", {0.6, 0.6, 0.3, 0.1}, false);
    std::printf("drafts_beside_test: %s\n", g_fail == 0 ? "ok" : "FAILED");
    return g_fail != 0;
}
