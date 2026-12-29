// tests/program/park_slots_test.cpp - what the server does with a chat that leaves for RAM, by its number of batch slots: a
// model of one conversation has none (on old cards all but Qwen4 on one card), a pooled one has one. The server's own park_current on cells in host memory.
#include "session_runtime.hpp"

#include "basalt/program/flag_rules.hpp"
#include "model/conversation_session.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt::program::serve;
using basalt::model::ConversationCells;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                                         \
    do {                                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s (%d slots)\n", __FILE__, __LINE__, #c, g_slots); ++g_fail; } \
    } while (0)
int g_slots = 0;

constexpr int64_t kTokens = 5000, kRootTokens = 3000, kCells = 8192, kCellBytes = 1024;
constexpr size_t kSharedCells = 2 * kRootTokens * kCellBytes;   // keys and values below the root

/// Cells in host memory, one conversation.
struct Cells final : basalt::model::Conversation {
    std::vector<uint8_t> k = std::vector<uint8_t>(kCells * kCellBytes), v = k;
    uint8_t state[64] = {};
    std::string none;
    /// Chat `n` has been read: cells of its own after the start that all of them share.
    void read(int n) {
        for (size_t i = 0; i < k.size(); ++i) {
            const size_t own = i < (size_t) (kRootTokens * kCellBytes) ? 0 : (size_t) n;
            k[i] = (uint8_t) (i * 31 + i / 251 + own), v[i] = (uint8_t) (i * 17 + i / 241 + own);
        }
    }
    int64_t vocab() const override { return 64; }
    int64_t max_context() const override { return kCells; }
    int64_t position() const override { return kTokens; }
    bool reset() override { return true; }
    int feed_rows() const override { return 64; }
    bool feed(const int32_t*, int, bool) override { return true; }
    bool settle() override { return true; }
    bool logits(int, std::vector<float>&) override { return false; }
    void running_state(basalt::core::RunningState& s) const override { s.head.assign(state, state + sizeof state); }
    void restored(int64_t) override {}
    std::vector<ConversationCells> cells(int64_t positions) const override {
        std::vector<ConversationCells> all(1);
        all[0].shape.cells = positions, all[0].shape.page_size = 1, all[0].shape.heads = 1, all[0].shape.head_dim = kCellBytes / 2;
        all[0].parts[0] = {const_cast<uint8_t*>(k.data()), (size_t) (positions * kCellBytes)};
        all[0].parts[1] = {const_cast<uint8_t*>(v.data()), (size_t) (positions * kCellBytes)};
        return all;
    }
    bool copy_cells(int, void* to, const void* from, size_t bytes, bool) override { return std::memcpy(to, from, bytes), true; }
    basalt::model::ModelSession::ExpertCounts expert_counts() const override { return {}; }
    std::vector<basalt::model::ModelSession::CardExperts> card_experts() const override { return {}; }
    std::vector<basalt::model::ModelSession::CardKv> card_kv() const override { return {}; }
    basalt::model::WeightPlaces weight_places() const override { return {}; }
    const std::string& error() const override { return none; }
};

struct FakeModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    FakeModel() { d.n_vocab = 64; }
    const basalt::model::ModelDesc& desc() const override { return d; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
    basalt::model::Result attach(const basalt::model::LoadRequest&,
                                 std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
};

std::vector<int32_t> tokens(int64_t n, int chat) {
    std::vector<int32_t> t((size_t) n, 7);
    for (int64_t i = kRootTokens; i < n; ++i) t[(size_t) i] = chat;
    return t;
}

ConvCheckpoint checkpoint(int64_t at, int chat, ConvCheckpoint::Source source, size_t state) {
    ConvCheckpoint c;
    c.ids = tokens(at, chat);
    c.ids.shrink_to_fit();
    c.source = source;
    c.state_a.resize(state, (uint8_t) chat);
    return c;
}

/// Two chats with one start leave a server of `slots` slots; `state`: a checkpoint's bytes.
void chats_in_turn(int slots, size_t state) {
    g_slots = slots;
    Cells cells;
    basalt::program::CommonOptions opts;
    opts.max_context = kCells;
    opts.batch = slots;
    opts.conversation_cache_min_free_mib = 0;
    basalt::core::ModelFile model_file;
    std::string err;
    basalt::model::Started started;
    started.model = std::make_unique<FakeModel>();
    for (int i = 0; i < std::max(slots, 1); ++i) started.sessions.push_back(basalt::model::make_conversation_session(cells, "none"));
    SessionRuntime rt(opts, model_file, err, started);
    rt.conversations.emplace((size_t) 256 << 20, 4);
    rt.bs.resize((size_t) slots);
    std::vector<const uint8_t*> states;
    for (int chat = 1; chat <= 2; ++chat) {
        cells.read(chat);
        rt.live = tokens(kTokens, chat);
        rt.live_ok = rt.cvec_cached = true;   // steering is on when no request says otherwise
        rt.checks.clear();
        rt.checks.push_back(checkpoint(kRootTokens, 0, ConvCheckpoint::kRoot, state));
        rt.checks.push_back(checkpoint(kTokens - 1, chat, ConvCheckpoint::kTurnEnd, state));
        states.push_back(rt.checks.back().state_a.data());
        CHECK(rt.park_current(0, 0));
        rt.conversations->limit_reuse(kRootTokens);   // the next chat goes on from their common start, as restore() says
    }
    CHECK(rt.conversations->size() == 2);
    // with more slots the session's cells need not be the last chat's; and a start with a state larger than its cells saves nothing
    const size_t starts = slots <= 1 && state < kSharedCells ? 1 : 0;
    if (rt.conversations->starts() != starts) std::printf("%zu starts\n", rt.conversations->starts());
    CHECK(rt.conversations->starts() == starts);
    for (int chat = 1; chat <= 2; ++chat) {
        const auto m = rt.conversations->best(tokens(kTokens + 5, chat), {}, true);
        CHECK(m.tokens == kTokens);
        const basalt::core::SavedConversation s = rt.conversations->take(m);
        cells.read(chat);
        CHECK(s.kv.size() == 1 && s.checkpoints.size() == 2);
        bool same = s.kv[0].k.size() == (size_t) (kTokens * kCellBytes);
        (void) s.kv[0].k.visit(0, s.kv[0].k.size(), [&](const uint8_t* p, size_t n, size_t at) { return same = same && std::memcmp(p, cells.k.data() + at, n) == 0; });
        CHECK(same);
        // handed over, a checkpoint keeps its memory; a server of several slots copies it
        CHECK((s.checkpoints.back().state_a.data() == states[(size_t) chat - 1]) == (slots <= 1));
    }
}

}  // namespace

int main() {
    // what a server is given on a model that has no pool of cells for slots, and on one that has
    CHECK(basalt::program::resolve_batch_slots(0, true, false, 4) == 0 && basalt::program::resolve_batch_slots(1, true, false, 4) == 0);
    CHECK(basalt::program::resolve_batch_slots(1, true, true, 4) == 1);
    for (const int slots : {0, 1, 2}) chats_in_turn(slots, 2 << 20);
    chats_in_turn(0, kSharedCells + (1 << 20));
    std::printf("park_slots_test: %s\n", g_fail == 0 ? "ok" : "FAILED");
    return g_fail != 0;
}
