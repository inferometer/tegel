// tests/program/shared_start_bits_test.cpp - a chat gets the same bits whatever other chats left behind: read from its first
// token, from a start that it shares with one of them, and with that start placed by --prompt-cache-root at:N. Whole requests
// of the server on a model in host memory, whose every row is a digest of all that a real one's bits depend on: the rows before
// it, their cells, the arithmetic it had and its place in a block of rows computed together.
#include "session_runtime.hpp"

#include "model/conversation_session.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt::program::serve;
using basalt::model::ConversationCells;

namespace {

int g_fail = 0;
constexpr int64_t kCells = 8192, kBlock = 16;
constexpr int kTurn = 1, kSystem = 2, kUser = 3, kReply = 4;

struct Digest final : basalt::model::Conversation {
    std::vector<uint64_t> cell = std::vector<uint64_t>(kCells);
    uint64_t row = 0, answer = 0;   // the last row's; that of the first logits since ask() began
    int64_t at = 0, begin = 0, rows_read = 0;
    bool rounded = false, answered = false;
    std::string none;

    int64_t vocab() const override { return 64; }
    int64_t max_context() const override { return kCells; }
    int64_t position() const override { return at; }
    bool reset() override { return at = 0, row = 0, true; }
    int feed_rows() const override { return 512; }
    int block_rows() const override { return kBlock; }
    void reading(int64_t, bool r) override { begin = at, rounded = r; }
    bool feed(const int32_t* tokens, int n, bool prompt) override {
        for (int i = 0; i < n; ++i, ++at) {
            const uint64_t how = prompt && rounded ? (uint64_t) ((at - begin) % kBlock) : 99;
            for (const uint64_t v : {(uint64_t) tokens[i], how, at > 0 ? cell[(size_t) (at / 2)] : 0, at > 0 ? cell[(size_t) (at - 1)] : 0})
                row = (row ^ v) * 0x9E3779B97F4A7C15u, row ^= row >> 29;
            cell[(size_t) at] = row;
        }
        if (prompt) rows_read += n;
        return true;
    }
    bool settle() override { return true; }
    bool logits(int, std::vector<float>& l) override {
        if (!answered) answered = true, answer = row;
        l.assign(64, 0.0f);
        l[32 + row % 32] = 50.0f;
        return true;
    }
    void running_state(basalt::core::RunningState& s) const override { s.head.assign(sizeof row, 0); }
    void restored(int64_t p) override { at = p, row = p > 0 ? cell[(size_t) (p - 1)] : 0; }   // the state is in the cells
    std::vector<ConversationCells> cells(int64_t positions) const override {
        std::vector<ConversationCells> all(1);
        all[0].shape.cells = positions, all[0].shape.page_size = 1, all[0].shape.heads = 1, all[0].shape.head_dim = 4;
        all[0].parts[0] = {reinterpret_cast<uint8_t*>(const_cast<uint64_t*>(cell.data())), (size_t) positions * sizeof(uint64_t)};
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

using Tokens = std::vector<int32_t>;
constexpr int64_t kAlike = 40;   // the server divides the third one's read so shortly after their start

/// A chat: `system` tokens of a system prompt that are the same in every chat below `parts` and `name`'s own from there on (but
/// that the second and the third go on alike for some), then `turns` turns of `user` tokens each, answered but for the last.
Tokens chat(int name, int64_t system, int64_t parts, int64_t user, int turns = 1) {
    Tokens t{kTurn, kSystem};
    for (int64_t i = 2; i < system; ++i) t.push_back(i < parts ? 8 + (int) (i * 7 % 11) : name > 1 && i < parts + kAlike ? 20 : 20 + name);
    for (int k = 0; k < turns; ++k) {
        t.push_back(kTurn), t.push_back(kUser);
        for (int64_t i = 0; i < user; ++i) t.push_back(8 + (int) ((i * 5 + name + k) % 13));
        t.push_back(kTurn), t.push_back(kReply);
        if (k + 1 < turns) t.push_back(40 + name);
    }
    return t;
}

/// A server with that model.
struct Server {
    Digest model;
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile file;
    std::string err;
    basalt::model::Started started;
    std::unique_ptr<SessionRuntime> rt;
    int64_t read = 0;   // tokens the last prompt read

    explicit Server(int64_t at) {
        opts.max_context = kCells;
        opts.turn_token = kTurn, opts.reply_role_token = kReply, opts.system_role_token = kSystem;
        opts.prompt_cache_root = 256, opts.prompt_cache_root_at = at;
        opts.conversation_cache_mib = 64, opts.conversation_cache_min_free_mib = 0;
        started.model = std::make_unique<FakeModel>();
        started.sessions.push_back(basalt::model::make_conversation_session(model, "none"));
        rt = std::make_unique<SessionRuntime>(opts, file, err, started);
        rt->conversations.emplace((size_t) 64 << 20, 8);
    }
    uint64_t ask(const Tokens& prompt) {
        std::string line = "GEN 3 ";
        for (size_t i = 0; i < prompt.size(); ++i) line += (i ? "," : "") + std::to_string(prompt[i]);
        model.answered = false, model.rows_read = 0;
        rt->in_lines.push_back(line);
        if (rt->dispatch() != Flow::next || !model.answered) std::printf("FAIL the request is answered\n"), ++g_fail;
        read = model.rows_read;
        return model.answer;
    }
};

void check(bool ok, const std::string& what) {
    if (!ok) std::printf("FAIL %s\n", what.c_str()), ++g_fail;
}

}  // namespace

int main() {
    constexpr int64_t kSystemEnd = 1003;
    for (const int64_t user : {5, 40, 58, 59, 60, 61, 62, 63, 64, 300})
        for (const int64_t parts : {403, 990, 1003})
            for (const int64_t at : {0, 500, 1010, 1100}) {
                const std::string what = "a first turn of " + std::to_string(user) + ", system prompts alike to " + std::to_string(parts) + ", at:" + std::to_string(at);
                const Tokens a = chat(1, kSystemEnd, parts, user), a2 = chat(1, kSystemEnd, parts, user, 2), b = chat(2, kSystemEnd, parts, user),
                             b2 = chat(2, kSystemEnd, parts, user, 2), c = chat(3, kSystemEnd, parts, user);
                const auto alone = [&](std::initializer_list<const Tokens*> asked) {
                    Server s(0);
                    uint64_t last = 0;
                    for (const Tokens* t : asked) last = s.ask(*t);
                    return last;
                };
                Server s(at);
                check(s.ask(a) == alone({&a}), what + ": the first chat");
                check(s.ask(a2) == alone({&a, &a2}), what + ": its next turn");
                check(s.ask(b) == alone({&b}), what + ": a chat that parts from it");
                check(s.ask(c) == alone({&c}), what + ": the next one, from their start");
                const int64_t start = at > 0 && at < (int64_t) c.size() - 2 ? at : parts;
                // at:N also places a start behind the system prompt, which only chats with the same first turn share
                if (start <= parts) check(s.read < (int64_t) c.size() - start + kBlock, what + ": which it did not read again");
                check(s.ask(a2) == alone({&a, &a2}), what + ": back to the first");
                check(s.ask(b2) == alone({&b, &b2}), what + ": and to the second");
            }
    std::printf("shared_start_bits_test: %s\n", g_fail == 0 ? "ok" : "FAILED");
    return g_fail != 0;
}
