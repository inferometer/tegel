// tests/program/respell_bound_test.cpp - Request::respell_prompt against the cells the admission backed (CPU only):
// a held spelling whose grown prompt runs past admit_backed is refused - the read writes K/V up to the grown length
// and backs nothing of its own - and a shorter spelling that stays within the cells stands in its place.
#include "state.hpp"
#include "request.hpp"
#include "session_runtime.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/platform/system.hpp"

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

struct FakeSession final : basalt::model::ModelSession {
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
};

struct TestRuntime final : Runtime {
    FakeSession sess{};
    TestRuntime(basalt::program::CommonOptions& opts, basalt::core::ModelFile& mf,
                std::string& err_s, const int64_t& nv,
                std::optional<basalt::program::grammar::PackVocab>& pv)
        : Runtime(opts, mf, err_s, nv, pv) {}
    int init_before_input() override { return 0; }
    int init_after_input() override { return 0; }
    void print_info() override {}
    bool next_batch_window() override { return false; }
    bool vram_command(const std::string&, std::string&, bool, std::string*) override { return false; }
    void sleep_command(bool, std::string&, std::string&) override {}
    Flow run_request() override { return Flow::quit; }
    bool park_current(size_t, int64_t) override { return false; }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string&) override { return false; }
    int64_t slot_context(int) const override { return 4096; }
    bool copy_to_slot(int, const std::vector<int32_t>&, std::string&) override { return false; }
    bool slot0_solo() const override { return false; }
    void enc_command(const std::string&) override {}
    Spilled spill_to_disk(bool, size_t, bool) override { return {}; }
    bool park_idle_engine(std::string&) override { return false; }
    int64_t disk_min_tokens() const override { return 0; }
    basalt::model::ModelSession& slot_session(int) override { return sess; }
};

struct TestRequest final : Request {
    using Request::Request;
    using Request::prepare_prompt;
    using Request::respell_prompt;
    using Request::respelled_length;
    using Request::ids;
    using Request::ids32;
    using Request::n;
    using Request::max_new;
    Flow prepare_image() override { return Flow::proceed; }
    Flow decode() override { return Flow::proceed; }
    Flow set_sampling() override { return Flow::proceed; }
    Flow read_to(int64_t) override { return Flow::proceed; }
    bool release_room() override { return true; }
    bool checkpoint_mount(const ConvCheckpoint&) override { return true; }
};

// The request as restore() leaves it before the respell: the prompt in both views, its own current ids.
struct Harness {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile model_file;
    std::string err_s;
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv;
    TestRuntime rt;
    TestRequest req;
    explicit Harness(const std::vector<int32_t>& prompt, int64_t backed, int64_t vocab = 0)
        : nv(vocab), rt(opts, model_file, err_s, nv, pv), req(rt) {
        opts.max_context = 64;
        rt.admit_slot = -1;   // a solo request: the context is the engine's, the answer cap the request's
        rt.admit_backed = backed;
        // ids 1-11: "a", "b", "ab", "<end>", a newline, "c", "<sys>", "hi" - all ordinary
        const std::string vocab_json = "{\"a\":1,\"b\":2,\"ab\":3,\"<end>\":4,\"\\n\":5,\"c\":6,\"<sys>\":10,\"hi\":11}";
        const std::string types = "[1,1,1,1,1,1,1,1,1,1,1,1]";
        std::string err;
        if (!rt.text_tokenizer.load(vocab_json, "", types, err)) { std::printf("FAIL tokenizer: %s\n", err.c_str()); ++g_fail; }
        rt.conversations = basalt::core::ConversationCache(1 << 20, 4);
        rt.live_ok = true;
        req.ids.assign(prompt.begin(), prompt.end());
        req.ids32 = prompt;
        req.n = (int64_t) prompt.size();
        req.max_new = 4;
        rt.cur = req.ids;
    }
};

/// A session with windows of one token that says which positions it was asked to back, and refuses those past `room`.
struct BackedSession final : basalt::model::ModelSession {
    int64_t room = 1000;
    std::vector<int64_t> asked;
    int max_window() const override { return 1; }
    basalt::model::Result set_logit_bias(const float*) override { return {}; }
    basalt::model::Result kv_back(int64_t positions) override {
        asked.push_back(positions);
        if (positions > room) return {basalt::model::Status::Refused, "no room"};
        return {};
    }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    basalt::model::Result decode_window(const basalt::model::DecodeRequest& r) override {
        if (r.next_token) *r.next_token = 9;
        return {};
    }
};

struct OneModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    OneModel() { d.n_vocab = 64; }
    const basalt::model::ModelDesc& desc() const override { return d; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
    basalt::model::Result attach(const basalt::model::LoadRequest&,
                                 std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
};

/// A whole request in the server: "ab" `pieces` times in the prompt, held as "a", "b"; `room` positions of memory. The
/// conversation the session holds after it, and what it was asked to back first.
void whole_request(int pieces, int64_t room, bool kept) {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile file;
    std::string err;
    basalt::model::Started started;
    opts.max_context = 256;
    opts.prompt_cache = 4;
    opts.eos_ids = {9};
    started.model = std::make_unique<OneModel>();
    auto one = std::make_unique<BackedSession>();
    BackedSession& session = *one;
    session.room = room;
    started.sessions.push_back(std::move(one));
    SessionRuntime rt(opts, file, err, started);
    rt.policy.emplace(1, 0.03, false, false);
    rt.conversations.emplace((size_t) 1 << 20, 4);
    rt.solo_slot = rt.admit_slot = -1;
    if (!rt.text_tokenizer.load("{\"a\":1,\"b\":2,\"ab\":3,\"\\n\":5,\"c\":6,\"hi\":7,\"x\":8}", "", "[1,1,1,1,1,1,1,1,1]", err)) ++g_fail;
    std::vector<int32_t> held = {7};
    rt.line = "GEN 1 7";
    for (int i = 0; i < pieces; ++i) held.push_back(1), held.push_back(2), rt.line += ",3";
    rt.line += ",5,6";
    rt.live = held;
    rt.live_ok = rt.cvec_cached = true;
    (void) SessionRequest(rt).execute();
    const int64_t n = pieces + 3;
    CHECK(!session.asked.empty() && session.asked.front() == n + pieces + 1);
    std::vector<int32_t> want = kept ? held : std::vector<int32_t>{7};
    if (!kept) want.resize(1 + (size_t) pieces, 3);
    want.push_back(5), want.push_back(6);
    CHECK(rt.live.size() >= want.size() && std::equal(want.begin(), want.end(), rt.live.begin()));
}

}  // namespace

int main() {
    whole_request(2, 1000, true);    // two tokens more than the client's text has, one drafted window's worth or not
    whole_request(9, 1000, true);
    whole_request(9, 14, false);     // no memory for the longer spelling: the request runs as the client wrote it
    {   // The model wrote a, b; the prompt reads ab: the spelling grows the prompt by one token, and the admission
        // backed the prompt's own length - the respell runs past the cells, and is refused.
        Harness h({10, 11, 3, 4, 5, 6}, 6);
        h.rt.live = {10, 11, 1, 2};
        h.req.respell_prompt();
        CHECK(h.req.n == 6);
        CHECK(h.rt.cur == std::vector<int64_t>({10, 11, 3, 4, 5, 6}));
    }
    {   // The same spelling with the cells for it: it stands, and the prompt becomes the held ids, then its own
        // tokens from the boundary.
        Harness h({10, 11, 3, 4, 5, 6}, 7);
        h.rt.live = {10, 11, 1, 2};
        h.req.respell_prompt();
        CHECK(h.req.n == 7);
        CHECK(h.rt.cur == std::vector<int64_t>({10, 11, 1, 2, 4, 5, 6}));
    }
    {   // A live spelling one token past the backed cells leaves the parked one that stays within them: the longest
        // eligible spelling, not the longest one.
        Harness h({10, 3, 3, 3}, 5);
        h.rt.live = {10, 1, 2, 1, 2};   // "a b" splits the prompt's first two "ab" tokens: grows to 6
        using basalt::core::ConversationCheckpoint;
        using basalt::core::SavedConversation;
        SavedConversation s;
        s.live.ids = {10, 1, 2, 3};     // one split, the rest exact: grows to 5
        s.live.state_a.resize(64, 7);
        s.cvec = false;
        ConversationCheckpoint root;
        root.source = ConversationCheckpoint::kRoot;
        root.ids = {10};
        root.state_a.resize(64, 7);
        s.checkpoints = {root};
        h.rt.conversations->put(std::move(s));
        h.req.respell_prompt();
        CHECK(h.req.n == 5);
        CHECK(h.rt.cur == std::vector<int64_t>({10, 1, 2, 3, 3}));
    }
    {   // A parked chat returns with an earlier reply in other tokens and its last reply cut: only its checkpoints
        // meet the prompt, and the deepest one is not the last of the chain.
        Harness h({10, 11, 3, 3, 5, 6}, 8);
        using basalt::core::ConversationCheckpoint;
        basalt::core::SavedConversation s;
        s.live.ids = {10, 11, 1, 2, 1, 2, 6, 6};
        s.live.state_a.resize(64, 7);
        s.cvec = false;
        for (int len : {1, 6, 4}) {
            ConversationCheckpoint c;
            if (len == 1) c.source = ConversationCheckpoint::kRoot;
            c.ids.assign(s.live.ids.begin(), s.live.ids.begin() + len);
            c.state_a.resize(64, 7);
            s.checkpoints.push_back(std::move(c));
        }
        h.rt.conversations->put_slot(std::move(s), 4);
        CHECK(h.rt.conversations->best(h.req.ids32, {}, false).tokens == 1);
        h.req.respell_prompt();
        CHECK(h.req.ids32 == std::vector<int32_t>({10, 11, 1, 2, 1, 2, 5, 6}));
        const auto m = h.rt.conversations->best(h.req.ids32, {}, false);
        CHECK(m.tokens == 6 && !m.live);
    }
    // The cells an admission asks for, in a server whose windows hold one token: the held spelling stands, however much longer.
    for (const int pieces : {1, 2, 5, 40}) {   // "ab" of the prompt, written as "a", "b" this often
        for (const int where : {0, 1, 2}) {    // the live conversation, a checkpoint of it, a parked one
            std::vector<int32_t> prompt = {10, 11}, held = prompt;
            for (int i = 0; i < pieces; ++i) prompt.push_back(3), held.push_back(1), held.push_back(2);
            prompt.push_back(5), prompt.push_back(6);
            Harness h(prompt, 0);
            h.opts.max_context = 200;
            if (where == 0) h.rt.live = held;
            if (where == 1) {
                h.rt.live = {10};
                basalt::core::ConversationCheckpoint c;
                c.ids = held;
                h.rt.checks.push_back(std::move(c));
            }
            if (where == 2) {
                basalt::core::SavedConversation s;
                s.live.ids = held;
                s.live.state_a.resize(64, 7);
                s.cvec = false;
                h.rt.conversations->put(std::move(s));
            }
            const int64_t n = (int64_t) prompt.size();
            CHECK(h.req.respelled_length() == n + pieces);
            h.rt.admit_backed = n + 1;   // what was asked for before
            h.req.respell_prompt();
            CHECK(h.req.n == (pieces == 1 ? n + 1 : n));
            Harness g(prompt, 0);
            g.opts.max_context = 200;
            g.rt.live = held;
            g.rt.admit_backed = g.req.respelled_length() + 1;
            g.req.respell_prompt();
            CHECK(g.req.n == n + pieces);
        }
    }
    {   // A prompt that leaves a conversation on disk behind its checkpoint, whose reply the client spells in other pieces: the
        // checkpoint's ids stand. The one behind a picture is not asked, nor is another control-vector state's.
        const auto dir = std::filesystem::temp_directory_path() /
                         ("basalt-respell-disk-checkpoint-" + std::to_string(basalt::platform::process_id()));
        struct Cleanup {
            std::filesystem::path path;
            ~Cleanup() { std::error_code ec; std::filesystem::remove_all(path, ec); }
        } cleanup{dir};
        const auto utf8 = dir.u8string();
        const std::vector<int32_t> prompt{10, 3, 5, 11, 6}, respelled{10, 1, 2, 5, 11, 6};
        Harness h(prompt, 16);
        h.rt.live_ok = false;
        constexpr uint64_t budget = 8u << 20;
        CHECK(h.rt.disk.open(std::string(utf8.begin(), utf8.end()), 1, budget, h.err_s));
        basalt::core::SavedConversation s;
        s.cvec = false;
        s.live.ids = {10, 1, 2, 5};
        s.live.state_a.resize(64, 7);
        s.checkpoints = {s.live};
        s.live.ids.insert(s.live.ids.end(), 4097, 11);   // more than the writer adds to a stored conversation in place
        s.live.imgs = {{100, 42}};
        s.checkpoints.push_back(s.live);
        s.checkpoints.back().ids.resize(200);
        CHECK(h.rt.disk.put(basalt::core::SavedConversation(s), budget));
        h.rt.disk.flush();
        CHECK(h.rt.disk.stats().written == 1);
        std::vector<std::vector<int32_t>> asked;
        const auto ask = [&](std::span<const int32_t> ids) { asked.emplace_back(ids.begin(), ids.end()); };
        h.rt.disk.each_checkpoint_ids(true, ask);
        CHECK(asked.empty());
        h.rt.disk.each_checkpoint_ids(false, ask);
        CHECK(asked == std::vector<std::vector<int32_t>>({{10, 1, 2, 5}}));
        CHECK(h.rt.disk.best(prompt.data(), prompt.size(), {}, false).tokens == 0);
        CHECK(h.req.respelled_length() == 6);
        h.req.respell_prompt();
        CHECK(h.req.ids32 == respelled);
        CHECK(h.rt.disk.best(h.req.ids32.data(), h.req.ids32.size(), {}, false).tokens == 4);
    }
    {   // nothing to respell: the prompt's own length; and no more than the context has room for
        Harness h({10, 11, 3, 3, 5, 6}, 0);
        h.rt.live = {10, 11, 3};
        CHECK(h.req.respelled_length() == 6);
        h.rt.live = {10, 11, 1, 2, 1, 2};
        CHECK(h.req.respelled_length() == 8);
        h.opts.max_context = 16;
        CHECK(h.req.respelled_length() == 6);
    }
    {   // A stale record: prepare_prompt() zeroes it before admitting, and the base admit_room records nothing,
        // so the record stays zeroed and the respell is refused - not the last request's number.
        Harness h({10, 11, 3, 4, 5, 6}, 7, 1000);
        h.rt.admit_backed = 99;
        h.req.prepare_prompt();
        CHECK(h.rt.admit_backed == 0);
        h.rt.live = {10, 11, 1, 2};
        h.req.respell_prompt();
        CHECK(h.req.n == 6);
    }
    if (g_fail) return 1;
    std::printf("respell_bound_test: ok\n");
    return 0;
}
