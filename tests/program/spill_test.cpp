// tests/program/spill_test.cpp - which conversations SessionRuntime::spill_to_disk writes to a disk tier on this machine's
// temporary folder (CPU only): each once after its last turn, also with a budget too small for all of them; one larger than
// the writer's queue, from the session and at the exit from RAM; none any more once a line waits.
#include "park_mount.hpp"
#include "session_runtime.hpp"

#include "model/conversation_session.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace basalt::program::serve;
using basalt::model::ConversationCells;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

constexpr int64_t kTokens = 5000, kCells = 8192, kCellBytes = 256;   // 1.2 MiB of keys, as much of values

/// Cells in host memory; `format`: how a row is written, with fewer bytes in the second.
struct Cells final : basalt::model::Conversation {
    std::vector<uint8_t> k, v;
    uint8_t state[64] = {};
    std::string none;
    int format = 0;
    std::string words;   // state_form()
    size_t row() const { return (size_t) (format == 0 ? kCellBytes : kCellBytes / 2); }
    explicit Cells(int seed) : k(kCells * kCellBytes), v(kCells * kCellBytes) {
        for (size_t i = 0; i < k.size(); ++i) k[i] = (uint8_t) (i * 31 + i / 251 + (size_t) seed), v[i] = (uint8_t) (i * 17 + i / 241 + (size_t) seed);
        state[0] = (uint8_t) seed;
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
    std::string state_form() const override { return words; }
    std::vector<ConversationCells> cells(int64_t positions) const override {
        std::vector<ConversationCells> all(1);
        all[0].shape.format = format;
        all[0].shape.cells = positions;
        all[0].shape.page_size = 1;
        all[0].shape.heads = 1;
        all[0].shape.head_dim = kCellBytes / 2;
        all[0].device = 0;
        all[0].parts[0] = {const_cast<uint8_t*>(k.data()), (size_t) positions * row()};
        all[0].parts[1] = {const_cast<uint8_t*>(v.data()), (size_t) positions * row()};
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

/// Two slots, each with an idle conversation of its own. `shared`: on that folder, which stays, under the server's own identity.
struct Server {
    std::string dir;
    bool own;
    Cells a{1}, b{2};
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile model_file;
    std::string err;
    basalt::model::Started started;
    std::unique_ptr<SessionRuntime> rt;

    Server(uint64_t budget, int64_t queue_mib, const std::string& shared = {}, int format = 0, const std::string& words = {}) : dir(shared), own(shared.empty()) {
        if (own) {
            dir = (std::filesystem::temp_directory_path() / ("spill_test_" + std::to_string(basalt::platform::process_id()))).string();
            std::filesystem::remove_all(dir);
            std::filesystem::create_directories(dir);
        }
        a.format = b.format = format;
        a.words = b.words = words;
        opts.model = dir + "/model";
        opts.max_context = kCells;
        opts.batch = 2;
        opts.conversation_cache_disk_min_tokens = 1;
        opts.conversation_cache_min_free_mib = 0;
        opts.conversation_cache_disk_queue_mib = queue_mib;
        started.model = std::make_unique<FakeModel>();
        started.sessions.push_back(basalt::model::make_conversation_session(a, "none"));
        started.sessions.push_back(basalt::model::make_conversation_session(b, "none"));
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        rt->conversations = basalt::core::ConversationCache(64 << 20, 4);
        CHECK(rt->disk.open(dir, own ? 7 : rt->stored_identity(), budget, err));
        rt->bs.resize(2);
        for (int i = 0; i < 2; ++i) turn(i, 1.0);
    }
    ~Server() {
        rt.reset();
        if (own) std::filesystem::remove_all(dir);
    }
    /// A turn of slot `i`'s conversation that ended at `busy` on the busy clock.
    void turn(int i, double busy) {
        auto& s = rt->bs[(size_t) i];
        s.ids.assign((size_t) kTokens, i + 1);
        s.ids.back() = (int32_t) busy;
        s.cached = true;
        s.idle_busy = busy;
    }
    /// The saves of one pause, as dispatch() makes them; more than `most` is endless.
    size_t pause(size_t most = 10) {
        size_t n = 0;
        for (; n < most; ++n) {
            if (rt->spill_to_disk(false, 1, true).written == 0) break;
            rt->disk.flush();
        }
        return n;
    }
    /// How much of slot `i`'s conversation the folder has for its next turn.
    int64_t found(int i) {
        std::vector<int32_t> next = rt->bs[(size_t) i].ids;
        next.push_back(9);
        return rt->disk.best(next.data(), next.size(), {}, rt->bs[(size_t) i].cvec).tokens;
    }
    bool stored(int i) { return rt->disk.holds(rt->bs[(size_t) i].ids, {}, rt->bs[(size_t) i].cvec); }
    basalt::core::ConversationStore::Stats stats() { return rt->disk.flush(), rt->disk.stats(); }
};

void small_budget(int64_t queue_mib) {
    Server s(3 << 20, queue_mib);   // one of the two
    CHECK(s.pause() == 2);
    CHECK(s.stats().written == 2 && s.stats().files == 1 && s.stats().evicted == 1);
    CHECK(s.pause() == 0);
    s.turn(0, 2.0);
    CHECK(s.pause() == 1);
}

void above_the_queue() {
    Server s(64 << 20, 1);
    const auto all = s.rt->spill_to_disk(false, SIZE_MAX, true);
    CHECK(all.written == 2 && !all.refused && !all.stopped);
    CHECK(s.stats().files == 2 && s.stats().streamed == 2);
    // a parked one at the exit
    Server t(64 << 20, 1);
    basalt::core::SavedConversation image;
    std::string e;
    CHECK(t.rt->capture(image, t.rt->bs[1].ids, {}, {}, false, e));
    CHECK(image.bytes() > (1 << 20) && t.rt->conversations->put(std::move(image)));
    t.rt->bs[0].cached = t.rt->bs[1].cached = false;
    CHECK(t.rt->spill_to_disk(true, SIZE_MAX).written == 1 && t.stats().files == 1);
}

void a_line_waits() {
    Server s(64 << 20, 1);
    s.rt->in_lines.push_back("GEN 1 1,2");
    const auto r = s.rt->spill_to_disk(false, SIZE_MAX, true);
    CHECK(r.stopped && r.written == 0 && s.stats().dropped <= 1);
    s.rt->in_lines.clear();
    CHECK(s.pause() == 2 && s.stats().files == 2);
}

/// A conversation that another one's return pushed out of RAM is on disk for its next turn, not between the two tiers.
void pushed_out_by_a_return() {
    Server s(64 << 20, 64);
    const auto image = [&](int i) {
        basalt::core::SavedConversation c;
        std::string e;
        CHECK(s.rt->capture(c, s.rt->bs[(size_t) i].ids, {}, {}, s.rt->bs[(size_t) i].cvec, e));
        return c;
    };
    s.rt->conversations = basalt::core::ConversationCache(image(0).bytes() * 3 / 2, 4);   // room for one
    s.rt->conversations->set_spill(true);
    std::optional<basalt::core::SavedConversation> lent = image(0);
    CHECK(s.rt->conversations->put(image(1)));
    CHECK(s.found(1) == 0);
    repark_refused(*s.rt->conversations, lent, 2);
    s.rt->store_spilled();
    CHECK(s.found(1) == kTokens && s.found(0) == 0);
    CHECK(s.rt->conversations->take_spilled().empty() && s.stats().written == 1);
}

/// Servers whose K/V has another format, or whose state is of another form (a drafter's context, another arithmetic of the prompt attention), share a folder: neither finds,
/// counts as stored or removes the other's.
void two_formats() {
    const std::string dir = (std::filesystem::temp_directory_path() / ("spill_test_formats_" + std::to_string(basalt::platform::process_id()))).string();
    std::filesystem::create_directories(dir);
    { std::FILE* f = std::fopen((dir + "/model").c_str(), "wb"); CHECK(f != nullptr); if (f) std::fputs("a model", f), std::fclose(f); }
    for (const int of : {0, 1, 2, 3}) {
        Server f(64 << 20, 64, dir, of == 1, of == 2 ? "drafter 1" : of == 3 ? "attention-fp16-sums" : "");
        CHECK(f.found(0) == 0 && f.found(1) == 0 && !f.stored(0) && !f.stored(1));
        CHECK(f.pause() == 2);
        CHECK(f.stats().written == 2 && f.stats().files == 2);
    }
    for (const int of : {0, 1, 2, 3}) {
        Server f(64 << 20, 64, dir, of == 1, of == 2 ? "drafter 1" : of == 3 ? "attention-fp16-sums" : "");
        CHECK(f.found(0) == kTokens && f.found(1) == kTokens && f.stored(0) && f.stored(1));
        CHECK(f.stats().files == 2 && f.stats().read_bytes == 0);
    }
    std::filesystem::remove_all(dir);
}

}  // namespace

int main() {
    two_formats();
    small_budget(64);
    small_budget(1);
    above_the_queue();
    a_line_waits();
    pushed_out_by_a_return();
    std::printf("spill_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail != 0;
}
