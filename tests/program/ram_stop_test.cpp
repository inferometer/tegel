// tests/program/ram_stop_test.cpp - a request that the RAM guard stops stays stopped until the next one, also when RAM comes
// back between two questions: a prompt read asks between its layers, and what it left cannot be read on.
#include "session_runtime.hpp"

#include "basalt/platform/memory.hpp"
#include "model/conversation_session.hpp"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::program::serve;
using basalt::platform::RamLevel;

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) std::printf("FAIL %s\n", what), ++g_fail;
}

RamLevel g_level = RamLevel::Ok;
bool g_asked = false;

/// Ten layers a chunk; RAM comes back as soon as one of them was told to stop.
struct Layers final : basalt::model::Conversation {
    std::function<bool()> stop;
    std::string why;
    int64_t at = 0;
    int stopped = 0;
    int64_t vocab() const override { return 64; }
    int64_t max_context() const override { return 8192; }
    int64_t position() const override { return at; }
    bool reset() override { return at = 0, true; }
    int feed_rows() const override { return 100; }
    void stop_when(std::function<bool()> s) override { stop = std::move(s); }
    bool feed(const int32_t*, int n, bool prompt) override {
        for (int l = 0; l < 10; ++l) {
            if (at == 100 && l == 5) g_level = RamLevel::Critical;   // RAM runs short inside the second chunk
            if (prompt && stop && stop()) {
                ++stopped;
                g_level = RamLevel::Ok;
                return why = basalt::model::kReadStopped, false;
            }
        }
        return at += n, true;
    }
    bool settle() override { return true; }
    bool logits(int, std::vector<float>&) override { return false; }
    void running_state(basalt::core::RunningState& s) const override { s.head.assign(8, 0); }
    void restored(int64_t p) override { at = p; }
    std::vector<basalt::model::ConversationCells> cells(int64_t) const override { return {}; }
    bool copy_cells(int, void*, const void*, size_t, bool) override { return false; }
    basalt::model::ModelSession::ExpertCounts expert_counts() const override { return {}; }
    std::vector<basalt::model::ModelSession::CardExperts> card_experts() const override { return {}; }
    std::vector<basalt::model::ModelSession::CardKv> card_kv() const override { return {}; }
    basalt::model::WeightPlaces weight_places() const override { return {}; }
    const std::string& error() const override { return why; }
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

}  // namespace

/// In place of platform::ram_guard_level (the linker's --wrap): a machine's RAM cannot be told to run short.
extern "C" RamLevel __wrap__ZN6basalt8platform15ram_guard_levelEPmS1_PNS0_12MemoryStallsEPbS4_(uint64_t* avail, uint64_t* floor,
                                 basalt::platform::MemoryStalls*, bool*, bool*) {
    g_asked = true;
    if (avail) *avail = g_level == RamLevel::Ok ? uint64_t{16} << 30 : 1;
    if (floor) *floor = uint64_t{2} << 30;
    return g_level;
}

int main() {
    Layers layers;
    basalt::program::CommonOptions opts;
    opts.max_context = 8192;
    basalt::core::ModelFile file;
    std::string err;
    basalt::model::Started started;
    started.model = std::make_unique<FakeModel>();
    started.sessions.push_back(basalt::model::make_conversation_session(layers, "none"));
    SessionRuntime rt(opts, file, err, started);
    check(!rt.halted(), "a request begins with enough RAM");
    check(g_asked, "the guard here stands in for the platform's: the --wrap symbol in tests_host.cmake is its name");
    const std::vector<int32_t> tokens(500, 1);
    basalt::model::PrefillRequest r;
    r.tokens = tokens.data(), r.n_tokens = 500;
    r.stop = [&] { return rt.halted(); };
    const basalt::model::Result read = rt.session().prefill_chunk(r);
    check(layers.stopped == 1 && layers.at == 100, "the read ends inside its second chunk");
    check(read.ok(), "which is a stop and not a fault");
    check(rt.halted() && rt.ram_stopped(), "the server that asks after it hears the same");
    { const std::lock_guard<std::mutex> lock(rt.ram_stop_mu); rt.ram_stop_reason.clear(); }   // as the next request begins
    check(!rt.halted(), "the next request runs");
    std::printf("ram_stop_test: %s\n", g_fail == 0 ? "ok" : "FAILED");
    return g_fail != 0;
}
