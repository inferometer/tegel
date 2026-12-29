// tests/program/policy_prices_test.cpp - the server's start hands a session's window prices to the draft policy (CPU only):
// a session that states them gives a policy with prices, one that states none leaves the policy to time its windows.
#include "state.hpp"
#include "session_runtime.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

/// A session with windows of 8 rows that states the prices of `priced` widths.
struct PricedSession final : basalt::model::ModelSession {
    int priced = 0;
    int max_window() const override { return 8; }
    int window_shape(double* check, double* rest, int n) const override {
        const int rows = std::min(n, priced);
        for (int t = 0; t < rows; ++t) check[t] = t < 2 ? 40.0 + 7.0 * t : 62.0, rest[t] = 10.0;
        return rows;
    }
    basalt::model::Result set_logit_bias(const float*) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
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

/// The policy of a server started over a session that states `priced` widths: whether it has prices, and the drafts it asks for
/// after a window of two rows.
void start(int priced, bool want, int drafts) {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile file;
    std::string err;
    basalt::model::Started started;
    opts.max_context = 256;
    started.model = std::make_unique<OneModel>();
    auto one = std::make_unique<PricedSession>();
    one->priced = priced;
    started.sessions.push_back(std::move(one));
    SessionRuntime rt(opts, file, err, started);
    CHECK(rt.init_before_input() == 0);
    CHECK(rt.policy && rt.policy->priced() == want);
    CHECK(rt.policy && rt.policy->drafts(2, 7) == drafts);
}

}  // namespace

int main() {
    start(8, true, 7);    // three to eight rows at one price: every draft is asked for
    start(0, false, 2);   // no prices: as many drafts as the last window had rows
    if (g_fail == 0) std::printf("policy_prices_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
