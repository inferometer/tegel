// tests/core/expert_heat_test.cpp - the use-ranked expert residency against a direct search over every place.
#include "basalt/core/expert_heat.hpp"

#include <cstdio>
#include <random>
#include <set>

namespace {
int failed = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    ++failed;
    std::printf("FAIL: %s\n", what);
}
}  // namespace

int main() {
    using basalt::core::ExpertHeat;
    const int L = 4, E = 16, S = 20;
    std::vector<std::pair<int32_t, int32_t>> ranked;
    for (int e = 0; e < E; ++e)
        for (int l = 0; l < L; ++l) ranked.emplace_back(l, e);
    ExpertHeat none;
    check(none.slot_of(0, 0) == ExpertHeat::kNone, "an unopened tier holds nothing");

    ExpertHeat h;
    h.open(L, E, S, ranked);
    for (size_t i = 0; i < ranked.size(); ++i)
        check(h.slot_of(ranked[i].first, ranked[i].second) == (i < S ? static_cast<int32_t>(i) : ExpertHeat::kNone),
              "the first of the ranking start resident");
    check(h.take(3, 15) == ExpertHeat::kNone, "an unused expert takes no place");
    h.use(3, 15, h.use_weight(0));
    check(h.take(3, 15) == S - 1, "one use takes the place of the lowest ranked");
    check(h.slot_of(ranked[S - 1].first, ranked[S - 1].second) == ExpertHeat::kNone, "the victim left");
    check(h.take(3, 15) == ExpertHeat::kNone, "a resident takes no second place");

    std::mt19937 rng(7);
    for (int t = 0; t < 400000; ++t) {
        const int l = static_cast<int>(rng() % L), e = static_cast<int>((rng() % E) * (rng() % E) / E);
        h.use(l, e, h.use_weight(0));
        h.advance(1);
        if (t % 997 != 0 && t < 399000) continue;
        double cold = 1e300;
        std::set<int32_t> places;
        for (int i = 0; i < L * E; ++i)
            if (const int32_t s = h.slot_of(i / E, i % E); s != ExpertHeat::kNone) {
                places.insert(s);
                cold = std::min(cold, h.heat(i / E, i % E));
            }
        check(places.size() == S && *places.begin() == 0 && *places.rbegin() == S - 1, "every place has one owner");
        const bool resident = h.slot_of(l, e) != ExpertHeat::kNone;
        const double mine = h.heat(l, e);
        const int32_t got = h.take(l, e);
        check((got != ExpertHeat::kNone) == (!resident && mine > cold * ExpertHeat::kMargin), "the coldest gives way by the margin");
    }
    if (failed == 0) std::printf("expert_heat_test: ok\n");
    return failed == 0 ? 0 : 1;
}
