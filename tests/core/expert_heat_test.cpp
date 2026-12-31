// tests/core/expert_heat_test.cpp - the use-ranked expert residency against a direct search over every place.
#include "basalt/core/expert_heat.hpp"

#include <cmath>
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

    {   // layers 2 and 3 first in the ranking: they get four of five places while others are left, and each keeps its order
        std::vector<std::pair<int32_t, int32_t>> hot;
        for (const int l : {2, 3, 0, 1})
            for (int e = 0; e < E; ++e) hot.emplace_back(l, e);
        const auto held = [](int32_t l) { return l >= 2; };
        const auto capped = basalt::core::at_most(hot, 0.8, held);
        std::vector<std::pair<int32_t, int32_t>> of[2], was[2];
        size_t most = 0;
        for (size_t i = 0; i < capped.size(); ++i) {
            of[held(capped[i].first)].push_back(capped[i]), was[held(hot[i].first)].push_back(hot[i]);
            if (of[0].size() < 2 * E && of[1].size() * 5 > (i + 1) * 4) ++most;
        }
        check(capped.size() == hot.size() && of[0] == was[0] && of[1] == was[1] && most == 0, "no more than the share in any beginning, both in their order");
        check(basalt::core::at_most(ranked, 0.8, held) == ranked, "an order within the share stays as it is");
        check(basalt::core::at_most(hot, 0.8, [](int32_t) { return true; }) == hot, "layers without others take every place");
    }
    {   // a chunk of many rows with a short half-life
        ExpertHeat s;
        s.open(L, E, S, ranked, {}, 24.0);
        for (int i = 0; i < 40; ++i) s.use(3, 15, s.use_weight(16383, 16384)), s.advance(16384);
        check(std::isfinite(s.heat(3, 15)) && s.heat(3, 15) > 0.9 && s.take(3, 15) != ExpertHeat::kNone, "long chunks leave the heat finite");
    }
    // chunks of any length behind written tokens: the heats stay finite, and the choices are those of numbers without an end
    // (a long double counts to 2^16384)
    for (const int rows : {4096, 24576, 26624, 32768, 400000}) {
        const double half = 32.0;
        ExpertHeat s;
        s.open(L, E, S, ranked, {}, half);
        std::vector<long double> want(static_cast<size_t>(L * E), 0.0L);
        std::mt19937 draw(3);
        const auto pass = [&](int n, double of) {
            for (long double& w : want) w *= std::exp2(-static_cast<long double>(n) / half);
            for (int l = 0; l < L; ++l)
                for (int r = 0; r < n; ++r) {
                    const int e = static_cast<int>((draw() % E) * (draw() % E) / E);
                    s.use(l, e, s.use_weight(r, n) * of);
                    want[static_cast<size_t>(l * E + e)] += of * std::exp2(static_cast<long double>(r - n) / half);
                }
            s.advance(n);
            bool close = true;
            for (int i = 0; i < L * E; ++i) {
                const long double x = s.heat(i / E, i % E), y = want[static_cast<size_t>(i)];
                close = close && std::isfinite(s.heat(i / E, i % E)) && std::fabs(x - y) <= 1e-9L * y + 2e-3L;
            }
            check(close, "a long chunk's rows count as they should");
        };
        for (int t = 0; t < 6300; ++t) pass(1, 1.0);
        for (int again = 0; again < 3; ++again) {
            pass(rows, 0.3);
            for (int i = 0; i < L * E; ++i) {
                double cold = 1e300;
                for (int j = 0; j < L * E; ++j)
                    if (s.slot_of(j / E, j % E) != ExpertHeat::kNone) cold = std::min(cold, s.heat(j / E, j % E));
                const bool gets = s.slot_of(i / E, i % E) == ExpertHeat::kNone && s.heat(i / E, i % E) > cold * ExpertHeat::kMargin;
                check((s.take(i / E, i % E) != ExpertHeat::kNone) == gets, "and the coldest gives way after it");
            }
        }
    }

    ExpertHeat h;
    h.open(L, E, S, ranked);
    for (size_t i = 0; i < ranked.size(); ++i)
        check(h.slot_of(ranked[i].first, ranked[i].second) == (i < S ? static_cast<int32_t>(i) : ExpertHeat::kNone),
              "the first of the ranking start resident");
    check(h.take(3, 15) == ExpertHeat::kNone, "an unused expert takes no place");
    h.use(3, 15, h.use_weight(0, 1));
    check(h.take(3, 15) == S - 1, "one use takes the place of the lowest ranked");
    check(h.slot_of(ranked[S - 1].first, ranked[S - 1].second) == ExpertHeat::kNone, "the victim left");
    check(h.take(3, 15) == ExpertHeat::kNone, "a resident takes no second place");

    std::mt19937 rng(7);
    for (int t = 0; t < 400000; ++t) {
        const int l = static_cast<int>(rng() % L), e = static_cast<int>((rng() % E) * (rng() % E) / E);
        h.use(l, e, h.use_weight(0, 1));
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
        const int32_t next = h.place_for(l, e, {});
        const int32_t got = h.take(l, e);
        check(got == next, "an expert is told the place that it then takes");
        check((got != ExpertHeat::kNone) == (!resident && mine > cold * ExpertHeat::kMargin), "the coldest gives way by the margin");
    }

    // kept places: their experts stay through uses, a rescale, a loan of the others and a copy of the tier
    ExpertHeat k;
    const int K = 6;
    k.open(L, E, S, ranked, {}, 2.0);
    k.keep(K);
    const auto stay = [&](const ExpertHeat& of, const char* what) {
        for (int i = 0; i < K; ++i) check(of.slot_of(ranked[static_cast<size_t>(i)].first, ranked[static_cast<size_t>(i)].second) == i, what);
    };
    std::set<int32_t> given;
    for (int t = 0; t < 20000; ++t) {
        const int i = K + static_cast<int>(rng() % (L * E - K));
        k.use(ranked[static_cast<size_t>(i)].first, ranked[static_cast<size_t>(i)].second, k.use_weight(0, 1));
        k.advance(1);
        if (const int32_t s = k.take(ranked[static_cast<size_t>(i)].first, ranked[static_cast<size_t>(i)].second); s != ExpertHeat::kNone) given.insert(s);
    }
    check(static_cast<int>(given.size()) == S - K && *given.begin() == K, "every place but the kept ones changes hands");
    stay(k, "a kept place keeps its expert");
    k.lend(K);
    ExpertHeat copy = k;
    k.use(3, 15, k.use_weight(0, 1));
    copy.use(3, 15, copy.use_weight(0, 1));
    check(k.take(3, 15) == ExpertHeat::kNone && copy.take(3, 15) == ExpertHeat::kNone, "with all others lent there is no place to take");
    k.reclaim();
    check(k.take(3, 15) >= K, "a place that is back is taken");
    stay(k, "a kept place keeps its expert through a loan");

    // two sizes: layers 0 and 2 small, 1 and 3 large
    const std::vector<int32_t> size = {0, 1, 0, 1};
    for (const bool own : {false, true}) {   // own: no expert in a larger place
        ExpertHeat z;
        z.open(L, E, S, ranked, size, ExpertHeat::kHalfLife, ExpertHeat::kNone, own);
        std::vector<int32_t> place(S);
        for (int i = 0; i < S; ++i) place[static_cast<size_t>(i)] = size[static_cast<size_t>(ranked[static_cast<size_t>(i)].first)];
        const auto takes = [&](int32_t at, int32_t of) { return own ? at == of : at >= of; };
        for (int t = 0; t < 100000; ++t) {
            const int l = static_cast<int>(rng() % L), e = static_cast<int>((rng() % E) * (rng() % E) / E);
            z.use(l, e, z.use_weight(0, 1));
            z.advance(1);
            double cold = 1e300;
            for (int i = 0; i < L * E; ++i)
                if (const int32_t s = z.slot_of(i / E, i % E); s != ExpertHeat::kNone) {
                    check(takes(place[static_cast<size_t>(s)], size[static_cast<size_t>(i / E)]), "an expert's place holds it");
                    if (takes(place[static_cast<size_t>(s)], size[static_cast<size_t>(l)])) cold = std::min(cold, z.heat(i / E, i % E));
                }
            const bool resident = z.slot_of(l, e) != ExpertHeat::kNone;
            const double mine = z.heat(l, e);
            check((z.take(l, e) != ExpertHeat::kNone) == (!resident && mine > cold * ExpertHeat::kMargin),
                  "the coldest place large enough gives way");
        }
    }
    // a chunk's layers in order: only those up to the running one give up places
    ExpertHeat c;
    c.open(L, E, S, ranked);
    for (int l = 0; l < L; ++l) {
        for (int e = 0; e < E; ++e) c.use(l, e, c.use_weight(0, 1) * (1 + 10 * l + e));
        std::vector<int32_t> later;
        for (int i = (l + 1) * E; i < L * E; ++i) later.push_back(c.slot_of(i / E, i % E));
        double cold = 1e300;
        for (int i = 0; i < (l + 1) * E; ++i)
            if (c.slot_of(i / E, i % E) != ExpertHeat::kNone) cold = std::min(cold, c.heat(i / E, i % E));
        const bool resident = c.slot_of(l, E - 1) != ExpertHeat::kNone;
        const double mine = c.heat(l, E - 1);
        check((c.take(l, E - 1, {l}) != ExpertHeat::kNone) == (!resident && mine > cold * ExpertHeat::kMargin),
              "the coldest of the layers so far gives way");
        for (int e = 0; e < E - 1; ++e) (void) c.take(l, e, {l});
        for (int i = (l + 1) * E; i < L * E; ++i)
            check(c.slot_of(i / E, i % E) == later[static_cast<size_t>(i - (l + 1) * E)], "a later layer keeps its places");
    }
    // nor an expert the layer has yet to run
    ExpertHeat f;
    f.open(1, 4, 2, {{0, 2}, {0, 1}, {0, 0}, {0, 3}});
    f.use(0, 2, f.use_weight(0, 1));
    f.use(0, 0, 9 * f.use_weight(0, 1));
    f.use(0, 1, 2 * f.use_weight(0, 1));
    check(f.take(0, 0, {0, 1}) == ExpertHeat::kNone, "an expert still to run keeps its place");
    check(f.take(0, 0, {0, 2}) == 0, "one that has run gives it up");
    // places lent and given back: the experts there are gone, the rest stay, and misses take the empty places first
    ExpertHeat g;
    g.open(1, 6, 4, {{0, 0}, {0, 1}, {0, 2}, {0, 3}, {0, 4}, {0, 5}});
    for (int e = 0; e < 6; ++e) g.use(0, e, g.use_weight(0, 1) * (1 + e % 5));
    g.lend(2);
    check(g.slot_of(0, 1) == 1 && g.slot_of(0, 2) == ExpertHeat::kNone, "lent places hold no expert");
    check(g.take(0, 4) == 0 && g.slot_of(0, 0) == ExpertHeat::kNone, "the places left go on changing hands");
    check(g.take(0, 0) == ExpertHeat::kNone, "a lent place is not given out");
    g.reclaim();
    check(g.place_for(0, 0, {}) == 2 && g.take(0, 0) == 2 && g.take(0, 2) == 3 && g.slot_of(0, 1) == 1, "misses take the places given back, however cold");
    check(g.take(0, 5) == ExpertHeat::kNone, "then a place changes hands by heat again");
    // two cards' places: an expert asks for one card's, and that card's coldest gives way
    ExpertHeat t;
    t.open(L, E, S, ranked, {}, basalt::core::ExpertHeat::kHalfLife, S / 3);
    for (int i = 0; i < 4 * L * E; ++i) {
        const int l = i % L, e = (i * 7 + i / L) % E, card = i % 2;
        t.use(l, e, t.use_weight(0, 1) * (1 + i % 5));
        double cold = 1e300;
        for (int k = 0; k < L * E; ++k)
            if (const int32_t s = t.slot_of(k / E, k % E); s != ExpertHeat::kNone && (s >= S / 3) == (card == 1)) cold = std::min(cold, t.heat(k / E, k % E));
        const bool resident = t.slot_of(l, e) != ExpertHeat::kNone;
        const double mine = t.heat(l, e);
        const ExpertHeat::Card on = card == 1 ? ExpertHeat::Card::Second : ExpertHeat::Card::First;
        const int32_t next = t.place_for(l, e, {L}, on), got = t.take(l, e, {L}, on);
        check(got == next, "and it is told before");
        check((got != ExpertHeat::kNone) == (!resident && mine > cold * ExpertHeat::kMargin), "the card's coldest gives way");
        check(got == ExpertHeat::kNone || (got >= S / 3) == (card == 1), "the place is the card's");
    }
    // lending with two cards: the second's places leave and return, each card's experts ask for its own, and one still to
    // run stays put on either
    ExpertHeat u;
    using Card = ExpertHeat::Card;
    u.open(2, 4, 4, {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {0, 2}, {1, 2}, {0, 3}, {1, 3}}, {}, ExpertHeat::kHalfLife, 2);
    u.lend(2);
    check(u.slot_of(0, 0) == 0 && u.slot_of(1, 0) == 1 && u.slot_of(0, 1) == ExpertHeat::kNone, "the second card's places are lent");
    check(u.taken(1) && !u.taken(2) && !u.taken(3), "a lent place holds no expert");
    u.use(0, 3, 9 * u.use_weight(0, 1));
    check(u.take(0, 3, {}, Card::Second) == ExpertHeat::kNone, "a card without places takes no expert");
    u.reclaim();
    check(u.take(1, 3, {}, Card::First) == ExpertHeat::kNone, "the first card's coldest does not give way to a cold one");
    check(u.take(1, 3, {}, Card::Second) >= 2 && u.take(0, 3, {}, Card::Second) >= 2, "the second card's empty places fill");
    u.use(1, 2, 99 * u.use_weight(0, 1));
    check(u.take(1, 2, {1, 2}, Card::Second) >= 2 && u.slot_of(1, 3) >= 2 && u.slot_of(0, 3) == ExpertHeat::kNone, "a colder expert still to run stays");
    u.use(1, 1, 999 * u.use_weight(0, 1));
    check(u.take(1, 1, {0}, Card::First) == 0 && u.slot_of(1, 0) == 1, "only the layers that have run give way");
    // both cards lend their last places, one after the other
    ExpertHeat v;
    v.open(1, 8, 6, {{0, 0}, {0, 1}, {0, 2}, {0, 3}, {0, 4}, {0, 5}, {0, 6}, {0, 7}}, {}, ExpertHeat::kHalfLife, 3);
    v.lend(2, 3), v.lend(5, 6);
    for (int e = 0; e < 6; ++e) check((v.slot_of(0, e) == ExpertHeat::kNone) == (e == 2 || e == 5), "only the lent places lose their experts");
    v.reclaim(3);
    check(v.place_for(0, 7, {}, Card::First) != 2 && v.place_for(0, 6, {}, Card::Second) == 5, "a range of places comes back alone");
    v.reclaim(0, 3);
    check(v.take(0, 6, {}, Card::Second) == 5 && v.take(0, 7, {}, Card::First) == 2, "each card gets its own places back");
    if (failed == 0) std::printf("expert_heat_test: ok\n");
    return failed == 0 ? 0 : 1;
}
