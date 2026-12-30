// tests/spec/draft_policy_test.cpp - DraftPolicy: when does a lookup window beat the MTP's? How many of a drafter's
// stated-chance drafts does a window take?
//
// Simulated rounds with measured window costs (about 10 ms more per token) check that
//   1. with no lookup proposal the MTP window is kept;
//   2. lookup drafts that are mostly rejected stop being taken (their bucket's rate falls);
//   3. lookup drafts that are always accepted are taken, and the window grows with them;
//   4. match-length buckets learn separately (short matches failing does not stop long ones);
//   5. the policy never proposes a window beyond its cap;
//   6. a size measured too dear long ago is measured again.
// Drafter windows (stated chances, DeepSeek's measured shape: about 3.6 ms more per row on 13 ms):
//   7. drafts that are always accepted fill the window, which grows past a size measured too dear at the start;
//   8. middling chances stop the window where another row costs more than it returns;
//   9. a head that overstates its chances is calibrated down, and the window shrinks with it;
//  10. rows that cost little take more drafts at the same chances;
//  11. never more rows than the drafts, nor beyond the cap.
// A drafter with stated chances against a lookup proposal (choose_window):
//  12. no proposal keeps the drafter's window; a long, reliable copy takes a wider window than confident drafts would;
//  13. a short copy that keeps failing loses to confident drafts; windows past 8 rows stay within the cap.
// Lookup windows alone, where a row costs as much as a plain token:
//  17. a size not run for a while keeps its measured cost (not the guessed shape), and a middling copy is not taken.
//  18. a server's first windows at three times their cost do not rule short matches out for good: after a while one
//      window is tried again and the steady matches are taken; where a row costs a token the retries stay few; a
//      drafter's window grows again the same way, and may_verify agrees with it.
//  19. a copy with a match in every round still times a plain round now and then, so a row that costs more than a token
//      is noticed and the windows stop; where rows are cheap the plain rounds cost under 1 %.
// Drafting against plain rounds (draft_next, observe_round):
//  14. drafting that commits more tokens per ms than plain rounds keeps drafting (single plain rounds at a start tell their price,
//      the median of them, with a reply's first round);
//  15. drafting that loses pauses for most rounds, measures itself again, and drafts again when its rounds get cheap;
//  16. an untimed policy always drafts.
//  21. with a gain asked for, drafting that gains less than it pauses, and drafting that gains more goes on.
// Windows of whole tiles (whole_tiles_above), with the round times of a card where rows 5 to 8 come at a step, and of one where they
// are dearer for their tokens than 4 rows:
//  22. only 1 to 4 and 8 rows are taken; a middling copy leaves 8 after the trials its long match promised; one that holds takes 8
//      where it pays;
//  23. where it does not, all of a long copy's rounds cost less than 1 % more than with a cap of 4;
//  24. a drafter is asked for 3 drafts, for 7 after three windows of 4 that kept all, and not again once no window took them.
// Between replies (new_reply):
//  20. the copies of a file written again do not make the next reply try useless ones for longer than after a start.
#include "basalt/spec/draft_policy.hpp"
#include "basalt/spec/suffix_drafter.hpp"

#include <cmath>
#include <cstdio>
#include <random>

using basalt::spec::DraftPolicy;
using basalt::spec::SuffixDrafter;
using basalt::spec::HeldCopy;
using basalt::spec::WideCopy;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
double cost(int t) { return 19.0 + 10.5 * (t - 1); }   // ms per round, measured shape
double ds_cost(int t) { return 13.0 + 3.6 * (t - 1); }  // DeepSeek's round: verify + commit + draft
// rounds of a drafter whose drafts are each accepted with chance `q` (a fixed-seed draw), stating `stated`; returns the
// window the policy picks most often over the last half
int run(DraftPolicy& p, float stated, float q, int rounds, double (*c)(int)) {
    const float ch[5] = {stated, stated, stated, stated, stated};
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    int seen[DraftPolicy::kMaxT + 1] = {};
    for (int i = 0; i < rounds; ++i) {
        const int t = p.window(ch, 5);
        int a = 0;
        while (a < t - 1 && u(rng) < q) ++a;
        p.observe_window(ch, t, a, c(t));
        if (2 * i >= rounds) ++seen[t];
    }
    int best = 1;
    for (int t = 1; t <= DraftPolicy::kMaxT; ++t)
        if (seen[t] > seen[best]) best = t;
    return best;
}
}  // namespace

int run_draft_policy_test() {
    std::printf("draft_policy_test\n");
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));   // MTP windows of 4: 3 tokens each
        const DraftPolicy::Pick k = p.choose(4, 0, 0);
        check(!k.lookup && k.t == 4, "no proposal: the MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));
        for (int t = 2; t <= 6; ++t) p.observe(false, t, 0, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 0, 4, cost(6));      // short matches, all rejected
        check(p.lookup_rate(4) < 0.15, "rejected short-match drafts: their rate falls below 0.15");
        check(!p.choose(4, 5, 4).lookup, "rejected short-match drafts: no longer taken");
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 5, 30, cost(6));     // long matches, all accepted
        check(p.lookup_rate(30) > 0.9, "accepted long-match drafts: their rate rises above 0.9");
        const DraftPolicy::Pick k = p.choose(4, 5, 30);
        check(k.lookup && k.t == 6, "accepted long matches: the full lookup window is taken");
        check(!p.choose(4, 5, 4).lookup, "buckets are separate: short matches still not taken");
        check(p.choose(4, 20, 30).t <= 6, "never beyond the window cap");
    }
    {
        DraftPolicy p(8);
        for (int i = 0; i < 50; ++i) p.observe(false, 3, 2, 0, cost(3));      // a very good MTP: 3 of 3 tokens
        for (int t = 2; t <= 8; ++t) p.observe(false, t, t - 1, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 4, 2, 8, cost(4));       // lookup at q ~ 0.67
        check(!p.choose(3, 7, 8).lookup, "a mediocre lookup does not replace a strong MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 3, 0, cost(4));      // a near-perfect MTP, only size 4 seen
        const DraftPolicy::Pick k = p.choose(4, 5, 40);
        check(k.lookup && k.t == 6, "an unmeasured size is probed for a confident lookup");
        for (int i = 0; i < 3; ++i) p.observe(true, 6, 5, 40, 3.0 * cost(6));   // it turns out very expensive
        check(!p.choose(4, 5, 40).lookup, "after the probes, the measured cost decides");
        for (int i = 0; i < 300; ++i) p.observe(false, 4, 3, 0, cost(4));
        check(p.choose(4, 5, 40).lookup, "a size measured long ago is probed again");
    }
    {
        DraftPolicy p(6);
        const float ch[5] = {0.999f, 0.999f, 0.999f, 0.999f, 0.999f};
        for (int i = 0; i < 20; ++i) {   // a cold start: size 6 measured dear beside size 1
            p.observe_window(nullptr, 1, 0, ds_cost(1));
            p.observe_window(ch, 6, 5, 3.0 * ds_cost(6));
        }
        check(p.window(ch, 5) < 6, "drafter: a size measured dear is not taken at first");
        const int t = run(p, 0.999f, 1.0f, 800, ds_cost);
        check(t == 6, "drafter: accepted drafts fill the window once its cost is known");
        check(p.cost_ms(6) < 1.2 * ds_cost(6), "drafter: the dear size's cost is measured again");
    }
    {
        DraftPolicy p(6);
        const float ch[5] = {0.6f, 0.6f, 0.6f, 0.6f, 0.6f};
        const int t = run(p, 0.6f, 0.6f, 300, ds_cost);
        // E/cost at q 0.6: t1 1/13 = .0769, t2 1.6/16.6 = .0964, t3 1.96/20.2 = .0970, t4 2.18/23.8 = .0914
        check(t == 2 || t == 3, "drafter: middling chances stop at 2 or 3 rows");
        check(p.window(ch, 5) <= 3, "drafter: no deeper than the rows pay");
    }
    {
        DraftPolicy p(6);
        const float ch[5] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
        const int t0 = run(p, 0.95f, 0.95f, 200, ds_cost);
        DraftPolicy o(6);
        const int t1 = run(o, 0.95f, 0.45f, 300, ds_cost);   // stated 0.95, accepted 0.45
        check(o.chance_rate(0.95f) < 0.7, "drafter: an overstated chance is calibrated down");
        check(t1 < t0, "drafter: the window shrinks with the calibrated chance");
        (void) ch;
    }
    {
        DraftPolicy p(6), q(6);
        const int t_dear = run(p, 0.75f, 0.75f, 300, ds_cost);
        const int t_cheap = run(q, 0.75f, 0.75f, 300, [](int t) { return 13.0 + 0.8 * (t - 1); });
        check(t_cheap > t_dear, "drafter: cheap rows take more drafts at the same chances");
    }
    {
        DraftPolicy p(4);
        const float ch[5] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        check(p.window(ch, 2) <= 3, "drafter: never more rows than drafts + 1");
        check(p.window(ch, 5) <= 4, "drafter: never beyond the cap");
        check(p.window(ch, 0) == 1, "drafter: no drafts, one row");
    }
    {
        DraftPolicy p(DraftPolicy::kMaxT);
        const float ch[DraftPolicy::kMaxT - 1] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
        for (int i = 0; i < 200; ++i) {
            const int t = 1 + i % DraftPolicy::kMaxT;
            p.observe(true, t, t - 1, 40, 20.0 + 1.5 * (t - 1));   // copies behind long matches: all accepted, rows cheap
        }
        const DraftPolicy::Pick none = p.choose_window(ch, 7, 0, 0);
        check(!none.lookup && none.t == p.window(ch, 7), "drafter vs lookup: no proposal, the drafter's window");
        const DraftPolicy::Pick k = p.choose_window(ch, 7, 15, 40);
        check(k.lookup && k.t > 8, "drafter vs lookup: a long reliable copy takes a wide window");
        check(p.choose_window(ch, 7, 40, 40).t <= DraftPolicy::kMaxT, "drafter vs lookup: never beyond the cap");
        for (int i = 0; i < 200; ++i) p.observe(true, 6, 0, 4, 20.0 + 1.5 * 5);   // short matches: the first draft fails
        const float sure[7] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
        check(!p.choose_window(sure, 7, 5, 4).lookup, "drafter vs lookup: a failing short copy loses to sure drafts");
    }
    {   // may_verify: a draft it rules out is in no window of any later chances, and stopping there keeps the window
        std::mt19937 rng(11);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        bool sound = true, same = true;
        int stops = 0, asked = 0;
        for (int pass = 0; pass < 40; ++pass) {
            DraftPolicy p(6);
            const double row = 1.0 + 6.0 * u(rng);   // ms a row on top of a 15 ms round
            for (int i = 0; i < 30 + pass * 7; ++i) {
                float ch[5];
                for (float& c : ch) c = u(rng);
                const int t = p.window(ch, 5);
                int a = 0;
                while (a < t - 1 && u(rng) < ch[a]) ++a;
                p.observe_window(ch, t, a, 15.0 + row * (t - 1));
            }
            for (int k = 0; k < 200; ++k) {
                float ch[5];
                for (float& c : ch) c = u(rng) < 0.3f ? 0.99f + 0.01f * u(rng) : u(rng);
                const int n = 1 + k % 5;
                for (int j = 0; j < n; ++j) {
                    ++asked;
                    if (p.may_verify(ch, j, n)) continue;
                    ++stops;
                    const int cut = p.window(ch, j);   // the drafts made before the stop
                    for (int r = 0; r < 20; ++r) {
                        float full[5];
                        std::copy(ch, ch + 5, full);
                        for (int i = j + 1; i < n; ++i) full[i] = r == 0 ? 1.0f : u(rng);
                        const int t = p.window(full, n);
                        sound = sound && t <= j + 1;
                        same = same && t == cut;
                    }
                    break;
                }
            }
        }
        std::printf("  (may_verify stopped %d of %d asks)\n", stops, asked);
        check(sound, "may_verify: a draft ruled out is in no window of any later chances");
        check(same, "may_verify: the window of the drafts made is the full window");
        check(stops > asked / 10, "may_verify: drafts are ruled out");
        DraftPolicy p(6);
        for (int i = 0; i < 100; ++i) {   // prose-like: a first draft at 0.6, a second at 0.45
            const float ch[5] = {0.6f, 0.45f, 0.45f, 0.45f, 0.45f};
            const int t = p.window(ch, 2);
            p.observe_window(ch, t, i % 5 < 3 ? std::min(1, t - 1) : 0, 16.0 + 4.0 * (t - 1));
        }
        const float lo[2] = {0.6f, 0.2f};
        check(p.window(lo, 2) <= 2 && !p.may_verify(lo, 1, 2), "may_verify: a weak second draft is not made");
        const float none[1] = {0.0f};
        check(!p.may_verify(none, 0, 0) && !p.may_verify(none, 5, 5), "may_verify: no draft past the drafts or the cap");
    }
    {   // an untimed policy ignores round times: the same outcomes give the same picks whatever the clock said
        DraftPolicy fast(8, 0.03, false), slow(8, 0.03, false);
        std::mt19937 rng(7);
        std::uniform_int_distribution<int> acc(0, 5);
        bool same = true;
        for (int i = 0; i < 300; ++i) {
            const int t = 2 + i % 6, a2 = std::min(acc(rng), t - 1), m = 3 + (i * 5) % 40;
            const bool lk = i % 3 == 0;
            fast.observe(lk, t, a2, m, 10.0 + 7.0 * t);
            slow.observe(lk, t, a2, m, 55.0 - 3.0 * t + (i % 11));
            const DraftPolicy::Pick x = fast.choose(t, 5 + i % 9, m), y = slow.choose(t, 5 + i % 9, m);
            same = same && x.lookup == y.lookup && x.t == y.t;
        }
        check(same, "untimed: the picks do not depend on the round times");
    }
    {   // resident vs spilled prior: on-card placement flattens unmeasured row cost; spilled matches the CPU-spilled shape
        DraftPolicy def(DraftPolicy::kMaxT), res(DraftPolicy::kMaxT, 0.03, true, 0.0);
        DraftPolicy spilled(DraftPolicy::kMaxT, 0.03, true, 0.45);
        bool exact = true;
        for (int t = 1; t <= DraftPolicy::kMaxT; ++t) exact = exact && def.cost_ms(t) == spilled.cost_ms(t);
        check(exact, "spill prior: spilled off-card share matches the CPU-spilled shape");
        check(res.cost_ms(1) == def.cost_ms(1) && res.cost_ms(8) < spilled.cost_ms(8),
              "spill prior: on-card placement has a flatter unmeasured row cost than spilled");
        const float block[4] = {0.78f, 0.50f, 0.81f, 0.97f};
        check(res.window(block, 4) > spilled.window(block, 4),
              "spill prior: non-monotonic block drafts take a wider window when resident");
        const int learned = run(res, 0.6f, 0.6f, 300, ds_cost);
        check(learned <= 3, "spill prior: measured round times still govern once observed");
    }
    {
        // observe_cost calibrates window cost ratios without altering drafter confidence bins.
        DraftPolicy p(16, 0.03, true, 0.0), cold(16, 0.03, true, 0.0);
        const double q0 = p.chance_rate(0.05f);
        cold.observe_cost(1, 12.0);
        p.observe_cost(1, 12.0);
        for (int i = 0; i < 24; ++i) {
            p.observe_cost(1, 12.0);
            p.observe_cost(3, 12.4);
            p.observe_cost(8, 13.1);
        }
        check(p.cost_ms(8) / p.cost_ms(1) < cold.cost_ms(8) / cold.cost_ms(1) &&
                  p.cost_ms(8) < p.cost_ms(1) * 1.25,
              "observe_cost: learns flat resident cost curve across early windows");
        check(p.chance_rate(0.05f) == q0, "observe_cost: leaves drafter confidence bins untouched");
    }
    {
        // rounds of a loop: plain 7 ms; drafted rounds commit `tok` tokens in `dms` ms (from round `cheap` on, `dms2`), the drafter's
        // part of them what they take beyond a plain round
        const auto loop = [](DraftPolicy& p, int rounds, double tok, double dms, int cheap, double dms2, int& drafted) {
            bool before = false;
            drafted = 0;
            for (int i = 0; i < rounds; ++i) {
                const bool now = p.draft_next();
                const double ms = (i >= cheap ? dms2 : dms) * (now ? 1.0 : 0.0) + (now ? 0.0 : 7.0);
                p.observe_round(before, now, before ? 3 : 1, before && now ? (int) tok : 1, ms, now ? ms - 7.0 : 0.0);
                if (now && i >= rounds / 2) ++drafted;
                before = now;
            }
        };
        DraftPolicy good(5);
        int d = 0;
        loop(good, 400, 2.0, 9.0, 1 << 30, 0.0, d);   // 0.22 tokens/ms against 0.14
        check(d > 190, "drafting that pays: drafts nearly every round");
        DraftPolicy bad(5);
        loop(bad, 800, 1.2, 9.5, 1 << 30, 0.0, d);    // 0.126 tokens/ms against 0.143
        check(d < 60, "drafting that loses: paused for most rounds");
        check(bad.plain_rate() > bad.drafting_rate(), "drafting that loses: measured below plain rounds");
        DraftPolicy turn(5);
        loop(turn, 2000, 1.2, 9.5, 400, 5.0, d);      // drafting gets cheap: 0.24 tokens/ms
        check(d > 900, "drafting that turns cheap: drafts again");
        DraftPolicy fixed(5, 0.03, false);
        loop(fixed, 100, 1.0, 50.0, 1 << 30, 0.0, d);
        check(d == 50, "untimed: always drafts");
        DraftPolicy even(5), wants(5, 0.03, true, 1.0, 0.03);
        loop(even, 800, 2.0, 13.9, 1 << 30, 0.0, d);    // 0.144 tokens/ms against 0.143
        check(d > 380, "drafting that gains 1 %: goes on");
        loop(wants, 800, 2.0, 13.9, 1 << 30, 0.0, d);
        check(d < 60, "drafting that gains 1 % where 3 % are asked: paused for most rounds");
        DraftPolicy lost(5), lost_gain(5, 0.03, true, 1.0, 0.03);
        int all = 0, all_gain = 0;
        const auto count = [&](DraftPolicy& p, int& n) {   // every drafting round of 2,000 after the start, a draft of 0.57 of a token's time
            bool before = false;
            for (int i = 0; i < 2000; ++i) {
                const bool now = p.draft_next();
                p.observe_round(before, now, 1, 1, now ? 11.0 : 7.0, now ? 4.0 : 0.0);
                n += now && i >= 100, before = now;
            }
        };
        count(lost, all), count(lost_gain, all_gain);
        check(all_gain * 3 < all * 2 && all_gain < 80, "a drafter far behind where a gain is asked: its probes end once their rate is known");
        {   // the start: what a plain round costs is learned from single rounds, and a first round of three times the time does not make the price
            DraftPolicy start(5), slow(5);
            int plain = 0, row = 0, longest = 0, off_at = -1;
            bool before = false;
            for (int i = 0; i < 64; ++i) {
                const bool now = start.draft_next();
                start.observe_round(before, now, before ? 3 : 1, before && now ? 2 : 1, now ? 9.0 : 7.0, now ? 2.0 : 0.0);
                plain += !now, row = now ? 0 : row + 1, longest = std::max(longest, row), before = now;
            }
            check(plain == 2 && longest == 1, "drafting that pays: two single plain rounds at a start beside its first round, no block of them");
            before = false;
            for (int i = 0; i < 64 && off_at < 0; ++i) {
                const bool now = slow.draft_next();
                const double ms = (i == 0 ? 3.0 : 1.0) * (now ? 9.5 : 7.0);
                slow.observe_round(before, now, before ? 3 : 1, 1, ms, now ? ms - (i == 0 ? 21.0 : 7.0) : 0.0);
                if (!now && !before) off_at = i;
                before = now;
            }
            check(off_at > 0 && off_at <= 20 && std::abs(1.0 / slow.plain_rate() - 7.0) < 1e-9, "drafting that loses is off within 20 rounds of a start, at the median's price");
        }
        DraftPolicy pays(5, 0.03, true, 1.0, 0.03);
        loop(pays, 400, 2.0, 12.0, 1 << 30, 0.0, d);    // 0.167 tokens/ms
        check(d > 190, "drafting that gains 17 % where 3 % are asked: drafts nearly every round");
        pays.new_reply();   // the chat turns to a text whose drafts fail
        int turned = 0;
        for (int i = 0; i < 100; ++i) {
            const bool now = pays.draft_next();
            pays.observe_round(now, now, 1, 1, now ? 11.0 : 7.0);
            turned += now;
        }
        check(turned < 30, "a reply whose drafts fail after one whose drafts paid: its first rounds end the drafting");
        DraftPolicy patchy(5, 0.03, true, 1.0, 0.03);   // drafts kept in patches, 1 % behind plain in all: 4 rounds of 3 tokens, 12 of one
        int in_patches = 0;
        bool before = false;
        for (int i = 0; i < 4000; ++i) {
            const bool now = patchy.draft_next(), lucky = i % 16 < 4;
            const double ms = now ? (lucky ? 24.0 : 16.5) : 12.2;
            patchy.observe_round(before, now, before ? 2 : 1, now && lucky ? 3 : 1, ms, ms - 12.2);
            in_patches += now, before = now;
        }
        check(in_patches < 800, "drafts kept in patches that do not pay in all: a lucky patch does not keep the drafting on");
    }
    {
        DraftPolicy full(DraftPolicy::kMaxT);
        DraftPolicy mixed(DraftPolicy::kMaxT, 0.03, true, 0.2);
        bool mono_full = true, mono_mixed = true;
        for (int t = 1; t <= DraftPolicy::kMaxT; ++t) {
            const double cf = full.cost_ms(t), cm = mixed.cost_ms(t);
            mono_full = mono_full && std::isfinite(cf) && cf > 0.0 && (t == 1 || cf > full.cost_ms(t - 1));
            mono_mixed = mono_mixed && std::isfinite(cm) && cm > 0.0 && (t == 1 || cm > mixed.cost_ms(t - 1));
        }
        check(mono_full && mono_mixed, "kShape covers 1..kMaxT with finite strictly increasing costs");
        const float zero[20] = {};
        check(full.window(zero, 20) == 1, "zero-acceptance drafts do not pick t >= 17");
        const double cost = full.cost_ms(DraftPolicy::kMaxT);
        full.observe(true, 64, 63, 0, 100.0);
        check(full.cost_ms(DraftPolicy::kMaxT) == cost, "a wider series leaves the calibrated costs alone");
        full.observe_cost(17, 40.0);
        bool finite_after = true;
        for (int t = 1; t <= DraftPolicy::kMaxT; ++t)
            finite_after = finite_after && std::isfinite(full.cost_ms(t)) && full.cost_ms(t) > 0.0;
        check(finite_after, "observe_cost(17, 40.0) keeps every cost finite and positive");
    }
    {
        DraftPolicy p(4);
        for (int i = 0; i < 20; ++i) p.observe(false, 1, 0, 0, 10.0);
        for (int i = 0; i < 12; ++i) {                                     // windows of 3 rows: three plain rounds, half kept
            p.observe(true, 3, 1, 4, 30.0);
            for (int j = 0; j < 5; ++j) p.observe(false, 1, 0, 0, 10.0);
        }
        for (int i = 0; i < 100; ++i) p.observe(false, 1, 0, 0, 10.0);     // ordinary text: plain rounds only
        check(p.cost_ms(3) > 2.5 * p.cost_ms(1), "a size not run lately keeps its measured cost");
        check(p.cost_ms(2) > 1.7 * p.cost_ms(1) && p.cost_ms(4) > 3.2 * p.cost_ms(1), "the sizes beside it follow the measured rows");
        check(!p.choose_window(nullptr, 0, 3, 4).lookup, "a middling copy is not taken where a row costs a token");
    }
    {
        // every round offers 3 drafts behind a 4-token match; four of five drafts are right (or every second one);
        // a window of t rows costs 10 (1 + row (t - 1)) ms, the first `cold` windows three times that
        struct Run { int windows = 0, late = 0; double speed = 0.0; };
        const auto serve = [](double row, int wrong_every, int cold, int tokens) {
            DraftPolicy p(4);
            Run r;
            double ms = 0.0;
            int tok = 0, draft = 0;
            for (int i = 0; i < 20; ++i) p.observe(false, 1, 0, 0, 10.0);
            while (tok < tokens) {
                const DraftPolicy::Pick k = p.choose_window(nullptr, 0, 3, 4);
                if (!k.lookup) {
                    p.observe(false, 1, 0, 0, 10.0);
                    ms += 10.0;
                    ++tok;
                    continue;
                }
                int a = 0;
                while (a < k.t - 1 && ++draft % wrong_every != 0) ++a;
                const double c = 10.0 * (1.0 + row * (k.t - 1)) * (r.windows < cold ? 3.0 : 1.0);
                p.observe(true, k.t, a, 4, c);
                ms += c;
                if (2 * tok >= tokens) ++r.late;
                tok += a + 1;
                ++r.windows;
            }
            r.speed = tok * 10.0 / ms;
            return r;
        };
        const Run warm = serve(0.35, 5, 0, 3000), cold = serve(0.35, 5, 3, 3000), dear = serve(1.0, 2, 0, 4000);
        check(cold.late > 300 && cold.speed > 0.9 * warm.speed, "slow first windows: steady short matches are taken again");
        check(dear.windows <= 16 && dear.speed > 0.99, "a row that costs a token: the retries stay few");

        DraftPolicy d(4);
        const float ch[3] = {0.7f, 0.7f, 0.7f};
        for (int i = 0; i < 20; ++i) d.observe_window(ch, 1, 0, 10.0);
        for (int i = 0; i < 6; ++i) {                                             // a cold start between plain rounds
            d.observe_window(ch, 3, 1, 4.0 * 17.0);
            for (int j = 0; j < 4; ++j) d.observe_window(ch, 1, 0, 10.0);
        }
        const bool out = d.window(ch, 3) == 1;
        int grew = -1;
        bool agree = true;
        for (int i = 0; i < 600 && grew < 0; ++i) {
            const int t = d.window(ch, 3);
            agree = agree && (t < 2 || d.may_verify(ch, 0, 3));
            if (t > 1) grew = i;
            else d.observe_window(ch, 1, 0, 10.0);
        }
        check(out && grew > 64 && agree, "a drafter's window priced out by a cold start is tried again, and may_verify allows it");
        for (int i = 0; i < 40; ++i) d.observe_window(ch, d.window(ch, 3), 2, 10.0 + 3.5 * (d.window(ch, 3) - 1));
        check(d.window(ch, 3) > 1, "and stays open at its steady cost");
    }
    {
        // every round offers 3 drafts behind a 30-token match and all are right; a window of t rows costs 10 (1 + row (t - 1)) ms
        const auto copy = [](double row, int tokens, int& late_windows) {
            DraftPolicy p(4);
            double ms = 0.0;
            int tok = 0;
            late_windows = 0;
            while (tok < tokens) {
                const DraftPolicy::Pick k = p.choose_window(nullptr, 0, 3, 30);
                const int t = k.lookup ? k.t : 1;
                const double c = 10.0 * (1.0 + row * (t - 1));
                if (k.lookup) p.observe(true, t, t - 1, 30, c);
                else p.observe(false, 1, 0, 0, c);
                if (t > 1 && 2 * tok >= tokens) ++late_windows;
                ms += c;
                tok += t;
            }
            return tok * 10.0 / ms;
        };
        int dear_late = 0, cheap_late = 0;
        const double dear = copy(1.5, 6000, dear_late), cheap = copy(0.35, 6000, cheap_late);
        check(dear_late < 200 && dear > 0.85, "a copy whose rows cost 1.5 tokens: the windows stop");
        check(cheap > 1.93 && cheap_late > 700, "a copy whose rows are cheap: the plain rounds cost under 1 %");
    }
    {   // a reply that copied a file, then a short one whose copies all break off: it gives up as soon as after a start
        const auto refusals = [](DraftPolicy& p) {   // proposals of 3 behind a short match, none kept, in 46 rounds
            int n = 0;
            for (int i = 0; i < 46; ++i) {
                const DraftPolicy::Pick pk = p.choose_window(nullptr, 0, i % 2 == 0 ? 3 : 0, 3);
                const double ms = 10.0 + 4.0 * (pk.t - 1);
                if (pk.lookup) p.observe(true, pk.t, 0, 3, ms), ++n;
                else p.observe_window(nullptr, 1, 0, ms);
            }
            return n;
        };
        const auto after_a_file = [] {
            DraftPolicy p(4);
            for (int i = 0; i < 150; ++i) p.observe(true, 4, 3, 3, 22.0);
            for (int i = 0; i < 8; ++i) p.observe_window(nullptr, 1, 0, 10.0);
            return p;
        };
        DraftPolicy fresh(4), kept = after_a_file(), told = after_a_file();
        told.new_reply();
        const int f = refusals(fresh), k = refusals(kept), t = refusals(told);
        std::printf("useless copies tried: %d after a start, %d after a file, %d with new_reply\n", f, k, t);
        check(k >= f + 3 && t <= f + 2, "a new reply does not expect the copies of the last one to go on");
        const double low = kept.lookup_rate(3);
        kept.new_reply();
        check(kept.lookup_rate(3) == low && low < 0.75, "what a reply learned of copies that fail stays");
        DraftPolicy again = after_a_file();
        again.new_reply();
        check(again.choose_window(nullptr, 0, 3, 3).t == 4, "a file written again after a file starts with full windows");
    }
    {
        constexpr double kPays[9] = {0, 12.9, 16.7, 20.4, 24.0, 31.6, 33.9, 36.1, 37.3}, kDear[9] = {0, 22.0, 34.0, 46.0, 58.0, 100.0, 112.0, 122.0, 130.0};
        // a copy of 4,000 tokens whose drafts hold with chance q: its time, and in `seen` the windows by width
        const auto copy = [](int cap, const double (&ms)[9], double q, int (&seen)[9]) {
            DraftPolicy p(cap, 0.03, true, 1.0);
            p.whole_tiles_above(4);
            std::mt19937 rng(7);
            std::uniform_real_distribution<double> u(0.0, 1.0);
            double all = 0.0;
            for (int t = 1; t <= 4; ++t) p.observe_cost(t, ms[t]);
            for (int left = 4000; left > 0;) {
                const DraftPolicy::Pick w = p.choose_window(nullptr, 0, cap - 1, 40);
                int a = 0;
                while (a < w.t - 1 && u(rng) < q) ++a;
                p.observe(w.lookup, w.t, a, 40, ms[w.t]);
                ++seen[w.t], all += ms[w.t], left -= a + 1;
            }
            return all;
        };
        int pays[9] = {}, dear[9] = {}, middling[9] = {}, narrow[9] = {};
        const double wide_ms = copy(8, kPays, 0.99, pays), narrow_ms = copy(4, kPays, 0.99, narrow);
        check(pays[5] + pays[6] + pays[7] == 0 && pays[8] > 400 && wide_ms < 0.85 * narrow_ms, "tiles: a copy that holds takes 8 rows where they pay");
        copy(8, kPays, 0.6, middling);
        check(middling[5] + middling[6] + middling[7] == 0 && middling[8] <= 2, "tiles: a middling copy tries them twice at most");
        const double dear_ms = copy(8, kDear, 0.99, dear), best_ms = copy(4, kDear, 0.99, narrow);
        check(dear[8] >= 2 && dear_ms < 1.01 * best_ms, "tiles: where they are dear, trying them costs under 1 %");
        DraftPolicy p(8, 0.03, true, 1.0);
        const bool before = p.drafts(7, 7) == 7;   // without whole tiles as asked
        p.whole_tiles_above(4);
        const float sure[7] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
        int asked[6];
        for (int& n : asked) n = p.drafts(7, 7), p.observe_window(sure, 4, 3, 24.0);
        check(before && asked[0] == 3 && asked[2] == 3 && asked[3] == 7 && asked[5] == 3 && p.drafts(2, 7) == 2, "tiles: a drafter is asked for a tile's drafts after windows that kept all");
        std::printf("  tiles: %.0f against %.0f ms where they pay (%d of 8 rows), %.0f against %.0f where not (%d), middling copy %d\n", wide_ms, narrow_ms, pays[8], dear_ms, best_ms, dear[8], middling[8]);
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}

int run_wide_copy_test() {
    g_fail = 0;
    std::printf("wide_copy_test\n");
    constexpr int kNeural = 4, kLookup = 32, kShort = 5, kStrong = SuffixDrafter::LONG_ORDER, kSure = 2 * SuffixDrafter::LONG_ORDER;
    // the rows a copy behind `match` gets with plenty of room: what the solo loop and a slot's window ask
    const auto rows = [&](const WideCopy& w, int match, bool greedy, bool constrained) {
        return SuffixDrafter::lookup_rows(kNeural, kLookup, 1000, WideCopy::earned(greedy, constrained, false), w.cap(kNeural, kLookup, match));
    };
    const auto copied = [&](WideCopy& w, int match, int t, int accepted) { w.observe(kNeural, kLookup, true, match, t, accepted); };
    const auto plain = [&](WideCopy& w) { w.observe(kNeural, kLookup, false, 0, kNeural, 1); };
    for (const bool grammar : {false, true}) {   // sampled alone, sampled under a grammar
        WideCopy w;
        check(rows(w, kShort, false, grammar) == kNeural, "a request starts at the neural width");
        check(rows(w, kStrong, false, grammar) == 8, "a strong match starts at 8 rows");
        int t = kNeural;
        bool doubles = true;
        for (const int next : {8, 16, 32, 32}) {
            copied(w, kShort, t, t - 1);
            t = rows(w, kShort, false, grammar);
            doubles = doubles && t == next;
        }
        check(doubles, "copies that hold double the width up to the verifier's");
        copied(w, kShort, 32, 2);
        check(rows(w, kShort, false, grammar) == kNeural, "a wide miss goes back to the neural width at once");
        check(rows(w, kStrong, false, grammar) == kNeural, "a strong match waits for the cooldown too");
        check(rows(w, kSure, false, grammar) == 16, "a match of twice LONG_ORDER goes through, at half the width");
        plain(w);
        check(rows(w, kShort, false, grammar) == kNeural, "the cooldown lasts two rounds");
        plain(w);
        check(rows(w, kShort, false, grammar) == 16, "after it the copy goes on at half the width");
        copied(w, kShort, 16, 4);   // 4 of 15: under 0.35
        plain(w);
        plain(w);
        check(rows(w, kShort, false, grammar) == 8, "a low acceptance halves the width again");
    }
    {
        WideCopy w;
        check(rows(w, kShort, true, true) == kNeural && rows(w, kStrong, true, true) == 8, "greedy under a grammar ramps the same way");
        check(rows(w, kShort, true, false) == kLookup, "greedy and unconstrained: the whole width at once");
    }
    {
        WideCopy w;
        copied(w, kStrong, 8, 6);   // t - 2
        check(rows(w, kShort, false, false) == 16, "a clean strong start doubles from its own width");
        copied(w, kShort, 16, 8);   // neither clean nor a miss
        check(rows(w, kShort, false, false) == 16, "a middling round leaves the width");
        copied(w, kShort, 16, 1);
        copied(w, kShort, kNeural, 3);
        check(rows(w, kShort, false, false) == kNeural, "a short clean copy does not end the cooldown early");
        copied(w, kSure, kNeural, 3);
        check(rows(w, kShort, false, false) == 16, "a long match that holds does");
    }
    {
        WideCopy w;
        copied(w, kShort, 2, 0);
        copied(w, kShort, 2, 1);
        check(rows(w, kShort, false, false) == kNeural, "a window of two rows proves nothing");
        copied(w, kShort, kNeural, 0);
        check(rows(w, kStrong, false, false) == 8, "a miss at the neural width costs no cooldown");
    }
    {
        WideCopy w;
        check(w.series_cap(kNeural, kLookup) == 16, "a series starts at 16 rows");
        copied(w, 0, 16, 15);
        check(w.series_cap(kNeural, kLookup) == 32, "a series that holds doubles");
        const auto miss = [&] {
            copied(w, 0, 16, 1);
            const bool waits = w.series_cap(kNeural, kLookup) == kNeural;
            plain(w);
            plain(w);
            return waits;
        };
        check(miss() && miss() && w.series_cap(kNeural, kLookup) == 16, "a series that breaks off waits, then tries again");
        copied(w, 0, 16, 15);   // the count starts over
        check(miss() && miss() && w.series_cap(kNeural, kLookup) > kNeural, "a series that holds clears the misses before it");
        check(miss() && w.series_cap(kNeural, kLookup) == kNeural, "three misses in a row end the request's wide series");
        copied(w, kShort, kNeural, 3);
        check(rows(w, kShort, false, false) == 8 && w.series_cap(kNeural, kLookup) == kNeural, "copies behind a match go on without them");
    }
    {
        WideCopy same;
        copied(same, 32, 8, 7);
        check(same.cap(8, 8, 32) == 8 && same.series_cap(8, 8) == 8 && same.cap(1, 1, 32) == 1,
              "a verifier no wider than the drafter's window has no wide copies");
    }
    {   // a model with prices: a greedy request earns its wide copies too, and a series is as wide as they are
        constexpr int kDraft = 8, kWide = 16;
        const auto priced_rows = [&](const WideCopy& w, int match) {
            return SuffixDrafter::lookup_rows(kDraft, kWide, 1000, WideCopy::earned(true, false, true), w.cap(kDraft, kWide, match));
        };
        WideCopy w;
        check(!WideCopy::earned(true, false, false) && WideCopy::earned(true, false, true), "prices make a greedy request earn its width");
        check(priced_rows(w, kSure) == kDraft && w.series_cap(kDraft, kWide, true) == kDraft, "the first copy and the first series stay in the drafter's window");
        w.observe(kDraft, kWide, true, kSure, kDraft, kDraft - 1);
        check(priced_rows(w, kStrong) == kWide && w.series_cap(kDraft, kWide, true) == kWide, "a copy that held opens the wide window");
        w.observe(kDraft, kWide, true, kStrong, kWide, 1);
        check(priced_rows(w, kStrong) == kDraft && w.series_cap(kDraft, kWide, true) == kDraft, "a wide copy that broke off closes it");
    }
    {   // greedy copies that always hold say nothing about sampled ones
        DraftPolicy p(DraftPolicy::kMaxT);
        const double prior = p.lookup_rate(30, true);
        for (int i = 0; i < 60; ++i) p.observe(true, 16, 15, 30, cost(16));
        check(p.lookup_rate(30) > 0.99 && p.lookup_rate(30, true) == prior, "a greedy streak leaves the sampled rate alone");
        for (int i = 0; i < 60; ++i) p.observe(true, 16, 1, 30, cost(16), true);
        check(p.lookup_rate(30, true) < 0.6 && p.lookup_rate(30) > 0.99, "sampled misses leave the greedy rate alone");
        check(p.choose(4, 31, 30).t > p.choose(4, 31, 30, true).t, "each kind's window follows its own rate");
        const float ch[3] = {0.5f, 0.5f, 0.5f};
        check(p.choose_window(ch, 3, 31, 30).t > p.choose_window(ch, 3, 31, 30, true).t, "against stated chances too");
    }
    {   // a model's own prices: a dense model with a drafter, whose windows of 3 to 8 rows cost the same
        const double check_ms[8] = {41, 47, 62, 62, 62, 62, 62, 62}, rest_ms[8] = {8, 11, 11, 11, 11, 11, 11, 11};
        const auto step_ms = [&](int t) { return check_ms[t - 1] + rest_ms[t - 1]; };
        // drafted steps of a reply: the first `kept[i]` of 7 drafts stated at `chance` hold
        const int kept[8] = {2, 0, 5, 1, 7, 0, 3, 1};
        const auto reply = [&](DraftPolicy& p, int& plain, int& between, int& probes) {
            plain = between = probes = 0;
            float chance[7];
            for (int i = 0; i < 400; ++i) {
                const bool drafted = p.draft_next();
                if (!drafted) {
                    ++plain;
                    p.observe_cost(1, check_ms[0]);
                    p.observe_round(false, false, 1, 1, check_ms[0]);
                    continue;
                }
                for (int j = 0; j < 7; ++j) chance[j] = j < kept[i % 8] ? 0.9f : 0.4f;
                const int t = p.window(chance, 7), a = std::min(t - 1, kept[i % 8]);
                between += t >= 3 && t < 8;
                probes += p.probed() != 0;
                p.observe_window(chance, t, a, step_ms(t));
                p.observe_round(true, true, t, a + 1, step_ms(t));
            }
        };
        int plain = 0, between = 0, probes = 0;
        DraftPolicy shaped(8, 0.03, true, 0.0), line(8, 0.03, true, 0.0);
        shaped.shape(check_ms, rest_ms);
        float all[7] = {0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f};
        check(shaped.window(all, 7) == 8 && line.window(all, 7) < 8, "the first window takes all the drafts where 8 rows cost what 3 do");
        check(std::abs(shaped.cost_ms(8) / shaped.cost_ms(1) - 73.0 / 49.0) < 1e-9 && std::abs(shaped.cost_ms(2) / shaped.cost_ms(1) - 58.0 / 49.0) < 1e-9,
              "a width's price is the model's before any round");
        check(shaped.drafts(2, 7) == 7 && line.drafts(2, 7) == 2, "and every draft is asked for from the first step");
        reply(shaped, plain, between, probes);
        check(shaped.drafts(2, 7) == 7, "also after windows that broke off");
        check(plain == 0, "no plain step while the drafts are kept");
        check(between == 0, "no window of 3 to 7 rows where 8 cost the same");
        check(probes == 0, "no width is tried only for its price");
        check(std::abs(shaped.cost_ms(5) - shaped.cost_ms(8)) < 0.02 * shaped.cost_ms(8), "a width never timed costs what its timed neighbour does by the shape");
        DraftPolicy priced(8, 0.03, true, 0.0), timed(8, 0.03, true, 0.0);
        priced.shape(check_ms, rest_ms);
        for (DraftPolicy* p : {&priced, &timed}) {
            p->observe_window(nullptr, 1, 0, 49.0);
            for (int i = 0; i < 80; ++i) p->observe_window(all, 8, 7, 73.0);
        }
        check(priced.choose(1, 7, 40).lookup && !timed.choose(1, 7, 40).lookup,
              "after many windows a copy is taken at once with the model's prices; without them a round of one row is timed first");
        // above 8 rows a check costs what 16 rows do: a copy of 9 to 15 rows runs as it is, or is cut to 8, by the prices
        const double tile_check[16] = {39.5, 46.4, 55.3, 58.3, 61.2, 62.2, 63.0, 63.5, 82, 83, 84, 86, 87, 88, 88, 88};
        const double tile_rest[16] = {};
        DraftPolicy tiles(16, 0.03, true, 0.0);
        tiles.whole_tiles_above(8);
        tiles.shape(tile_check, tile_rest);
        check(tiles.choose(1, 15, 40).t == 16, "a long copy takes the tile of 16 with the model's prices, before any was timed");
        check(tiles.choose(1, 13, 40).t == 14, "a copy of 13 tokens runs as 14 rows where that beats 8");
        check(tiles.choose(1, 8, 40).t == 8, "a copy of 8 tokens is cut to 8 rows where 9 cost what 16 do");
        reply(line, plain, between, probes);
        check(plain > 0, "without a shape the plain rounds are timed apart, as before");
        DraftPolicy poor(8, 0.03, true, 0.0);   // drafts that never hold: plain rounds, found without timing them first
        poor.shape(check_ms, rest_ms);
        int rounds = 0, drafted_rounds = 0;
        float low[7] = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
        for (int i = 0; i < 400; ++i) {
            const bool drafted = poor.draft_next();
            const int t = drafted ? poor.window(low, 7) : 1;
            const double ms = drafted ? step_ms(t) : check_ms[0];
            if (drafted) poor.observe_window(low, t, 0, ms);
            else poor.observe_cost(1, ms);
            poor.observe_round(drafted, drafted, t, 1, ms);
            ++rounds, drafted_rounds += drafted;
        }
        check(drafted_rounds < rounds / 4, "drafts that never hold end drafting, by the shape's price of a plain round");
        check(shaped.drafts(2, 7, 0) == 7, "rows that cost little: every draft, whatever the last window kept");
        const double dear_check[8] = {17, 24, 31, 38, 45, 52, 59, 66}, dear_rest[8] = {0, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5};
        DraftPolicy dear(8, 0.03, true, 0.0);   // experts off the card: a row costs four tenths of a token
        dear.shape(dear_check, dear_rest);
        check(dear.drafts(2, 7, 0) == 2 && dear.drafts(2, 7, 3) == 5 && dear.drafts(2, 7, 7) == 7 && dear.drafts(2, 7) > 5, "rows that cost much: two drafts more than the last window kept");
    }
    {   // a window that loses a draft takes longer than a whole one: that part is learned apart and weighed with the chance of it
        const double check_ms[4] = {19.3, 26.0, 33.0, 40.0}, rest_ms[4] = {};
        const auto taught = [&](double lost, double gain) {
            DraftPolicy p(4, 0.03, true, 1.0, gain);
            p.shape(check_ms, rest_ms);
            const float half = 0.5f;
            for (int i = 0; i < 400; ++i) {
                p.observe_window(nullptr, 1, 0, check_ms[0]);
                p.observe_window(&half, 2, i % 2, check_ms[1] + (i % 2 == 0 ? lost : 0.0));
            }
            return p;
        };
        const float even[1] = {0.5f}, sure[3] = {0.97f, 0.97f, 0.97f};
        const DraftPolicy same = taught(0.0, 0.03), dear = taught(9.0, 0.03), mixed = taught(9.0, 0.0);
        check(same.window(even, 1) == 2, "a draft of an even chance is taken where losing it costs nothing more");
        check(dear.window(even, 1) == 1 && !dear.may_verify(even, 0, 1), "and left out where a lost one costs half a token");
        check(dear.window(sure, 3) == 4, "sure drafts are taken there too");
        check(std::abs(dear.cost_ms(2) - 26.0) < 1.0 && std::abs(dear.cost_ms(1) - 19.3) < 1.0, "a width's price stays a whole window's");
        check(std::abs(mixed.cost_ms(2) - 30.5) < 1.0, "without a gain asked for the price is every window's, as before");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}

int run_held_copy_test() {
    g_fail = 0;
    std::printf("held_copy_test\n");
    constexpr int kRegular = 4, kWidest = 256;
    const auto wide_ms = [](int rows) { return 170.0 + rows; };   // a wide window: a fixed time and little more with each row
    // feeds a copy that breaks off after `run` tokens; returns its time, and in `widest` the widest window it took
    const auto run_of = [&](HeldCopy& h, int run, int& widest) {
        double ms = 0.0;
        widest = kRegular;
        h.observe(false, kRegular, 1, 0, 6.0);
        for (int left = run; left > 0;) {
            const int t = h.width(kRegular, kWidest, kWidest);
            widest = std::max(widest, t);
            const int kept = std::min(t, left);
            const double cost = t > kRegular ? wide_ms(t) + (kept < t ? wide_ms(kept) : 0.0) : 26.0;
            h.observe(true, kRegular, t, kept == t ? t - 1 : kept - 1, cost);
            ms += cost;
            left -= kept;
        }
        return ms;
    };
    HeldCopy h;
    int widest = 0;
    check(h.width(kRegular, kWidest, kWidest) == kRegular, "no copy yet: the regular window");
    run_of(h, 40, widest);
    check(widest == kRegular, "a short copy stays in regular windows");
    const double first = run_of(h, 600, widest);
    check(widest > 64 && h.cost_ms(128) > 0.0, "a long copy is tried wide and measured");
    const double later = run_of(h, 600, widest);
    check(widest == kWidest && later < 0.6 * 600 / kRegular * 26.0 && later <= first, "a long copy takes the widest window once the line is measured");
    check(std::abs(h.cost_ms(100) - wide_ms(100)) < 15.0, "the cost of a width is the line through the measured ones");
    {
        HeldCopy e = h;   // a text quoted in pieces: every copy ends a few tokens after it went wide
        e.new_reply();
        int early = 0, late = 0;
        for (int i = 0; i < 12; ++i) (i < 4 ? early : late) += (run_of(e, 140, widest), widest > kRegular);
        check(early > 0 && late == 0, "copies that keep breaking are tried wide a few times, then wait for a longer copy");
        run_of(e, 600, widest);
        check(widest == kWidest, "a long copy is still taken wide");
        int wide = 0;
        for (int i = 0; i < 6; ++i) {
            run_of(e, 140, widest);
            run_of(e, 600, widest);
            wide += widest == kWidest;
        }
        check(wide == 6, "and so is each long copy between short ones");
    }
    const double brief = run_of(h, 24, widest);
    check(widest == kRegular && brief <= 6 * 26.0, "a copy of a few tokens is not read as a prompt");
    h.new_reply();
    check(h.streak() == 0 && h.width(kRegular, kWidest, kWidest) == kRegular, "a new reply starts its streak over");
    {   // a short proposal behind a short copy: the first wide window waits as long as for a long one
        HeldCopy e;
        e.observe(false, kRegular, 1, 0, 6.0);
        for (int i = 0; i < 4; ++i) e.observe(true, kRegular, kRegular, kRegular - 1, 26.0);
        check(e.streak() == 16 && e.width(kRegular, 13, kWidest) == kRegular, "a short proposal does not open the first wide window early");
        for (int i = 0; i < 12; ++i) e.observe(true, kRegular, kRegular, kRegular - 1, 26.0);
        check(e.streak() == 64 && e.width(kRegular, 13, kWidest) == 13, "after the wait it takes the proposal whole");
    }
    {
        HeldCopy e;   // the first wide window breaks off: the next is tried after twice the streak
        for (int i = 0; i < 16; ++i) e.observe(true, kRegular, kRegular, kRegular - 1, 26.0);
        const int tried = e.width(kRegular, kWidest, kWidest);
        e.observe(true, kRegular, tried, 2, 400.0);
        for (int i = 0; i < 16; ++i) e.observe(true, kRegular, kRegular, kRegular - 1, 26.0);
        const int again = e.width(kRegular, kWidest, kWidest);
        for (int i = 0; i < 16; ++i) e.observe(true, kRegular, kRegular, kRegular - 1, 26.0);
        check(tried == 64 && again == kRegular && e.width(kRegular, kWidest, kWidest) == 128, "a first wide window that broke off doubles the wait for the next");
    }
    {
        HeldCopy e = h;   // the measured one: the copy's source, or the reply's limit, ends in a few tokens
        for (int i = 0; i < 100; ++i) e.observe(true, kRegular, kRegular, kRegular - 1, 26.0);
        check(e.width(kRegular, 10, kWidest) <= 10 && e.width(kRegular, kRegular, kWidest) == kRegular && e.width(kRegular, 2, kWidest) == kRegular,
              "a window never passes the end of what there is to copy");
        const int before = e.streak();
        e.observe(false, kRegular, kRegular, kRegular - 1, 30.0);
        check(e.streak() == before, "a drafter's window whose drafts held leaves the streak");
        e.observe(false, kRegular, kRegular, 1, 30.0);
        check(e.streak() == 0, "a drafter's window that broke off ends it");
        for (int i = 0; i < 100; ++i) e.observe(true, kRegular, kRegular, kRegular - 1, 26.0);
        e.observe(false, kRegular, 1, 0, 8.0);
        check(e.streak() == 0, "a plain round ends it");
    }
    {
        HeldCopy e;   // rounds that are not timed (a cold window, a policy without times) widen nothing
        for (int i = 0; i < 200; ++i) e.observe(true, kRegular, kRegular, kRegular - 1, 0.0);
        check(e.streak() == 800 && e.width(kRegular, kWidest, kWidest) == kRegular, "untimed rounds widen nothing");
    }
    HeldCopy slow;   // wide windows that cost twice the regular windows of their tokens never pay
    for (int i = 0; i < 40; ++i) slow.observe(true, kRegular, kRegular, kRegular - 1, 26.0);
    for (const int rows : {64, 128}) slow.observe(true, kRegular, rows, rows - 1, rows * 6.5 * 2.0);
    for (int i = 0; i < 40; ++i) slow.observe(true, kRegular, kRegular, kRegular - 1, 26.0);
    check(slow.width(kRegular, kWidest, kWidest) == kRegular, "wide windows slower than regular ones are left");
    {   // one copy that broke off must not leave the drafter running before every window of the next copy
        DraftPolicy p(4, 0.03, true, 0.1, 0.03);
        const float ch[3] = {0.99f, 0.99f, 0.99f};
        for (int i = 0; i < 60; ++i) p.observe_window(ch, 1 + i % 4, i % 4, cost(1 + i % 4) + 2.0);
        p.observe(true, 4, 0, 40, cost(4) + 2.0);
        p.new_reply();
        check(p.lookup_rate(40) < 0.90 && !p.choose_window(ch, 3, 3, 40).lookup, "after a miss the drafter keeps the window");
        const int32_t text[4] = {5, 6, 7, 8}, other[4] = {5, 6, 9, 8};
        int rounds = 0;
        for (; rounds < 100 && p.lookup_rate(40) < 0.90; ++rounds) p.observe_unused(text, 3, text, 4, 40);
        check(rounds > 1 && rounds < 6, "copies that were not used but held bring the rate back in a few windows");
        const double before = p.lookup_rate(40);
        p.observe_unused(text, 3, other, 4, 40);
        check(p.lookup_rate(40) < before, "one that did not hold lowers it");
        const double held = p.lookup_rate(40);
        p.observe_unused(text, 0, text, 4, 40);
        p.observe_unused(text, 3, text, 4, 0);
        check(p.lookup_rate(40) == held, "no proposal, or a series, says nothing");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
