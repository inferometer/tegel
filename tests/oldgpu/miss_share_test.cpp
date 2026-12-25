// tests/oldgpu/miss_share_test.cpp - what the CPU, the card and the link between them take of the experts a
// layer misses.
#include "oldgpu/miss_share.hpp"

#include <algorithm>
#include <cstdio>

using basalt::oldgpu::MissShare;

static int failed = 0;
static void check(bool ok, const char* what) {
    if (!ok) std::printf("FAIL %s\n", what), ++failed;
}

int main() {
    constexpr double kCpu = 100.0, kLink = 150.0;   // microseconds an expert
    const uint64_t bytes = static_cast<uint64_t>(kCpu * MissShare::kCpuRate);
    MissShare s;
    s.open({bytes, bytes, bytes}, static_cast<double>(bytes) / kLink);
    check(s.to_card(0, 0, 0.0) == 0, "nothing missed, nothing sent");
    check(s.to_card(0, 1, 0.0) == 0, "a single miss stays with the faster CPU");
    for (const double busy : {0.0, 200.0})
        for (int m = 1; m <= 40; ++m) {
            const auto us = [&](int n) { return std::max((m - n) * kCpu, n > 0 ? busy + n * kLink + MissShare::kCardUs : 0.0); };
            const int n = s.to_card(0, m, busy);
            check(n >= 0 && n <= m, "a part of the misses");
            for (int k = 0; k <= m; ++k) check(us(n) <= us(k) + 1e-9, "no other division ends sooner");
        }
    check(s.to_card(0, 4, 1e4) == 0, "a link busy for long gets none");
    // the CPU turns out four times as slow in one layer: the card takes more there, and only there
    const int before = s.to_card(0, 6, 0.0);
    for (int i = 0; i < 100; ++i) s.cpu_took(0, 3, 3 * 4 * kCpu);
    check(s.to_card(0, 6, 0.0) > before, "a slow CPU gives more away");
    check(s.to_card(0, 1, 0.0) == 1, "even a single miss");
    check(s.to_card(1, 6, 0.0) == before, "each layer has its own times");
    // one run held up by something else hardly counts
    s.cpu_took(1, 1, 1e6);
    check(s.to_card(1, 6, 0.0) <= before + 1, "one slow run does not turn the division over");

    // the next layer's experts have the time of its other stages, and of this layer's CPU part
    for (int i = 0; i < 100; ++i) s.stages_took(2, 4.8 * kLink);
    check(s.ahead(1, 0, 0.0, 0.0) == 4, "as many as cross meanwhile, and none that would be late");
    check(s.ahead(1, 3, 0.0, 0.0) > 4, "more while the CPU works");
    check(s.ahead(1, 0, 1e4, 1e4) == 4, "what is under way for this layer puts both off");
    check(s.ahead(1, 0, 0.0, 1e4) == 0, "none behind what no layer waits for");
    check(s.ahead(1, 1000, 0.0, 0.0) == MissShare::kMostAhead, "never more than the most");

    // an expert on its way goes back to the CPU when that ends the layer sooner
    check(s.sooner_on_cpu(2, 0, 0, kCpu) && !s.sooner_on_cpu(2, 0, 0, kCpu - 1.5 * MissShare::kCardUs), "the CPU alone against the rest of the way");
    check(!s.sooner_on_cpu(2, 1, 0, kCpu) && s.sooner_on_cpu(2, 1, 0, 2 * kCpu), "a CPU with work of its own takes longer");
    // beside a card that is busy with its own experts the CPU's cost nothing
    const int held = static_cast<int>(2 * kCpu / MissShare::kHeldUs) + 1;
    check(s.to_card(2, 3, 0.0) == 1 && s.to_card(2, 3, 0.0, 2 * held) == 0, "the card's own experts count");
    check(s.sooner_on_cpu(2, 1, held, 0.5 * kCpu), "also for one on its way");

    // guesses go on while they save something, by layer
    check(s.guess_pays(1) && !s.guess_pays(3), "at first, for every layer there is");
    for (int i = 0; i < 100; ++i) s.missed(1, 12, 1, 1, 1), s.missed(2, 10, 4, 1, 1);
    check(!s.guess_pays(1) && s.guess_pays(2), "a single miss ends with the card's experts");
    for (int i = 0; i < 400; ++i) s.missed(2, 10, 4, 2, 0);
    check(!s.guess_pays(2), "wrong guesses save nothing");
    for (int i = 0; i < 20000; ++i) s.missed(2, 10, 4, 0, 0);
    check(s.guess_pays(2), "after a while they are tried again");
    {   // misses that save the cost on average, some tokens more and some none
        MissShare edge;
        edge.open({bytes, bytes}, static_cast<double>(bytes) / kLink);
        int changes = 0;
        for (int i = 0; i < 4000; ++i) {
            const bool before_it = edge.guess_pays(1);
            edge.missed(1, 10, i * 7 % 10 < 5 ? 3 : 0, 1, i % 2);
            changes += edge.guess_pays(1) != before_it;
        }
        check(changes <= 4000 / 100, "a layer near the cost seldom changes");
    }

    check(s.ahead(2, 5, 0.0, 0.0) == 0, "no layer follows the last");
    const int kept = s.to_card(2, 6, 0.0);
    s.cpu_took(2, 0, 0.0);
    check(s.to_card(2, 6, 0.0) == kept, "a report of no experts changes nothing");

    MissShare gap;   // layers without experts
    gap.open({0, bytes, 0}, static_cast<double>(bytes) / kLink);
    check(gap.link() && gap.to_card(1, 6, 0.0) == before, "a layer without experts leaves the link to the others");
    check(gap.ahead(0, 0, 0.0, 0.0) > 0 && gap.ahead(1, 5, 0.0, 0.0) == 0, "none for a layer without experts");

    MissShare none;
    none.open({bytes, bytes}, 0.0);
    check(none.to_card(0, 10, 0.0) == 0 && none.ahead(0, 10, 0.0, 0.0) == 0 && !none.guess_pays(0), "without a link the CPU keeps them all");
    if (failed == 0) std::printf("oldgpu_miss_share_test: ok\n");
    return failed == 0 ? 0 : 1;
}
