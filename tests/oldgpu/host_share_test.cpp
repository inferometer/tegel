// tests/oldgpu/host_share_test.cpp - which of a long feed's experts off the card the CPU computes beside the link, on
// invented machines: each has a true time for the CPU, the link and the card, and the rule sees only what a layer took.
#include "oldgpu/host_share.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <vector>

using basalt::oldgpu::HostShare;
using basalt::oldgpu::HostShares;

static int failed = 0;
static void check(bool ok, const char* what) {
    if (!ok) std::printf("FAIL %s\n", what), ++failed;
}

namespace {

constexpr uint64_t kBytes = 1703936;

int64_t sum(const std::vector<int32_t>& rows, int from) {
    int64_t n = 0;
    for (size_t i = static_cast<size_t>(from); i < rows.size(); ++i) n += rows[i];
    return n;
}

struct Machine {
    int threads = 6;
    double expert_us = 100.0, row_us = 17.0;   ///< the CPU's, all threads busy
    double link_us = 127.0;                    ///< an expert's upload
    double card_us = 0.5;                      ///< a row on the card
    double steps_us = 300.0;
    double card_expert_us = 5.0;               ///< what an expert adds, few rows or many

    double cpu(const std::vector<int32_t>& rows, int from) const {
        if (from >= static_cast<int>(rows.size())) return 0.0;
        double all = 0.0;
        for (size_t i = static_cast<size_t>(from); i < rows.size(); ++i) all += expert_us + row_us * rows[i];
        return std::max(all, threads * (expert_us + row_us * rows[static_cast<size_t>(from)]));
    }
    double card(const std::vector<int32_t>& rows, int k, int64_t card_rows) const {   // `card_rows` more are there, of 20 experts
        return (20 + k) * card_expert_us + static_cast<double>(card_rows + sum(rows, 0) - sum(rows, k)) * card_us;
    }
    /// The layer when the link brings the first k.
    double layer(const std::vector<int32_t>& rows, int k, int64_t card_rows, double busy) const {
        const double c = cpu(rows, k);
        return std::max({busy + k * link_us, card(rows, k, card_rows), c > 0.0 ? steps_us + c : 0.0});
    }
};

/// A layer as the runtimes run it; returns how many experts the CPU had and adds the layer's time.
int run(HostShare& s, const Machine& m, const std::vector<int32_t>& rows, int64_t card_rows, double busy, double& us) {
    const int n = static_cast<int>(rows.size());
    const HostShare::Layer l{kBytes, m.link_us, busy, 20 + n, card_rows + sum(rows, 0), 512};
    int k = s.to_link(rows.data(), n, l);
    if (k == n && s.due(rows.data(), n, l)) k -= s.again(rows.data(), n, l);
    if (k < n) s.took(n - k, sum(rows, k), rows[static_cast<size_t>(k)], kBytes, m.cpu(rows, k), m.steps_us);
    s.card_took(20, card_rows, 20 * m.card_expert_us + static_cast<double>(card_rows) * m.card_us);
    for (int i = 0; i < k; i += 8) {   // as the uploads come, by parts
        const int e = std::min(k, i + 8) - i;
        const int64_t r = sum(rows, i) - sum(rows, i + e);
        s.card_took(e, r, e * m.card_expert_us + static_cast<double>(r) * m.card_us);
    }
    us += m.layer(rows, k, card_rows, busy);
    return n - k;
}

/// Layers once the times are known: against the best division, and against the link alone.
struct Outcome {
    double us = 0.0, best = 0.0, alone = 0.0;
    int cpu = 0;
};
Outcome settled(const Machine& m, const std::vector<int32_t>& rows, int64_t card_rows, double busy, int layers = 4000) {
    HostShare s;
    s.open(m.threads, -1.0);
    Outcome o;
    double before = 0.0;
    for (int i = 0; i < 300; ++i) run(s, m, rows, card_rows, busy, before);
    const int n = static_cast<int>(rows.size());
    double best = m.layer(rows, n, card_rows, busy);
    for (int k = n - 1; k >= 0 && sum(rows, k) <= 512; --k) best = std::min(best, m.layer(rows, k, card_rows, busy));
    for (int i = 0; i < layers; ++i) o.cpu += run(s, m, rows, card_rows, busy, o.us);
    o.best = layers * best, o.alone = layers * m.layer(rows, n, card_rows, busy);
    return o;
}

}  // namespace

int main() {
    const std::vector<int32_t> turn(68, 3);                 // a short turn: many experts of few rows
    std::vector<int32_t> chunk;                             // a long chunk: the last ones have few
    for (int i = 0; i < 40; ++i) chunk.push_back(400 - 10 * i);
    const HostShare::Layer plain{kBytes, 127.0, 0.0, 88, 404, 512};
    {
        HostShare s;
        s.open(6, -1.0);
        check(s.to_link(nullptr, 0, plain) == 0, "nothing off the card, nothing sent");
        check(s.again(nullptr, 0, plain) == 0, "nor computed");
        const int first = s.to_link(turn.data(), 68, plain);
        check(first > 0 && first < 68, "both take a part of a short turn's experts before anything is timed");
        HostShare::Layer busy = plain;
        busy.busy_us = 4000.0;
        check(s.to_link(turn.data(), 68, busy) < first, "a link that is busy first gets fewer");
        busy.busy_us = -3000.0;
        check(s.to_link(turn.data(), 68, busy) > first, "a link that had a start gets more");
        check(s.to_link(turn.data(), 2, plain) == 2, "two experts are not worth the card's steps");
        for (int i = 0; i < HostShare::kFirst; ++i) s.took(40, 120, 3, kBytes, s.cpu_us(40, 120, 3, kBytes), 300.0);
        s.took(40, 120, 3, kBytes, 1e6, 300.0);
        check(s.to_link(turn.data(), 68, plain) <= first + 8, "one slow layer does not turn the division over");
        check(s.cpu_us(12, 36, 3, 2 * kBytes) == 2.0 * s.cpu_us(12, 36, 3, kBytes), "an expert of twice the bytes takes twice as long");
        check(s.cpu_us(1, 3, 3, kBytes) == s.cpu_us(6, 18, 3, kBytes), "one expert keeps one thread as long as six keep six");
    }
    // the machines: never slower than the link alone by more than the looks at the CPU cost, near the best division
    struct Case {
        const char* what;
        Machine m;
        bool shares;   ///< the CPU has a part of the short turn
    };
    const Case cases[] = {
        {"a middling CPU and link", {}, true},
        {"a slow CPU and a fast link", {4, 900.0, 150.0, 60.0, 0.5, 300.0}, false},
        {"a fast CPU and an x4 link", {16, 20.0, 3.0, 510.0, 0.5, 200.0}, true},
        {"one thread", {1, 500.0, 90.0, 127.0, 0.5, 300.0}, true},
    };
    for (const Case& c : cases) {
        for (const std::vector<int32_t>* rows : std::initializer_list<const std::vector<int32_t>*>{&turn, &chunk})
            for (const double busy : {0.0, 3000.0}) {
                const Outcome o = settled(c.m, *rows, 200, busy);
                if (o.us > 1.05 * o.best || o.us > 1.01 * o.alone)
                    std::printf("%s, %zu experts, busy %.0f: %.0f us, best %.0f, the link alone %.0f, %d on the CPU\n", c.what, rows->size(), busy, o.us, o.best, o.alone, o.cpu);
                check(o.us <= 1.05 * o.best, "near the best division");
                check(o.us <= 1.01 * o.alone, "no slower than the link alone");
            }
        const Outcome o = settled(c.m, turn, 200, 0.0);
        check(c.shares == (o.cpu > 4000 * 4), c.what);
    }
    {   // the card is what the layer waits for, and every expert costs it a launch's part: the CPU takes that off it
        Machine m;
        m.card_us = 2.0, m.card_expert_us = 550.0;
        const Outcome o = settled(m, chunk, 20000, 0.0);
        check(o.cpu > 4000 * 4 && o.us < 0.98 * o.alone && o.us <= 1.01 * o.best, "a card that is the bound has experts taken off it");
    }
    {   // the same card without that cost, and a CPU that would end after it
        Machine m;
        m.card_us = 1.0, m.card_expert_us = 0.0, m.expert_us = 1500.0, m.row_us = 250.0;
        const Outcome o = settled(m, chunk, 20000, 0.0);
        check(o.us <= 1.01 * o.alone, "a share that would end after the card is not taken");
        m.expert_us = 100.0, m.row_us = 17.0;
        const Outcome much = settled(m, turn, 200000, 0.0);
        check(much.cpu == 0 && much.us == much.alone, "nor one that would spare the card nothing to speak of");
    }
    {   // other programs take the CPU for some layers, then leave it
        const Machine free;
        Machine busy = free;
        busy.expert_us *= 20.0, busy.row_us *= 20.0;
        HostShare s;
        s.open(free.threads, -1.0);
        double us = 0.0;
        int usual = 0, had = 0;
        for (int i = 0; i < 60; ++i) usual = run(s, free, turn, 200, 0.0, us);
        check(usual > 0, "a free CPU has its part");
        for (int i = 0; i < 100; ++i) had = run(s, busy, turn, 200, 0.0, us);
        had = 0, us = 0.0;
        for (int i = 0; i < 300; ++i) had += run(s, busy, turn, 200, 0.0, us) > 0 ? 1 : 0;
        check(had <= 6, "a busy one is looked at now and then");
        check(us <= 1.05 * 300 * free.layer(turn, 68, 200, 0.0), "which costs little");
        int layers = 0;
        while (layers < 1000 && run(s, free, turn, 200, 0.0, us) < usual - 2) ++layers;
        check(layers <= HostShare::kMostAgain + 30, "free again, it has its part back");
    }
    {   // nothing may be left for the CPU when a look is due: it stays due
        HostShare s;
        s.open(4, -1.0);
        for (int i = 0; i < 200; ++i) s.took(20, 60, 3, kBytes, 1e9, 300.0);
        check(s.to_link(turn.data(), 68, plain) == 68, "a CPU of no use gets none");
        int waited = 0;
        while (!s.due(turn.data(), 68, plain) && waited < 5000) ++waited;
        check(waited > HostShare::kAgain && waited < 5000, "a look comes due, the later the more it costs");
        check(s.again(turn.data(), 0, plain) == 0 && s.again(turn.data(), 68, plain) == 4, "one expert a thread");
        check(s.again(turn.data(), 68, plain) == 0, "once");
    }
    {   // the first layers of a run: the steps take far longer than the guess, and the times are known after a few
        HostShare s;
        s.open(6, -1.0);
        for (int i = 0; i < HostShare::kFirst; ++i) s.took(40, 120, 3, kBytes, 3.0 * s.cpu_us(40, 120, 3, kBytes), 4000.0);
        check(s.steps_us() > 3900.0, "the first times count in full");
        int timed = 0;
        const bool very_first = s.time_card();
        for (int i = 1; i <= HostShare::kFirst; ++i) timed += s.time_card() ? 1 : 0;
        check(!very_first && timed == HostShare::kFirst, "the card is timed from the second layer on");
        for (int i = 0; i < 700; ++i) timed += s.time_card() ? 1 : 0;
        check(timed <= HostShare::kFirst + 101, "then in one layer of seven");
    }
    {   // the user's part
        HostShare s;
        HostShare::Layer l = plain;
        l.rows = 1000000;
        s.card_took(1, 1, 100.0);
        s.open(6, 0.0);
        check(s.to_link(turn.data(), 68, l) == 68 && !s.due(turn.data(), 68, l) && s.again(turn.data(), 68, l) == 0, "0: none, and no looks");
        s.open(6, 0.5);
        check(s.to_link(turn.data(), 68, l) == 34, "half, whatever the times say");
        l.missing = 100;
        check(s.to_link(turn.data(), 68, l) == 18, "half of all that are off the card");
        s.open(6, 1.0);
        check(s.to_link(turn.data(), 68, l) == 0, "1: all");
        l.most_rows = 30;
        check(s.to_link(turn.data(), 68, l) == 58, "no more than the CPU takes at a time");
    }
    {
        HostShares s;
        s.open(6, -1.0);
        for (int i = 0; i < 40; ++i) s.of(4096).took(10, 300, 60, kBytes, 1e9, 9000.0);
        check(s.of(134).steps_us() == HostShare::kStepsUs && s.of(4096).steps_us() > 8000.0, "a short turn does not go by a long chunk's times");
    }
    if (failed == 0) std::printf("oldgpu_host_share_test: ok\n");
    return failed == 0 ? 0 : 1;
}
