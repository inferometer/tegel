// tests/oldgpu/host_share_test.cpp - which of a long feed's experts off the card the CPU computes beside the link.
#include "oldgpu/host_share.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

using basalt::oldgpu::HostShare;

static int failed = 0;
static void check(bool ok, const char* what) {
    if (!ok) std::printf("FAIL %s\n", what), ++failed;
}

int main() {
    constexpr double kLink = 127.0;   // microseconds an expert
    constexpr uint64_t kBytes = 1703936;
    HostShare s;
    const HostShare fresh;
    check(s.to_link(nullptr, 0, kBytes, kLink, 0.0, 512) == 0, "nothing off the card, nothing sent");
    // experts with the most rows first, as the runtime sorts them
    for (const int n : {1, 2, 7, 40, 68, 140})
        for (const int most : {1, 3, 12})
            for (const double busy : {0.0, 2000.0})
                for (const int64_t room : {int64_t{16}, int64_t{512}}) {
                    std::vector<int32_t> rows;
                    for (int i = 0; i < n; ++i) rows.push_back(1 + (most - 1) * (n - 1 - i) / std::max(n - 1, 1));
                    const auto us = [&](int k) {   // the link takes the first k
                        int64_t sum = 0;
                        for (int i = k; i < n; ++i) sum += rows[static_cast<size_t>(i)];
                        if (sum > room) return 1e30;
                        return k == n ? busy + n * kLink : std::max(busy + k * kLink, s.steps_us() + s.cpu_us(n - k, sum, kBytes));
                    };
                    const int k = s.to_link(rows.data(), n, kBytes, kLink, busy, room);
                    check(k >= 0 && k <= n, "a part of the experts");
                    int soonest = n;
                    for (int j = n - 1; j >= 0; --j)
                        if (us(j) < us(soonest)) soonest = j;
                    int64_t sum = 0;
                    for (int i = soonest; i < n; ++i) sum += rows[static_cast<size_t>(i)];
                    const bool worth = s.cpu_us(n - soonest, sum, kBytes) <= HostShare::kMostLinks * (n - soonest) * kLink;
                    check(k == (worth ? soonest : n), "the division that ends soonest, or the links alone where the CPU's part costs too much");
                }
    {   // experts of many rows each, a card's long chunk: the CPU's part would save the links little for its time
        const std::vector<int32_t> many = {300, 280, 250, 220, 200, 180, 150, 120, 90, 60, 40, 30, 20, 12, 8};
        check(s.to_link(many.data(), 15, kBytes, kLink, 9000.0, 512) == 15, "a share several times as dear as its uploads is left to the links");
    }
    const std::vector<int32_t> rows(68, 3);
    const int first = s.to_link(rows.data(), 68, kBytes, kLink, 0.0, 512);
    check(first > 0 && first < 68, "both take a part of a short turn's experts");
    check(s.to_link(rows.data(), 68, kBytes, kLink, 4000.0, 512) < first, "a link that is busy first gets fewer");
    check(s.to_link(rows.data(), 2, kBytes, kLink, 0.0, 512) == 2, "two experts are not worth the card's steps");

    // one layer held up by something else hardly counts
    s.took(40, 120, kBytes, 1e6, 300.0);
    check(s.to_link(rows.data(), 68, kBytes, kLink, 0.0, 512) <= first + 4, "one slow layer does not turn the division over");
    // a CPU that other programs use: half as slow again, layer after layer
    for (int i = 0; i < 40; ++i) s.took(40, 120, kBytes, 1.5 * fresh.cpu_us(40, 120, kBytes), 300.0);
    const int busy_cpu = s.to_link(rows.data(), 68, kBytes, kLink, 0.0, 512);
    check(busy_cpu > first + 4 && busy_cpu < 68, "a busy CPU gets fewer");
    // three times as slow: its share would cost more than kMostLinks times its uploads
    for (int i = 0; i < 40; ++i) s.took(40, 120, kBytes, 3.0 * fresh.cpu_us(40, 120, kBytes), 300.0);
    check(s.to_link(rows.data(), 68, kBytes, kLink, 0.0, 512) == 68, "a CPU that needs several times the links' time gets none");
    // one that is of no use: the link takes all, and the CPU is tried again after a while
    for (int i = 0; i < 40; ++i) s.took(8, 24, kBytes, 1e9, 300.0);
    check(s.to_link(rows.data(), 8, kBytes, kLink, 0.0, 512) == 8, "a CPU slower than the link gets none");
    for (int i = 0; i < 2000; ++i) s.idle();
    check(s.to_link(rows.data(), 68, kBytes, kLink, 0.0, 512) <= first + 1, "left alone it gets its part again");

    check(fresh.cpu_us(4, 12, 2 * kBytes) == 2.0 * fresh.cpu_us(4, 12, kBytes), "an expert of twice the bytes takes twice as long");
    if (failed == 0) std::printf("oldgpu_host_share_test: ok\n");
    return failed == 0 ? 0 : 1;
}
