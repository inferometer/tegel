// tests/oldgpu/cache_segments_test.cpp - the expert cache's segments from the sizes alone: they cover the arena once and in
// order, and start_below and kept_after_shrink answer as the plain rules do. A build for older cards has no
// qwen4exp_late_sizes_test, which checks the same on Basalt's Qwen4 engine.
#include "basalt/core/expert_cache.hpp"

#include <cstdint>
#include <cstdio>

using Segments = basalt::core::ExpertCache::Segments;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    failures += !ok;
}

static int64_t below(const Segments& s, int64_t pos, int64_t mapped) {
    int64_t best = -1;
    for (int64_t i = 0; i < mapped && i < (int64_t) s.off.size(); ++i)
        if (s.off[(size_t) i] < pos) best = s.off[(size_t) i];
    return best;
}

static int64_t kept(const Segments& s, int64_t keep_bytes, int64_t mapped) {
    int64_t keep = 0;
    while (keep < (int64_t) s.off.size() && s.off[(size_t) keep] < keep_bytes) ++keep;
    if (s.off.empty() || keep >= mapped) return -1;
    return keep > 0 ? s.off[(size_t) keep - 1] + s.size[(size_t) keep - 1] : 0;
}

int main() {
    constexpr uint64_t gran = 2ull << 20, GiB = 1ull << 30;
    const uint64_t want = 5 * GiB + (3ull << 20) + 5, tail = GiB + (7ull << 20);
    const Segments s = basalt::core::ExpertCache::segments(want, 0, (int64_t) tail, gran);
    check(s.total == (want + gran - 1) / gran * gran, "the arena is the request in whole granules");
    check(s.head_end == (int64_t) (s.total - tail / gran * gran), "the tail is whole granules of the elastic bytes");
    bool order = !s.off.empty() && s.off[0] == 0, sizes = true;
    for (size_t i = 0; i < s.off.size(); ++i) {
        const int64_t end = i + 1 < s.off.size() ? s.off[i + 1] : (int64_t) s.total;
        order = order && s.off[i] + s.size[i] == end;
        sizes = sizes && (s.off[i] < s.head_end ? s.size[i] <= (int64_t) GiB : s.size[i] == (int64_t) gran);
    }
    check(order, "the segments cover the arena once, in order");
    check(sizes, "segments of up to 1 GiB before the tail, granules over it");
    bool rules = true;
    const int64_t n = (int64_t) s.off.size();
    for (const int64_t mapped : {n, n - 3, (int64_t) 1})
        for (int64_t pos = -1; pos < (int64_t) (s.total + GiB); pos += 7919 * 1024 + 13)
            rules = rules && s.start_below(pos, mapped) == below(s, pos, mapped) && s.kept_after_shrink(pos, mapped) == kept(s, pos, mapped);
    check(rules, "start_below and kept_after_shrink follow the plain rules");
    return failures ? 1 : 0;
}
