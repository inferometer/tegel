// tests/oldgpu/growing_kv_plain_test.cpp - a conversation past the first step of its K/V where the driver has no virtual memory
// management: the K/V is whole from the start, so it goes on and the experts keep their places. Needs a CUDA device; skips (77)
// without one.
#include "../core/no_vmm.hpp"
#include "oldgpu/growing_kv.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

int main() {
    using namespace basalt::oldgpu;
    constexpr int64_t kMost = 4 * kKvStep, kCell = 64, kPlaces = 8;
    int n = 0, fails = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    std::string err;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) std::printf("FAIL %s %s\n", what, err.c_str()), ++fails;
    };
    basalt::core::SharedKvPool pool;
    basalt::core::PooledKv kv;
    basalt::core::ExpertCache tier;
    bool refused = false;
    pool.pool.set_budget(UINT64_MAX);
    void* const cells = kv.add(kCell, kMost, err);
    check(cells != nullptr && kv.back(kKvStep, pool, nullptr, refused, err), "the K/V opens with one step");
    check(tier.open_sized(std::vector<int64_t>(kPlaces, 1 << 20), 1, kPlaces, err) && !tier.segmented(), "the experts' places open in one piece");
    const int64_t mapped = tier.mapped_bytes();
    int lent = 0;
    for (int64_t p = kKvStep; fails == 0 && p < kMost; p += kKvStep) {
        KvMove m;
        m.want = kv_step(p, kMost), m.lend = [&](int64_t) { ++lent; };
        check(kv_moves(kv, tier, m.want, false) && move_kv(kv, pool, tier, m, err) && !m.refused && kv.backed() == m.want, "the K/V goes on past a step");
    }
    check(kv.backed() == kMost && lent == 0 && tier.slots() == kPlaces && tier.mapped_bytes() == mapped, "to the whole context, and the experts keep their places");
    check(cudaMemset(cells, 1, static_cast<size_t>(kMost * kCell)) == cudaSuccess, "every position has memory");
    check(!kv_moves(kv, tier, kKvStep, true), "nothing is given back");
    std::puts(fails == 0 ? "growing_kv_plain_test: ok" : "growing_kv_plain_test: FAILED");
    return fails == 0 ? 0 : 1;
}
