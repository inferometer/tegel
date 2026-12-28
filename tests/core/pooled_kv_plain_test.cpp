// core::PooledKv where the driver has no virtual memory management: the caches are whole from the start, nothing is left to grow,
// and backing every position only says so. Needs a CUDA device; skips (77) without one.
#include "basalt/core/pooled_kv.hpp"
#include "no_vmm.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>

int main() {
    int n = 0, fails = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    const auto check = [&](bool ok, const char* what) {
        if (!ok) std::printf("FAIL %s\n", what), ++fails;
    };
    basalt::core::SharedKvPool pool;
    basalt::core::PooledKv kv;
    std::string err;
    bool refused = false;
    pool.pool.set_budget(UINT64_MAX);
    check(!pool.open_reservoir(err), "no reservoir without virtual memory");
    check(kv.add(1024, 8192, err) != nullptr && kv.add(64, 8192, err) != nullptr, "the caches are allocated whole");
    check(kv.back(2048, pool, nullptr, refused, err) && kv.backed() == 2048, "the first positions are backed");
    const uint64_t held = kv.backing();
    check(kv.growth(8192) == 0 && held == 8192 * (1024 + 64), "nothing is left to grow");
    check(kv.back(8192, pool, nullptr, refused, err) && kv.backed() == 8192 && kv.backing() == held, "backing every position maps nothing and says so");
    std::puts(fails == 0 ? "pooled_kv_plain_test: ok" : "pooled_kv_plain_test: FAILED");
    return fails == 0 ? 0 : 1;
}
