// tests/oldgpu/reserve_test.cpp - what an old GPU's runtime leaves free, with and without a driver that pages device memory (no GPU).
#include "oldgpu/reserve.hpp"

#include <cstdio>

static bool pages = false;
bool basalt::platform::gpu_memory_pages() { return pages; }

int main() {
    using basalt::oldgpu::reserve_bytes;
    int failed = 0;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) std::printf("FAIL: %s\n", what), ++failed;
    };
    constexpr uint64_t kMiB = 1 << 20;
    basalt::model::LoadRequest unset, given;
    given.vram_reserve_given = true;
    check(reserve_bytes(unset, 512) == 512 * kMiB, "unset: the model's own");
    pages = true;
    check(reserve_bytes(unset, 512) == 700 * kMiB, "unset on Windows and WSL2: 700");
    check(reserve_bytes(unset, 1024) == 1024 * kMiB, "unset there: a larger one of the model stays");
    for (const bool p : {false, true}) {
        pages = p;
        for (const int mib : {0, 64, 333, 2048}) {
            given.vram_reserve_mib = mib;
            check(reserve_bytes(given, 512) == static_cast<uint64_t>(mib) * kMiB, "a value given is kept");
        }
        given.vram_reserve_mib = -1;
        check(reserve_bytes(given, 512) == 0, "a negative one leaves nothing");
    }
    if (failed == 0) std::printf("reserve_test: ok\n");
    return failed == 0 ? 0 : 1;
}
