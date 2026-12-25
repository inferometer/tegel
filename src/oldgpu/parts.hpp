// src/oldgpu/parts.hpp - a chunk's host work, on threads of its own.
#pragma once

#include "basalt/kernels/cpu/cpu_quota.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace basalt::oldgpu {

/// `f` on a thread of its own, or here where the system starts no more of them.
template <class F>
void on_thread(std::thread& t, const F& f) {
    try {
        t = std::thread(f);
    } catch (const std::system_error&) {
        f();
    }
}

/// The most threads a chunk's rows are spread over: half the processors, and what a CPU quota leaves.
inline int part_threads() {
    static const int n = std::clamp(kernels::cpu::threads_in_quota(static_cast<int>(std::thread::hardware_concurrency()) / 2), 1, 6);
    return n;
}

/// part(from, to, err) over [0, rows), a long chunk's rows spread over a few threads.
template <class Part>
bool in_parts(int rows, std::string& err, const Part& part) {
    constexpr int kRowsPerThread = 128;
    const int parts = std::clamp(rows / kRowsPerThread, 1, part_threads());
    if (parts == 1) return part(0, rows, err);
    std::vector<std::string> errs(static_cast<size_t>(parts));
    std::vector<char> ok(static_cast<size_t>(parts), 0);
    const auto run = [&](int p) {
        ok[static_cast<size_t>(p)] = part(static_cast<int>(int64_t{rows} * p / parts), static_cast<int>(int64_t{rows} * (p + 1) / parts),
                                          errs[static_cast<size_t>(p)]);
    };
    std::vector<std::thread> others(static_cast<size_t>(parts));
    for (int p = 1; p < parts; ++p) on_thread(others[static_cast<size_t>(p)], [&run, p] { run(p); });
    run(0);
    for (std::thread& t : others)
        if (t.joinable()) t.join();
    for (int p = 0; p < parts; ++p)
        if (!ok[static_cast<size_t>(p)]) {
            err = errs[static_cast<size_t>(p)];
            return false;
        }
    return true;
}

}  // namespace basalt::oldgpu
