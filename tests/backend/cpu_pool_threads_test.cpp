// tests/backend/cpu_pool_threads_test.cpp - how many threads the CPU experts' pool starts: a CPU quota read from fake cgroup
// trees, and the threads this process really has after calls that ask for some.
#include "backend/common/cpu_expert_run.hpp"
#include "basalt/kernels/cpu/cpu_quota.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace basalt;
using backend::common::cpu_pool_threads;

namespace {
int failed = 0;
void same(int got, int want, const char* what) {
    std::printf("%s %s: %d threads, %d expected\n", got == want ? "ok  " : "FAIL", what, got, want);
    failed += got != want;
}

/// 0 where the OS has no list of them.
int threads_now() { return platform::threads_in_disk_wait().threads; }

/// One product large enough for several tasks; n as run_cpu_swiglu takes it.
bool compute(int n) {
    constexpr int kIn = 64, kHidden = 1024;
    static const std::vector<float> w(size_t{kIn} * kHidden, 0.5f), x(kIn, 1.0f);
    std::vector<float> y(kIn);
    const auto* bytes = reinterpret_cast<const uint8_t*>(w.data());
    const backend::common::CpuMatrix up{backend::QuantFormat::F32, bytes, kHidden, kIn}, down{backend::QuantFormat::F32, bytes, kIn, kHidden};
    return backend::common::run_cpu_swiglu(up, up, down, x.data(), y.data(), 1, n).ok();
}
}  // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / ("cpu_pool_threads_test_" + std::to_string(platform::process_id()));
    const auto put = [&](const std::string& rel, const std::string& text) {
        fs::create_directories((dir / rel).parent_path());
        std::ofstream(dir / rel) << text;
    };
    const auto on16 = [&](const std::string& self) {
        put("cgroup", self);
        return cpu_pool_threads(16, kernels::cpu::cgroup_cpu_quota((dir / "cgroup").string(), (dir / "fs").string()));
    };
    put("fs/cpu,cpuacct/cpu.cfs_quota_us", "768000\n"), put("fs/cpu,cpuacct/cpu.cfs_period_us", "100000\n");
    same(on16("5:cpu,cpuacct:/docker/hidden\n0::/docker/hidden\n"), 5, "cgroup v1, 7.68 CPUs");
    put("fs/cpu,cpuacct/cpu.cfs_quota_us", "-1\n");
    same(on16("5:cpu,cpuacct:/docker/hidden\n"), 16, "cgroup v1, no quota");
    put("fs/box/cpu.max", "400000 100000\n");
    same(on16("0::/box\n"), 2, "cgroup v2, 4 CPUs");
    put("fs/box/cpu.max", "50000 100000\n");
    same(on16("0::/box\n"), 1, "cgroup v2, half a CPU");
    put("fs/box/cpu.max", "6400000 100000\n");
    same(on16("0::/box\n"), 16, "cgroup v2, more than the cores");
    put("fs/box/cpu.max", "max 100000\n");
    same(on16("0::/box\n"), 16, "cgroup v2, no quota");
    fs::remove_all(dir);

    const int before = threads_now();
    if (before == 0) {
        std::printf(failed ? "FAILED\n" : "all passed\n");
        return failed != 0;
    }
    const int cores = std::clamp(static_cast<int>(platform::detect_cpu_topology(false).worker_cores.size()), 1, 64);
    const double quota = kernels::cpu::cgroup_cpu_quota();
    std::printf("this machine: %d cores, quota %.2f CPUs (0: none)\n", cores, quota);
    if (cores >= 3) {
        failed += !compute(2);
        same(threads_now() - before, 2, "a call for 2");
        failed += !compute(3);
        same(threads_now() - before, 3, "then one for 3");
    }
    failed += !compute(0);
    const int by_default = cpu_pool_threads(cores, quota);
    same(threads_now() - before, std::max(cores >= 3 ? 3 : 0, by_default == 1 ? 0 : by_default), "then one for the default");
    std::printf(failed ? "FAILED\n" : "all passed\n");
    return failed != 0;
}
