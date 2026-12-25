// tests/common/failed_checks.hpp - the failures a GPU test found before it launched its first kernel.
#pragma once

#include <atomic>

namespace basalt::test {

inline std::atomic<int> g_failed_checks{0};

/// Notes n failed checks. A test that checks something on the CPU first calls it before its first launch: a card without code
/// for that kernel ends the test there (missing_kernel.cpp), as skipped only if nothing has failed.
inline void failed_checks(int n) { g_failed_checks += n; }

}  // namespace basalt::test
