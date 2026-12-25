// tests/common/card_below.hpp - a GPU test's question whether the card has what a kernel needs.
#pragma once

#include <cuda_runtime.h>

#include <cstdio>

namespace basalt::test {

/// Whether the current card is below compute capability major.minor, said in a SKIP line. A test that needs the capability
/// leaves with 77 then (skipped); one that needs it for a part leaves that part out.
inline bool card_below(int major, int minor, const char* what) {
    int dev = 0, have_major = 0, have_minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&have_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&have_minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
        return false;
    if (have_major > major || (have_major == major && have_minor >= minor)) return false;
    std::printf("SKIP: %s needs compute capability %d.%d, this card has %d.%d\n", what, major, minor, have_major, have_minor);
    return true;
}

}  // namespace basalt::test
