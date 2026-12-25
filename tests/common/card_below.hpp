// tests/common/card_below.hpp - a GPU test's question whether the card has what a kernel needs.
#pragma once

#include <cuda_runtime.h>

#include <cstdio>

namespace basalt::test {

/// Whether card dev is below compute capability major.minor, said in a SKIP line. A test that needs the capability leaves with
/// 77 then (skipped); one that needs it for a part, or on a second card, leaves that part out.
inline bool card_below(int dev, int major, int minor, const char* what) {
    int have_major = 0, have_minor = 0;
    if (cudaDeviceGetAttribute(&have_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&have_minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
        return false;
    if (have_major > major || (have_major == major && have_minor >= minor)) return false;
    std::printf("SKIP: %s needs compute capability %d.%d, card %d has %d.%d\n", what, major, minor, dev, have_major, have_minor);
    return true;
}

/// The same for the current card.
inline bool card_below(int major, int minor, const char* what) {
    int dev = 0;
    return cudaGetDevice(&dev) == cudaSuccess && card_below(dev, major, minor, what);
}

}  // namespace basalt::test
