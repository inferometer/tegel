// tests/common/missing_kernel.cpp - tells a card a GPU test has no kernels for from a failure. basalt_gpu_test
// (CMakeLists.txt) links it into the test programs of a build for older cards, with --wrap for the two launch calls.
//
// A launch reports a kernel without code for the card only through its return value, which a test may not read: it would go
// on and compare buffers no kernel wrote. So the test ends there. At the very first launch of the process that is a skip
// (77), unless a check before it failed (failed_checks.hpp). At a later one it is a failure: a test that can run in part asks
// card_below() before the rest. With TEST_MUST_RUN (the MUST_RUN option of basalt_gpu_test) the first one is a failure too.
#include "failed_checks.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>

extern "C" {
cudaError_t __real___cudaLaunchKernel(cudaKernel_t, dim3, dim3, void**, size_t, cudaStream_t);
cudaError_t __real_cudaLaunchKernelExC(const cudaLaunchConfig_t*, const void*, void**);
}

namespace {

#ifdef TEST_MUST_RUN
constexpr bool kMustRun = true;
#else
constexpr bool kMustRun = false;
#endif

// ctest reads the output through a pipe: by lines, so that a test that aborts keeps the ones it wrote
[[maybe_unused]] const int g_lines = std::setvbuf(stdout, nullptr, _IOLBF, BUFSIZ);

std::atomic<long> g_launches{0};

cudaError_t check(cudaError_t e) {
    const long before = g_launches.fetch_add(1);
    if (e != cudaErrorNoKernelImageForDevice) return e;
    const bool skip = before == 0 && !kMustRun && basalt::test::g_failed_checks == 0;
    std::printf("%s: kernel launch %ld: %s\n", skip ? "SKIP" : "FAIL", before + 1, cudaGetErrorString(e));
    std::fflush(stdout);
    std::_Exit(skip ? 77 : 1);
}

}  // namespace

extern "C" {
cudaError_t __wrap___cudaLaunchKernel(cudaKernel_t kernel, dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t stream) {
    return check(__real___cudaLaunchKernel(kernel, grid, block, args, shared, stream));
}
cudaError_t __wrap_cudaLaunchKernelExC(const cudaLaunchConfig_t* config, const void* fn, void** args) {
    return check(__real_cudaLaunchKernelExC(config, fn, args));
}
}
