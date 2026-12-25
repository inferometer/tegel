// tests/common/missing_kernel.cpp - ends a GPU test at the first launch of a kernel the build holds no code for on this
// card. A launch reports that only through its return value, which a test may not read: it would go on and compare
// buffers no kernel wrote. Linked with --wrap for the two launch calls (basalt_gpu_test, CMakeLists.txt).
#include <cuda_runtime.h>

#include <cstdio>
#include <unistd.h>

extern "C" {
cudaError_t __real___cudaLaunchKernel(cudaKernel_t, dim3, dim3, void**, size_t, cudaStream_t);
cudaError_t __real_cudaLaunchKernelExC(const cudaLaunchConfig_t*, const void*, void**);
}

static cudaError_t check(cudaError_t e) {
    if (e != cudaErrorNoKernelImageForDevice) return e;
    std::fflush(stdout);
    std::fprintf(stderr, "kernel launch: %s\n", cudaGetErrorString(e));
    _exit(1);
}

extern "C" {
cudaError_t __wrap___cudaLaunchKernel(cudaKernel_t kernel, dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t stream) {
    return check(__real___cudaLaunchKernel(kernel, grid, block, args, shared, stream));
}
cudaError_t __wrap_cudaLaunchKernelExC(const cudaLaunchConfig_t* config, const void* fn, void** args) {
    return check(__real_cudaLaunchKernelExC(config, fn, args));
}
}
