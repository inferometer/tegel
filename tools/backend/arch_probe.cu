// Inferrum old-GPU arch probe: a tiny CUDA target compiled for every arch of the active profile
// (legacy: sm_60/61/70/72/75/80/86, modern: sm_75/80/86). It exists to prove the toolchain and
// CMake profile work and to give tools/backend/check_arch_coverage.py a real fatbin to inspect;
// it is EXCLUDE_FROM_ALL and never part of a release artifact.
#include <cuda_runtime.h>

#include <cstdio>

__global__ void inferrum_arch_probe_kernel(int* out, int value) {
    if (threadIdx.x == 0 && out != nullptr) {
#if defined(__CUDA_ARCH__)
        out[0] = value + (int) (__CUDA_ARCH__ % 1000);
#else
        out[0] = value;
#endif
    }
}

static void* keep_probe_kernel() { return (void*) &inferrum_arch_probe_kernel; }

int main() {
    // Host-only description of the compiled target list. The probe is not a benchmark and does not
    // launch any kernel; a single cudaGetDeviceCount is safe on headless/CPU-only build hosts.
    int count = -1;
    const cudaError_t err = cudaGetDeviceCount(&count);
    std::printf("inferrum_arch_probe compiled=%s devices=%d%s%s\n",
#if defined(BASALT_INFERRUM_PROFILE_LEGACY)
                "legacy",
#elif defined(BASALT_INFERRUM_PROFILE_MODERN)
                "modern",
#else
                "upstream",
#endif
                count, err == cudaSuccess ? "" : " cuda_error=", err == cudaSuccess ? "" : cudaGetErrorString(err));
    (void) keep_probe_kernel;
    return 0;
}
