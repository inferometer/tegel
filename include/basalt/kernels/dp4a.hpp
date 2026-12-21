// include/basalt/kernels/dp4a.hpp - the byte-wise dot product and the doorbell pause the kernels share.
#pragma once

#include <cstdint>

// INFERRUM-BEGIN: portable fallbacks for sm_60 (no __dp4a) and pre-sm_70 (no __nanosleep)
namespace basalt::kernels::detail {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 610)
// __dp4a is a compute_61+ instruction; on sm_60 the same signed 4x int8 dot-accumulate is four multiplies.
__device__ __forceinline__ int dp4a_scalar(int a, int b, int c) {
    int sum = c;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int av = static_cast<int>(static_cast<int8_t>(static_cast<uint32_t>(a) >> (8 * i)));
        const int bv = static_cast<int>(static_cast<int8_t>(static_cast<uint32_t>(b) >> (8 * i)));
        sum += av * bv;
    }
    return sum;
}
#endif

}  // namespace basalt::kernels::detail

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 610)
#define DP4A(a, b, c) ::basalt::kernels::detail::dp4a_scalar((a), (b), (c))
#else
#define DP4A(a, b, c) __dp4a((a), (b), (c))
#endif

/// Yield the thread while a doorbell flag is being polled.  The length of the pause is a backoff hint, not a
/// contract.
__device__ __forceinline__ void spin_pause() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    // __nanosleep needs sm_70; a compiler barrier keeps the volatile flag load in the polling loop.
    asm volatile("" ::: "memory");
#else
    __nanosleep(100);
#endif
}
// INFERRUM-END
