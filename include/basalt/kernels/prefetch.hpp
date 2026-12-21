// include/basalt/kernels/prefetch.hpp - L2 read-ahead of a device range.
//
// INFERRUM-BEGIN: cp.async.bulk.prefetch.L2 is sm_90+; on older targets the same range is warmed with ordinary
// prefetch.global.L2 hints (a backoff hint either way: correctness never depends on a line having landed).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

__device__ __forceinline__ void bulk_prefetch_l2(const void* p, uint64_t bytes) {
    if (bytes == 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"((uint32_t) bytes) : "memory");
#else
    const uint8_t* const begin = static_cast<const uint8_t*>(p);
    const uint8_t* const end = begin + bytes;
    for (const uint8_t* q = begin; q < end; q += 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(q));
#endif
}

}  // namespace basalt::kernels
// INFERRUM-END
