// The SiLU of prefill/mmq/mmq_pair.cuh as the kernel has it, for prefill_mmq_pair_test: compiled with the kernels' flags.
#include "prefill/mmq/mmq_pair.cuh"

__global__ static void compare(const float* silu, uint32_t first, unsigned* misses) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float g = __uint_as_float(first + i), of = silu[i];
    const auto same = [&](float v) { return __float_as_uint(v) == __float_as_uint(of) || (__float_as_uint(v) << 1 > 0xff000000u && __float_as_uint(of) << 1 > 0xff000000u); };   // any NaN for a NaN
    if (!same(mmq_pair::any_silu(g)) || (mmq_pair::plain(g) && !same(mmq_pair::silu(g)))) atomicAdd(misses, 1u);
}

void count_other_silu(const float* silu, uint32_t first, int n, unsigned* misses) { compare<<<n / 256, 256>>>(silu, first, misses); }
