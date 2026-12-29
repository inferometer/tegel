// src/oldgpu/core_rates.cu - core_sum_rates() of card_rates.hpp: the FP16 tensor cores alone, every warp repeating one
// product of eight terms on registers with four independent sums.
#include "oldgpu/card_rates.hpp"

#include "basalt/core/device.hpp"

namespace basalt::oldgpu {
namespace {

constexpr int kThreads = 512, kSums = 4;

// Below sm_75 the products are empty, and the kernel over them is never launched.
template <bool Wide>
__global__ void __launch_bounds__(kThreads) sums_kernel(float* __restrict__ out, int steps) {
    [[maybe_unused]] const uint32_t a[2] = {0x3c003c00u, 0x3c003c00u}, b = 0x38003800u;   // ones times halves
    float w[kSums][4];
    uint32_t h[kSums][2];
#pragma unroll
    for (int c = 0; c < kSums; ++c) {
#pragma unroll
        for (int i = 0; i < 4; ++i) w[c][i] = 0.0f;
        h[c][0] = h[c][1] = 0u;
    }
    for (int i = 0; i < steps; ++i) {
#pragma unroll
        for (int c = 0; c < kSums; ++c) {
#if __CUDA_ARCH__ >= 750
            if (Wide)
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                             : "+f"(w[c][0]), "+f"(w[c][1]), "+f"(w[c][2]), "+f"(w[c][3]) : "r"(a[0]), "r"(a[1]), "r"(b));
            else
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n" : "+r"(h[c][0]), "+r"(h[c][1]) : "r"(a[0]), "r"(a[1]), "r"(b));
#endif
        }
    }
    float sum = 0.0f;
#pragma unroll
    for (int c = 0; c < kSums; ++c) sum += w[c][0] + w[c][1] + w[c][2] + w[c][3] + static_cast<float>(h[c][0] ^ h[c][1]);
    out[blockIdx.x * kThreads + threadIdx.x] = sum;
}

}  // namespace

CoreSums core_sum_rates(cudaStream_t s, double warm) {
    constexpr int kSteps = 20000, kRounds = 8;   // a launch of some milliseconds: shorter ones are disturbed by the host
    CoreSums r;
    int device = 0;
    cudaDeviceProp p;
    float* out = nullptr;
    if (!core::device_tensor_cores() || cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&p, device) != cudaSuccess) return r;
    const int blocks = p.multiProcessorCount;
    if (cudaMalloc(reinterpret_cast<void**>(&out), static_cast<size_t>(blocks) * kThreads * sizeof(float)) != cudaSuccess) return r;
    const double work = static_cast<double>(kSteps) * kSums * 1024.0 * (kThreads / 32) * blocks;
    const auto wide = [&] { return sums_kernel<true><<<blocks, kThreads, 0, s>>>(out, kSteps), cudaGetLastError() == cudaSuccess; };
    const auto half = [&] { return sums_kernel<false><<<blocks, kThreads, 0, s>>>(out, kSteps), cudaGetLastError() == cudaSuccess; };
    if (warm_up(s, warm, wide)) r.wide = best_rate(s, work, kRounds, wide), r.half = best_rate(s, work, kRounds, half);
    (void) cudaFree(out);
    return r;
}

}  // namespace basalt::oldgpu
