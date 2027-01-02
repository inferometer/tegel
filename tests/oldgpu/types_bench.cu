// tests/oldgpu/types_bench.cu - the speed of each quantized type's products on one card: a few rows (oldgpu::row_product)
// and a prompt's tiles (prefill::mmq), over enough copies of a matrix to miss every cache.
//
//     types_bench [OUTxIN] [rows N] [bytes] [type ...]   a line a type; GB/s are of packed weights.  A prompt's tiles also give the
//                                       bits of their result and how far its first 16 rows are from the FP32 rows'
//                                       (relative, a row).  rows: a prompt's (512 without it).  bytes: the tiles as --prompt-weights bytes takes them
#include "oldgpu/row_product.hpp"

#include "basalt/core/prompt_weights.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "random_blocks.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {
using namespace oldgpu_test;
namespace mmq = basalt::prefill::mmq;

void ck(cudaError_t e) {
    if (e != cudaSuccess) std::printf("%s\n", cudaGetErrorString(e)), std::exit(1);
}

/// The card's own reading speed: the sum of 16-byte words.
__global__ void read_kernel(const uint4* __restrict__ p, size_t n, unsigned* __restrict__ out) {
    unsigned a = 0;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint4 v = p[i];
        a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (a == 0x12345678u) *out = a;
}

/// Milliseconds of the fastest of `reps` calls of `f`, after one that warms up: another user of the card slows some.
double ms_of(int reps, const std::function<void()>& f) {
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a)), ck(cudaEventCreate(&b));
    f();
    float best = 0.0f;
    for (int i = 0; i < reps; ++i) {
        ck(cudaEventRecord(a));
        f();
        ck(cudaEventRecord(b));
        ck(cudaEventSynchronize(b));
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, a, b));
        if (i == 0 || ms < best) best = ms;
    }
    cudaEventDestroy(a), cudaEventDestroy(b);
    return best;
}

constexpr size_t kRoom = size_t{256} << 20;

}  // namespace

int main(int argc, char** argv) {
    int kOut = 4096, kIn = 4096;   // or the first argument's, OUTxIN
    if (argc > 1 && std::sscanf(argv[1], "%dx%d", &kOut, &kIn) == 2) --argc, ++argv;
    int kPrompt = 512;
    if (argc > 2 && std::strcmp(argv[1], "rows") == 0) kPrompt = std::max(std::atoi(argv[2]), 16), argc -= 2, argv += 2;
    if (argc > 1 && std::strcmp(argv[1], "bytes") == 0) basalt::core::prompt_weights::bytes() = true, --argc, ++argv;
    cudaDeviceProp card;
    if (cudaGetDeviceProperties(&card, 0) != cudaSuccess) return std::printf("no CUDA device: skipped\n"), 77;
    uint8_t* w = nullptr;
    float *x = nullptr, *y = nullptr;
    void *codes = nullptr, *low = nullptr;
    int32_t *ids = nullptr, *bounds = nullptr;
    ck(cudaMalloc(&w, kRoom)), ck(cudaMalloc(&x, static_cast<size_t>(kPrompt) * kIn * 4)), ck(cudaMalloc(&y, static_cast<size_t>(kPrompt) * kOut * 4));
    ck(cudaMalloc(&codes, mmq::q8_bytes(kPrompt, kIn))), ck(cudaMalloc(&low, mmq::q8_bytes(kPrompt, kIn)));
    ck(cudaMalloc(&ids, static_cast<size_t>(kPrompt) * 4)), ck(cudaMalloc(&bounds, 8));
    const int32_t span[2] = {0, kPrompt};
    ck(cudaMemcpy(bounds, span, 8, cudaMemcpyHostToDevice));
    mmq::iota(ids, kPrompt, nullptr);
    std::vector<float> hx(static_cast<size_t>(kPrompt) * kIn);
    std::mt19937 rng(3);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (float& v : hx) v = normal(rng);
    ck(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemset(w, 1, kRoom));
    // long enough for the card to leave its idle clocks
    const double read = ms_of(400, [&] { read_kernel<<<card.multiProcessorCount * 8, 256>>>(reinterpret_cast<const uint4*>(w), kRoom / 16, reinterpret_cast<unsigned*>(y)); });
    std::printf("%s: reads %.0f GB/s. Matrices of %d x %d.\n", card.name, kRoom / read / 1e6, kOut, kIn);

    mmq::Context context;
    for (const QuantFormat f : {QuantFormat::Q2_K, QuantFormat::Q3_K, QuantFormat::Q4_0, QuantFormat::Q4_1, QuantFormat::Q4_K, QuantFormat::Q5_0,
                                QuantFormat::Q5_1, QuantFormat::Q5_K, QuantFormat::Q6_K, QuantFormat::Q8_0, QuantFormat::Q2_0, QuantFormat::IQ2_XXS,
                                QuantFormat::IQ2_XS, QuantFormat::IQ2_S, QuantFormat::IQ3_XXS, QuantFormat::IQ3_S, QuantFormat::IQ4_NL, QuantFormat::IQ4_XS,
                                QuantFormat::IQ1_S, QuantFormat::IQ1_M, QuantFormat::NVFP4, QuantFormat::MXFP4, QuantFormat::MXFP8}) {
        bool wanted = argc < 2;
        for (int i = 1; i < argc; ++i) wanted = wanted || std::strcmp(argv[i], quant_format_name(f)) == 0;
        if (!wanted) continue;
        const std::vector<uint8_t> one = random_rows(f, kOut, kIn, 5);
        const size_t bytes = one.size(), step = (bytes + 255) / 256 * 256;
        const int copies = static_cast<int>(kRoom / step);
        ck(cudaMemcpy(w, one.data(), bytes, cudaMemcpyHostToDevice));
        for (int c = 1; c < copies; ++c) ck(cudaMemcpy(w + c * step, w, bytes, cudaMemcpyDeviceToDevice));
        std::string err;
        const auto rows = [&](int n, int reps) {
            return ms_of(reps, [&] {
                for (int c = 0; c < copies; ++c)
                    if (!basalt::oldgpu::row_product(nullptr, f, w + c * step, kOut, kIn, x, y, kOut, n, err)) std::printf("%s\n", err.c_str()), std::exit(1);
            }) / copies;
        };
        std::printf("%-7s", quant_format_name(f));
        for (const int n : {1, 2, 3, 4, 8, 16}) {
            const double ms = rows(n, n == 1 ? 8 : 4);
            std::printf(" | %d row%s %.3f ms %.0f GB/s", n, n == 1 ? "" : "s", ms, bytes / ms / 1e6);
        }
        const int type = static_cast<int>(f);
        if (f != QuantFormat::MXFP8 && mmq::fits(type, kOut)) {   // MXFP8's activation codes are not in an old-GPU build
            const bool sixteen = f != QuantFormat::Q2_K;
            for (const bool wide : {false, true}) {
                if (wide && !sixteen) continue;
                mmq::load(type, kOut, false, wide);
                mmq::quantize(x, nullptr, codes, type, kIn, kIn, kPrompt, nullptr, wide ? low : nullptr);
                mmq::Product p;
                p.type = type, p.w_rows = kOut, p.w_cols = kIn, p.expert_bytes = bytes, p.n = 1, p.xq = codes, p.xq_low = wide ? low : nullptr;
                p.bounds = bounds, p.ids = ids, p.total_rows = p.max_rows = kPrompt, p.dst = y, p.ld_dst = kOut;
                const int some = std::min(copies, 8);
                const double ms = ms_of(4, [&] {
                    for (int c = 0; c < some; ++c) p.w = w + c * step, context.run(p, nullptr);
                }) / some;
                p.w = w, context.run(p, nullptr);
                std::vector<uint32_t> got(static_cast<size_t>(kPrompt) * kOut);
                ck(cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost));
                uint32_t sum = 2166136261u;
                for (const uint32_t v : got) sum = (sum ^ v) * 16777619u;
                std::printf(" | %d rows, %d-bit codes %.3f ms, bits %08x", kPrompt, wide ? 16 : 8, ms, sum);
                if (!basalt::oldgpu::row_product(nullptr, f, w, kOut, kIn, x, y, kOut, 16, err)) std::printf("%s\n", err.c_str()), std::exit(1);
                std::vector<float> exact(size_t{16} * kOut);
                ck(cudaMemcpy(exact.data(), y, exact.size() * 4, cudaMemcpyDeviceToHost));
                double mean = 0.0, worst = 0.0;
                for (int r = 0; r < 16; ++r) {
                    double d2 = 0.0, e2 = 0.0;
                    for (int o = 0; o < kOut; ++o) {
                        float t;
                        std::memcpy(&t, &got[size_t(r) * kOut + o], 4);
                        const double e = exact[size_t(r) * kOut + o];
                        d2 += (t - e) * (t - e), e2 += e * e;
                    }
                    const double off = std::sqrt(d2 / e2);
                    mean += off / 16, worst = std::max(worst, off);
                }
                std::printf(", off %.3e worst %.3e", mean, worst);
                if (!wide) for (const int n : {2, 4, 8, 16}) {   // a window's
                    const int32_t few[2] = {0, n};
                    ck(cudaMemcpy(bounds, few, 8, cudaMemcpyHostToDevice));
                    mmq::quantize(x, nullptr, codes, type, kIn, kIn, n, nullptr);
                    p.total_rows = p.max_rows = n;
                    std::printf(", %d %.3f", n, ms_of(4, [&] {
                        for (int c = 0; c < copies; ++c) p.w = w + c * step, context.run(p, nullptr);
                    }) / copies);
                    ck(cudaMemcpy(bounds, span, 8, cudaMemcpyHostToDevice));
                }
            }
        }
        std::printf("\n");
    }
    return 0;
}
