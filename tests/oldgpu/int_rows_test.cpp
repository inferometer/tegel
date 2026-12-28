// tests/oldgpu/int_rows_test.cpp - oldgpu::int_product against the same arithmetic written plainly from its definition
// (int_rows.hpp): every type it takes, 1 to 64 rows, bit for bit, so a row's result cannot depend on the rows beside it.
// --times: also the time of 1 to 64 rows, beside that of the FP32 rows (row_product.hpp). --times N_OUT N_IN: the times of that shape only.
#include "oldgpu/int_rows.hpp"
#include "oldgpu/row_product.hpp"

#include "backend/common/cpu_expert_quant.hpp"
#include "random_blocks.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace oldgpu_test;
namespace cpu = basalt::backend::common::cpu_detail;
using enum QuantFormat;

void ck(cudaError_t e) {
    if (e != cudaSuccess) std::printf("%s\n", cudaGetErrorString(e)), std::exit(1);
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n, const void* from = nullptr) {
        ck(cudaMalloc(&p, n));
        if (from != nullptr) ck(cudaMemcpy(p, from, n, cudaMemcpyHostToDevice));
    }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

/// The step of a block's weights.
float unit_of(QuantFormat f, const uint8_t* b) {
    uint32_t h = b[0] | (static_cast<uint32_t>(b[1]) << 8);
    if (f == IQ1_M) h = (b[49] >> 4) | (b[51] & 0xF0u) | ((b[53] & 0xF0u) << 4) | ((b[55] & 0xF0u) << 8);
    return basalt::kernels::f32_from_f16(static_cast<uint16_t>(h)) * (f == IQ3_S ? 1.0f : f == IQ3_XXS ? 0.25f : 0.125f);
}

std::vector<float> reference(QuantFormat f, const std::vector<uint8_t>& w, int n_out, int n_in, const std::vector<float>& x, int rows) {
    const size_t N = static_cast<size_t>(n_in), spans = N / 256;
    std::vector<int32_t> code(x.size());
    std::vector<float> scale(static_cast<size_t>(rows) * spans), out(static_cast<size_t>(rows) * static_cast<size_t>(n_out));
    for (size_t s = 0; s < scale.size(); ++s) {
        float most = 0.0f;
        for (size_t i = 0; i < 256; ++i) most = std::max(most, std::fabs(x[256 * s + i]));
        const float to_code = most > 0.0f ? 32639.0f / most : 0.0f;
        scale[s] = most / 32639.0f;
        for (size_t i = 0; i < 256; ++i) code[256 * s + i] = static_cast<int32_t>(std::rint(x[256 * s + i] * to_code));
    }
    std::vector<int32_t> v(N);
    std::vector<float> unit(spans);
    for (size_t o = 0; o < static_cast<size_t>(n_out); ++o) {
        for (size_t s = 0; s < spans; ++s) {
            const uint8_t* b = w.data() + o * static_cast<size_t>(row_bytes(f, n_in)) + s * static_cast<size_t>(lowbit::block_bytes(f));
            unit[s] = unit_of(f, b);
            for (int i = 0; i < 256; ++i) v[256 * s + static_cast<size_t>(i)] = static_cast<int32_t>(std::lround(cpu::decode_elem(f, b, i) / unit[s]));
        }
        for (size_t r = 0; r < static_cast<size_t>(rows); ++r) {
            float sum = 0.0f;
            for (size_t s = 0; s < spans; ++s) {
                int64_t whole = 0;
                for (size_t i = 256 * s; i < 256 * (s + 1); ++i) whole += static_cast<int64_t>(v[i]) * code[r * N + i];
                sum = std::fma(scale[r * spans + s], unit[s] * static_cast<float>(whole), sum);
            }
            out[r * static_cast<size_t>(n_out) + o] = sum;
        }
    }
    return out;
}

bool check(QuantFormat f, const char* name, int n_out, int n_in, bool times, bool bits = true) {
    constexpr int kRows = 64;
    const std::vector<uint8_t> w = random_rows(f, n_out, n_in, 5u * static_cast<unsigned>(f) + static_cast<unsigned>(n_in));
    std::vector<float> x(static_cast<size_t>(kRows) * static_cast<size_t>(n_in));
    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (float& v : x) v = normal(rng);
    std::fill(x.begin(), x.begin() + 256, 0.0f);   // a span without a value
    const std::vector<float> want = bits ? reference(f, w, n_out, n_in, x, kRows) : std::vector<float>();
    const size_t ld = static_cast<size_t>(n_out) + 3;   // the rows of out stand apart
    const Dev dw(w.size(), w.data()), dx(x.size() * 4, x.data()), dy(ld * kRows * 4), room(basalt::oldgpu::int_codes_bytes(kRows, n_in));
    const auto weights = static_cast<const uint8_t*>(dw.p);
    const auto codes = basalt::oldgpu::int_codes_at(room.p, kRows, n_in);
    size_t wrong = 0;
    if (bits)
    for (const int way : {-1, 0, 1})   // as int_product chooses, the rows' byte dot products, the tensor cores' tiles
    for (const int rows : {1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 17, 31, 64})
        for (const int first : {0, kRows - rows}) {
            const size_t before = wrong;
            ck(cudaMemset(dy.p, 0xff, ld * kRows * 4));
            ck(basalt::oldgpu::int_codes(nullptr, static_cast<const float*>(dx.p) + static_cast<size_t>(first) * static_cast<size_t>(n_in), rows, n_in, codes));
            if (way < 0) ck(basalt::oldgpu::int_product(nullptr, f, weights, n_out, n_in, codes, rows, static_cast<float*>(dy.p), static_cast<int64_t>(ld)));
            else ck(basalt::oldgpu::int_product_by(nullptr, f, weights, n_out, n_in, codes, rows, static_cast<float*>(dy.p), static_cast<int64_t>(ld), way));
            std::vector<float> got(ld * kRows);
            ck(cudaMemcpy(got.data(), dy.p, got.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t r = 0; r < kRows; ++r)
                for (size_t o = 0; o < ld; ++o) {
                    uint32_t bits = 0, right = 0xffffffffu;   // untouched past the rows and between them
                    std::memcpy(&bits, &got[r * ld + o], 4);
                    if (r < static_cast<size_t>(rows) && o < static_cast<size_t>(n_out)) std::memcpy(&right, &want[(static_cast<size_t>(first) + r) * static_cast<size_t>(n_out) + o], 4);
                    wrong += bits != right;
                }
            if (wrong != before) std::printf("  way %d, %d rows from %d: %zu wrong\n", way, rows, first, wrong - before);
        }
    if (bits) std::printf("%-8s %d x %d: %zu wrong\n", name, n_out, n_in, wrong);
    else std::printf("%-8s %d x %d\n", name, n_out, n_in);
    const auto time = [&](const char* what, const std::function<void(int)>& f) {
        std::printf("  %s:", what);
        for (const int rows : {1, 2, 3, 4, 5, 8, 16, 32, 64}) {
            float best = 0.0f;
            cudaEvent_t a, b;
            ck(cudaEventCreate(&a)), ck(cudaEventCreate(&b));
            for (int i = 0; i < 50; ++i) {
                ck(cudaEventRecord(a)), f(rows), ck(cudaEventRecord(b)), ck(cudaEventSynchronize(b));
                float ms = 0.0f;
                ck(cudaEventElapsedTime(&ms, a, b));
                best = i == 0 ? ms : std::min(best, ms);
            }
            ck(cudaEventDestroy(a)), ck(cudaEventDestroy(b));
            std::printf(" %d %.4f", rows, best);
        }
        std::printf(" ms\n");
    };
    if (times) {
        std::string err;
        time("FP32 rows", [&](int n) { basalt::oldgpu::row_product(nullptr, f, weights, n_out, n_in, static_cast<const float*>(dx.p), static_cast<float*>(dy.p), n_out, n, err); });
        time("16 bits  ", [&](int n) { ck(basalt::oldgpu::int_product_by(nullptr, f, weights, n_out, n_in, codes, n, static_cast<float*>(dy.p), n_out, 0)); });
        time("the tiles", [&](int n) { ck(basalt::oldgpu::int_product_by(nullptr, f, weights, n_out, n_in, codes, n, static_cast<float*>(dy.p), n_out, 1)); });
        time("the codes", [&](int n) { ck(basalt::oldgpu::int_codes(nullptr, static_cast<const float*>(dx.p), n, n_in, codes)); });
    }
    return wrong == 0;
}

}  // namespace

int main(int argc, char** argv) {
    cudaDeviceProp card;
    if (cudaGetDeviceProperties(&card, 0) != cudaSuccess) return 77;
    std::printf("%s\n", card.name);
    if (card.major * 10 + card.minor < 75) return std::printf("no byte dot products\n"), 77;
    const bool times = argc > 1 && std::strcmp(argv[1], "--times") == 0;
    if (times && argc > 3) {   // --times N_OUT N_IN: the times of that shape alone, no bits
        for (const auto& [f, name] : {std::pair<QuantFormat, const char*>{IQ3_S, "IQ3_S"}, {IQ2_S, "IQ2_S"}}) check(f, name, std::atoi(argv[2]), std::atoi(argv[3]), true, false);
        return 0;
    }
    bool ok = !basalt::oldgpu::int_rows_take(Q8_0, 4096) && !basalt::oldgpu::int_rows_take(IQ3_S, 4096 + 128);
    const std::pair<QuantFormat, const char*> types[] = {{IQ1_S, "IQ1_S"}, {IQ1_M, "IQ1_M"}, {IQ2_XXS, "IQ2_XXS"}, {IQ2_XS, "IQ2_XS"}, {IQ2_S, "IQ2_S"}, {IQ3_XXS, "IQ3_XXS"}, {IQ3_S, "IQ3_S"}};
    for (const auto& [f, name] : types) {
        ok = ok && basalt::oldgpu::int_rows_take(f, 4096);
        ok = check(f, name, 77, 1280, false) && ok;
        ok = check(f, name, times ? 4096 : 260, 4096, times) && ok;
    }
    std::printf(ok ? "all passed\n" : "FAILED\n");
    return ok ? 0 : 1;
}
