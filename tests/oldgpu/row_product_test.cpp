// tests/oldgpu/row_product_test.cpp - oldgpu::row_product against the plain decoder: every type, widths with and without
// a tail beside the 256-value steps, 1 to 64 rows.  The bits must be the scalar rows' (cpu_expert_quant.hpp), so they
// cannot depend on the number of rows or on a row's place.
#include "oldgpu/row_product.hpp"

#include "backend/common/cpu_expert_quant.hpp"
#include "random_blocks.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace oldgpu_test;
namespace cpu = basalt::backend::common::cpu_detail;

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n, const void* from = nullptr) {
        cudaError_t e = cudaMalloc(&p, n);
        if (e == cudaSuccess && from != nullptr) e = cudaMemcpy(p, from, n, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) std::printf("%s\n", cudaGetErrorString(e)), std::exit(1);
    }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

/// The rows of w times x in the lane and reduction order of expert_math.hpp, each weight from the plain decoder.
std::vector<float> reference(QuantFormat f, const std::vector<uint8_t>& w, int n_out, int n_in, const std::vector<float>& x, int rows) {
    std::vector<float> out(static_cast<size_t>(rows) * n_out);
    const int elems = lowbit::block_elems(f), bytes = lowbit::block_bytes(f);
    std::vector<std::thread> pool;
    for (int p = 0; p < 4; ++p)
        pool.emplace_back([&, p] {
            std::vector<float> v(static_cast<size_t>(n_in));
            for (int o = p; o < n_out; o += 4) {
                const uint8_t* row = w.data() + o * row_bytes(f, n_in);
                for (int i = 0; i < n_in; ++i) v[static_cast<size_t>(i)] = cpu::decode_elem(f, row + i / elems * bytes, i % elems);
                for (int r = 0; r < rows; ++r) {
                    float lane[32] = {};
                    for (int i = 0; i < n_in; ++i) lane[i % 32] = std::fma(v[static_cast<size_t>(i)], x[static_cast<size_t>(r) * n_in + i], lane[i % 32]);
                    for (int off = 16; off > 0; off /= 2)
                        for (int l = 0; l < off; ++l) lane[l] += lane[l + off];
                    out[static_cast<size_t>(r) * n_out + o] = lane[0];
                }
            }
        });
    for (std::thread& t : pool) t.join();
    return out;
}

/// `by`: a scale that row_product is to give its sums as it stores them.
bool check(QuantFormat f, int n_out, int n_in, float by = 1.0f) {
    constexpr int kRows = 64;
    const std::vector<uint8_t> w = random_rows(f, n_out, n_in, 7u * static_cast<unsigned>(f) + static_cast<unsigned>(n_in));
    std::vector<float> x(static_cast<size_t>(kRows) * n_in);
    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (float& v : x) v = normal(rng);
    std::vector<float> want = reference(f, w, n_out, n_in, x, kRows);
    for (float& v : want) v *= by;
    const size_t ld = static_cast<size_t>(n_out) + 3;   // the rows of out stand apart
    const Dev dw(w.size(), w.data()), dx(x.size() * 4, x.data()), dy(ld * kRows * 4);
    size_t wrong = 0, values = 0;
    for (const int rows : {1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 64})
        for (const int first : {0, kRows - rows}) {
            std::vector<float> got(ld * static_cast<size_t>(rows));
            std::string err;
            cudaMemset(dy.p, 0xff, ld * kRows * 4);
            const bool ran = basalt::oldgpu::row_product(nullptr, f, static_cast<const uint8_t*>(dw.p), n_out, n_in, static_cast<const float*>(dx.p) + static_cast<size_t>(first) * n_in,
                                                         static_cast<float*>(dy.p), static_cast<int64_t>(ld), rows, err, by);
            const cudaError_t e = cudaMemcpy(got.data(), dy.p, got.size() * 4, cudaMemcpyDeviceToHost);
            if (!ran || e != cudaSuccess) {
                std::printf("%s: %s\n", quant_format_name(f), ran ? cudaGetErrorString(e) : err.c_str());
                return false;
            }
            for (size_t i = 0; i < got.size(); ++i, ++values) {
                const size_t r = i / ld, o = i % ld;
                uint32_t is, due = 0xffffffffu;
                std::memcpy(&is, &got[i], 4);
                if (o < static_cast<size_t>(n_out)) std::memcpy(&due, &want[(static_cast<size_t>(first) + r) * n_out + o], 4);
                if (is != due && ++wrong == 1) std::printf("%s: %d rows from %d, row %zu, value %zu: %08x for %08x\n", quant_format_name(f), rows, first, r, o, is, due);
            }
        }
    std::printf("%-7s %d x %d: %zu of %zu values with other bits\n", quant_format_name(f), n_out, n_in, wrong, values);
    return wrong == 0;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return std::printf("no CUDA device: skipped\n"), 77;
    bool ok = true;
    for (const QuantFormat f : {QuantFormat::Q3_K, QuantFormat::Q4_0, QuantFormat::Q2_K, QuantFormat::Q4_1, QuantFormat::Q5_0, QuantFormat::Q5_1,
                                QuantFormat::Q4_K, QuantFormat::Q5_K, QuantFormat::Q6_K, QuantFormat::Q8_0, QuantFormat::Q2_0, QuantFormat::IQ1_S, QuantFormat::IQ1_M,
                                QuantFormat::IQ2_XXS, QuantFormat::IQ2_XS, QuantFormat::IQ2_S, QuantFormat::IQ3_XXS, QuantFormat::IQ3_S,
                                QuantFormat::IQ4_NL, QuantFormat::IQ4_XS, QuantFormat::IQ1_S, QuantFormat::IQ1_M,
                                QuantFormat::NVFP4, QuantFormat::MXFP4, QuantFormat::MXFP8}) {
        for (const int n_in : {256, 768, 5120}) ok = check(f, 77, n_in) && ok;
        if (basalt::oldgpu::row_product_scales(f)) ok = check(f, 4101, 768, 0.0371f) && ok;
        ok = check(f, 4101, 256) && ok;   // some kernels take another shape for many rows
        if (lowbit::block_elems(f) <= 32)   // an odd number of blocks: every other row may begin half a word late
            for (const int n_in : {288, 1120}) ok = check(f, 77, n_in) && ok;
        if (lowbit::block_elems(f) > 64) continue;
        ok = check(f, 1856, 2688) && ok;
        ok = check(f, 131, 1856) && ok;
        ok = check(f, 3, 192) && ok;
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
