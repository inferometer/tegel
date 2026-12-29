// tests/models/qwen4exp/host_rows_test.cpp - rows decoded whole against the same rows element by element (CPU only).
#include "models/qwen4exp/host_rows.hpp"

#include "backend/common/lowbit_decode.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using basalt::backend::QuantFormat;
using basalt::models::qwen4exp::dequantize_row_host;
namespace lowbit = basalt::backend::lowbit;

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what, QuantFormat fmt) {
        if (!ok) ++failures, std::printf("FAIL %s %s\n", basalt::backend::quant_format_name(fmt), what);
    };
    std::mt19937 rng(20261225);
    std::string err;
    constexpr int kCols = 2560;
    using enum QuantFormat;
    for (const QuantFormat fmt : {F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_0,
                                Q2_K, Q3_K, Q4_0, Q4_1, Q5_0, Q5_1, MXFP4}) {
        int elems = 1, bytes = fmt == F32 ? 4 : 2;
        const bool blocks = fmt != F32 && fmt != F16 && fmt != BF16;
        if (blocks) check(lowbit::geometry(fmt, elems, bytes), "has a geometry", fmt);
        std::vector<uint8_t> row(static_cast<size_t>(kCols / elems * bytes));
        std::vector<float> got(kCols), want(kCols);
        double best = 1e9;
        for (int round = 0; round < 200; ++round) {
            for (uint8_t& b : row) b = static_cast<uint8_t>(rng());
            for (int i = 0; i < kCols; ++i) want[static_cast<size_t>(i)] = lowbit::decode_elem(fmt, row.data() + i / elems * bytes, i % elems);
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = dequantize_row_host(fmt, row.data(), kCols, static_cast<int64_t>(row.size()), got.data(), err);
            best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            bool same = ok;
            for (size_t i = 0; i < got.size(); ++i)   // a random scale may be a NaN, whose payload is nobody's business
                same = same && (std::memcmp(&got[i], &want[i], 4) == 0 || (got[i] != got[i] && want[i] != want[i]));
            check(same, "has the elements' bits", fmt);
        }
        check(!dequantize_row_host(fmt, row.data(), kCols, static_cast<int64_t>(row.size()) + 1, got.data(), err), "refuses another row size", fmt);
        std::printf("  %-8s %5.2f us a row of %d\n", basalt::backend::quant_format_name(fmt), best, kCols);
    }
    std::vector<float> none(kCols);
    std::vector<uint8_t> raw(4 * kCols);
    check(!dequantize_row_host(NVFP4, raw.data(), kCols, 1, none.data(), err), "is refused", NVFP4);
    std::printf("qwen4exp_host_rows_test: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
