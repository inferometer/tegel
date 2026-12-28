// tests/oldgpu/table_row_test.cpp - table rows decoded whole against the same rows element by element, and the rows of
// Hy4's Engram table (E4M3, BF16, IQ4_NL) against values built from the formats' definitions (CPU only).
#include "oldgpu/table_row.hpp"

#include "backend/common/lowbit_decode.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using basalt::backend::QuantFormat;
using basalt::oldgpu::table_row;
using basalt::oldgpu::table_row_bytes;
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
    for (const QuantFormat fmt : {F32, F16, BF16, F8_E4M3, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_0,
                                Q2_K, Q3_K, Q4_0, Q4_1, Q5_0, Q5_1, MXFP4}) {
        int elems = 1, bytes = fmt == F32 ? 4 : fmt == F8_E4M3 ? 1 : 2;
        const bool blocks = fmt != F32 && fmt != F16 && fmt != BF16 && fmt != F8_E4M3;
        if (blocks) check(lowbit::geometry(fmt, elems, bytes), "has a geometry", fmt);
        std::vector<uint8_t> row(static_cast<size_t>(kCols / elems * bytes));
        std::vector<float> got(kCols), want(kCols);
        double best = 1e9;
        for (int round = 0; round < 200; ++round) {
            for (uint8_t& b : row) b = static_cast<uint8_t>(rng());
            for (int i = 0; i < kCols; ++i) want[static_cast<size_t>(i)] = lowbit::decode_elem(fmt, row.data() + i / elems * bytes, i % elems);
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = table_row(fmt, row.data(), kCols, static_cast<int64_t>(row.size()), got.data(), err);
            best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            bool same = ok;
            for (size_t i = 0; i < got.size(); ++i)   // a random scale may be a NaN, whose payload is nobody's business
                same = same && (std::memcmp(&got[i], &want[i], 4) == 0 || (got[i] != got[i] && want[i] != want[i]));
            check(same, "has the elements' bits", fmt);
        }
        check(!table_row(fmt, row.data(), kCols, static_cast<int64_t>(row.size()) + 1, got.data(), err), "refuses another row size", fmt);
        check(table_row_bytes(fmt, kCols) == static_cast<int64_t>(row.size()), "names its row's bytes", fmt);
        std::printf("  %-8s %5.2f us a row of %d\n", basalt::backend::quant_format_name(fmt), best, kCols);
    }
    std::vector<float> none(kCols);
    std::vector<uint8_t> raw(4 * kCols);
    check(!table_row(NVFP4, raw.data(), kCols, 1, none.data(), err), "is refused", NVFP4);
    check(table_row_bytes(NVFP4, kCols) == 0 && table_row_bytes(Q8_0, kCols) == kCols / 32 * 34 && table_row_bytes(IQ4_NL, 100) == 0 && table_row_bytes(BF16, 0) == 0,
          "a row's bytes are 0 for a format without a reader and a width that is not whole blocks", NVFP4);

    // the three forms of Hy4's Engram rows (96 values) from their definitions, not from decode_elem
    constexpr int n = 96;
    float out[n];
    {   // E4M3: every code by its fields; the NaN codes read as 0
        uint8_t codes[256];
        float all[256];
        for (int i = 0; i < 256; ++i) codes[i] = static_cast<uint8_t>(i);
        bool ok = table_row(F8_E4M3, codes, 256, 256, all, err);
        for (int i = 0; i < 256 && ok; ++i) {
            const int e = (i >> 3) & 15, m = i & 7;
            const double want = (i & 0x7f) == 0x7f ? 0.0 : (e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp(static_cast<double>(m), -9)) * ((i & 0x80) ? -1.0 : 1.0);
            ok = static_cast<double>(all[i]) == want;
        }
        check(ok, "decodes every code by its fields", F8_E4M3);
    }
    {   // BF16: the upper half of a float
        uint8_t bytes[2 * n];
        bool ok = true;
        float want[n];
        for (int i = 0; i < n; ++i) {
            const float v = std::ldexp(static_cast<float>(static_cast<int>(rng() % 2001) - 1000), -9);
            uint32_t u;
            std::memcpy(&u, &v, 4);
            u &= 0xffff0000u;
            std::memcpy(&want[i], &u, 4);
            bytes[2 * i] = static_cast<uint8_t>(u >> 16), bytes[2 * i + 1] = static_cast<uint8_t>(u >> 24);
        }
        ok = table_row(BF16, bytes, n, 2 * n, out, err) && std::memcmp(out, want, sizeof want) == 0;
        check(ok, "decodes the upper half of a float", BF16);
    }
    {   // IQ4_NL: an FP16 step and 32 nibbles a block, the low nibbles first, through llama.cpp's table of 16 levels
        static const int8_t levels[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        uint8_t bytes[54];
        double want[n];
        for (int b = 0; b < 3; ++b) {
            const uint16_t d = static_cast<uint16_t>(0x2c00 + 0x155 * b);   // 2^-4 (1 + m / 1024)
            std::memcpy(bytes + 18 * b, &d, 2);
            const double step = std::ldexp(1.0 + (d & 1023) / 1024.0, ((d >> 10) & 31) - 15);
            for (int i = 0; i < 16; ++i) {
                const int lo = (i * 5 + b) & 15, hi = (i * 3 + 7 * b + 1) & 15;
                bytes[18 * b + 2 + i] = static_cast<uint8_t>(lo | (hi << 4));
                want[32 * b + i] = step * levels[lo], want[32 * b + 16 + i] = step * levels[hi];
            }
        }
        bool ok = table_row_bytes(IQ4_NL, n) == 54 && table_row(IQ4_NL, bytes, n, 54, out, err);
        for (int i = 0; i < n && ok; ++i) ok = std::abs(out[i] - want[i]) <= 1e-7 * std::abs(want[i]);
        check(ok, "decodes by llama.cpp's levels", IQ4_NL);
    }
    std::printf("oldgpu_table_row_test: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
