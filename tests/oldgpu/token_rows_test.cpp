// tests/oldgpu/token_rows_test.cpp - the shared reader of a token table's rows (src/oldgpu/token_rows.hpp): every type's
// row against lowbit::decode_elem value by value (the fast paths of the common types must give its bits), the scale, and
// the tables it refuses. Host only.
#include "oldgpu/token_rows.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using basalt::backend::QuantFormat;
using basalt::oldgpu::TokenRows;
namespace lowbit = basalt::backend::lowbit;
namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) ++failures;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

constexpr int kRows = 5, kWidth = 768;   // three blocks of 256 values a row, 24 of 32

/// A table of random bytes: every bit pattern of a block is a value some file could hold. The float types get finite values.
std::vector<uint8_t> table(QuantFormat f, uint64_t row_bytes, std::mt19937& rng) {
    std::vector<uint8_t> t(row_bytes * kRows);
    for (uint8_t& b : t) b = static_cast<uint8_t>(rng());
    if (f == QuantFormat::F32)
        for (size_t i = 3; i < t.size(); i += 4) t[i] = static_cast<uint8_t>((t[i] & 0x80) | 0x3f);   // exponents near 1
    if (f == QuantFormat::F16 || f == QuantFormat::BF16)
        for (size_t i = 1; i < t.size(); i += 2) t[i] = static_cast<uint8_t>((t[i] & 0x80) | 0x3c);
    return t;
}

/// The same bits. A block of random bytes can have a scale that is not a number, which no file holds: there both must
/// give one, whatever its sign and payload (a fused and a plain multiply-add differ in those alone).
bool same(float a, float b) { return std::memcmp(&a, &b, 4) == 0 || (std::isnan(a) && std::isnan(b)); }

void same_as_decode(const char* name, QuantFormat f, std::mt19937& rng) {
    TokenRows rows{static_cast<int>(f), nullptr, kRows, kWidth};
    const uint64_t row = rows.row_bytes();
    const int elems = lowbit::block_elems(f), bytes = lowbit::block_bytes(f);
    std::string err;
    if (row == 0 || elems <= 0 || row != static_cast<uint64_t>(kWidth / elems) * static_cast<uint64_t>(bytes)) return check(false, std::string(name) + ": a row's bytes");
    const std::vector<uint8_t> t = table(f, row, rng);
    rows.at = t.data();
    check(rows.known(t.size(), err), std::string(name) + ": the table is known " + err);
    std::vector<float> got(kWidth), scaled(kWidth);
    int wrong = 0, wrong_scaled = 0;
    for (int r = 0; r < kRows; ++r) {
        rows.row(r, 1.0f, got.data());
        rows.row(r, 53.0f, scaled.data());
        for (int i = 0; i < kWidth; ++i) {
            const float want = lowbit::decode_elem(f, t.data() + static_cast<uint64_t>(r) * row + static_cast<size_t>(i / elems) * static_cast<size_t>(bytes), i % elems);
            const float want_scaled = want * 53.0f;
            wrong += !same(want, got[static_cast<size_t>(i)]);
            wrong_scaled += !same(want_scaled, scaled[static_cast<size_t>(i)]);
        }
    }
    check(wrong == 0, std::string(name) + ": every value has decode_elem's bits (" + std::to_string(wrong) + " differ)");
    check(wrong_scaled == 0, std::string(name) + ": times the scale (" + std::to_string(wrong_scaled) + " differ)");
}

/// Every code beside every scale: a row for each of the 256 scale bytes, its value bytes counting through all 256 (for
/// NVFP4 both 4-bit codes of a byte through all 16). The whole of the form, not a sample of it.
void all_codes(const char* name, QuantFormat f) {
    const int elems = lowbit::block_elems(f), bytes = lowbit::block_bytes(f), scales = 4, width = 2 * 256;
    TokenRows rows{static_cast<int>(f), nullptr, 256, width};
    const uint64_t row = rows.row_bytes();
    std::vector<uint8_t> t(row * 256);
    for (int s = 0; s < 256; ++s)
        for (int b = 0; b < width / elems; ++b) {
            uint8_t* blk = t.data() + static_cast<uint64_t>(s) * row + static_cast<size_t>(b) * static_cast<size_t>(bytes);
            for (int g = 0; g < scales; ++g) blk[g] = static_cast<uint8_t>(s);
            for (int i = scales; i < bytes; ++i) blk[i] = static_cast<uint8_t>(b * (bytes - scales) + i - scales);
        }
    rows.at = t.data();
    std::vector<float> got(static_cast<size_t>(width));
    int wrong = 0;
    for (int s = 0; s < 256; ++s) {
        rows.row(s, 1.0f, got.data());
        for (int i = 0; i < width; ++i)
            wrong += !same(lowbit::decode_elem(f, t.data() + static_cast<uint64_t>(s) * row + static_cast<size_t>(i / elems) * static_cast<size_t>(bytes), i % elems), got[static_cast<size_t>(i)]);
    }
    check(wrong == 0, std::string(name) + ": every code beside every scale has decode_elem's bits (" + std::to_string(wrong) + " differ)");
}

}  // namespace

int main() {
    std::mt19937 rng(20261229);
#define ROW(F) same_as_decode(#F, QuantFormat::F, rng);
    // the fast paths
    ROW(F32) ROW(F16) ROW(BF16) ROW(Q8_0) ROW(Q4_K) ROW(Q5_K) ROW(Q6_K) ROW(Q3_K) ROW(IQ4_NL) ROW(NVFP4) ROW(MXFP8)
    // through decode_elem itself: the row's bytes and block walk are what is checked
    ROW(Q2_K) ROW(Q4_0) ROW(Q5_0) ROW(IQ4_XS) ROW(IQ2_XXS) ROW(IQ2_S) ROW(IQ3_XXS) ROW(IQ3_S) ROW(I8) ROW(F8_E4M3)
#undef ROW
    all_codes("NVFP4", QuantFormat::NVFP4);
    all_codes("MXFP8", QuantFormat::MXFP8);
    std::string err;
    const int q4k = static_cast<int>(QuantFormat::Q4_K), q8 = static_cast<int>(QuantFormat::Q8_0);
    check(TokenRows{q4k, nullptr, 4, 2816}.row_bytes() == 11 * 144 && TokenRows{q8, nullptr, 4, 2816}.row_bytes() == 88 * 34, "Gemma 4's rows of 2,816 values: 1,584 bytes in Q4_K, 2,992 in Q8_0");
    // the answer first, then its sentence: the order of a call's arguments is not fixed
    const auto refused = [&](const TokenRows& t, uint64_t bytes, const char* word, const std::string& what) {
        err.clear();
        const bool ok = !t.known(bytes, err) && err.find(word) != std::string::npos;
        check(ok, what + " is refused: " + err);
    };
    refused({q4k, nullptr, 4, 704}, 4 * 3 * 144, "rows of 704 values", "a table with rows that are not whole blocks");
    check(TokenRows{q8, nullptr, 4, 704}.known(4 * 22 * 34, err), "the same rows in a 32-value type are read");
    refused({q8, nullptr, 4, 704}, 4 * 22 * 34 + 34, "bytes", "a table of other bytes");
    refused({-1, nullptr, 4, 256}, 0, "not supported", "a type below 0");
    refused({70000, nullptr, 4, 256}, 0, "not supported", "a type above 65,535");
    refused({999, nullptr, 4, 256}, 0, "not supported", "an unknown type");
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
