// tests/models/qwen4exp/oldgpu_table_check_test.cpp - rows of an n-gram table, as they are and with other data in their place.
#include "models/qwen4exp/oldgpu_table_check.hpp"

#include <cstdio>
#include <random>
#include <vector>

using namespace basalt;
using backend::QuantFormat;
using models::qwen4exp::oldgpu::odd_table_scale;

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) ++failures, std::printf("FAIL %s\n", what);
    };
    std::mt19937 rng(3);
    for (const QuantFormat f : {QuantFormat::IQ4_NL, QuantFormat::Q8_0, QuantFormat::Q5_1}) {
        const float most = models::qwen4exp::oldgpu::most_table_scale(f);
        std::uniform_real_distribution<float> scale(-most, most);
        const int64_t block = backend::lowbit::block_bytes(f), bytes = 5 * block;
        std::vector<uint8_t> row(static_cast<size_t>(bytes));
        int found = 0;
        for (int i = 0; i < 10000; ++i) {
            for (uint8_t& b : row) b = static_cast<uint8_t>(rng());
            found += odd_table_scale(f, row.data(), bytes).has_value();
            for (int64_t at = 0; at < bytes; at += block) {
                const uint16_t s = kernels::f16_from_f32(scale(rng));
                std::memcpy(row.data() + at, &s, 2);
            }
            check(!odd_table_scale(f, row.data(), bytes), "a row of the table");
            for (const uint16_t odd : {uint16_t{0x7c00}, uint16_t{0xfc00}, uint16_t{0x7e00}}) {
                std::vector<uint8_t> one = row;
                std::memcpy(one.data() + 3 * block, &odd, 2);
                check(odd_table_scale(f, one.data(), bytes).has_value(), "a scale that is no number");
            }
        }
        std::printf("random bytes in a row's place: %d of 10000 noticed\n", found);
        check(found > 8000, "random bytes in a row's place");
    }
    std::vector<uint8_t> other(110, 0xff);
    check(!odd_table_scale(QuantFormat::Q4_K, other.data(), 110), "a type with its scales elsewhere is not looked at");
    const std::string e = models::qwen4exp::oldgpu::table_row_error("m.basalt", 7, 630, QuantFormat::IQ4_NL, 2.5f);
    check(e.find("m.basalt") != std::string::npos && e.find("byte 630") != std::string::npos && e.find("2.5, where at most 1") != std::string::npos,
          "the message names the file, the place and the scale");
    std::printf("oldgpu_table_check_test: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
