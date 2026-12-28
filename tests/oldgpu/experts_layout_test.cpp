// tests/oldgpu/experts_layout_test.cpp - the shared reader of `experts.layout` (src/oldgpu/experts_layout.hpp): a layout as
// the converter writes it gives the tier's shape, and each defect is refused with a sentence. Host only.
#include "oldgpu/experts_layout.hpp"

#include "basalt/backend/types.hpp"

#include <cstdio>
#include <string>

using namespace basalt::oldgpu;
using basalt::backend::QuantFormat;
namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) ++failures;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}
}  // namespace

int main() {
    // gated experts 2048 -> 512: Q4_K rows are 144 bytes for 256 values, Q8_0 rows 34 for 32
    const int q4k = static_cast<int>(QuantFormat::Q4_K), q8 = static_cast<int>(QuantFormat::Q8_0);
    const uint64_t up = 512ull * (2048 / 256) * 144, down_q8 = 2048ull * (512 / 32) * 34, down_q4k = 2048ull * (512 / 256) * 144;
    const uint64_t a = 2 * up + down_q8, b = 2 * up + down_q4k;
    LayoutAsk ask;
    ask.layers = 2, ask.n_in = 2048, ask.n_ff = 512, ask.n_expert = 4, ask.n_used = 2, ask.gated = true, ask.section_bytes = 4 * (a + b);
    const auto text = [&](const std::string& lines) { return "# experts v5: layer gu_type d_type offset blob_bytes (n_expert 4, total 0)\n" + lines; };
    const auto line = [](int l, int gu, int dt, uint64_t off, uint64_t by) { return std::to_string(l) + " " + std::to_string(gu) + " " + std::to_string(dt) + " " + std::to_string(off) + " " + std::to_string(by) + "\n"; };
    ExpertShape s;
    std::string err;
    const bool read = read_experts_layout(text(line(1, q4k, q4k, 4 * a, b) + line(0, q4k, q8, 0, a)), ask, s, err);
    check(read && err.empty(), "a layout of two layers is read " + err);
    check(read && s.gated && s.n_in == 2048 && s.n_ff == 512 && s.n_expert == 4 && s.n_used == 2 && s.layers.size() == 2, "the shape's widths and counts");
    check(read && s.layers[0].up_type == q4k && s.layers[0].down_type == q8 && s.layers[0].file_at == 0 && s.layers[0].bytes == a && s.layers[0].up_at == up && s.layers[0].down_at == 2 * up,
          "the first layer's types, place and matrices");
    check(read && s.layers[1].file_at == 4 * a && s.layers[1].bytes == b && s.layers[1].down_type == q4k, "the second layer's, listed first");
    check(read && s.largest(false) == (a > b ? a : b), "the largest expert");
    const auto refused = [&](const std::string& what, const std::string& lines, const std::string& word, LayoutAsk q) {
        ExpertShape t;
        std::string e;
        const bool ok = !read_experts_layout(text(lines), q, t, e) && e.find(word) != std::string::npos;
        check(ok, what + " is refused: " + e);
    };
    refused("a missing layer", line(0, q4k, q8, 0, a), "no experts for layer 1", ask);
    refused("a layer listed twice", line(0, q4k, q8, 0, a) + line(0, q4k, q8, 0, a), "twice", ask);
    refused("a layer the model lacks", line(0, q4k, q8, 0, a) + line(2, q4k, q8, 0, a), "not one of", ask);
    refused("a blob of other bytes", line(0, q4k, q8, 0, a + 16) + line(1, q4k, q4k, 4 * a, b), "their matrices take", ask);
    refused("a layer past the section", line(0, q4k, q8, 0, a) + line(1, q4k, q4k, 4 * a + 1, b), "past the section", ask);
    refused("gate and up of two types", "0 " + std::to_string(q4k) + " " + std::to_string(q8) + " 0 " + std::to_string(a) + " " + std::to_string(q8) + "\n" + line(1, q4k, q4k, 4 * a, b), "two types", ask);
    refused("a type without a product", line(0, 1000, q8, 0, a) + line(1, q4k, q4k, 4 * a, b), "layer 0", ask);
    refused("a line of words", "zero one two\n", "bad line", ask);
    LayoutAsk odd = ask;
    odd.n_ff = 500;   // not whole blocks of 256
    refused("a width that is not whole blocks", line(0, q4k, q4k, 0, b) + line(1, q4k, q4k, 4 * b, b), "layer 0", odd);
    // an ungated layer has no gate rows
    LayoutAsk plain = ask;
    plain.gated = false, plain.layers = 1;
    const bool ungated = read_experts_layout(text(line(0, q4k, q8, 0, up + down_q8)), plain, s, err);
    check(ungated && s.layers[0].up_at == 0 && s.layers[0].down_at == up, "an ungated layer: up rows first " + err);
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
