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
    // a model whose pack reader has parsed the section adds its layers one by one: the same places, the same refusals
    ExpertShape own;
    own.n_in = 2048, own.n_ff = 512, own.n_expert = 4, own.n_used = 2, own.gated = true;
    const bool added = add_expert_layer(own, 7, q4k, q8, 0, a, err) && add_expert_layer(own, 8, q4k, q4k, 4 * a, b, err);
    check(added && own.layers.size() == 2, "two layers added " + err);
    check(added && read_experts_layout(text(line(0, q4k, q8, 0, a) + line(1, q4k, q4k, 4 * a, b)), ask, s, err) && s.layers.size() == 2, "the same layers read from a layout");
    for (size_t i = 0; added && i < 2; ++i) {
        const ExpertLayer &x = own.layers[i], &y = s.layers[i];
        check(x.up_type == y.up_type && x.down_type == y.down_type && x.file_at == y.file_at && x.bytes == y.bytes && x.up_at == y.up_at && x.down_at == y.down_at && x.tail == y.tail,
              "an added layer is the read one, " + std::to_string(i));
    }
    // rows of 704 values (Gemma 4's experts) are whole blocks of a 32-value type and take its tail for the tile loads
    ExpertShape g4;
    g4.n_in = 2816, g4.n_ff = 704, g4.gated = true;
    const int iq2 = static_cast<int>(QuantFormat::IQ2_XXS), nl = static_cast<int>(QuantFormat::IQ4_NL);
    const uint64_t g4_up = 704ull * (2816 / 256) * 66, g4_down = 2816ull * (704 / 32) * 18;
    check(add_expert_layer(g4, 0, iq2, nl, 0, 2 * g4_up + g4_down, err) && g4.layers[0].bytes == 2137344 && g4.layers[0].down_at == 2 * g4_up && g4.layers[0].tail == 2 * 18,
          "a Gemma 4 UD-IQ2_XXS expert: 2,137,344 bytes, down rows after gate and up, a tail of two blocks " + err);
    const auto not_added = [&](const std::string& what, int gu, int dt, uint64_t by, const std::string& word, ExpertShape shape) {
        std::string e;
        const size_t before = shape.layers.size();
        const bool ok = !add_expert_layer(shape, 3, gu, dt, 0, by, e) && e.find(word) != std::string::npos && e.find("layer 3's") == 0 && shape.layers.size() == before;
        check(ok, what + " is not added: " + e);
    };
    not_added("a blob of other bytes", q4k, q8, a + 1, "their matrices take", own);
    not_added("a type without a product", 1000, q8, a, "not supported", own);
    ExpertShape narrow = own;
    narrow.n_ff = 500, narrow.layers.clear();
    not_added("rows that are not whole blocks", q4k, q4k, b, "not whole blocks", narrow);
    not_added("an expert without widths", q4k, q8, a, "widths", ExpertShape{});
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
