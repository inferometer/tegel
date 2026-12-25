// tests/core/layer_cut_test.cpp - the layer a two-card split cuts at, from the cards' memory, speeds and links.
#include "basalt/core/layer_cut.hpp"

#include <cstdio>

namespace {
int failed = 0;
void check(int got, int want, const char* what) {
    if (got == want) return;
    ++failed;
    std::printf("FAIL: %s: %d, expected %d\n", what, got, want);
}
}  // namespace

int main() {
    using basalt::core::CutLayer, basalt::core::CutCard;
    const auto cut = [](const std::vector<CutLayer>& layers, const CutCard& first, const CutCard& second, int least) {
        return basalt::core::layer_cut(layers, first, second, least, static_cast<int>(layers.size())).first;
    };
    const std::vector<CutLayer> moe(40, {1.0, 10.0}), dense(40, {1.0, 0.0});
    check(cut(moe, {160.0}, {160.0}, 1), 20, "unknown speeds, equal rooms");
    check(cut(moe, {160.0, 2.0}, {160.0}, 1), 20, "one unknown speed");
    check(cut(moe, {160.0, 1.0}, {160.0, 1.0}, 1), 20, "equal cards");
    check(cut(moe, {160.0, 1.35}, {160.0, 1.0}, 1), 23, "a faster first card takes more layers");
    check(cut(moe, {160.0, 1.0}, {160.0, 1.35}, 1), 17, "a faster second card takes more layers");
    check(cut(moe, {160.0, 9.0}, {160.0, 1.0}, 1), 25, "the share of the experts ends it");
    check(cut(moe, {160.0, 1.0}, {160.0, 9.0}, 18), 18, "the first card's least layers");
    check(cut(moe, {300.0, 1.0}, {100.0, 1.0}, 1), 28, "the smaller card's share ends it");
    check(cut(moe, {250.0, 3.0}, {250.0, 1.0}, 1), 22, "a model that fits stays on the cards");
    check(cut(moe, {160.0, 9.0, 10.0}, {160.0, 9.0, 7.0}, 1), 21, "the slower link takes fewer layers");
    check(cut(moe, {160.0, 1.35, 1e9}, {160.0, 1.0, 1e9}, 1), 23, "quick links leave it to the speeds");
    check(cut(dense, {100.0, 3.0}, {100.0, 1.0}, 1), 30, "a dense model goes by speed");
    check(cut(dense, {25.0, 3.0}, {100.0, 1.0}, 1), 25, "a dense model goes by speed as far as it fits");
    check(basalt::core::layer_cut(moe, {160.0, 9.0, 10.0}, {160.0, 9.0, 7.0}, 1, 40).uploads, 1, "slow links set the pace");
    check(basalt::core::layer_cut(moe, {160.0, 1.35, 1e9}, {160.0, 1.0, 1e9}, 1, 40).uploads, 0, "the cards' work sets the pace");
    if (failed == 0) std::printf("layer_cut_test: ok\n");
    return failed == 0 ? 0 : 1;
}
