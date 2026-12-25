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
    const basalt::core::LayerCut slow = basalt::core::layer_cut(moe, {160.0, 9.0, 10.0}, {160.0, 9.0, 7.0}, 1, 40);
    check(slow.uploading > slow.computing, 1, "slow links set the pace");
    const basalt::core::LayerCut quick = basalt::core::layer_cut(moe, {160.0, 1.35, 1e9}, {160.0, 1.0, 1e9}, 1, 40);
    check(quick.uploading > quick.computing, 0, "the cards' work sets the pace");
    using basalt::core::chunk_count, basalt::core::longer_chunks_pay;
    check(static_cast<int>(chunk_count(4608, 2048, 512)), 2, "the last chunk takes what is left when it fits");
    check(static_cast<int>(chunk_count(4609, 2048, 512)), 3, "a chunk more when it does not");
    check(static_cast<int>(chunk_count(8192, 4096, 512)), 2, "long chunks");
    const basalt::core::LayerCut links{32, 0.91, 1.75}, work{32, 2.0, 1.0};   // seconds a chunk of 2048 rows
    check(longer_chunks_pay(links, 4608, 2048, 4096, 512), 0, "one chunk for two saves no more than the wait may cost");
    check(longer_chunks_pay(links, 6656, 2048, 4096, 512), 0, "one upload saved is not enough");
    check(longer_chunks_pay(links, 6657, 2048, 4096, 512), 1, "two uploads saved pay");
    check(longer_chunks_pay(links, 8192, 2048, 4096, 512), 1, "a prompt of 8192 tokens saves two");
    check(longer_chunks_pay(work, 16000, 2048, 4096, 512), 0, "work that outweighs the uploads needs a longer prompt");
    check(longer_chunks_pay(work, 20000, 2048, 4096, 512), 1, "which saves enough of them");
    check(longer_chunks_pay(quick, 200000, 2048, 4096, 512), 0, "nothing to save without uploads");
    check(longer_chunks_pay(links, 200000, 2048, 2048, 512), 0, "no longer chunk");
    if (failed == 0) std::printf("layer_cut_test: ok\n");
    return failed == 0 ? 0 : 1;
}
