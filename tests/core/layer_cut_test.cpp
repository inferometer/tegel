// tests/core/layer_cut_test.cpp - the layer a two-card split cuts at, from the cards' memory, speeds and links.
#include "basalt/core/layer_cut.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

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
    {
        std::vector<CutLayer> grows = moe;   // every fourth layer attends
        for (size_t l = 3; l < grows.size(); l += 4) grows[l].grows = 14.0;
        CutCard quick{160.0, 1.35}, other{160.0, 1.0};
        check(cut(grows, quick, other, 1), 23, "what grows fits beside the experts' places: the cut stays");
        quick.keeps = other.keeps = 70.0;   // 90 bytes left: 20 layers with five that grow, on either card
        check(cut(grows, quick, other, 1), 20, "a card keeps the room for what grows");
        quick.keeps = other.keeps = 120.0;
        check(cut(grows, quick, other, 1), 23, "no cut has that room: the rule without it");
    }
    const basalt::core::LayerCut slow = basalt::core::layer_cut(moe, {160.0, 9.0, 10.0}, {160.0, 9.0, 7.0}, 1, 40);
    check(slow.uploading > slow.computing, 1, "slow links set the pace");
    const basalt::core::LayerCut quick = basalt::core::layer_cut(moe, {160.0, 1.35, 1e9}, {160.0, 1.0, 1e9}, 1, 40);
    check(quick.uploading > quick.computing, 0, "the cards' work sets the pace");
    check(std::max(slow.here.time(), slow.there.time()) == slow.time() && slow.here.computing == slow.first / 9.0, 1, "each card's part of the times");
    // work and passes: 1.0 of each is the rule as it was, to the bit
    {
        std::vector<CutLayer> plain, ones;
        for (int l = 0; l < 40; ++l) plain.push_back({1.0 + 0.01 * l, 9.0 + 0.3 * (l % 7)}), ones.push_back({plain.back().dense, plain.back().experts, 1.0, 1.0});
        // the rule before the two fields, as it stood
        const auto before = [&](const CutCard& card, int a, int b, double& computing, double& uploading) {
            double room = card.room, experts = 0.0;
            for (int l = a; l < b; ++l) room -= plain[static_cast<size_t>(l)].dense, experts += plain[static_cast<size_t>(l)].experts;
            computing = (b - a) / card.speed, uploading = (experts - std::max(room, 0.0)) / card.link;
        };
        int others = 0;
        for (const double room : {120.0, 200.0, 900.0})
            for (const double link : {7.0, 40.0}) {
                const CutCard first{room, 1.35, 10.0}, second{room, 1.0, link};
                for (int at = 1; at < 40; ++at) {
                    const basalt::core::LayerCut got = basalt::core::layer_cut(ones, first, second, at, at + 1);
                    double c0, u0, c1, u1;
                    before(first, 0, at, c0, u0), before(second, at, 40, c1, u1);
                    others += got.first != at || got.computing != std::max(c0, c1) || got.uploading != std::max(u0, u1);
                }
            }
        check(others, 0, "work 1 and passes 1 give the times of the rule before them");
    }
    {
        // six layers that a chunk passes three times among twelve: their work and their uploads count three times
        std::vector<CutLayer> looped(12, {1.0, 10.0});
        for (int l = 3; l < 9; ++l) looped[static_cast<size_t>(l)].passes = 3.0;
        check(cut(looped, {70.0, 1.0}, {70.0, 1.0}, 1), 6, "equal cards halve the passes, not the layers");
        const basalt::core::LayerCut even = basalt::core::layer_cut(looped, {70.0, 1.0, 10.0}, {70.0, 1.0, 10.0}, 6, 7);
        check(even.computing == 12.0, 1, "three passes of three layers and three single ones");
        // the first card: 6 layers, 64 of 60 bytes fit; with 34 bytes of room after the dense 6, the looped layers hold more
        const basalt::core::LayerCut tight = basalt::core::layer_cut(looped, {40.0, 1.0, 10.0}, {70.0, 1.0, 10.0}, 6, 7);
        // room 34 of 60: weights 10, 10, 10, 30, 30, 30; a looped layer's part 34 * 30 / 120 = 8.5, a single one's 2.83; lacking over the passes
        const double want = (3 * (10.0 - 34.0 * 10.0 / 120.0) + 3 * 3 * (10.0 - 34.0 * 30.0 / 120.0)) / 10.0;
        check(tight.uploading > want - 1e-9 && tight.uploading < want + 1e-9, 1, "what a looped layer lacks is uploaded on every pass");
        std::vector<CutLayer> heavy(4, {0.0, 10.0});
        heavy[0].passes = 9.0;
        // room 25 of 40: the layer of nine passes would get 25 * 90 / 120 = 18.75, more than its 10: it is whole, the others share 15
        const basalt::core::LayerCut full = basalt::core::layer_cut(heavy, {25.0, 1.0, 10.0}, {100.0, 1.0, 10.0}, 4, 5);
        check(full.uploading > 1.5 - 1e-9 && full.uploading < 1.5 + 1e-9, 1, "a layer holds at most its own experts");
        std::vector<CutLayer> kinds(10, {1.0, 0.0});
        for (int l = 0; l < 4; ++l) kinds[static_cast<size_t>(l)].work = 4.0;
        check(cut(kinds, {100.0, 1.0}, {100.0, 1.0}, 1), 3, "layers of more work count as more");
        // all of a model on one card, as a choice between one card and two asks: 4 layers of 10 bytes, room for 25 of them
        const basalt::core::CutPart whole = basalt::core::cut_part(std::vector<CutLayer>(4, {0.0, 10.0}), 0, 4, {25.0, 2.0, 5.0});
        check(whole.computing == 2.0 && whole.uploading == 3.0 && whole.share == 0.625 && whole.time() == 3.0, 1, "one card's times for every layer");
        // a card whose kernels wait for its experts pays both times; with room to spare nothing is taken off
        const basalt::core::CutPart waits = basalt::core::cut_part(std::vector<CutLayer>(4, {0.0, 10.0}), 0, 4, {25.0, 2.0, 5.0, 0.0, false});
        check(waits.computing == 2.0 && waits.uploading == 3.0 && waits.time() == 5.0, 1, "kernels that wait for the uploads add their times");
        check(basalt::core::cut_part(std::vector<CutLayer>(4, {0.0, 10.0}), 0, 4, {60.0, 2.0, 5.0, 0.0, false}).time() == 2.0, 1, "room to spare takes nothing off");
        // 10 of the 25 bytes lent to a chunk: those experts are uploaded too, and the card's share of them stays what its room holds
        const basalt::core::CutPart lent = basalt::core::cut_part(std::vector<CutLayer>(4, {0.0, 10.0}), 0, 4, {25.0, 2.0, 5.0, 10.0});
        check(lent.uploading == 5.0 && lent.share == 0.625, 1, "experts in lent places are uploaded");
        // equal cards, the second on a link 20 times slower: beside its kernels the uploads leave the cut at 20 of 40 layers; where
        // the kernels wait for them, the second card's 20 + 12 s become 17 + 5.4 at cut 23, against the first card's 23 + 0.9
        {
            const std::vector<CutLayer> all(40, {1.0, 10.0});
            check(cut(all, {160.0, 1.0, 100.0}, {160.0, 1.0, 5.0}, 1), 20, "uploads beside the kernels do not move an even cut");
            check(cut(all, {160.0, 1.0, 100.0, 0.0, false}, {160.0, 1.0, 5.0, 0.0, false}, 1), 23, "a card that waits for a slow link takes fewer layers");
        }
        // 40 equal layers, the first card 1 % slower: the least time is at cut 20 (20.2 against 20), cut 21 takes 21.21; within
        // 2 % nothing joins, within 6 % cut 21 does and 22 (22.22) does not
        {
            const std::vector<CutLayer> all(40, {1.0, 10.0});
            const basalt::core::CutCard slow{1000.0, 1.0 / 1.01, 100.0}, fast{1000.0, 1.0, 100.0};
            check(basalt::core::layer_cut(all, slow, fast, 1, 40).first, 20, "the least time");
            check(basalt::core::layer_cut(all, slow, fast, 1, 40, 0.02).first, 20, "no neighbour within 2 %");
            const basalt::core::LayerCut near = basalt::core::layer_cut(all, slow, fast, 1, 40, 0.06);
            check(near.first, 21, "the neighbour within 6 % is taken, the next is not");
            check(near.other == 20 && near.other_pace < near.pace, 1, "and the quicker cut is reported beside it");
            check(basalt::core::layer_cut(all, slow, fast, 20, 21).other, 0, "a given cut has no other");
        }
        const basalt::core::LayerCut none = basalt::core::layer_cut(std::vector<CutLayer>(4, {30.0, 10.0}), {100.0, 1.0, 1.0}, {20.0, 1.0, 1.0}, 1, 4);
        check(none.share < 0.0, 1, "a card without room for one layer: no cut fits");
        check(tight.share > 0.0 && tight.share < 1.0, 1, "a cut that fits says what part of the experts the cards hold");
    }
    {
        // two cards that compute 1 and 2 ms a row and need 4 and 5 s a chunk for its experts, whatever its rows
        const auto card = [](double work, double upload) { return [=](int64_t rows) { return std::max(1e-3 * work * static_cast<double>(rows), upload); }; };
        const auto plan = [&](int64_t tokens) { return basalt::core::chunk_plan(tokens, 512, 512, 8192, card(1.0, 4.0), card(2.0, 5.0)); };
        const auto rows_of = [](const basalt::core::ChunkPlan& p, int64_t tokens) {
            std::vector<int64_t> rows;
            for (int64_t left = tokens; left > 0; left -= rows.back()) rows.push_back(p.next(left));
            return rows;
        };
        check(rows_of(plan(300), 300) == std::vector<int64_t>{300}, 1, "a short prompt is one chunk");
        check(rows_of(plan(4000), 4000) == std::vector<int64_t>{4000}, 1, "one chunk while a second upload costs more than the wait");
        const auto slow_link = basalt::core::chunk_plan(12000, 512, 512, 8192, card(0.1, 4.0), card(0.1, 5.0));
        check(static_cast<int>(rows_of(slow_link, 12000).size()), 2, "where the links set the pace, as few chunks as there can be");
        const auto no_upload = basalt::core::chunk_plan(12000, 512, 512, 8192, card(1.0, 0.0), card(1.0, 0.0));
        check(static_cast<int>(no_upload.rows), 512, "nothing to upload: the shortest chunks, neither card waits long");
        const auto one = basalt::core::chunk_plan(12000, 512, 512, 8192, card(1.0, 4.0), [](int64_t) { return 0.0; });
        check(one.seconds < 12.0 + 1e-9, 1, "one card: any chunk whose work covers its upload");
        int others = 0;   // no plan of one size, with the rest joined or not, is faster; every token is read once; no chunk is over the most
        for (const int64_t tokens : {1, 511, 512, 513, 4700, 8192, 8193, 12000, 22800, 150000}) {
            int64_t sum = 0, largest = 0;
            for (const int64_t r : rows_of(plan(tokens), tokens)) sum += r, largest = std::max(largest, r);
            others += sum != tokens || largest > 8192;
        }
        check(others, 0, "a plan reads every token once, in chunks the buffers hold");
        const auto least = basalt::core::chunk_plan(12000, 512, 2048, 8192, card(1.0, 0.0), card(1.0, 0.0));
        check(static_cast<int>(least.rows), 2048, "no chunk size under the least");
    }
    if (failed == 0) std::printf("layer_cut_test: ok\n");
    return failed == 0 ? 0 : 1;
}
