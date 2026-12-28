// tests/oldgpu/cell_copies_test.cpp - a conversation's cells to RAM and back (oldgpu/cell_copies.hpp): every byte lands where it
// belongs, and none beside it, for pieces of any size on every card and for cells that lie in RAM.
#include "oldgpu/cell_copies.hpp"

#include "basalt/core/on_device.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using basalt::model::CellPiece;

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::puts("no card"), 77;
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) ++failures, std::printf("FAIL %s\n", what);
    };
    std::mt19937 rng(7);
    const size_t gap = 64, whole = basalt::oldgpu::CellCopies::kPieceBytes;
    const size_t sizes[] = {1, 0, whole, whole + 3, 5 * whole + 4097, 40000, 17 * whole, 63};
    size_t total = 0;
    for (const size_t n : sizes) total += n + gap;
    std::vector<std::vector<uint8_t>> from, back;   // by card, then the one in RAM
    std::vector<uint8_t*> card;
    std::vector<CellPiece> pieces;
    for (int d = 0; d <= cards; ++d) {
        from.emplace_back(total), back.emplace_back(total, uint8_t{0xee});
        for (uint8_t& b : from.back()) b = static_cast<uint8_t>(rng());
    }
    for (int d = 0; d <= cards; ++d) {
        void* p = nullptr;
        if (d < cards) {
            const basalt::core::OnDevice on(d);
            if (cudaMalloc(&p, total) != cudaSuccess || cudaMemcpy(p, from[d].data(), total, cudaMemcpyHostToDevice) != cudaSuccess)
                return std::puts("no memory on the card"), 77;
        } else {
            p = std::malloc(total);
            std::memcpy(p, from[d].data(), total);
        }
        card.push_back(static_cast<uint8_t*>(p));
        size_t at = 0;
        for (const size_t n : sizes) pieces.push_back({d < cards ? d : -1, card[d] + at, back[d].data() + at, n}), at += n + gap;
    }
    basalt::oldgpu::CellCopies copies;
    for (int turn = 0; turn < 2; ++turn) {   // the second time with the page-locked pieces that are there
        for (auto& b : back) std::fill(b.begin(), b.end(), uint8_t{0xee});
        check(copies.run(pieces, true), "the copy to RAM");
        for (int d = 0; d <= cards; ++d) {
            size_t at = 0;
            bool same = true, beside = true;
            for (const size_t n : sizes) {
                same = same && std::memcmp(back[d].data() + at, from[d].data() + at, n) == 0;
                for (size_t i = 0; i < gap; ++i) beside = beside && back[d][at + n + i] == 0xee;
                at += n + gap;
            }
            check(same, "the bytes in RAM");
            check(beside, "nothing beside them");
        }
    }
    for (int d = 0; d <= cards; ++d)   // other bytes back to the card
        for (uint8_t& b : back[d]) b = static_cast<uint8_t>(b ^ 0x5a);
    check(copies.run(pieces, false), "the copy back");
    for (int d = 0; d <= cards; ++d) {
        std::vector<uint8_t> now(total);
        if (d < cards) {
            const basalt::core::OnDevice on(d);
            check(cudaMemcpy(now.data(), card[d], total, cudaMemcpyDeviceToHost) == cudaSuccess, "reading the card");
        } else {
            std::memcpy(now.data(), card[d], total);
        }
        size_t at = 0;
        bool same = true, beside = true;
        for (const size_t n : sizes) {
            same = same && std::memcmp(now.data() + at, back[d].data() + at, n) == 0;
            beside = beside && std::memcmp(now.data() + at + n, from[d].data() + at + n, gap) == 0;
            at += n + gap;
        }
        check(same, "the bytes on the card");
        check(beside, "nothing beside them on the card");
        if (d < cards) (void) cudaFree(card[d]);
        else std::free(card[d]);
    }
    check(copies.run({}, true), "nothing to copy");
    std::printf("cell_copies_test: %d card(s), %d failure(s)\n", cards, failures);
    return failures != 0;
}
