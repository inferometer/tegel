// tests/core/copy_crew_test.cpp - every piece arrives whole, round after round, with and without helpers.
#include <cstdio>
#include <vector>

#include "basalt/core/copy_crew.hpp"

int main() {
    using basalt::core::CopyCrew;
    for (int helpers : {0, 1, 3}) {
        CopyCrew crew;
        crew.open(helpers);
        for (int round = 0; round < 200; ++round) {
            const size_t n = static_cast<size_t>(round % 9), bytes = 4096 + static_cast<size_t>(round);
            std::vector<uint8_t> from(n * bytes), to(n * bytes, 0);
            for (size_t i = 0; i < from.size(); ++i) from[i] = static_cast<uint8_t>(i * 31 + static_cast<size_t>(round) + 1);
            std::vector<CopyCrew::Piece> pieces;
            for (size_t i = 0; i < n; ++i) pieces.push_back({to.data() + i * bytes, from.data() + i * bytes, bytes});
            crew.copy(pieces);
            if (to != from) {
                std::printf("copy_crew_test: helpers %d round %d: FAIL\n", helpers, round);
                return 1;
            }
        }
    }
    std::printf("copy_crew_test: ok\n");
}
