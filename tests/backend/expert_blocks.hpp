// tests/backend/expert_blocks.hpp - blocks of random bytes in every quantized format, with scales that keep the sums
// finite.
#pragma once

#include "basalt/backend/types.hpp"

#include <cstddef>
#include <cstdint>
#include <iterator>

namespace expert_blocks {

/// The n-th choice of the block's scales: FP16 ones of either sign, zero and subnormal ones included, or byte exponents.
inline void set_scales(basalt::backend::QuantFormat fmt, uint8_t* blk, size_t n) {
    using F = basalt::backend::QuantFormat;
    static constexpr uint16_t kHalf[] = {0x0C00, 0x8C00, 0x3C01, 0xBFFF, 0x0001, 0x83FF, 0x0000, 0x8000, 0x2ABC};
    static constexpr uint8_t kExp[] = {120, 131, 127, 126, 114, 128, 125, 122, 0, 1, 2, 255};
    const uint16_t d = kHalf[n % std::size(kHalf)], m = kHalf[(n / 2 + 3) % std::size(kHalf)];
    const auto half = [blk](int at, uint16_t v) {
        blk[at] = static_cast<uint8_t>(v & 0xFF);
        blk[at + 1] = static_cast<uint8_t>(v >> 8);
    };
    switch (fmt) {
        case F::Q2_K: half(80, d); half(82, m); break;
        case F::Q3_K: half(108, d); break;
        case F::Q6_K: half(208, d); break;
        case F::Q4_1:
        case F::Q5_1:
        case F::Q4_K:
        case F::Q5_K: half(0, d); half(2, m); break;
        case F::IQ1_M:   // a nibble at the top of each of the last four 16-bit words
            for (int i = 0; i < 4; ++i)
                blk[49 + 2 * i] = static_cast<uint8_t>((blk[49 + 2 * i] & 0x0F) | ((d >> (4 * i) & 0xF) << 4));
            break;
        case F::NVFP4: break;   // every byte is a finite scale
        case F::MXFP4: blk[0] = kExp[n % 11]; break;   // 255 would overflow
        case F::MXFP8:
            for (size_t s = 0; s < 4; ++s) blk[s] = kExp[(n + s) % std::size(kExp)];
            break;
        default: half(0, d); break;
    }
}

}  // namespace expert_blocks
