// src/oldgpu/pack_form.cpp - see pack_form.hpp.
#include "oldgpu/pack_form.hpp"

#include "basalt/backend/types.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "oldgpu/dense.hpp"

#include <algorithm>
#include <cstring>
#include <thread>
#include <vector>

namespace basalt::oldgpu {
namespace {

using backend::QuantFormat;
namespace planes = kernels::nvfp4p;

constexpr int kPlanes = static_cast<int>(QuantFormat::NVFP4_PLANES), kE4m3 = static_cast<int>(QuantFormat::F8_E4M3), kInt8 = static_cast<int>(QuantFormat::I8);

/// The low nibble of byte j is nibble j of v.
uint64_t spread(uint32_t v) {
    uint64_t x = v;
    x = (x | x << 16) & 0x0000FFFF0000FFFFull;
    x = (x | x << 8) & 0x00FF00FF00FF00FFull;
    return (x | x << 4) & 0x0F0F0F0F0F0F0F0Full;
}

void planes_row(const uint8_t* from, int64_t rows, int64_t cols, int64_t r, uint8_t* to) {
    const uint8_t *codes = from + r * cols / 2, *scales = from + planes::scale_offset(rows, cols);
    for (int64_t g = 0; g < cols / 16; ++g) {   // a block is four scales, then for each its 16 codes
        uint8_t* block = to + g / 4 * 36;
        uint32_t v[2];
        std::memcpy(v, codes + 8 * g, 8);
        const uint64_t q = spread(v[0]) | spread(v[1]) << 4;
        block[g % 4] = scales[planes::scale_index(r, g, cols)];
        std::memcpy(block + 4 + 8 * (g % 4), &q, 8);
    }
}

void e4m3_row(const uint8_t* from, int64_t cols, uint8_t* to) {
    for (int64_t c = 0; c < cols; c += 128, to += 132) std::memset(to, 127, 4), std::memcpy(to + 4, from + c, 128);
}

void int8_row(const uint8_t* from, int64_t cols, uint8_t* to) {
    constexpr uint16_t kOne = 0x3C00;   // in FP16
    for (int64_t c = 0; c < cols; c += 32, to += 34) std::memcpy(to, &kOne, 2), std::memcpy(to + 2, from + c, 32);
}

}  // namespace

int block_type(int type) {
    return type == kPlanes ? static_cast<int>(QuantFormat::NVFP4) : type == kE4m3 ? static_cast<int>(QuantFormat::MXFP8) : type == kInt8 ? kQ8 : type;
}

bool has_blocks(int type, int64_t rows, int64_t cols) { return (type != kPlanes || planes::fits(rows, cols)) && matrix_bytes(block_type(type), rows, cols) > 0; }

uint64_t form_bytes(int type, int64_t rows, int64_t cols) {
    return type == kPlanes ? planes::bytes(rows, cols) : type == kE4m3 || type == kInt8 ? static_cast<uint64_t>(rows * cols) : matrix_bytes(type, rows, cols);
}

void to_blocks(int type, const uint8_t* from, int64_t rows, int64_t cols, int64_t first, int64_t n, uint8_t* to) {
    const int64_t row = static_cast<int64_t>(matrix_bytes(block_type(type), 1, cols));
    const auto part = [=](int64_t i, int64_t end) {
        if (block_type(type) == type) std::memcpy(to + i * row, from + (first + i) * row, static_cast<size_t>((end - i) * row));
        else
            for (; i < end; ++i) {
                const int64_t r = first + i;
                if (type == kPlanes) planes_row(from, rows, cols, r, to + i * row);
                else if (type == kE4m3) e4m3_row(from + r * cols, cols, to + i * row);
                else int8_row(from + r * cols, cols, to + i * row);
            }
    };
    const int64_t threads = std::clamp<int64_t>(static_cast<int64_t>(std::thread::hardware_concurrency()) / 2, 1, 8), each = std::max<int64_t>((n + threads - 1) / threads, 64);
    std::vector<std::jthread> others;
    for (int64_t i = each; i < n; i += each) others.emplace_back(part, i, std::min(n, i + each));
    part(0, std::min(n, each));
}

}  // namespace basalt::oldgpu
