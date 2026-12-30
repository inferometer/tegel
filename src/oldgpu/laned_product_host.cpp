// src/oldgpu/laned_product_host.cpp - laned_product.hpp on the host: the layout, and the product with the card's bits. No CUDA.
#include "oldgpu/laned_product.hpp"

#include <cmath>
#include <cstring>

namespace basalt::oldgpu {
namespace {

constexpr int kF32 = 0, kBf16 = 30, kLanes = 32, kStep = 4;

size_t value_bytes(int type) { return type == kBf16 ? 2 : 4; }

/// Where weight c of output o of head h lies among the lanes, in values.
size_t place(const LanedMatrix& m, int h, int o, int c) {
    const size_t groups = static_cast<size_t>((m.n_out + kLanes - 1) / kLanes), steps = static_cast<size_t>(m.n_in / kStep);
    return ((static_cast<size_t>(h) * groups + static_cast<size_t>(o / kLanes)) * steps + static_cast<size_t>(c / kStep)) * kLanes * kStep +
           static_cast<size_t>(o % kLanes) * kStep + static_cast<size_t>(c % kStep);
}

}  // namespace

uint64_t laned_bytes(int type, int heads, int n_out, int n_in) {
    if ((type != kF32 && type != kBf16) || heads < 1 || n_out < 1 || n_in < 64 || n_in % 64 != 0) return 0;
    return static_cast<uint64_t>(heads) * static_cast<uint64_t>((n_out + kLanes - 1) / kLanes * kLanes) * static_cast<uint64_t>(n_in) * value_bytes(type);
}

bool exact_bf16(const float* v, size_t n) {
    constexpr size_t kPart = 1 << 16;   // a matrix with other values is known after its first part
    for (size_t at = 0; at < n; at += kPart) {
        const size_t end = n - at < kPart ? n : at + kPart;
        uint32_t low = 0;
        for (size_t i = at; i < end; ++i) {
            uint32_t u;
            std::memcpy(&u, v + i, 4);
            low |= u;
        }
        if ((low & 0xffffu) != 0) return false;
    }
    return true;
}

void lay_lanes(int from, const uint8_t* w, const LanedMatrix& m, uint8_t* to) {
    std::memset(to, 0, laned_bytes(m.type, m.heads, m.n_out, m.n_in));
    const size_t in = value_bytes(from), out = value_bytes(m.type), steps = static_cast<size_t>(m.n_in / kStep);
    for (int h = 0; h < m.heads; ++h)
        for (int o = 0; o < m.n_out; ++o) {
            const uint8_t* row = w + (static_cast<size_t>(h) * static_cast<size_t>(m.n_out) + static_cast<size_t>(o)) * static_cast<size_t>(m.n_in) * in;
            uint8_t* lane = to + place(m, h, o, 0) * out;
            for (size_t s = 0; s < steps; ++s, row += kStep * in, lane += kLanes * kStep * out) {
                if (from == m.type) {
                    std::memcpy(lane, row, kStep * out);
                    continue;
                }
                uint32_t bits[kStep];
                uint16_t half[kStep];
                if (from == kF32) std::memcpy(bits, row, sizeof bits);
                else std::memcpy(half, row, sizeof half);
                for (int i = 0; i < kStep; ++i) {
                    if (from == kF32) half[i] = static_cast<uint16_t>(bits[i] >> 16);
                    else bits[i] = static_cast<uint32_t>(half[i]) << 16;
                }
                std::memcpy(lane, m.type == kBf16 ? static_cast<const void*>(half) : bits, kStep * out);
            }
        }
}

void laned_product_host(const LanedMatrix& m, float scale, const float* x, int64_t x_head, int64_t x_row, float* y, int64_t y_head, int64_t y_row, int rows) {
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < m.heads; ++h)
            for (int o = 0; o < m.n_out; ++o) {
                const float* xr = x + r * x_row + h * x_head;
                float acc = 0.0f;
                for (int c = 0; c < m.n_in; ++c) {
                    uint32_t bits = 0;
                    if (m.type == kBf16) {
                        uint16_t half;
                        std::memcpy(&half, m.w + place(m, h, o, c) * 2, 2);
                        bits = static_cast<uint32_t>(half) << 16;
                    } else {
                        std::memcpy(&bits, m.w + place(m, h, o, c) * 4, 4);
                    }
                    float v;
                    std::memcpy(&v, &bits, 4);
                    acc = std::fma(v, xr[c], acc);
                }
                y[r * y_row + h * y_head + o] = acc * scale;
            }
}

}  // namespace basalt::oldgpu
