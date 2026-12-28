// src/oldgpu/heads_product_host.cpp - heads_product.hpp's reference on the host. No CUDA.
#include "oldgpu/heads_product.hpp"

#include <cmath>
#include <cstring>

namespace basalt::oldgpu {
namespace {

double weight(int type, const uint8_t* row, int c) {
    if (type == 0) {
        float v;
        std::memcpy(&v, row + 4 * static_cast<size_t>(c), 4);
        return v;
    }
    if (type == 30) {
        const uint32_t u = static_cast<uint32_t>(row[2 * c] | (row[2 * c + 1] << 8)) << 16;
        float v;
        std::memcpy(&v, &u, 4);
        return v;
    }
    const uint8_t* b = row + static_cast<size_t>(c / 32) * 34;
    const int h = b[0] | (b[1] << 8), e = (h >> 10) & 31, m = h & 1023;
    const double d = e == 0 ? std::ldexp(static_cast<double>(m), -24) : std::ldexp(static_cast<double>(1024 + m), e - 25);
    return ((h & 0x8000) ? -d : d) * static_cast<double>(static_cast<int8_t>(b[2 + c % 32]));
}

}  // namespace

void heads_product_reference(const HeadsMatrix& m, const float* x, int64_t x_head, int64_t x_row, double* y, int64_t y_head, int64_t y_row, int rows) {
    const size_t row_bytes = heads_matrix_bytes(m.type, 1, 1, m.n_in);
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < m.heads; ++h)
            for (int o = 0; o < m.n_out; ++o) {
                const uint8_t* row = m.w + (static_cast<size_t>(h) * m.n_out + o) * row_bytes;
                double acc = 0.0;
                for (int c = 0; c < m.n_in; ++c) acc += weight(m.type, row, c) * static_cast<double>(x[r * x_row + h * x_head + c]);
                y[r * y_row + h * y_head + o] = acc;
            }
}

}  // namespace basalt::oldgpu
