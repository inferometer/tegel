// src/oldgpu/pooled_index_host.cpp - pooled_index.hpp's references on the host: double precision in the plainest order,
// and the selection exactly. No CUDA.
#include "oldgpu/pooled_index.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

namespace basalt::oldgpu::index {

float half_value_host(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e == 0 ? std::ldexp(static_cast<double>(m), -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(static_cast<double>(1024 + m), e - 25);
    return static_cast<float>((h & 0x8000) ? -v : v);
}

void raw_rows_reference(const Shape& s, const float* k, const float* k_norm, const float* w_value, const float* w_gate, int rows, double* values, double* gates) {
    std::vector<double> xn(static_cast<size_t>(s.dim));
    for (int r = 0; r < rows; ++r) {
        const float* x = k + static_cast<size_t>(r) * s.dim;
        double ss = 0.0;
        for (int c = 0; c < s.dim; ++c) ss += static_cast<double>(x[c]) * x[c];
        const double rs = 1.0 / std::sqrt(ss / s.dim + static_cast<double>(s.eps));
        for (int c = 0; c < s.dim; ++c) xn[static_cast<size_t>(c)] = x[c] * rs * k_norm[c];
        for (int o = 0; o < s.dim; ++o) {
            double v = 0.0, g = 0.0;
            for (int c = 0; c < s.dim; ++c)
                v += static_cast<double>(w_value[static_cast<size_t>(o) * s.dim + c]) * xn[static_cast<size_t>(c)],
                    g += static_cast<double>(w_gate[static_cast<size_t>(o) * s.dim + c]) * xn[static_cast<size_t>(c)];
            values[static_cast<size_t>(r) * s.dim + o] = v, gates[static_cast<size_t>(r) * s.dim + o] = g;
        }
    }
}

void pool_reference(const Shape& s, const float* values, const float* gates, const float* ape, const float* norm_w, const int32_t group_pos3[3], double* key) {
    double ss = 0.0;
    for (int d = 0; d < s.dim; ++d) {
        double lg[kMostPool], top = -INFINITY, sum = 0.0, acc = 0.0;
        for (int j = 0; j < s.pool; ++j) top = std::max(top, lg[j] = static_cast<double>(gates[static_cast<size_t>(j) * s.dim + d]) + ape[static_cast<size_t>(j) * s.dim + d]);
        for (int j = 0; j < s.pool; ++j) sum += (lg[j] = std::exp(lg[j] - top));
        for (int j = 0; j < s.pool; ++j) acc += lg[j] / sum * values[static_cast<size_t>(j) * s.dim + d];
        key[d] = acc;
        ss += acc * acc;
    }
    const double rs = 1.0 / std::sqrt(ss / s.dim + static_cast<double>(s.eps));
    for (int d = 0; d < s.dim; ++d) key[d] = key[d] * rs * norm_w[d];
    double* p = key + s.dim - s.rot;
    for (int i = 0; i < s.rot / 2; ++i) {
        const int axis = i % 3 == 1 && i < 3 * s.sec_h ? 1 : i % 3 == 2 && i < 3 * s.sec_w ? 2 : 0;
        const float inv = std::pow(s.base, -static_cast<float>(2 * i) / static_cast<float>(s.rot));
        const double theta = static_cast<double>(static_cast<float>(group_pos3[axis]) * inv);
        const double x0 = p[2 * i], x1 = p[2 * i + 1];
        p[2 * i] = x0 * std::cos(theta) - x1 * std::sin(theta);
        p[2 * i + 1] = x0 * std::sin(theta) + x1 * std::cos(theta);
    }
}

double score_reference(const Shape& s, const float* q, const float* w, float w_scale, const uint16_t* key) {
    double total = 0.0;
    for (int h = 0; h < s.heads; ++h) {
        double dot = 0.0;
        for (int i = 0; i < s.dim; ++i) dot += static_cast<double>(q[static_cast<size_t>(h) * s.dim + i]) * half_value_host(key[i]);
        total += static_cast<double>(w[h] * w_scale) * std::max(dot, 0.0);
    }
    return total;
}

void select_reference(const float* scores, int groups, int keep, int pool, int tail0, int tail_n, int32_t* cells) {
    const auto key = [&](int i) {
        uint32_t u;
        std::memcpy(&u, scores + i, 4);
        return u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
    };
    std::vector<int> order(static_cast<size_t>(groups));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return key(a) > key(b); });   // equal keys keep the lower group first
    order.resize(static_cast<size_t>(keep));
    std::sort(order.begin(), order.end());
    for (int i = 0; i < keep; ++i)
        for (int j = 0; j < pool; ++j) cells[i * pool + j] = order[static_cast<size_t>(i)] * pool + j;
    for (int j = 0; j < tail_n; ++j) cells[keep * pool + j] = tail0 + j;
}

}  // namespace basalt::oldgpu::index
