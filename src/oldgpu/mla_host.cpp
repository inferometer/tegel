// src/oldgpu/mla_host.cpp - mla.hpp's references on the host, in double precision and the plainest order: what the parity
// test holds the kernels against. No CUDA.
#include "oldgpu/mla.hpp"
#include "oldgpu/mla_math.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace basalt::oldgpu::mla {
namespace {

float half_value(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e == 0 ? std::ldexp(static_cast<double>(m), -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(static_cast<double>(1024 + m), e - 25);
    return static_cast<float>((h & 0x8000) ? -v : v);
}
uint16_t u16_at(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }

}  // namespace

uint8_t e4m3_encode_host(float v) { return e4m3_code(v); }
float e4m3_decode_host(uint8_t code) { return e4m3_value(code); }

float row_value_host(const uint8_t* row, Row format, int rank, int rot, int e) {
    (void) rot;
    if (format == Row::fp16) return half_value(u16_at(row + 2 * e));
    if (e >= rank) return bf16_value(u16_at(row + rank + (rank / 128) * 4 + 2 * (e - rank)));
    float scale;
    std::memcpy(&scale, row + rank + (e / 128) * 4, 4);
    return e4m3_value(row[e]) * scale;
}

void row_reference(const Shape& s, const float* kv, const float* norm_w, const int32_t pos3[3], double* row) {
    double ss = 0.0;
    for (int c = 0; c < s.rank; ++c) ss += static_cast<double>(kv[c]) * kv[c];
    const double rs = 1.0 / std::sqrt(ss / s.rank + static_cast<double>(s.eps));
    for (int c = 0; c < s.rank; ++c) row[c] = kv[c] * rs * norm_w[c];
    for (int i = 0; i < s.rot / 2; ++i) {
        const int axis = i % 3 == 1 && i < 3 * s.sec_h ? 1 : i % 3 == 2 && i < 3 * s.sec_w ? 2 : 0;
        // the kernels' angle is a float product of a float frequency
        const float inv = std::pow(s.base, -static_cast<float>(2 * i) / static_cast<float>(s.rot));
        const double theta = static_cast<double>(static_cast<float>(pos3[axis]) * inv);
        const double x0 = kv[s.rank + 2 * i], x1 = kv[s.rank + 2 * i + 1];
        row[s.rank + 2 * i] = x0 * std::cos(theta) - x1 * std::sin(theta);
        row[s.rank + 2 * i + 1] = x0 * std::sin(theta) + x1 * std::cos(theta);
    }
}

void attend_reference(const Shape& s, const uint8_t* cache_rows, Row format, int ring, const float* q, const int32_t* first, const int32_t* count, const int32_t* list,
                      int stride, const float* sinks, int rows, double* out) {
    const int W = s.rank + s.rot;
    const size_t rb = row_bytes(format, s.rank, s.rot);
    std::vector<double> cell(static_cast<size_t>(W)), score;
    std::vector<std::vector<double>> held;
    for (int r = 0; r < rows; ++r) {
        const int n = count[r];
        held.assign(static_cast<size_t>(n), {});
        for (int j = 0; j < n; ++j) {
            const int c = first[r] < 0 ? list[static_cast<size_t>(r) * stride + j] : ring > 0 ? (first[r] + j) % ring : first[r] + j;
            held[static_cast<size_t>(j)].resize(static_cast<size_t>(W));
            for (int e = 0; e < W; ++e) held[static_cast<size_t>(j)][static_cast<size_t>(e)] = row_value_host(cache_rows + static_cast<size_t>(c) * rb, format, s.rank, s.rot, e);
        }
        for (int h = 0; h < s.heads; ++h) {
            const float* qh = q + (static_cast<size_t>(r) * s.heads + h) * W;
            score.assign(static_cast<size_t>(n), 0.0);
            double top = sinks[h];
            for (int j = 0; j < n; ++j) {
                double d = 0.0;
                for (int e = 0; e < W; ++e) d += static_cast<double>(qh[e]) * held[static_cast<size_t>(j)][static_cast<size_t>(e)];
                score[static_cast<size_t>(j)] = d * static_cast<double>(s.scale);
                top = std::max(top, score[static_cast<size_t>(j)]);
            }
            double sum = std::exp(static_cast<double>(sinks[h]) - top);
            for (int j = 0; j < n; ++j) sum += (score[static_cast<size_t>(j)] = std::exp(score[static_cast<size_t>(j)] - top));
            double* o = out + (static_cast<size_t>(r) * s.heads + h) * s.rank;
            for (int c = 0; c < s.rank; ++c) {
                double v = 0.0;
                for (int j = 0; j < n; ++j) v += score[static_cast<size_t>(j)] * held[static_cast<size_t>(j)][static_cast<size_t>(c)];
                o[c] = v / sum;
            }
        }
    }
}

}  // namespace basalt::oldgpu::mla
