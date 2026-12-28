// src/models/hy4flash/oldgpu/kernels_parity.cpp - the kernels only Hy4-flash has on old cards (kernels.hpp). On the host:
// the Engram table's rows of each type against values built from the formats' definitions, and the row norm. On every
// visible card: the Engram step, the output gate and the FP32 products against references in double precision, and a
// row's bits independent of the rows beside it. Exit 77 without a card when the host part passed.
#include "models/hy4flash/oldgpu/kernels.hpp"
#include "parity_card.hpp"

using namespace basalt::models::hy4flash::oldgpu;
using namespace parity;
namespace {

void host_part() {
    constexpr int n = 96;
    std::mt19937 rng(3);
    float got[n];
    // E4M3: every code by its fields
    for (int type : {43, 44}) {
        uint8_t row[n];
        double want[n];
        for (int i = 0; i < n; ++i) {
            row[i] = static_cast<uint8_t>((i * 37 + 11) & 0xff);
            if ((row[i] & 0x7f) == 0x7f) row[i] = 0x35;
            const int e = (row[i] >> 3) & 15, m = row[i] & 7;
            want[i] = (e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp(static_cast<double>(m), -9)) * ((row[i] & 0x80) ? -1.0 : 1.0);
        }
        check(engram_row_bytes(type, n) == 96 && engram_row_values(type, row, n, got) && worst(got, want, n, 0.0) == 0.0, "E4M3 rows (type " + std::to_string(type) + ") decode by their fields");
    }
    {   // BF16: the upper half of a float
        uint8_t row[2 * n];
        double want[n];
        const std::vector<float> v = bell(n, 0.3f, rng);
        for (int i = 0; i < n; ++i) {
            uint32_t u;
            std::memcpy(&u, &v[i], 4);
            u &= 0xffff0000u;
            float f;
            std::memcpy(&f, &u, 4);
            want[i] = f, row[2 * i] = static_cast<uint8_t>(u >> 16), row[2 * i + 1] = static_cast<uint8_t>(u >> 24);
        }
        check(engram_row_bytes(30, n) == 192 && engram_row_values(30, row, n, got) && worst(got, want, n, 0.0) == 0.0, "BF16 rows decode");
    }
    {   // IQ4_NL: an FP16 step and 32 nibbles a block, the low nibbles first, through llama.cpp's table of 16 levels
        static const int8_t levels[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        uint8_t row[54];
        double want[n];
        for (int b = 0; b < 3; ++b) {
            const uint16_t d = static_cast<uint16_t>(0x2c00 + 0x155 * b);   // 2^-4 (1 + m / 1024)
            std::memcpy(row + 18 * b, &d, 2);
            const double step = std::ldexp(1.0 + (d & 1023) / 1024.0, ((d >> 10) & 31) - 15);
            for (int i = 0; i < 16; ++i) {
                const int lo = (i * 5 + b) & 15, hi = (i * 3 + 7 * b + 1) & 15;
                row[18 * b + 2 + i] = static_cast<uint8_t>(lo | (hi << 4));
                want[32 * b + i] = step * levels[lo], want[32 * b + 16 + i] = step * levels[hi];
            }
        }
        check(engram_row_bytes(20, n) == 54 && engram_row_values(20, row, n, got) && worst(got, want, n, 0.0) < 1e-7, "IQ4_NL rows decode by llama.cpp's levels");
    }
    check(engram_row_bytes(12, n) == 0 && engram_row_bytes(20, 100) == 0 && !engram_row_values(12, nullptr, n, got), "other row types are refused");
    const std::vector<float> v = bell(n, 0.2f, rng), w = bell(n, 1.0f, rng);
    double ss = 0.0, want[n];
    for (int i = 0; i < n; ++i) ss += static_cast<double>(v[i]) * v[i];
    for (int i = 0; i < n; ++i) want[i] = v[i] / std::sqrt(ss / n + 1.1920929e-07) * w[i];
    engram_norm_row(v.data(), w.data(), 1.0f, n, got);
    check(worst(got, want, n, 1e-3) < 1e-5, "a table row's norm");
    engram_norm_row(v.data(), w.data(), 0.0f, n, got);
    bool zero = true;
    for (int i = 0; i < n; ++i) zero = zero && got[i] == 0.0f;
    check(zero, "a row without an n-gram is all zero");
}

void card_part() {
    std::mt19937 rng(11);
    for (const int rows : {1, 7, 70}) {
        const int n = 3072;
        const std::string name = std::to_string(rows) + " rows";
        const size_t N = static_cast<size_t>(n);
        const std::vector<float> kv = bell(static_cast<size_t>(rows) * 5 * N, 0.8f, rng), kv_b = bell(5 * N, 0.1f, rng), gate_w = bell(4 * N, 1.5f, rng),
                                 pre = bell(N, 1.0f, rng), hs = bell(4 * N, 0.2f, rng), x = bell(static_cast<size_t>(rows) * 4 * N, 1.3f, rng);
        std::vector<float> valid(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r) valid[static_cast<size_t>(r)] = r % 5 == 3 ? 0.0f : 1.0f;
        Dev<float> d_kv(kv), d_b(kv_b), d_g(gate_w), d_p(pre), d_h(hs), d_valid(valid), d_x(x);
        engram_apply(d_kv.p, d_b.p, d_g.p, d_p.p, d_h.p, d_valid.p, rows, n, 1.1920929e-07f, d_x.p, nullptr);
        cu(cudaDeviceSynchronize(), "engram_apply");
        const std::vector<float> got = d_x.get();
        std::vector<double> want(got.size());
        engram_apply_reference(kv.data(), kv_b.data(), gate_w.data(), pre.data(), hs.data(), valid.data(), rows, n, 1.1920929e-07f, x.data(), want.data());
        const double w = worst(got.data(), want.data(), got.size(), 1e-2);
        check(w < 1e-4, "the Engram step, " + name + ": worst relative " + std::to_string(w));
        int moved = 0, differ = 0;
        for (int r = 3; r < rows; r += 5) moved += std::memcmp(got.data() + static_cast<size_t>(r) * 4 * N, x.data() + static_cast<size_t>(r) * 4 * N, 4 * N * 4) != 0;
        check(moved == 0, "the Engram step, " + name + ": a row without an n-gram keeps its bits");
        for (int r = 0; r < rows; r += std::max(1, rows / 4)) {
            Dev<float> one(std::vector<float>(x.begin() + static_cast<long>(static_cast<size_t>(r) * 4 * N), x.begin() + static_cast<long>(static_cast<size_t>(r + 1) * 4 * N)));
            engram_apply(d_kv.p + static_cast<size_t>(r) * 5 * N, d_b.p, d_g.p, d_p.p, d_h.p, d_valid.p + r, 1, n, 1.1920929e-07f, one.p, nullptr);
            const std::vector<float> o = one.get();
            differ += std::memcmp(o.data(), got.data() + static_cast<size_t>(r) * 4 * N, 4 * N * 4) != 0;
        }
        check(differ == 0, "the Engram step, " + name + ": a row alone has the bits it has among others");

        // the FP32 products: the router's shape and the indexer's head weights
        for (const auto& [n_out, scale] : {std::pair<int, float>{512, 1.0f}, {16, 0.0220970869f}}) {
            const std::vector<float> wm = bell(static_cast<size_t>(n_out) * N, 0.05f, rng), xr = bell(static_cast<size_t>(rows) * N, 1.0f, rng);
            const int64_t ld = n_out + 3;
            Dev<float> d_w(wm), d_xr(xr), d_y(static_cast<size_t>(rows) * ld), d_one(static_cast<size_t>(n_out));
            f32_rows(d_w.p, n_out, n, scale, d_xr.p, rows, d_y.p, ld, nullptr);
            cu(cudaDeviceSynchronize(), "f32_rows");
            const std::vector<float> y = d_y.get();
            double worst_y = 0.0;
            int beside = 0, alone = 0;
            for (int r = 0; r < rows; ++r) {
                for (int o = 0; o < n_out; ++o) {
                    double acc = 0.0;
                    for (size_t c = 0; c < N; ++c) acc += static_cast<double>(wm[static_cast<size_t>(o) * N + c]) * xr[static_cast<size_t>(r) * N + c];
                    acc *= scale;
                    worst_y = std::max(worst_y, std::abs(y[static_cast<size_t>(r) * ld + o] - acc) / (std::abs(acc) + 1e-2));
                }
                for (int o = n_out; o < ld; ++o) beside += y[static_cast<size_t>(r) * ld + o] != 0.0f;
            }
            for (int r = 0; r < rows; r += std::max(1, rows / 3)) {
                f32_rows(d_w.p, n_out, n, scale, d_xr.p + static_cast<size_t>(r) * N, 1, d_one.p, 0, nullptr);
                const std::vector<float> o = d_one.get();
                alone += std::memcmp(o.data(), y.data() + static_cast<size_t>(r) * ld, static_cast<size_t>(n_out) * 4) != 0;
            }
            check(worst_y < 1e-4, "FP32 products " + std::to_string(n_out) + " x 3072, " + name + ": worst relative " + std::to_string(worst_y));
            check(beside == 0 && alone == 0, "FP32 products " + std::to_string(n_out) + " x 3072, " + name + ": nothing written beside the outputs, a row alone has its bits");
        }
    }
    // the gate
    const std::vector<float> g = bell(100003, 4.0f, rng), x = bell(100003, 1.0f, rng);
    Dev<float> d_g(g), d_x(x);
    gate_sigmoid(d_g.p, d_x.p, 100003, nullptr);
    cu(cudaDeviceSynchronize(), "gate_sigmoid");
    const std::vector<float> got = d_x.get();
    double w = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double want = x[i] / (1.0 + std::exp(-static_cast<double>(g[i])));
        w = std::max(w, std::abs(got[i] - want) / (std::abs(want) + 1e-6));
    }
    check(w < 1e-5, "the output gate: worst relative " + std::to_string(w));
}

}  // namespace

int main() {
    host_part();
    std::printf("host part: %s\n", failures ? "FAILED" : "passed");
    return on_cards(card_part);
}
