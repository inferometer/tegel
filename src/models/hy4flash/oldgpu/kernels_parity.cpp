// src/models/hy4flash/oldgpu/kernels_parity.cpp - the kernels only Hy4-flash has on old cards (kernels.hpp). On the host:
// the norm of an Engram table's row (the rows' decoding is tests/oldgpu/token_rows_test.cpp). On every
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
        double w = 0.0;   // a stream's values are sums: the error over a row's size
        for (int r = 0; r < rows; ++r) w = std::max(w, worst(got.data() + static_cast<size_t>(r) * 4 * N, want.data() + static_cast<size_t>(r) * 4 * N, 4 * N, size_of(want.data() + static_cast<size_t>(r) * 4 * N, 4 * N)));
        check(w < 2e-5, "the Engram step, " + name + ": worst error over a row's size " + std::to_string(w * 1e6) + "e-6");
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
            std::vector<double> want_y(static_cast<size_t>(n_out));
            for (int r = 0; r < rows; ++r) {
                for (int o = 0; o < n_out; ++o) {
                    double acc = 0.0;
                    for (size_t c = 0; c < N; ++c) acc += static_cast<double>(wm[static_cast<size_t>(o) * N + c]) * xr[static_cast<size_t>(r) * N + c];
                    want_y[static_cast<size_t>(o)] = acc * scale;
                }
                worst_y = std::max(worst_y, worst(y.data() + static_cast<size_t>(r) * ld, want_y.data(), static_cast<size_t>(n_out), size_of(want_y.data(), static_cast<size_t>(n_out))));
                for (int o = n_out; o < ld; ++o) beside += y[static_cast<size_t>(r) * ld + o] != 0.0f;
            }
            for (int r = 0; r < rows; r += std::max(1, rows / 3)) {
                f32_rows(d_w.p, n_out, n, scale, d_xr.p + static_cast<size_t>(r) * N, 1, d_one.p, 0, nullptr);
                const std::vector<float> o = d_one.get();
                alone += std::memcmp(o.data(), y.data() + static_cast<size_t>(r) * ld, static_cast<size_t>(n_out) * 4) != 0;
            }
            check(worst_y < 2e-5, "FP32 products " + std::to_string(n_out) + " x 3072, " + name + ": worst error over a row's size " + std::to_string(worst_y * 1e6) + "e-6");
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
