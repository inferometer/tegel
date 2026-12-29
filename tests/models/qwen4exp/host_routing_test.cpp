// tests/models/qwen4exp/host_routing_test.cpp - the host's routing against its definition, bit for bit (CPU only).
#include "models/qwen4exp/host_routing.hpp"

#include "model/host_sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using basalt::models::qwen4exp::router_topk_rows;

namespace {

/// One row as the definition has it.
void reference(const float* l, int n, int top_k, bool renorm, int32_t* ids, float* weights) {
    const float most = *std::max_element(l, l + n);
    std::vector<double> ex(static_cast<size_t>(n));
    double sum = 0.0;
    for (int e = 0; e < n; ++e) sum += ex[static_cast<size_t>(e)] = std::exp(static_cast<double>(l[e]) - static_cast<double>(most));
    const float inv = static_cast<float>(1.0 / sum);
    std::vector<float> p(static_cast<size_t>(n));
    for (size_t e = 0; e < p.size(); ++e) p[e] = static_cast<float>(ex[e] * static_cast<double>(inv));
    std::vector<int32_t> order(p.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return p[static_cast<size_t>(a)] > p[static_cast<size_t>(b)]; });
    double s = 0.0;
    for (int k = 0; k < top_k; ++k) ids[k] = order[static_cast<size_t>(k)], weights[k] = p[static_cast<size_t>(ids[k])], s += static_cast<double>(weights[k]);
    s = std::max(s, 6.103515625e-05);
    for (int k = 0; renorm && k < top_k; ++k) weights[k] = static_cast<float>(static_cast<double>(weights[k]) / s);
}

}  // namespace

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what, int kind) {
        if (!ok && ++failures < 20) std::printf("FAIL %s, row kind %d\n", what, kind);
    };
    std::mt19937 rng(20261225);
    std::normal_distribution<float> bell;
    constexpr int kKinds = 8, kRows = 6000;
    double worst = 0.0, took = 0.0, plain = 0.0;
    std::string err;
    for (int kind = 0; kind < kKinds; ++kind) {
        const int n = kind == 7 ? 97 : 512, rows = kRows;
        std::vector<float> l(static_cast<size_t>(n) * static_cast<size_t>(rows));
        for (float& v : l) {
            v = bell(rng) * (kind == 1 ? 0.01f : kind == 2 ? 8.0f : kind == 3 ? 60.0f : 1.5f) + (kind == 6 ? 900.0f : -3.0f);
            if (kind == 4) v = std::round(v * 2.0f) / 2.0f;                                              // equal scores
            if (kind == 5) v = 1.0f + static_cast<float>(rng() % 2000) * 0x1p-23f;                       // scores one p apart or none
        }
        for (const int top_k : {1, 8, 10, 64})
            for (const bool renorm : {false, true}) {
                std::vector<int32_t> ids(static_cast<size_t>(rows * top_k)), want_ids(ids);
                std::vector<float> weights(ids.size()), want(ids.size());
                const auto t0 = std::chrono::steady_clock::now();
                check(router_topk_rows(l.data(), 0, rows, n, top_k, renorm, ids, weights, err), "routes", kind);
                const auto t1 = std::chrono::steady_clock::now();
                for (int r = 0; r < rows; ++r) reference(l.data() + r * n, n, top_k, renorm, want_ids.data() + r * top_k, want.data() + r * top_k);
                if (kind == 0 && top_k == 8) {
                    took = std::chrono::duration<double, std::micro>(t1 - t0).count() / rows;
                    plain = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / rows;
                }
                check(ids == want_ids, "the experts", kind);
                check(std::memcmp(weights.data(), want.data(), want.size() * sizeof(float)) == 0, "the weights' bits", kind);
            }
        for (int r = 0; r < rows; ++r) {
            const float* x = l.data() + r * n;
            const double top = *std::max_element(x, x + n);
            long double exact = 0.0L;
            for (int e = 0; e < n; ++e) exact += std::exp(static_cast<long double>(x[e]) - static_cast<long double>(top));
            worst = std::max(worst, std::fabs(static_cast<double>((basalt::model::softmax_sum(x, n, top, 1.0) - exact) / exact)));
        }
    }
    check(worst < 0.01 * basalt::model::kSoftmaxSumError, "the sum's error is far within its bound", -1);
    std::vector<float> l(1024, 0.0f);
    std::vector<int32_t> ids(16);
    std::vector<float> weights(16);
    for (const float odd : {NAN, INFINITY, -INFINITY}) {
        l[512 + 77] = odd;
        check(!router_topk_rows(l.data(), 0, 2, 512, 8, true, ids, weights, err) && err.find("row 1, expert 77") != std::string::npos, "a score that is not finite", -1);
    }
    std::printf("  a row of 512: %.2f us, by the definition %.2f us; the sum's worst error %.1e\n", took, plain, worst);
    std::printf("qwen4exp_host_routing_test: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
