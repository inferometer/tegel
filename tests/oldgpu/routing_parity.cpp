// tests/oldgpu/routing_parity.cpp - the rule-driven router (src/oldgpu/routing.hpp): first the host function against rows
// made by hand (ties, a bias that changes the choice, the weights' sums), then on every visible card the kernel against
// the host function, bit for bit, for every gate with and without bias, prior, scales and norm. Exit 77 without a card
// when the host part passed.
#include "oldgpu/routing.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::oldgpu;
namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) { ++failures; std::printf("FAIL %s\n", what.c_str()); }
}
void cu(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("CUDA error in %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
using Gate = RouteRule::Gate;

void host_tables() {
    // ties go to the lower index, largest first
    {
        const float l[8] = {1.0f, 3.0f, 3.0f, -2.0f, 3.0f, 0.5f, 1.0f, 1.0f};
        int32_t ids[4];
        float w[4];
        RouteRule u;
        u.gate = Gate::softmax, u.n_expert = 8, u.k = 4;
        route_rows_host(u, l, 1, ids, w);
        check(ids[0] == 1 && ids[1] == 2 && ids[2] == 4 && ids[3] == 0, "softmax: equals in index order");
        const double e = std::exp(-2.0), sum = 3.0 + e;
        check(std::fabs(w[0] - 1.0 / sum) < 1e-6 && w[0] == w[1] && w[1] == w[2] && std::fabs(w[3] - e / sum) < 1e-6, "softmax: the chosen ones over their sum");
        check(std::fabs(w[0] + w[1] + w[2] + w[3] - 1.0f) < 1e-6f, "softmax: weights sum to 1");
        u.norm = false;
        route_rows_host(u, l, 1, ids, w);
        double all = 0.0;
        for (const float v : l) all += std::exp(static_cast<double>(v) - 3.0);
        check(std::fabs(w[0] - 1.0 / all) < 1e-6 && std::fabs(w[3] - e / all) < 1e-6, "softmax without norm: over all experts");
        const float scale_of[8] = {2.0f, 0.5f, 1.0f, 1.0f, 4.0f, 1.0f, 1.0f, 1.0f};
        u.norm = true, u.scale = 3.0f, u.expert_scale = scale_of;
        route_rows_host(u, l, 1, ids, w);
        check(std::fabs(w[0] - 3.0 * 0.5 / sum) < 1e-6 && std::fabs(w[2] - 3.0 * 4.0 / sum) < 1e-5 && std::fabs(w[3] - 3.0 * 2.0 * e / sum) < 1e-6, "scale, then the expert's scale");
    }
    // the bias decides the choice, not the weight
    {
        const float l[4] = {2.0f, 0.0f, -1.0f, 1.0f}, bias[4] = {0.0f, 0.0f, 5.0f, 0.0f};
        int32_t ids[2];
        float w[2];
        RouteRule u;
        u.gate = Gate::sigmoid, u.n_expert = 4, u.k = 2, u.bias = bias, u.scale = 2.5f;
        route_rows_host(u, l, 1, ids, w);
        const double a = 1.0 / (1.0 + std::exp(1.0)), b = 1.0 / (1.0 + std::exp(-2.0));
        check(ids[0] == 2 && ids[1] == 0, "sigmoid: the bias chooses");
        check(std::fabs(w[0] - 2.5 * a / (a + b)) < 1e-6 && std::fabs(w[1] - 2.5 * b / (a + b)) < 1e-6, "sigmoid: weights from the scores alone, over their sum, times scale");
        u.norm = false, u.scale = 1.0f, u.bias = nullptr, u.prior = bias;
        route_rows_host(u, l, 1, ids, w);
        check(ids[0] == 2 && std::fabs(w[0] - a) < 1e-6 && std::fabs(w[1] - b) < 1e-6, "sigmoid without norm: the scores; a prior chooses like a bias");
        u.gate = Gate::sqrt_softplus, u.prior = nullptr, u.norm = true, u.scale = 1.5f;
        route_rows_host(u, l, 1, ids, w);
        const double s0 = std::sqrt(std::log1p(std::exp(2.0))), s3 = std::sqrt(std::log1p(std::exp(1.0)));
        check(ids[0] == 0 && ids[1] == 3 && std::fabs(w[0] - 1.5 * s0 / (s0 + s3)) < 1e-6 && std::fabs(w[1] - 1.5 * s3 / (s0 + s3)) < 1e-6, "sqrt(softplus): DeepSeek's gate");
    }
    // the stride: other values behind a row's logits are not experts
    {
        const float l[10] = {0.0f, 1.0f, 2.0f, 9.0f, 9.0f, 2.0f, 1.0f, 0.0f, 9.0f, 9.0f};
        int32_t ids[2];
        float w[2];
        RouteRule u;
        u.gate = Gate::softmax, u.n_expert = 3, u.k = 1, u.stride = 5;
        route_rows_host(u, l, 2, ids, w);
        check(ids[0] == 2 && ids[1] == 0 && w[0] == 1.0f && w[1] == 1.0f, "a stride over the experts");
    }
}

// Qwen3.6's layer: softmax over 256 logits of a product that carries the shared expert's gate as float 256 of each row, the
// 8 largest over their sum; then the pairs' weighted sum and the gated shared expert. Against the model's definition in
// double precision (Basalt's kernels/moe_ffn.hpp: probabilities over all experts, the chosen ones divided by their sum,
// which its clamp at 2^-14 never reaches with 8 of 256).
void host_gated() {
    std::mt19937 rng(36u);
    std::normal_distribution<float> bell(0.0f, 3.0f);
    const int rows = 64, n = 256, k = 8, stride = 257, width = 96;
    std::vector<float> l(static_cast<size_t>(rows) * stride);
    for (float& v : l) v = bell(rng);
    RouteRule u;
    u.gate = Gate::softmax, u.n_expert = n, u.k = k, u.stride = stride;
    std::vector<int32_t> ids(static_cast<size_t>(rows) * k);
    std::vector<float> w(ids.size()), pairs(ids.size() * width), extra(static_cast<size_t>(rows) * width), out(extra.size());
    route_rows_host(u, l.data(), rows, ids.data(), w.data());
    for (float& v : pairs) v = bell(rng);
    for (float& v : extra) v = bell(rng);
    combine_pairs_gated_host(pairs.data(), w.data(), l.data() + n, stride, extra.data(), rows, k, width, out.data());
    double worst_w = 0.0, worst = 0.0;
    bool order = true;
    for (int r = 0; r < rows; ++r) {
        const float* row = l.data() + static_cast<size_t>(r) * stride;
        double top = -1e30, all = 0.0, chosen = 0.0;
        for (int e = 0; e < n; ++e) top = std::max(top, static_cast<double>(row[e]));
        for (int e = 0; e < n; ++e) all += std::exp(row[e] - top);
        for (int j = 0; j < k; ++j) {
            const int32_t id = ids[static_cast<size_t>(r) * k + j];
            chosen += std::exp(row[id] - top) / all;
            if (j > 0) order = order && row[id] <= row[ids[static_cast<size_t>(r) * k + j - 1]];
            int larger = 0;
            for (int e = 0; e < n; ++e) larger += row[e] > row[id];
            order = order && larger <= j;
        }
        order = order && chosen > 1.0 / 16384.0;
        const double share = 1.0 / (1.0 + std::exp(-static_cast<double>(row[n])));
        for (int j = 0; j < k; ++j) worst_w = std::max(worst_w, std::fabs(std::exp(row[ids[static_cast<size_t>(r) * k + j]] - top) / all / chosen - w[static_cast<size_t>(r) * k + j]));
        for (int i = 0; i < width; ++i) {
            double want = 0.0;
            for (int j = 0; j < k; ++j) want += static_cast<double>(w[static_cast<size_t>(r) * k + j]) * pairs[(static_cast<size_t>(r) * k + j) * width + i];
            want += share * extra[static_cast<size_t>(r) * width + i];
            worst = std::max(worst, std::fabs(want - out[static_cast<size_t>(r) * width + i]));
        }
    }
    check(order, "Qwen3.6's rule: the 8 largest of 256, largest first, their sum above the clamp");
    check(worst_w < 2e-6, "Qwen3.6's rule: weights are the probabilities over their sum (worst " + std::to_string(worst_w) + ")");
    check(worst < 2e-4, "the gated sum: pairs by their weights plus sigmoid(gate) times the shared expert (worst " + std::to_string(worst) + ")");
    std::vector<float> in_place = extra;   // out may be extra
    combine_pairs_gated_host(pairs.data(), w.data(), l.data() + n, stride, in_place.data(), rows, k, width, in_place.data());
    check(std::memcmp(in_place.data(), out.data(), out.size() * 4) == 0, "the gated sum in place");
}

// The card's gated sum against the host's, bit for bit: pairs on the card and in mapped host memory, out apart and in place.
void card_gated(int device) {
    cudaStream_t stream = nullptr;
    cu(cudaStreamCreate(&stream), "stream");
    std::mt19937 rng(3600u + static_cast<unsigned>(device));
    std::normal_distribution<float> bell(0.0f, 4.0f);
    for (const int k : {1, 8, 16})
        for (const int width : {256, 2048, 2304})
            for (const int rows : {1, 7, 700}) {
                const int stride = 257;
                const size_t P = static_cast<size_t>(rows) * k, N = static_cast<size_t>(width);
                std::vector<float> pairs(P * N), w(P), gate(static_cast<size_t>(rows) * stride), extra(static_cast<size_t>(rows) * N), want(extra.size()), got(extra.size());
                std::vector<uint8_t> off(P);
                for (float& v : pairs) v = bell(rng);
                for (float& v : w) v = 0.1f * bell(rng);
                for (float& v : gate) v = 3.0f * bell(rng);   // far tails of the sigmoid too
                for (float& v : extra) v = bell(rng);
                for (uint8_t& o : off) o = rng() % 3 == 0;
                combine_pairs_gated_host(pairs.data(), w.data(), gate.data() + 256, stride, extra.data(), rows, k, width, want.data());
                float *de = nullptr, *dw = nullptr, *dg = nullptr, *dx = nullptr, *dout = nullptr, *mapped = nullptr;
                uint8_t* doff = nullptr;
                cu(cudaMalloc(reinterpret_cast<void**>(&de), P * N * 4), "pairs");
                cu(cudaHostAlloc(reinterpret_cast<void**>(&mapped), P * N * 4, cudaHostAllocMapped), "host pairs");
                cu(cudaMalloc(reinterpret_cast<void**>(&dw), P * 4), "weights");
                cu(cudaMalloc(reinterpret_cast<void**>(&dg), gate.size() * 4), "gate");
                cu(cudaMalloc(reinterpret_cast<void**>(&dx), extra.size() * 4), "extra");
                cu(cudaMalloc(reinterpret_cast<void**>(&dout), extra.size() * 4), "out");
                cu(cudaMalloc(reinterpret_cast<void**>(&doff), P), "off");
                // a pair lies where `off` says, and rubbish in the other place
                std::vector<float> on_card(P * N, 1e30f);
                std::fill(mapped, mapped + P * N, -1e30f);
                for (size_t p = 0; p < P; ++p) std::copy_n(pairs.data() + p * N, N, (off[p] ? mapped : on_card.data()) + p * N);
                cu(cudaMemcpy(de, on_card.data(), P * N * 4, cudaMemcpyHostToDevice), "upload");
                cu(cudaMemcpy(dw, w.data(), P * 4, cudaMemcpyHostToDevice), "upload");
                cu(cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice), "upload");
                cu(cudaMemcpy(dx, extra.data(), extra.size() * 4, cudaMemcpyHostToDevice), "upload");
                cu(cudaMemcpy(doff, off.data(), P, cudaMemcpyHostToDevice), "upload");
                const std::string name = "card " + std::to_string(device) + ": the gated sum, k " + std::to_string(k) + ", width " + std::to_string(width) + ", rows " + std::to_string(rows);
                combine_pairs_gated(de, mapped, doff, dw, dg + 256, stride, dx, rows, k, width, dout, stream);
                cu(cudaMemcpyAsync(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost, stream), "out");
                cu(cudaStreamSynchronize(stream), "sync");
                check(std::memcmp(got.data(), want.data(), got.size() * 4) == 0, name);
                combine_pairs_gated(de, mapped, doff, dw, dg + 256, stride, dx, rows, k, width, dx, stream);
                cu(cudaMemcpyAsync(got.data(), dx, got.size() * 4, cudaMemcpyDeviceToHost, stream), "out");
                cu(cudaStreamSynchronize(stream), "sync");
                check(std::memcmp(got.data(), want.data(), got.size() * 4) == 0, name + ", in place");
                cudaFree(de), cudaFree(dw), cudaFree(dg), cudaFree(dx), cudaFree(dout), cudaFree(doff), cudaFreeHost(mapped);
            }
    cudaStreamDestroy(stream);
}

void card_parity(int device) {
    cudaStream_t stream = nullptr;
    cu(cudaStreamCreate(&stream), "stream");
    std::mt19937 rng(20261229u + static_cast<unsigned>(device));
    const int rows = 3000;
    for (const int n : {16, 128, 256, 288, 384, 512})
        for (const int k : {1, 6, 8, 16})
            for (int variant = 0; variant < 12; ++variant) {
                RouteRule u;
                u.gate = static_cast<Gate>(variant % 3);
                u.n_expert = n, u.k = k;
                u.norm = variant % 2 == 0;
                u.stride = variant >= 6 ? n + 1 : 0;
                u.scale = variant % 4 == 1 ? 2.5f : 1.0f;
                const size_t stride = static_cast<size_t>(u.stride > 0 ? u.stride : n);
                std::vector<float> l(rows * stride), bias(static_cast<size_t>(n)), prior(static_cast<size_t>(n)), es(static_cast<size_t>(n));
                std::normal_distribution<float> bell(0.0f, variant % 5 == 0 ? 12.0f : 2.0f);
                for (float& v : l) v = bell(rng);
                if (variant % 3 == 1)
                    for (float& v : l) v = std::round(v * 2.0f) / 2.0f;   // many equal logits
                const std::pair<size_t, float> odd[] = {{17, NAN}, {1500, INFINITY}, {2999, -INFINITY}};   // rows that no expert may take
                for (const auto& [r, v] : odd) l[r * stride + static_cast<size_t>(n) - 1 - r % 16] = v;
                for (int e = 0; e < n; ++e) bias[static_cast<size_t>(e)] = 0.01f * bell(rng), prior[static_cast<size_t>(e)] = 0.1f * bell(rng), es[static_cast<size_t>(e)] = 1.0f + 0.1f * bell(rng);
                float *dl = nullptr, *db = nullptr, *dp = nullptr, *de = nullptr, *dw = nullptr;
                int32_t* di = nullptr;
                cu(cudaMalloc(reinterpret_cast<void**>(&dl), l.size() * 4), "logits");
                cu(cudaMalloc(reinterpret_cast<void**>(&db), bias.size() * 4), "bias");
                cu(cudaMalloc(reinterpret_cast<void**>(&dp), bias.size() * 4), "prior");
                cu(cudaMalloc(reinterpret_cast<void**>(&de), bias.size() * 4), "scales");
                cu(cudaMalloc(reinterpret_cast<void**>(&dw), static_cast<size_t>(rows) * k * 4), "weights");
                cu(cudaMalloc(reinterpret_cast<void**>(&di), static_cast<size_t>(rows) * k * 4), "ids");
                cu(cudaMemcpy(dl, l.data(), l.size() * 4, cudaMemcpyHostToDevice), "upload");
                cu(cudaMemcpy(db, bias.data(), bias.size() * 4, cudaMemcpyHostToDevice), "upload");
                cu(cudaMemcpy(dp, prior.data(), bias.size() * 4, cudaMemcpyHostToDevice), "upload");
                cu(cudaMemcpy(de, es.data(), bias.size() * 4, cudaMemcpyHostToDevice), "upload");
                const bool with_bias = variant % 4 >= 2, with_prior = variant % 6 == 5, with_scales = variant % 3 != 2;
                RouteRule host = u, card = u;
                if (with_bias) host.bias = bias.data(), card.bias = db;
                if (with_prior) host.prior = prior.data(), card.prior = dp;
                if (with_scales) host.expert_scale = es.data(), card.expert_scale = de;
                std::vector<int32_t> hi(static_cast<size_t>(rows) * k), ci(hi.size());
                std::vector<float> hw(hi.size()), cw(hi.size());
                route_rows_host(host, l.data(), rows, hi.data(), hw.data());
                route_rows(card, dl, rows, di, dw, stream);
                cu(cudaMemcpyAsync(ci.data(), di, ci.size() * 4, cudaMemcpyDeviceToHost, stream), "ids");
                cu(cudaMemcpyAsync(cw.data(), dw, cw.size() * 4, cudaMemcpyDeviceToHost, stream), "weights");
                cu(cudaStreamSynchronize(stream), "sync");
                bool same = hi == ci;
                for (size_t i = 0; i < hw.size(); ++i) same = same && (std::memcmp(&hw[i], &cw[i], 4) == 0 || (std::isnan(hw[i]) && std::isnan(cw[i])));
                const auto refused = [&] {
                    size_t none = 0;
                    for (const auto& [r, v] : odd)
                        for (int j = 0; j < k; ++j) none += ci[r * static_cast<size_t>(k) + j] == -1 && std::isnan(cw[r * static_cast<size_t>(k) + j]);
                    return none == 3 * static_cast<size_t>(k) && std::count(ci.begin(), ci.end(), -1) == 3 * k;
                };
                same = same && refused();
                if (u.stride == 0) {   // the sigmoid router's own kernel
                    route(dl, db, rows, n, k, 1.0f, di, dw, stream);
                    cu(cudaMemcpyAsync(ci.data(), di, ci.size() * 4, cudaMemcpyDeviceToHost, stream), "ids");
                    cu(cudaMemcpyAsync(cw.data(), dw, cw.size() * 4, cudaMemcpyDeviceToHost, stream), "weights");
                    cu(cudaStreamSynchronize(stream), "sync");
                    same = same && refused();
                }
                check(same, "card " + std::to_string(device) + ": " + std::to_string(n) + " experts, k " + std::to_string(k) + ", variant " + std::to_string(variant));
                cudaFree(dl), cudaFree(db), cudaFree(dp), cudaFree(de), cudaFree(dw), cudaFree(di);
            }
    cudaStreamDestroy(stream);
}

}  // namespace

int main() {
    host_tables();
    host_gated();
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) {
        std::printf("routing_parity: no card; the host tables %s\n", failures == 0 ? "passed" : "FAILED");
        return failures == 0 ? 77 : 1;
    }
    for (int c = 0; c < cards; ++c) {
        cu(cudaSetDevice(c), "cudaSetDevice");
        cudaDeviceProp prop;
        cu(cudaGetDeviceProperties(&prop, c), "properties");
        std::printf("card %d: %s\n", c, prop.name);
        card_parity(c);
        card_gated(c);
    }
    std::printf("routing_parity: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
