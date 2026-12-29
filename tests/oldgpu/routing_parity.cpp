// tests/oldgpu/routing_parity.cpp - the rule-driven router (src/oldgpu/routing.hpp): first the host function against rows
// made by hand (ties, a bias that changes the choice, the weights' sums), then on every visible card the kernel against
// the host function, bit for bit, for every gate with and without bias, prior, scales and norm. Exit 77 without a card
// when the host part passed.
#include "oldgpu/routing.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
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
                const bool same = hi == ci && std::memcmp(hw.data(), cw.data(), hw.size() * 4) == 0;
                check(same, "card " + std::to_string(device) + ": " + std::to_string(n) + " experts, k " + std::to_string(k) + ", variant " + std::to_string(variant));
                cudaFree(dl), cudaFree(db), cudaFree(dp), cudaFree(de), cudaFree(dw), cudaFree(di);
            }
    cudaStreamDestroy(stream);
}

}  // namespace

int main() {
    host_tables();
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
    }
    std::printf("routing_parity: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
