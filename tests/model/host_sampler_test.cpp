// tests/model/host_sampler_test.cpp - the host sampler against the distribution its parameters name.
#include "model/host_sampler.hpp"

#include "basalt/kernels/logprobs.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using basalt::kernels::SamplerParams;
using basalt::model::HostDraw;
using basalt::model::host_sampler_refusal;
using basalt::model::logprobs_host;
using basalt::model::sample_host;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) { ++failures; std::printf("FAIL %s\n", what); }
}

static int32_t draw(const std::vector<float>& l, const SamplerParams& p, const HostDraw& d = {}) {
    int32_t t = -1;
    std::string err;
    return sample_host(l.data(), (int) l.size(), p, d, t, err) ? t : -1;
}

/// The share of each token over many draws lies near `want` (which sums to one).
static void shares(const std::vector<float>& l, SamplerParams p, const std::vector<double>& want, const char* what) {
    constexpr int kDraws = 40000;
    std::vector<int> n(l.size());
    for (int i = 0; i < kDraws; ++i) {
        p.counter = (uint64_t) i;
        const int32_t t = draw(l, p);
        if (t < 0) { check(false, what); return; }
        ++n[(size_t) t];
    }
    for (size_t v = 0; v < l.size(); ++v) {
        const double got = (double) n[v] / kDraws;
        check(want[v] == 0.0 ? n[v] == 0 : std::fabs(got - want[v]) < 0.015, what);
    }
}

int main() {
    // probabilities 0.4 0.3 0.2 0.1 at ids 2 0 3 1
    const std::vector<float> l = {std::log(0.3f), std::log(0.1f), std::log(0.4f), std::log(0.2f)};
    SamplerParams p;
    p.top_k = 0; p.top_p = 1.0f; p.seed = 7;
    shares(l, p, {0.3, 0.1, 0.4, 0.2}, "plain");
    p.top_k = 2;
    shares(l, p, {3.0 / 7, 0, 4.0 / 7, 0}, "top_k");
    p.top_k = 0; p.top_p = 0.65f;
    shares(l, p, {3.0 / 7, 0, 4.0 / 7, 0}, "top_p");
    p.top_p = 1.0f; p.min_p = 0.45f;
    shares(l, p, {3.0 / 9, 0, 4.0 / 9, 2.0 / 9}, "min_p");
    p.min_p = 0.0f; p.temperature = 0.5f;
    shares(l, p, {0.09 / 0.30, 0.01 / 0.30, 0.16 / 0.30, 0.04 / 0.30}, "temperature");

    SamplerParams g;
    g.greedy = true;
    check(draw(l, g) == 2, "greedy");
    check(draw({1.0f, 3.0f, 3.0f}, g) == 1, "a tie goes to the lower id");
    const uint32_t mask = 0b1001;
    HostDraw d;
    d.allow_mask = &mask;
    check(draw(l, g, d) == 0, "mask");
    const float bias[4] = {0, 5, 0, 0};
    d = {};
    d.bias = bias;
    check(draw(l, g, d) == 1, "bias");
    const uint32_t none = 0;
    d = {};
    d.allow_mask = &none;
    check(draw(l, g, d) == -1, "nothing left to draw");

    const std::vector<float> two = {2.0f, 1.5f};
    const int32_t history[3] = {0, -1, 1};
    d = {};
    d.history = history;
    d.history_len = 3;
    g.penalty_last_n = 1; g.penalty_present = 1.0f;
    check(draw(two, g, d) == 0, "the penalty window is the last tokens");
    const int32_t repeated[2] = {0, -1};
    d.history = repeated;
    d.history_len = 2;
    g.penalty_last_n = 2;
    check(draw(two, g, d) == 1, "presence penalty");
    g.penalty_present = 0.0f; g.penalty_repeat = 2.0f;
    check(draw(two, g, d) == 1, "repetition penalty");

    SamplerParams x;
    x.xtc_prob = 0.5f;
    check(draw(l, x) == -1 && host_sampler_refusal(x).starts_with("xtc_probability"), "an unsupported option is refused by name");
    x.greedy = true;
    check(draw(l, x) == 2 && host_sampler_refusal(x).empty(), "a greedy draw does not read it");

    float lp[basalt::kernels::kLogprobStride];
    logprobs_host(l.data(), 4, 0, 2, lp);
    int32_t ids[2];
    std::memcpy(&ids[0], lp + 2, sizeof ids[0]);
    std::memcpy(&ids[1], lp + 4, sizeof ids[1]);
    check(std::fabs(lp[0] - std::log(0.3f)) < 1e-5f && ids[0] == 2 && ids[1] == 0 && std::fabs(lp[3] - std::log(0.4f)) < 1e-5f,
          "the pick's log probability and the likeliest tokens");
    std::printf("host_sampler_test: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
