// tests/model/host_sampler_test.cpp - the host sampler against the distribution its parameters name.
#include "model/host_sampler.hpp"

#include "basalt/kernels/logprobs.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numbers>
#include <random>
#include <vector>

using basalt::kernels::SamplerParams;
using basalt::model::HostDraw;
using basalt::model::host_sampler_refusal;
using basalt::model::logprobs_host;
using basalt::model::sample_host;
using basalt::model::ShortList;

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

/// The n likeliest of a row and those equal to the last of them, a few more behind, as the cards list them; with a
/// temperature the sum too, added up in another order than the sampler's.
static ShortList likeliest(const std::vector<float>& l, int n, float temperature = 0.0f) {
    std::vector<float> order = l;
    const size_t last = std::min(order.size(), (size_t) (n + n / 4)) - 1;
    std::nth_element(order.begin(), order.begin() + (std::ptrdiff_t) last, order.end(), std::greater<>());
    ShortList s;
    for (size_t v = 0; v < l.size(); ++v)
        if (l[v] >= order[last]) s.ids.push_back((int32_t) v), s.logits.push_back(l[v]);
    if (temperature > 0.0f) {
        s.sums.push_back({0.0, order[last]});
        for (size_t v = l.size(); v-- > 0;) s.sums[0].weight += std::exp(((double) l[v] - order[last]) / temperature);
    }
    return s;
}

/// The same from two cards, the first of which has the tokens up to `cut`: each lists the n likeliest of its share.
static ShortList likeliest(const std::vector<float>& l, int n, float temperature, size_t cut) {
    if (cut == 0) return likeliest(l, n, temperature);
    ShortList all = likeliest({l.begin(), l.begin() + (std::ptrdiff_t) cut}, n, temperature), next = likeliest({l.begin() + (std::ptrdiff_t) cut, l.end()}, n, temperature);
    for (int32_t& v : next.ids) v += (int32_t) cut;
    basalt::model::join_share(all, next);
    return all;
}

/// Every setting picks from the likeliest tokens what it picks from the whole rows, or says that it needs those.
static void short_lists(const std::vector<std::vector<float>>& rows, int draws, double first_share) {
    std::mt19937_64 rng(5);
    for (const int top_k : {0, 40, 200, 300})
        for (const float top_p : {1.0f, 0.95f, 0.5f})
            for (const float min_p : {0.0f, 0.005f, 0.05f})
                for (const auto& [penalties, banned] : {std::pair{false, 0}, {true, 0}, {false, 1}, {false, 10}, {true, 10}}) {
                    int all = 0, whole = 0;
                    for (const float temperature : {0.2f, 0.8f, 1.0f, 1.5f, 3.0f})
                        for (const std::vector<float>& l : rows) {
                            const int n_vocab = (int) l.size();
                            SamplerParams p;
                            p.top_k = top_k, p.top_p = top_p, p.min_p = min_p, p.temperature = temperature, p.seed = rng();
                            std::vector<int32_t> history(64, -1);
                            const ShortList best = likeliest(l, 40);
                            HostDraw d;
                            if (penalties) {
                                for (size_t i = 4; i < history.size(); ++i)
                                    history[i] = i % 2 == 0 ? best.ids[rng() % best.ids.size()] : (int32_t) (rng() % (uint64_t) n_vocab);
                                d.history = history.data(), d.history_len = 64;
                                p.penalty_last_n = 60, p.penalty_repeat = 1.1f, p.penalty_freq = 0.2f, p.penalty_present = 0.5f;
                            }
                            std::vector<float> bias((size_t) n_vocab, 0.0f);   // bans the likeliest, lowers some others
                            std::vector<int32_t> lowered;
                            if (banned > 0) {
                                for (int i = 0; i < 20; ++i) bias[rng() % bias.size()] = -3.0f;
                                for (int i = 0; i < banned; ++i) {
                                    float most = -INFINITY;
                                    for (size_t v = 0; v < l.size(); ++v) if (bias[v] > -100.0f) most = std::max(most, l[v]);
                                    for (size_t v = 0; v < l.size(); ++v) if (bias[v] > -100.0f && l[v] == most) { bias[v] = i % 2 == 0 ? -INFINITY : -100.0f; break; }
                                }
                                check(basalt::model::lowered_by(bias.data(), n_vocab, lowered), "bans raise no token");
                                d.bias = bias.data(), d.lowered = &lowered;
                            }
                            const int n = basalt::model::short_list_len(p, d, n_vocab);
                            const ShortList list = n > 0 ? likeliest(l, n, basalt::model::needs_sums(p) ? temperature : 0.0f, (size_t) (first_share * n_vocab)) : ShortList{};
                            if (n > 0 && (int) list.ids.size() < n) check(false, "a list has the tokens asked for");
                            for (int i = 0; i < draws; ++i, ++all) {
                                p.counter = (uint64_t) i;
                                int32_t part = -1;
                                std::string err;
                                if (n > 0 && !basalt::model::sample_short(list, p, d, part, err)) check(false, "a draw from a short list");
                                if (part < 0) ++whole;
                                else if (part != draw(l, p, d)) check(false, "a short list picks what the whole row does");
                            }
                        }
                    const bool listed = top_k == 40 || top_k == 200 || (top_k == 300 && top_p < 1.0f) || (top_k == 300 && min_p == 0.0f);
                    check(!listed || whole == 0, "a top_k takes a short list");
                    // a third of these rows are flat, and ten bans leave little but the flat part of the others
                    const double most = banned == 10 ? 1.0 : penalties || banned > 0 ? 0.8 : 0.67;
                    check(whole <= most * all, "many draws need no row");
                    if (whole > 0)
                        std::printf("  top_k %d top_p %.2f min_p %.3f%s, %d banned: %d of %d draws took the whole row\n", top_k, top_p, min_p, penalties ? " penalties" : "", banned, whole, all);
                }
}

/// A normally distributed value. The rows are the same with every standard library: the generator's bits are specified,
/// the values std::normal_distribution makes of them are not, and those of GCC 16 differ from the ones before.
static float bell(std::mt19937_64& rng) {
    const double u = (double) (rng() >> 11) * 0x1p-53, v = (double) (rng() >> 11) * 0x1p-53;
    return (float) (std::sqrt(-2.0 * std::log1p(-u)) * std::cos(2.0 * std::numbers::pi * v));
}

/// Usual rows, flat ones, and coarse ones full of ties.
static std::vector<std::vector<float>> made_rows() {
    std::mt19937_64 rng(3);
    std::vector<std::vector<float>> rows;
    for (int r = 0; r < 24; ++r) {
        std::vector<float> l(6000);
        for (float& v : l) {
            v = 2.0f * bell(rng) - 4.0f;
            if (r % 3 == 1) v *= 0.1f;
            if (r % 3 == 2) v = std::round(v * 4.0f) / 4.0f;
        }
        for (int i = 0; r % 3 != 1 && i < 12; ++i) l[rng() % l.size()] += 9.0f + bell(rng);
        rows.push_back(std::move(l));
    }
    return rows;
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
    for (const double first_share : {0.0, 1.0 / 16, 0.5}) short_lists(made_rows(), 4, first_share);
    p = {};
    p.top_k = 0, p.top_p = 1.0f, p.min_p = 0.005f, p.temperature = 0.001f;
    p.penalty_last_n = 2, p.penalty_present = 3.0f;
    const int32_t both[2] = {0, 1};
    d = {};
    d.history = both, d.history_len = 2;
    int32_t token = 0;
    std::string err;
    check(basalt::model::sample_short({{0, 1}, {5.0f, 4.0f}, {}}, p, d, token, err) && token == -1, "penalties under all of a list leave the row to decide");
    p = {};
    p.top_k = 0, p.top_p = 1.0f, p.min_p = 0.005f;
    d = {};
    check(basalt::model::short_list_len(p, d, 1000) > 0, "min_p alone takes a short list");
    d.bias = l.data();
    check(basalt::model::short_list_len(p, d, 1000) == 0, "a bias may raise any token");
    std::vector<float> far(1000, 0.0f);
    std::vector<int32_t> lowered;
    far[3] = -INFINITY, far[900] = 0.5f;
    check(!basalt::model::lowered_by(far.data(), 1000, lowered), "one raised token takes the row");
    far[900] = -1.0f;
    check(basalt::model::lowered_by(far.data(), 1000, lowered) && lowered == std::vector<int32_t>{3, 900}, "the lowered tokens");
    const int32_t again[3] = {3, 5, 3};
    p.top_k = 40, p.min_p = 0.0f, p.penalty_last_n = 3, p.penalty_present = 1.0f;
    d.bias = far.data(), d.lowered = &lowered, d.history = again, d.history_len = 3;
    check(basalt::model::short_list_len(p, d, 1000) == 40 + 1 + 3, "a token both biased and penalised counts once");
    d = {}, d.allow_mask = &none;
    check(basalt::model::short_list_len(p, d, 1000) == 0, "a mask may leave none of the likeliest");
    std::printf("host_sampler_test: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
