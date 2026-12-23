// src/models/qwen4exp/host_sampler.cpp - see host_sampler.hpp.
#include "models/qwen4exp/host_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>

namespace basalt::models::qwen4exp {

namespace {

uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

double uniform(uint64_t seed, uint64_t counter) {
    return static_cast<double>(splitmix64(seed ^ (counter * 0x9e3779b97f4a7c15ull)) >> 11) * 0x1.0p-53;
}

const char* unsupported(const kernels::SamplerParams& p) {
    if (p.tfs_z > 0.0f && p.tfs_z < 1.0f) return "tail-free sampling";
    if (p.typical_p > 0.0f && p.typical_p < 1.0f) return "typical_p";
    if (p.top_a > 0.0f) return "top_a";
    if (p.xtc_prob > 0.0f) return "xtc";
    if (p.dyna_low != p.dyna_high) return "dynamic temperature";
    if (p.smooth_factor != 0.0f) return "smoothing";
    if (p.think_temperature >= 0.0f) return "a separate thinking temperature";
    return nullptr;
}

}  // namespace

bool sample_host(const float* logits, int n_vocab, const kernels::SamplerParams& p, const HostDraw& d, int32_t& token,
                 std::string& err) {
    const bool greedy = p.greedy || p.temperature <= 0.0f;
    if (const char* what = greedy ? nullptr : unsupported(p); what != nullptr) {
        err = std::string("the host sampler does not implement ") + what;
        return false;
    }
    std::vector<float> changed;
    const int window = d.history != nullptr ? std::min(p.penalty_last_n, d.history_len) : 0;
    if (d.bias != nullptr || d.allow_mask != nullptr || window > 0) {
        changed.assign(logits, logits + n_vocab);
        if (d.bias != nullptr)
            for (int v = 0; v < n_vocab; ++v) changed[static_cast<size_t>(v)] += d.bias[v];
        if (d.allow_mask != nullptr)
            for (int v = 0; v < n_vocab; ++v)
                if (((d.allow_mask[v >> 5] >> (v & 31)) & 1u) == 0) changed[static_cast<size_t>(v)] = -INFINITY;
        std::map<int32_t, int> counts;
        for (int i = d.history_len - window; i < d.history_len; ++i)
            if (d.history[i] >= 0 && d.history[i] < n_vocab) ++counts[d.history[i]];
        for (const auto& [v, count] : counts) {
            float& l = changed[static_cast<size_t>(v)];
            l = l <= 0.0f ? l * p.penalty_repeat : l / p.penalty_repeat;
            l -= static_cast<float>(count) * p.penalty_freq + p.penalty_present;
        }
        logits = changed.data();
    }
    const int best = static_cast<int>(std::max_element(logits, logits + n_vocab) - logits);
    if (!std::isfinite(logits[best])) {
        err = "no token is left to draw";
        return false;
    }
    if (greedy) {
        token = best;
        return true;
    }

    const double top = logits[best], temperature = p.temperature;
    const auto weight = [&](int32_t v) { return std::exp((static_cast<double>(logits[v]) - top) / temperature); };
    // the tokens in order, best first and ties to the lower id, taken from a heap as far as the draw needs them
    std::vector<int32_t> heap(static_cast<size_t>(n_vocab)), order;
    std::iota(heap.begin(), heap.end(), 0);
    const auto after = [&](int32_t a, int32_t b) { return logits[a] != logits[b] ? logits[a] < logits[b] : a > b; };
    std::make_heap(heap.begin(), heap.end(), after);
    const auto at = [&](int i) {
        while (static_cast<int>(order.size()) <= i) {
            std::pop_heap(heap.begin(), heap.end(), after);
            order.push_back(heap.back());
            heap.pop_back();
        }
        return order[static_cast<size_t>(i)];
    };

    const int listed = kernels::sampler_list_len(p.top_k, n_vocab);
    double total = 0.0;
    if (listed < n_vocab)
        for (int i = 0; i < listed; ++i) total += weight(at(i));
    else
        for (int32_t v = 0; v < n_vocab; ++v) total += weight(v);

    int kept = listed;
    double mass = total;
    if (p.top_p < 1.0f || p.min_p > 0.0f) {
        kept = 0;
        mass = 0.0;
        while (kept < listed) {
            const double w = weight(at(kept));
            if (kept > 0 && w < static_cast<double>(p.min_p)) break;
            mass += w;
            ++kept;
            if (p.top_p < 1.0f && kept >= p.min_keep && mass >= static_cast<double>(p.top_p) * total) break;
        }
    }
    const double draw = uniform(p.seed, p.counter) * mass;
    double sum = 0.0;
    int32_t pick = at(0);
    for (int i = 0; i < kept; ++i) {
        const double w = weight(at(i));
        if (w <= 0.0) break;
        pick = at(i);
        sum += w;
        if (draw < sum) break;
    }
    token = pick;
    return true;
}

}  // namespace basalt::models::qwen4exp
