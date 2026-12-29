// src/models/qwen4exp/host_routing.cpp - see host_routing.hpp.
//
// The card waits for this once a layer.  Of the exponentials only the chosen experts' are needed themselves; the others
// matter through inv alone, a float, which a sum known to within a margin settles in all but a few rows of a million.
#include "models/qwen4exp/host_routing.hpp"

#include "basalt/core/invalid_number.hpp"
#include "model/host_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace basalt::models::qwen4exp {
namespace {

constexpr int kSpan = 16, kMostChosen = 64;

struct Chosen {
    float value;
    int32_t expert;
};

/// The highest value, or a NaN when one is not finite.
float highest(const float* l, int n) {
    float m[kSpan];
    std::fill_n(m, kSpan, -std::numeric_limits<float>::infinity());
    int odd = 0, e = 0;
    for (; e + kSpan <= n; e += kSpan)
        for (int j = 0; j < kSpan; ++j) {
            const float v = l[e + j];
            m[j] = v > m[j] ? v : m[j];
            odd |= static_cast<int>(!(std::fabs(v) <= std::numeric_limits<float>::max()));
        }
    for (; e < n; ++e) {
        m[0] = std::max(m[0], l[e]);
        odd |= static_cast<int>(!std::isfinite(l[e]));
    }
    return odd != 0 ? std::numeric_limits<float>::quiet_NaN() : *std::max_element(m, m + kSpan);
}

/// The k highest values in order, the lower expert first among equals.
void top_values(const float* l, int n, int k, Chosen* c) {
    int kept = 0;
    for (int from = 0; from < n; from += kSpan) {
        const int to = std::min(from + kSpan, n);
        if (kept == k) {   // only a value above the last one kept goes in
            const float last = c[k - 1].value;
            int above = 0;
            for (int e = from; e < to; ++e) above |= static_cast<int>(l[e] > last);
            if (above == 0) continue;
        }
        for (int e = from; e < to; ++e) {
            const float v = l[e];
            if (kept == k && !(v > c[k - 1].value)) continue;
            int at = kept < k ? kept++ : k - 1;
            for (; at > 0 && v > c[at - 1].value; --at) c[at] = c[at - 1];
            c[at] = {v, e};
        }
    }
}

float inverse(double sum) { return static_cast<float>(1.0 / sum); }

/// float(1 / sum) for the sum of all exponentials as adding them in order rounds it.
float softmax_scale(const float* l, int n, double top) {
    // the margin: this sum's own error, and that of n roundings in the sum it stands for
    const double sum = model::softmax_sum(l, n, top, 1.0), margin = model::kSoftmaxSumError + n * 0x1p-52;
    const float inv = inverse(sum * (1.0 + margin));
    if (inv == inverse(sum * (1.0 - margin))) return inv;
    double exact = 0.0;
    for (int e = 0; e < n; ++e) exact += std::exp(static_cast<double>(l[e]) - top);
    return inverse(exact);
}

}  // namespace

bool router_topk_rows(const float* logits, int row0, int rows, int n_expert, int top_k, bool renorm, std::vector<int32_t>& ids,
                      std::vector<float>& weights, std::string& err) {
    if (rows <= 0 || n_expert <= 0 || n_expert > 4096 || top_k <= 0 || top_k > n_expert || top_k > kMostChosen) {
        err = "router: invalid geometry";
        return false;
    }
    Chosen c[kMostChosen];
    for (int r = row0; r < row0 + rows; ++r) {
        const float* l = logits + static_cast<size_t>(r) * static_cast<size_t>(n_expert);
        const float most = highest(l, n_expert);
        if (std::isnan(most)) {
            const auto odd = std::find_if(l, l + n_expert, [](float v) { return !std::isfinite(v); });
            err = core::invalid_number("the router's logits, row " + std::to_string(r) + ", expert " + std::to_string(odd - l));
            return false;
        }
        const double top = most, inv = softmax_scale(l, n_expert, top);
        const auto chance = [&](float v) { return static_cast<float>(std::exp(static_cast<double>(v) - top) * inv); };
        const auto before = [](const Chosen& a, const Chosen& b) { return a.value != b.value ? a.value > b.value : a.expert < b.expert; };
        top_values(l, n_expert, top_k, c);
        const double least = c[top_k - 1].value;
        for (int k = 0; k < top_k; ++k) c[k].value = chance(c[k].value);
        // Close scores may round to one p, and then the lower expert goes first, even one whose score came after the last.
        // So may any two whose p has left the normal floats.
        const bool tiny = c[top_k - 1].value < 1e-36f;
        const float near = tiny ? -std::numeric_limits<float>::max() : static_cast<float>(least - 1e-6 * (1.0 + std::fabs(least) + top - least));
        int close = 0;
        for (int e = 0; e < n_expert; ++e) close += static_cast<int>(l[e] >= near);
        if (close > top_k) {
            std::vector<Chosen> all;
            for (int e = 0; e < n_expert; ++e)
                if (l[e] >= near) all.push_back({chance(l[e]), e});
            std::partial_sort(all.begin(), all.begin() + top_k, all.end(), before);
            std::copy_n(all.begin(), top_k, c);
        } else {
            std::sort(c, c + top_k, before);
        }
        float* w = weights.data() + static_cast<size_t>(r) * static_cast<size_t>(top_k);
        int32_t* id = ids.data() + static_cast<size_t>(r) * static_cast<size_t>(top_k);
        for (int k = 0; k < top_k; ++k) w[k] = c[k].value, id[k] = c[k].expert;
        if (!renorm) continue;
        double s = 0.0;
        for (int k = 0; k < top_k; ++k) s += static_cast<double>(w[k]);
        s = std::max(s, 0x1p-14);
        for (int k = 0; k < top_k; ++k) w[k] = static_cast<float>(static_cast<double>(w[k]) / s);
    }
    return true;
}

}  // namespace basalt::models::qwen4exp
