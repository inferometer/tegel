// src/model/host_sampler.cpp - see host_sampler.hpp.
#include "model/host_sampler.hpp"

#include "basalt/kernels/logprobs.hpp"
#include "basalt/platform/compiler.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <utility>

namespace basalt::model {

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

bool takes_best(const kernels::SamplerParams& p) { return p.greedy || p.temperature <= 0.0f; }

/// The tokens before the pick that the penalties count.
int penalty_window(const kernels::SamplerParams& p, const HostDraw& d) {
    return d.history != nullptr ? std::min(p.penalty_last_n, d.history_len) : 0;
}

/// Whether min_p alone may end the list of tokens a draw is among: the sum of all the others is then not needed.
constexpr int kMinPList = 256;   // tokens that nearly always hold all that reach a usual min_p
bool ends_by_min_p(const kernels::SamplerParams& p) {
    return !takes_best(p) && p.min_p > 0.0f && p.top_p >= 1.0f && (p.top_k <= 0 || p.top_k > kMinPList);
}

constexpr int kLanes = 8, kBlock = 512;

/// exp(x) for x <= 0, zero under -700: plain arithmetic, so that a loop over it runs in vector registers.
inline double exp_neg(double x) {
    const double c = x > -700.0 ? x : -700.0;
    const double shifted = c * 1.4426950408889634 + 0x1.8p52, n = shifted - 0x1.8p52;
    const double r = (c - n * 0x1.62e42feep-1) - n * 0x1.a39ef35793c76p-33;
    double e = 1.0 / 479001600 * r + 1.0 / 39916800;
    e = e * r + 1.0 / 3628800;
    e = e * r + 1.0 / 362880;
    e = e * r + 1.0 / 40320;
    e = e * r + 1.0 / 5040;
    e = e * r + 1.0 / 720;
    e = e * r + 1.0 / 120;
    e = e * r + 1.0 / 24;
    e = e * r + 1.0 / 6;
    e = e * r + 0.5;
    e = (e * r + 1.0) * r + 1.0;
    const double scaled = std::bit_cast<double>(std::bit_cast<uint64_t>(e) + (std::bit_cast<uint64_t>(shifted) << 52));
    return x > -700.0 ? scaled : 0.0;
}

float largest(const float* l, int n) {
    float m[kLanes];
    std::fill_n(m, kLanes, -INFINITY);
    int v = 0;
    for (; v + kLanes <= n; v += kLanes)
        for (int j = 0; j < kLanes; ++j) m[j] = l[v + j] > m[j] ? l[v + j] : m[j];
    for (; v < n; ++v) m[0] = l[v] > m[0] ? l[v] : m[0];
    return *std::max_element(m, m + kLanes);
}

/// The tokens best first, ties to the lower id. A draw needs few of them, so they are taken in bands below the best logit.
class Ranked {
public:
    Ranked(const float* l, int n, float top, double temperature)
        : l_(l), n_(n), top_(top), step_(static_cast<float>(8.0 * temperature)) {}

    int32_t at(int i) {
        while (static_cast<int>(order_.size()) <= i) {
            while (heap_.empty()) widen();
            std::pop_heap(heap_.begin(), heap_.end(), After{l_});
            order_.push_back(heap_.back());
            heap_.pop_back();
        }
        return order_[static_cast<size_t>(i)];
    }

private:
    struct After {
        const float* l;
        bool operator()(int32_t a, int32_t b) const { return l[a] != l[b] ? l[a] < l[b] : a > b; }
    };
    void widen() {
        const float above = cut_, next = top_ - step_;
        cut_ = bands_++ < 3 && next < above ? next : -INFINITY;
        step_ *= 4.0f;
        const bool rest = cut_ == -INFINITY;
        for (int from = 0; from < n_; from += kBlock) {
            const int to = std::min(from + kBlock, n_);
            int inside = 0;
            for (int v = from; v < to; ++v) inside += static_cast<int>(rest || l_[v] >= cut_) & static_cast<int>(!(l_[v] >= above));
            if (inside == 0) continue;
            for (int v = from; v < to; ++v)
                if ((rest || l_[v] >= cut_) && !(l_[v] >= above)) heap_.push_back(v);
        }
        std::make_heap(heap_.begin(), heap_.end(), After{l_});
    }

    const float* l_;
    int n_;
    float top_, step_, cut_ = INFINITY;
    int bands_ = 0;
    std::vector<int32_t> heap_, order_;
};

/// The logits a draw is made from, in `own` where they are not the row's.
const float* changed(const float* logits, int n_vocab, const kernels::SamplerParams& p, const HostDraw& d, std::vector<float>& own) {
    const int window = penalty_window(p, d);
    if (d.bias == nullptr && d.allow_mask == nullptr && window <= 0) return logits;
    own.assign(logits, logits + n_vocab);
    if (d.bias != nullptr)
        for (int v = 0; v < n_vocab; ++v) own[static_cast<size_t>(v)] += d.bias[v];
    if (d.allow_mask != nullptr)
        for (int v = 0; v < n_vocab; ++v)
            if (((d.allow_mask[v >> 5] >> (v & 31)) & 1u) == 0) own[static_cast<size_t>(v)] = -INFINITY;
    std::map<int32_t, int> counts;
    for (int i = d.history_len - window; i < d.history_len; ++i)
        if (d.history[i] >= 0 && d.history[i] < n_vocab) ++counts[d.history[i]];
    for (const auto& [v, count] : counts) {
        float& l = own[static_cast<size_t>(v)];
        l = l <= 0.0f ? l * p.penalty_repeat : l / p.penalty_repeat;
        l -= static_cast<float>(count) * p.penalty_freq + p.penalty_present;
    }
    return own.data();
}

}  // namespace

std::string host_sampler_refusal(const kernels::SamplerParams& p) {
    if (takes_best(p)) return {};
    const char* field = p.think_temperature >= 0.0f               ? "thinking_temperature"
                        : p.tfs_z > 0.0f && p.tfs_z < 1.0f         ? "tfs"
                        : p.typical_p > 0.0f && p.typical_p < 1.0f ? "typical"
                        : p.top_a > 0.0f                           ? "top_a"
                        : p.xtc_prob > 0.0f                        ? "xtc_probability"
                        : p.dyna_low != p.dyna_high                ? "dynatemp_min, dynatemp_max"
                        : p.smooth_factor != 0.0f                  ? "smoothing_factor"
                                                                   : nullptr;
    return field != nullptr ? std::string(field) + ": not available for this model on this card" : std::string();
}

/// A million or more operations a draw, hence the build for AVX2 beside the plain one.
BASALT_ALSO_AVX2
double softmax_sum(const float* l, int n, double top, double temperature) {
    double lane[kLanes] = {}, w[kBlock];
    for (int from = 0; from < n; from += kBlock) {
        const int m = std::min(kBlock, n - from);
        for (int i = 0; i < m; ++i) w[i] = exp_neg((static_cast<double>(l[from + i]) - top) / temperature);
        std::fill(w + m, w + kBlock, 0.0);
        for (int i = 0; i < kBlock; i += kLanes)
            for (int j = 0; j < kLanes; ++j) lane[j] += w[i + j];
    }
    double sum = 0.0;
    for (const double x : lane) sum += x;
    return sum;
}

bool sample_host(const float* logits, int n_vocab, const kernels::SamplerParams& p, const HostDraw& d, int32_t& token,
                 std::string& err) {
    const bool greedy = takes_best(p);
    if (std::string lacks = host_sampler_refusal(p); !lacks.empty()) {
        err = std::move(lacks);
        return false;
    }
    std::vector<float> own;
    logits = changed(logits, n_vocab, p, d, own);
    const float highest = largest(logits, n_vocab);
    if (!std::isfinite(highest)) {
        err = "no token is left to draw";
        return false;
    }
    if (greedy) {
        token = static_cast<int32_t>(std::find(logits, logits + n_vocab, highest) - logits);
        return true;
    }

    const double top = highest, temperature = p.temperature;
    const auto weight = [&](int32_t v) { return exp_neg((static_cast<double>(logits[v]) - top) / temperature); };
    Ranked ranked(logits, n_vocab, highest, temperature);
    const auto at = [&](int i) { return ranked.at(i); };

    const int listed = kernels::sampler_list_len(p.top_k, n_vocab);
    double total = 0.0;
    if (listed < n_vocab)
        for (int i = 0; i < listed; ++i) total += weight(at(i));
    else if (p.top_p < 1.0f || p.min_p <= 0.0f)   // min_p alone needs no sum of all
        total = softmax_sum(logits, n_vocab, top, temperature);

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

void logprobs_host(const float* logits, int n_vocab, int32_t pick, int top, float* out) {
    const float peak = *std::max_element(logits, logits + n_vocab);
    double sum = 0.0;
    for (int v = 0; v < n_vocab; ++v) sum += std::exp(static_cast<double>(logits[v]) - peak);
    const float norm = static_cast<float>(peak + std::log(sum));
    out[0] = logits[pick] - norm;
    out[1] = norm;
    top = std::min(top, kernels::kLogprobMaxTop);
    std::vector<int32_t> ids(static_cast<size_t>(n_vocab));
    std::iota(ids.begin(), ids.end(), 0);
    const int listed = std::min(top, n_vocab);
    std::partial_sort(ids.begin(), ids.begin() + listed, ids.end(),
                      [&](int32_t a, int32_t b) { return logits[a] != logits[b] ? logits[a] > logits[b] : a < b; });
    for (int j = 0; j < top; ++j) {
        const int32_t id = j < listed ? ids[static_cast<size_t>(j)] : -1;
        std::memcpy(out + 2 + 2 * j, &id, sizeof id);
        out[3 + 2 * j] = id >= 0 ? logits[id] - norm : -INFINITY;
    }
}

void join_share(ShortList& l, const ShortList& next) {
    if (l.ids.empty()) return void(l = next);
    if (next.ids.empty()) return;
    const float bound = std::max(*std::min_element(l.logits.begin(), l.logits.end()), *std::min_element(next.logits.begin(), next.logits.end()));
    ShortList both;
    for (const ShortList* s : {static_cast<const ShortList*>(&l), &next})
        for (size_t i = 0; i < s->ids.size(); ++i)
            if (s->logits[i] >= bound) both.ids.push_back(s->ids[i]), both.logits.push_back(s->logits[i]);
    l = std::move(both);
}

int short_list_len(const kernels::SamplerParams& p, const HostDraw& d, int n_vocab) {
    const bool by_min_p = ends_by_min_p(p);
    const int k = takes_best(p) ? 1 : by_min_p ? kMinPList : p.top_k;
    if (d.bias != nullptr || d.allow_mask != nullptr || k <= 0) return 0;
    int lowered = 0;   // penalised tokens, each of which may leave its place to the next one
    if (const int window = penalty_window(p, d); window > 0) {
        if (!(p.penalty_repeat >= 1.0f && p.penalty_freq >= 0.0f && p.penalty_present >= 0.0f)) return 0;   // may raise any token
        std::vector<int32_t> seen(d.history + d.history_len - window, d.history + d.history_len);
        std::sort(seen.begin(), seen.end());
        lowered = static_cast<int>(std::unique(seen.begin(), seen.end()) - seen.begin());
    }
    // one more than top_k: sample_host adds up a whole row in another order.  sample_short sees where min_p ends a list.
    const int n = by_min_p ? k : k + 1 + lowered;
    return n < n_vocab ? n : 0;
}

bool sample_short(const ShortList& l, const kernels::SamplerParams& p, const HostDraw& d, int32_t& token, std::string& err) {
    HostDraw listed = d;
    std::vector<int32_t> history;
    if (const int window = penalty_window(p, d); window > 0) {
        history.reserve(static_cast<size_t>(window));
        for (int i = d.history_len - window; i < d.history_len; ++i) {
            const auto at = std::lower_bound(l.ids.begin(), l.ids.end(), d.history[i]);
            history.push_back(at != l.ids.end() && *at == d.history[i] ? static_cast<int32_t>(at - l.ids.begin()) : -1);
        }
        listed.history = history.data();
        listed.history_len = window;
    }
    const int n = static_cast<int>(l.logits.size());
    if (ends_by_min_p(p) && n > 0) {
        // Penalties only lower a token here, so none beyond the list is above the list's lowest logit before them.
        std::vector<float> own;
        const double top = largest(changed(l.logits.data(), n, p, listed, own), n);
        const double least = *std::min_element(l.logits.begin(), l.logits.end());
        constexpr double kRounding = 1e-9;   // far above that of two weights
        if (top < least || !(exp_neg((least - top) / static_cast<double>(p.temperature)) < static_cast<double>(p.min_p) * (1.0 - kRounding))) {
            token = -1;
            return true;
        }
    }
    if (!sample_host(l.logits.data(), n, p, listed, token, err)) return false;
    token = l.ids[static_cast<size_t>(token)];
    return true;
}

}  // namespace basalt::model
