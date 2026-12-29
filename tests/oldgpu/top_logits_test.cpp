// tests/oldgpu/top_logits_test.cpp - the lists of the highest logits, and the host sampler's picks from them, against the
// whole rows.  On every visible card; exit 77 without one.
#include "model/host_sampler.hpp"
#include "oldgpu/top_logits.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace basalt::oldgpu;
using basalt::kernels::SamplerParams;
using basalt::model::HostDraw;
using basalt::model::ShortList;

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

std::mt19937 rng(20261225);

/// Rows as a head gives them, and rows that are hard on the lists.
std::vector<float> row_of(int kind, int cols) {
    std::normal_distribution<float> bell(0.0f, 2.5f);
    std::vector<float> x(static_cast<size_t>(cols));
    for (float& v : x) v = bell(rng);
    if (kind == 0) for (int i = 0; i < 30; ++i) x[rng() % x.size()] = 12.0f + bell(rng);   // a few likely tokens
    if (kind == 1) for (float& v : x) v = std::round(v * 4.0f) / 4.0f;                      // many ties, zeros of both signs
    if (kind == 2) for (float& v : x) v = -1.0f - std::fabs(v);
    if (kind == 3) std::sort(x.begin(), x.end(), std::greater<>());                         // the highest side by side
    return x;
}

struct Card {
    cudaStream_t stream = nullptr;
    float *x = nullptr, *scratch = nullptr;
    TopLogit* list = nullptr;
    Card() {
        cu(cudaStreamCreate(&stream), "stream");
        cu(cudaMalloc(reinterpret_cast<void**>(&x), 4 * sizeof(float) * kTopCols), "rows");
        cu(cudaMalloc(reinterpret_cast<void**>(&scratch), 4 * sizeof(float) * kTopScratch), "scratch");
        cu(cudaMalloc(reinterpret_cast<void**>(&list), 4 * sizeof(TopLogit) * static_cast<size_t>(top_room(kMostTop))), "list");
    }
    ~Card() { cudaFree(x), cudaFree(scratch), cudaFree(list), cudaStreamDestroy(stream); }
    void rows(const std::vector<float>& all) { cu(cudaMemcpy(x, all.data(), all.size() * sizeof(float), cudaMemcpyHostToDevice), "upload"); }
    std::vector<TopLogit> top(int rows, int cols, int n, float temperature = 0.0f) {
        cu(top_logits(x, rows, cols, n, temperature, list, scratch, stream), "top_logits");
        std::vector<TopLogit> l(static_cast<size_t>(rows * top_room(n)));
        cu(cudaStreamSynchronize(stream), "top_logits");
        cu(cudaMemcpy(l.data(), list, l.size() * sizeof(TopLogit), cudaMemcpyDeviceToHost), "readback");
        return l;
    }
};

/// Row r's list by ascending index; empty when it was cut short.
ShortList listed(const std::vector<TopLogit>& all, int r, int n) {
    ShortList s;
    (void) basalt::oldgpu::add_listed(all.data() + r * top_room(n), n, 0, s);
    return s;
}

void test_lists(Card& card) {
    for (const int cols : {1, 63, 4097, 15520, 248320, kTopCols})
        for (const int n : {1, 2, 21, 65, 200, kMostTop}) {
            std::vector<float> all;
            for (int kind = 0; kind < 4; ++kind) {
                const std::vector<float> x = row_of(kind, cols);
                all.insert(all.end(), x.begin(), x.end());
            }
            card.rows(all);
            const float temperature = n == 1 ? 0.0f : 20.0f / static_cast<float>(n + 10);
            const std::vector<TopLogit> got = card.top(4, cols, n, temperature);
            for (int r = 0; r < 4; ++r) {
                const std::string what = "row kind " + std::to_string(r) + ", " + std::to_string(cols) + " values, highest " + std::to_string(n);
                const float* x = all.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
                const TopLogit* head = got.data() + r * top_room(n);
                const long long from = std::count_if(x, x + cols, [&](float v) { return v >= head->value; });
                check(head->index == from && from >= std::min(n, cols), what + ": as many values as there are from the lowest on");
                if (r == 0 && n <= basalt::oldgpu::most_top(cols)) check(head->index <= top_room(n) - kTopHead, what + ": a usual row has room");
                const ShortList s = listed(got, r, n);
                bool same = true;
                for (size_t i = 0; i < s.ids.size(); ++i)
                    same = same && (i == 0 || s.ids[i] > s.ids[i - 1]) && s.logits[i] == x[s.ids[i]] && s.logits[i] >= head->value;
                check(same, what + ": the values with their indices");
                double sum = 0.0;
                for (int i = cols; temperature > 0.0f && i-- > 0;) sum += std::exp((static_cast<double>(x[i]) - head->value) / temperature);
                if (std::isfinite(head->value))   // there is none to refer to in a row with fewer groups than n
                    check(std::fabs(std::bit_cast<double>(head[1]) - sum) <= 1e-11 * sum, what + ": the sum of the weights");
            }
        }
}

/// The same picks from the lists as from the whole rows, over many draws and settings.
void test_picks(Card& card) {
    constexpr int kCols = 248320, kDraws = 100;
    int drawn = 0, lists = 0, picks = 0, undecided = 0;
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::vector<int> seen;
    for (int round = 0; round < 60; ++round) {
        const std::vector<float> x = row_of(round % 3, kCols);
        card.rows(x);
        std::vector<int32_t> order(kCols);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + 100, order.end(), [&](int32_t a, int32_t b) { return x[static_cast<size_t>(a)] > x[static_cast<size_t>(b)]; });
        SamplerParams p;
        p.top_k = std::vector<int>{1, 20, 40, 64, 200}[rng() % 5];
        p.top_p = rng() % 3 == 0 ? 1.0f : 0.5f + 0.5f * u(rng);
        p.min_p = rng() % 3 == 0 ? 0.2f * u(rng) : 0.0f;
        p.temperature = 0.2f + 1.5f * u(rng);
        p.seed = rng();
        std::vector<int32_t> history(80, -1);
        HostDraw d;
        if (round % 2 == 1) {   // likely tokens among the penalised ones
            for (size_t i = 20; i < history.size(); ++i) history[i] = i % 2 == 0 ? order[rng() % 100] : static_cast<int32_t>(rng() % kCols);
            d.history = history.data(), d.history_len = static_cast<int>(history.size());
            p.penalty_last_n = 64, p.penalty_repeat = 1.0f + 0.3f * u(rng), p.penalty_freq = u(rng), p.penalty_present = 1.5f * u(rng);
            p.greedy = round % 10 == 1;
        }
        if (round % 4 == 2) p.top_k = 0;
        const int n = basalt::model::short_list_len(p, d, kCols);
        check(n > 0 && n <= kMostTop, "these settings take a list");
        const ShortList list = listed(card.top(1, kCols, n, basalt::model::needs_sums(p) ? p.temperature : 0.0f), 0, n);
        if (list.ids.empty()) continue;   // cut short by ties: the runtime takes the whole row
        ++lists;
        seen.assign(kCols, 0);
        for (int i = 0; i < kDraws; ++i, ++drawn) {
            p.counter = static_cast<uint64_t>(i);
            int32_t whole = -1, part = -2;
            std::string err;
            const bool ok = basalt::model::sample_host(x.data(), kCols, p, d, whole, err) && basalt::model::sample_short(list, p, d, part, err);
            if (ok && part == -1 && p.top_k == 0) {
                ++undecided;
                continue;
            }
            if (!ok || whole != part) {
                check(false, "round " + std::to_string(round) + ": the pick from the list is the whole row's");
                break;
            }
            picks += seen[static_cast<size_t>(whole)]++ == 0;
        }
    }
    check(lists >= 30, "most rounds had a list");
    std::printf("  %d draws from %d lists, %d of them left to the row, %d different picks a list on average\n", drawn, lists, undecided, picks / std::max(lists, 1));
}

/// No token from a row with a value that is no number: the list leaves it to the whole row, or either refuses.
void test_invalid(Card& card) {
    constexpr int kCols = 248320;
    for (const float bad : {NAN, INFINITY})
        for (const bool all : {false, true})
            for (const float temperature : {0.0f, 0.8f}) {
                std::vector<float> x = row_of(0, kCols);
                if (all) std::fill(x.begin(), x.end(), bad);
                else x[123457] = bad;
                card.rows(x);
                SamplerParams p;
                p.top_k = 20, p.temperature = 0.8f;
                HostDraw d;
                const std::string what = std::string(all ? "a row of " : "a row with a ") + (std::isnan(bad) ? "NaN" : "infinity");
                int32_t token = -1;
                std::string err;
                const ShortList list = listed(card.top(1, kCols, 21, temperature), 0, 21);
                if (!list.ids.empty()) check(!basalt::model::sample_short(list, p, d, token, err) || token == -1, what + ": no pick from its list");
                for (const bool greedy : {false, true}) {
                    p.greedy = greedy, err.clear();
                    check(!basalt::model::sample_host(x.data(), kCols, p, d, token, err) && err.find("checksum") != std::string::npos, what + ": no pick from it, and why");
                }
            }
}

/// Settings that no short list serves.
void test_whole_rows() {
    SamplerParams p;
    const std::vector<float> bias(100, 0.0f);
    const std::vector<uint32_t> mask(4, ~0u);
    const int32_t history[4] = {1, 2, 2, -1};
    HostDraw d;
    p.top_k = 20;
    check(basalt::model::short_list_len(p, d, 100) == 21, "top_k and one more");
    d.history = history, d.history_len = 4, p.penalty_last_n = 4, p.penalty_present = 1.0f;
    check(basalt::model::short_list_len(p, d, 100) == 23, "and one for each penalised token, counted once");
    p.penalty_present = -1.0f;
    check(basalt::model::short_list_len(p, d, 100) == 0, "a penalty that raises tokens takes the row");
    p.penalty_present = 1.0f, p.top_k = 0;
    check(basalt::model::short_list_len(p, d, 1000) > 0, "penalties without a top_k take a list too");
    d = {}, p.penalty_present = 0.0f;
    check(basalt::model::short_list_len(p, d, 1000) > 0 && basalt::model::needs_sums(p), "no top_k takes a list with its sum");
    p.top_k = 99;
    check(basalt::model::short_list_len(p, d, 100) == 0, "a list as long as the row is the row");
    p.top_k = 20, d.bias = bias.data();
    check(basalt::model::short_list_len(p, d, 100) == 0, "a bias takes the row");
    d.bias = nullptr, d.allow_mask = mask.data();
    check(basalt::model::short_list_len(p, d, 100) == 0, "a mask takes the row");
}

void bench(Card& card, int cols) {
    card.rows(row_of(0, cols));
    for (const auto& [n, temperature] : {std::pair{21, 0.0f}, {200, 0.0f}, {256, 0.8f}}) {
        double best = 1e9;
        for (int round = 0; round < 20; ++round) {
            cudaEvent_t a, b;
            cu(cudaEventCreate(&a), "event"), cu(cudaEventCreate(&b), "event");
            cu(cudaEventRecord(a, card.stream), "event");
            for (int i = 0; i < 20; ++i) cu(top_logits(card.x, 1, cols, n, temperature, card.list, card.scratch, card.stream), "top_logits");
            cu(cudaEventRecord(b, card.stream), "event"), cu(cudaEventSynchronize(b), "event");
            float ms = 0.0f;
            cu(cudaEventElapsedTime(&ms, a, b), "event");
            best = std::min(best, static_cast<double>(ms) * 1000.0 / 20.0);
            cudaEventDestroy(a), cudaEventDestroy(b);
        }
        std::printf("  bench highest %d of %d%s: %.1f us, %.0f GB/s\n", n, cols, temperature > 0.0f ? " and the sum" : "", best, 2.0 * cols * sizeof(float) / best / 1e3);
    }
}

}  // namespace

int main() {
    test_whole_rows();
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) {
        std::printf("top_logits_test: no card\n");
        return failures == 0 ? 77 : 1;
    }
    for (int c = 0; c < cards; ++c) {
        cu(cudaSetDevice(c), "cudaSetDevice");
        cudaDeviceProp prop;
        cu(cudaGetDeviceProperties(&prop, c), "properties");
        std::printf("card %d: %s\n", c, prop.name);
        Card card;
        test_lists(card);
        test_picks(card);
        test_invalid(card);
        bench(card, 248320);
    }
    std::printf("top_logits_test: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
