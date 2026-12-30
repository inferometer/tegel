// src/model/window_prices.cpp - see window_prices.hpp.
#include "model/window_prices.hpp"

#include <algorithm>
#include <chrono>

namespace basalt::model {

namespace {

constexpr int kBehind = 256;                                   // the prompt's tokens
constexpr int kWidths[] = {1, 2, 3, 4, 6, 8, 9, 12, 16, 24, 32};   // 8 and 9: where kernels made for a few rows end

double ms_since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }

}  // namespace

int WindowPrices::shape(double* check_out, double* rest_out, int n) const {
    const int rows = std::min(n, static_cast<int>(check.size()));
    for (int t = 0; t < rows; ++t) check_out[t] = check[static_cast<size_t>(t)], rest_out[t] = t == 0 ? 0.0 : draft;
    return rows;
}

bool time_windows(Conversation& c, int widest, WindowPrices& out) {
    out = {};
    std::vector<int> widths;
    for (const int w : kWidths)
        if (w < widest) widths.push_back(w);
    widths.push_back(widest);
    const int64_t steps = 2 * static_cast<int64_t>(widths.size()) + 2;   // each keeps a row
    const int behind = static_cast<int>(std::min<int64_t>({kBehind, c.feed_rows(), c.max_context() - steps - 2 * widest - 1}));
    if (widest < 2 || behind < 1) return true;
    const auto from = std::chrono::steady_clock::now();
    // every row another token, as a text's: the same ones again would find their experts on the card
    std::vector<int32_t> tokens(static_cast<size_t>(std::max(behind, widest)));
    size_t made_up = 0;
    const auto next = [&](int n) {
        for (int i = 0; i < n; ++i) tokens[static_cast<size_t>(i)] = static_cast<int32_t>((1000 + made_up++ * 7919) % static_cast<size_t>(c.vocab()));
        return tokens.data();
    };
    // a window's rows are all picked from
    const auto window = [&](int rows) {
        if (!c.feed(next(rows), rows, false)) return false;
        for (int r = 0; r < rows; ++r) {
            int32_t token = -1;
            ShortList list;
            if (!c.likeliest(r, token) || (token < 0 && !c.shortlist(r, 1, 0.0f, list))) return false;
        }
        return c.settle();
    };
    // read as a long prompt is, whose kernels are the fast ones; the first window pays for more than itself
    c.reading(behind, true);
    if (!c.reset() || !c.feed(next(behind), behind, true) || !c.settle() || !window(1)) return false;
    std::vector<double> timed(widths.size(), 0.0);
    for (int pass = 0; pass < 2; ++pass)
        for (size_t i = 0; i < widths.size(); ++i) {
            const int64_t at = c.position();
            const auto t0 = std::chrono::steady_clock::now();
            if (!window(widths[i])) return false;
            const double took = ms_since(t0);
            if (pass > 0) out.apart = std::max(out.apart, std::abs(took - timed[i]) / std::min(took, timed[i]));
            timed[i] = pass == 0 ? took : std::min(timed[i], took);
            if (!c.keep(at + 1)) return false;
        }
    if (c.drafts()) {
        std::vector<int32_t> ids(static_cast<size_t>(widest));
        std::vector<float> chance(ids.size());
        for (int pass = 0, made = 0; pass < 2; ++pass) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!c.draft(*next(1), widest - 1, [](int, int) { return true; }, ids.data(), chance.data(), made)) return false;
            const double took = ms_since(t0);
            out.draft = pass == 0 ? took : std::min(out.draft, took);
        }
    }
    if (!c.reset()) return false;
    out.check.resize(static_cast<size_t>(widest));
    for (size_t i = 0, t = 1; i < widths.size(); ++i)
        for (; t <= static_cast<size_t>(widths[i]); ++t) {
            const double lo = i == 0 ? timed[0] : timed[i - 1], w0 = i == 0 ? 1.0 : widths[i - 1];
            out.check[t - 1] = i == 0 ? timed[0] : lo + (timed[i] - lo) * (static_cast<double>(t) - w0) / (widths[i] - w0);
        }
    out.seconds = ms_since(from) / 1e3;
    return true;
}

}  // namespace basalt::model
