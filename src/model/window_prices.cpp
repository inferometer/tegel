// src/model/window_prices.cpp - see window_prices.hpp.
#include "model/window_prices.hpp"

#include "basalt/core/pinned.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace basalt::model {

namespace {

constexpr int kBehind = 256;                                   // the prompt's tokens
constexpr int kWidths[] = {1, 2, 3, 4, 6, 8, 9, 12, 16, 24, 32};   // 8 and 9: where kernels made for a few rows end

/// The middle one of the times, the faster one of two.
double middle(std::vector<double> t) {
    const auto at = t.begin() + static_cast<std::ptrdiff_t>((t.size() - 1) / 2);
    std::nth_element(t.begin(), at, t.end());
    return *at;
}

double ms_since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }

constexpr const char* kHead = "basalt window prices 1";

std::string hex(uint64_t v) {
    char s[17];
    std::snprintf(s, sizeof s, "%016llx", static_cast<unsigned long long>(v));
    return s;
}

std::string sum_of(const std::string& text) { return hex(core::fnv1a64(reinterpret_cast<const uint8_t*>(text.data()), text.size())); }

// The whole lines of the file, oldest first: `key drafter rows ms ... more ... sum`: `rows` times, then the model's own, and the sum
// over all before it.
std::vector<std::string> kept_lines(const std::string& file) {
    std::vector<std::string> lines;
    std::FILE* f = platform::open_file_utf8(file, "rb");
    if (f == nullptr) return lines;
    std::string text(static_cast<size_t>(64) << 10, '\0');
    text.resize(std::fread(text.data(), 1, text.size(), f));
    std::fclose(f);
    std::istringstream in(text);
    std::string line;
    if (!std::getline(in, line) || line != kHead) return lines;
    while (std::getline(in, line)) {
        const size_t at = line.rfind(' ');
        if (at != std::string::npos && line.substr(at + 1) == sum_of(line.substr(0, at))) lines.push_back(line.substr(0, at));
    }
    return lines;
}

}  // namespace

int WindowPrices::shape(double* check_out, double* rest_out, int n) const {
    const int rows = std::min(n, static_cast<int>(check.size()));
    for (int t = 0; t < rows; ++t) check_out[t] = check[static_cast<size_t>(t)], rest_out[t] = t == 0 ? 0.0 : draft;
    return rows;
}

bool time_windows(Conversation& c, int widest, WindowPrices& out, int times) {
    out = {};
    std::vector<int> widths;
    for (const int w : kWidths)
        if (w < widest) widths.push_back(w);
    widths.push_back(widest);
    const int64_t steps = times * static_cast<int64_t>(widths.size()) + 2;   // each keeps a row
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
    std::vector<std::vector<double>> took(widths.size());
    std::vector<double> drafted;
    std::vector<int32_t> ids(static_cast<size_t>(widest));
    std::vector<float> chance(ids.size());
    for (int pass = 0, made = 0; pass < times; ++pass)
        for (size_t i = 0; i < widths.size(); ++i) {
            const int64_t at = c.position();
            const auto t0 = std::chrono::steady_clock::now();
            if (!window(widths[i])) return false;
            took[i].push_back(ms_since(t0));
            if (!c.keep(at + 1)) return false;
            if (!c.drafts()) continue;
            const auto t1 = std::chrono::steady_clock::now();   // with the window's rows on their way into the drafter's context
            if (!c.draft(*next(1), widest - 1, [](int, int) { return true; }, ids.data(), chance.data(), made)) return false;
            drafted.push_back(ms_since(t1));
        }
    if (!c.reset()) return false;
    std::vector<double> timed;
    for (const std::vector<double>& t : took) {
        const auto [least, most] = std::minmax_element(t.begin(), t.end());
        out.apart = std::max(out.apart, (*most - *least) / *least);
        timed.push_back(middle(t));
    }
    if (!drafted.empty()) out.draft = middle(drafted);
    out.check.resize(static_cast<size_t>(widest));
    for (size_t i = 0, t = 1; i < widths.size(); ++i)
        for (; t <= static_cast<size_t>(widths[i]); ++t) {
            const double lo = i == 0 ? timed[0] : timed[i - 1], w0 = i == 0 ? 1.0 : widths[i - 1];
            out.check[t - 1] = i == 0 ? timed[0] : lo + (timed[i] - lo) * (static_cast<double>(t) - w0) / (widths[i] - w0);
        }
    out.seconds = ms_since(from) / 1e3;
    return true;
}

bool read_prices(const std::string& file, const std::string& of, int widest, WindowPrices& out) {
    const std::string key = sum_of(of);
    for (const std::string& line : kept_lines(file)) {
        std::istringstream in(line);
        std::string whose;
        WindowPrices p;
        size_t rows = 0;
        in >> whose >> p.draft >> rows;
        for (double v; in >> v;) (p.check.size() < rows ? p.check : p.more).push_back(v);
        const bool sound = in.eof() && p.draft >= 0.0 && std::all_of(p.check.begin(), p.check.end(), [](double ms) { return ms > 0.0; });
        if (whose != key || !sound || rows != static_cast<size_t>(widest) || p.check.size() != rows) continue;
        out = std::move(p), out.kept = true;
        return true;
    }
    return false;
}

bool write_prices(const std::string& file, const std::string& of, const WindowPrices& prices) {
    const std::string key = sum_of(of);
    std::vector<std::string> lines = kept_lines(file);
    std::erase_if(lines, [&](const std::string& line) { return line.starts_with(key + ' '); });
    std::string line = key;
    char ms[32];
    std::snprintf(ms, sizeof ms, " %.6g", prices.draft);
    line += ms + (' ' + std::to_string(prices.check.size()));
    for (const std::vector<double>* v : {&prices.check, &prices.more})
        for (const double t : *v) std::snprintf(ms, sizeof ms, " %.6g", t), line += ms;
    lines.push_back(line);
    if (lines.size() > static_cast<size_t>(kKeptLines)) lines.erase(lines.begin(), lines.end() - kKeptLines);
    std::string text = std::string(kHead) + '\n';
    for (const std::string& l : lines) text += l + ' ' + sum_of(l) + '\n';
    const std::string made = file + "." + std::to_string(platform::process_id());   // whole or not at all, also with two starts at once
    std::FILE* f = platform::open_file_utf8(made, "wb");
    if (f == nullptr) return false;
    const bool all = std::fwrite(text.data(), 1, text.size(), f) == text.size();
    if (std::fclose(f) == 0 && all && platform::rename_replace(made, file)) return true;
    platform::remove_file(made);
    return false;
}

bool window_prices(Conversation& c, int widest, const std::string& file, const std::string& of, WindowPrices& out,
                   const std::function<bool(std::vector<double>&, bool)>& learned) {
    if (!file.empty() && read_prices(file, of, widest, out) && (!learned || learned(out.more, true))) return true;
    if (!time_windows(c, widest, out)) return false;
    if (learned) learned(out.more, false);
    out.kept = !file.empty() && !out.check.empty() && write_prices(file, of, out);
    return true;
}

std::string prices_text(const WindowPrices& p, const std::string& file) {
    const std::string rows = "a step with 1 to " + std::to_string(p.check.size()) + " rows and the drafter's pass";
    if (p.kept && p.seconds == 0.0) return rows + " as an earlier start timed them (" + file + ")";
    char took[96];
    std::snprintf(took, sizeof took, " timed in %.2f s, two times of a width at most %.1f %% apart", p.seconds, p.apart * 100.0);
    return rows + took + (p.kept ? "; kept for the next start in " + file : file.empty() ? "" : "; " + file + " cannot be written, so the next start times them again");
}

}  // namespace basalt::model
