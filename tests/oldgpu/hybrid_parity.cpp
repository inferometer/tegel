// tests/oldgpu/hybrid_parity.cpp - the gated delta net, the attention and the joining kernels of src/oldgpu against FP64, on every
// visible card, and the bits of rows that come in one call or in several.
#include "oldgpu/attend.hpp"
#include "oldgpu/blocks.hpp"
#include "backend/common/mx_gemm.hpp"
#include "oldgpu/gdn.hpp"
#include "oldgpu/gdn_chunk.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {
namespace gdn = basalt::oldgpu::gdn;
namespace attention = basalt::oldgpu::attention;
using Floats = std::vector<float>;
using Doubles = std::vector<double>;

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) ++failures;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n;
    explicit Dev(size_t count) : n(count) {
        if (cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)) != cudaSuccess) std::printf("out of device memory\n"), std::exit(1);
        cudaMemset(p, 0, n * sizeof(T));
    }
    explicit Dev(const std::vector<T>& v) : Dev(v.size()) { cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice); }
    Dev(const Dev&) = delete;
    ~Dev() { cudaFree(p); }
    std::vector<T> host() const {
        std::vector<T> v(n);
        cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
        return v;
    }
};

/// The first card's values under each name; a later card's are the same bits. The checksum compares cards of different machines.
std::map<std::string, Floats> seen;
void expect_same_on_cards(const Floats& got, const std::string& what) {
    uint64_t sum = 0;
    for (const float x : got) {
        uint32_t bits;
        std::memcpy(&bits, &x, 4);
        sum = (sum ^ bits) * 0x100000001B3ull;
    }
    const auto [at, first] = seen.emplace(what, got);
    char line[32];
    std::snprintf(line, sizeof line, " %016llx", static_cast<unsigned long long>(sum));
    expect(first || got == at->second, what + ": the same bits on every card," + line);
}

std::mt19937 rng;
Floats normal(size_t n, float mean = 0.0f, float spread = 1.0f) {
    std::normal_distribution<float> d(mean, spread);
    Floats v(n);
    for (float& x : v) x = d(rng);
    return v;
}

void expect_near(const Floats& got, const Doubles& want, double bound, const std::string& what) {
    double top = 0, worst = 0;
    for (const double w : want) top = std::max(top, std::fabs(w));
    for (size_t i = 0; i < want.size(); ++i) worst = std::max(worst, std::isfinite(got[i]) ? std::fabs(got[i] - want[i]) : INFINITY);
    char line[160];
    std::snprintf(line, sizeof line, "%s: error %.2g of the largest value", what.c_str(), worst / top);
    expect(got.size() == want.size() && worst <= bound * top, line);
}

double silu(double x) { return x / (1 + std::exp(-x)); }
double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }

void recurrent() {
    gdn::Shape s{2, 6, 1e-6f};
    const int rows = 21, C = s.channels(), V = s.width(), HK = s.k_heads, HV = s.v_heads, D = gdn::kDim;
    const auto at = [](int r, int width, int i) { return static_cast<size_t>(r) * static_cast<size_t>(width) + static_cast<size_t>(i); };
    const Floats raw = normal(at(rows, C, 0)), z = normal(at(rows, V, 0)), ab = normal(at(rows, 2 * HV, 0)), before = normal(s.history_floats());
    const Floats taps = normal(at(C, 4, 0), 0.2f, 0.5f), dt = normal(HV, -3.0f), norm = normal(D, 1.0f, 0.1f);
    Floats a = normal(HV, -4.0f), state = normal(s.state_floats(), 0.0f, 0.1f);
    // the reference
    Doubles S(state.begin(), state.end()), y(at(rows, V, 0));
    const auto value = [&](int r, int c) { return static_cast<double>(r < 0 ? before[at(3 + r, C, c)] : raw[at(r, C, c)]); };
    for (int r = 0; r < rows; ++r) {
        Doubles h(static_cast<size_t>(C));
        for (int c = 0; c < C; ++c) {
            double sum = 0;
            for (int i = 0; i < 4; ++i) sum += value(r - 3 + i, c) * taps[at(c, 4, i)];
            h[static_cast<size_t>(c)] = silu(sum);
        }
        for (int k = 0; k < 2 * HK; ++k) {
            double sum = 0;
            for (int i = 0; i < D; ++i) sum += h[at(k, D, i)] * h[at(k, D, i)];
            for (int i = 0; i < D; ++i) h[at(k, D, i)] /= std::sqrt(sum + s.eps);
        }
        for (int v = 0; v < HV; ++v) {
            const double *q = &h[at(v % HK, D, 0)], *k = &h[at(HK + v % HK, D, 0)], *val = &h[at(2 * HK + v, D, 0)];
            const double decay = std::exp(std::log1p(std::exp(static_cast<double>(ab[at(r, 2 * HV, v)]) + dt[static_cast<size_t>(v)])) * a[static_cast<size_t>(v)]);
            const double beta = sigmoid(ab[at(r, 2 * HV, HV + v)]);
            double square = 0;
            for (int j = 0; j < D; ++j) {
                double sk = 0, o = 0;
                for (int i = 0; i < D; ++i) sk += S[(static_cast<size_t>(i) * HV + v) * D + j] * k[i];
                const double delta = (val[j] - decay * sk) * beta;
                for (int i = 0; i < D; ++i) {
                    double& e = S[(static_cast<size_t>(i) * HV + v) * D + j];
                    e = decay * e + k[i] * delta;
                    o += e * q[i];
                }
                y[at(r, V, v * D + j)] = o / std::sqrt(static_cast<double>(D));
                square += y[at(r, V, v * D + j)] * y[at(r, V, v * D + j)];
            }
            for (int j = 0; j < D; ++j) y[at(r, V, v * D + j)] *= norm[static_cast<size_t>(j)] * silu(z[at(r, V, v * D + j)]) / std::sqrt(square / D + s.eps);
        }
    }
    Dev<float> d_raw(raw), d_z(z), d_ab(ab), d_taps(taps), d_dt(dt), d_a(a), d_norm(norm), d_before(before), d_state(state);
    const gdn::Weights w{d_taps.p, d_dt.p, d_a.p, d_norm.p};
    Dev<float> h(raw.size()), o(y.size()), after(state.size()), last(before.size());
    /// The rows in calls of the sizes in `calls`.
    const auto run = [&](const std::vector<int>& calls) {
        const float *from = d_before.p, *S0 = d_state.p;
        int r = 0;
        for (const int n : calls) {
            gdn::inputs(s, w, d_raw.p + at(r, C, 0), from, n, h.p + at(r, C, 0), nullptr);
            gdn::history(s, d_raw.p + at(r, C, 0), from, n, last.p, nullptr);
            gdn::scan(s, w, h.p + at(r, C, 0), d_ab.p + at(r, 2 * HV, 0), S0, after.p, n, o.p + at(r, V, 0), nullptr);
            gdn::close(s, w, d_z.p + at(r, V, 0), n, o.p + at(r, V, 0), nullptr);
            from = last.p, S0 = after.p, r += n;
        }
    };
    run({rows});
    const Floats y1 = o.host(), s1 = after.host(), l1 = last.host();
    expect_near(y1, y, 3e-5, "gated delta net");
    expect_near(s1, S, 3e-5, "gated delta net, the state after");
    expect_same_on_cards(y1, "gated delta net");
    expect_same_on_cards(s1, "gated delta net, the state after");
    expect(std::memcmp(l1.data(), raw.data() + at(rows - 3, C, 0), l1.size() * 4) == 0, "gated delta net, the history after");
    run({1, 2, 9, 1, 4, 3, 1});
    expect(o.host() == y1 && after.host() == s1 && last.host() == l1, "gated delta net: the same bits in calls of 1, 2, 9, 1, 4, 3 and 1 rows");
    gdn::scan(s, w, h.p, d_ab.p, d_state.p, after.p, rows, nullptr, nullptr);
    expect(after.host() == s1, "gated delta net: the same state without the output");
    if (attention::has_cores()) {   // in chunks of 16 on the FP16 tensor cores: other rounding, and a chunk begins where a call does
        Dev<uint8_t> work(basalt::oldgpu::gdn_chunk_bytes(rows, HK, HV));
        Dev<float> st(state), hist(before), oc(y.size());
        const auto chunks = [&](int from, int n) {
            basalt::oldgpu::gdn_chunk_solve(nullptr, {d_raw.p + at(from, C, 0), reinterpret_cast<const uint8_t*>(d_taps.p), basalt::backend::QuantFormat::F32, 16, hist.p, s.eps,
                                                      d_ab.p + at(from, 2 * HV, 0), d_ab.p + at(from, 2 * HV, HV), d_dt.p, d_a.p, st.p, oc.p + at(from, V, 0), work.p, n, HK, HV,
                                                      2 * HV, true});
            gdn::close(s, w, d_z.p + at(from, V, 0), n, oc.p + at(from, V, 0), nullptr);
        };
        chunks(0, rows);
        const Floats yc = oc.host(), sc = st.host();
        expect_near(yc, y, 2e-3, "gated delta net in chunks");
        expect_near(sc, S, 2e-3, "gated delta net in chunks, the state after");
        expect(hist.host() == l1, "gated delta net in chunks, the history after");
        cudaMemcpy(st.p, state.data(), state.size() * 4, cudaMemcpyHostToDevice), cudaMemcpy(hist.p, before.data(), before.size() * 4, cudaMemcpyHostToDevice);
        chunks(0, 16), chunks(16, rows - 16);
        expect(oc.host() == yc && st.host() == sc && hist.host() == l1, "gated delta net in chunks: the same bits in calls of 16 and 5 rows");
    }
    // A card's share when cards divide the heads: some key heads and the value heads that read them, in their order.
    bool same = true;
    for (int share = 0; share < HK; ++share) {
        const gdn::Shape part{1, HV / HK, s.eps};
        std::vector<int> channels{share, HK + share}, values;
        for (int v = share; v < HV; v += HK) values.push_back(v), channels.push_back(2 * HK + v);
        /// Of rows of `heads` heads of `unit` values each, the heads in `which`.
        const auto of = [](const Floats& all, int heads, int unit, const std::vector<int>& which) {
            Floats out;
            for (size_t row = 0; row < all.size() / (static_cast<size_t>(heads) * unit); ++row)
                for (const int head : which) {
                    const float* from = all.data() + (row * heads + head) * unit;
                    out.insert(out.end(), from, from + unit);
                }
            return out;
        };
        const int heads = 2 * HK + HV, n = part.v_heads;
        Dev<float> p_raw(of(raw, heads, D, channels)), p_z(of(z, HV, D, values)), p_ab(of(ab, HV, 1, values)), p_taps(of(taps, heads, 4 * D, channels));
        Dev<float> p_dt(of(dt, HV, 1, values)), p_a(of(a, HV, 1, values)), p_before(of(before, heads, D, channels)), p_state(of(state, HV, D, values));
        const gdn::Weights pw{p_taps.p, p_dt.p, p_a.p, d_norm.p};
        Dev<float> ph(p_raw.n), po(p_z.n), p_after(p_state.n), p_last(p_before.n);
        gdn::inputs(part, pw, p_raw.p, p_before.p, rows, ph.p, nullptr);
        gdn::history(part, p_raw.p, p_before.p, rows, p_last.p, nullptr);
        gdn::scan(part, pw, ph.p, p_ab.p, p_state.p, p_after.p, rows, po.p, nullptr);
        gdn::close(part, pw, p_z.p, rows, po.p, nullptr);
        same = same && n * HK == HV && po.host() == of(y1, HV, D, values) && p_after.host() == of(s1, HV, D, values) && p_last.host() == of(l1, heads, D, channels);
    }
    expect(same, "gated delta net: a share of the heads alone has the bits it has among all");
}

/// Value d of cell `cell` of a cache read back from the card, in its form.
double held_value(const std::vector<uint16_t>& cache, size_t cell, int d, attention::Cells form) {
    const uint16_t* at = cache.data() + cell * static_cast<size_t>(attention::cell_words(form));
    if (form == attention::Cells::fp16) return __half2float(__ushort_as_half(at[d]));
    return static_cast<double>(reinterpret_cast<const int8_t*>(at)[d]) * __half2float(__ushort_as_half(at[attention::kDim / 2 + d / attention::kGroup]));
}

void attend(int rows, int64_t pos0, attention::Cells form = attention::Cells::fp16) {
    constexpr int D = attention::kDim, heads = 6, kv = 2, per = heads / kv;
    const bool int8 = form == attention::Cells::int8;
    const int64_t cells = pos0 + rows + 5;
    const auto n = [](int64_t v) { return static_cast<size_t>(v); };
    std::vector<float> turn(n(cells) * 64);
    for (int64_t p = 0; p < cells; ++p)
        for (int i = 0; i < 32; ++i) {
            const double angle = static_cast<double>(p) * std::pow(1e7, -i / 32.0);
            turn[n(p * 64 + 2 * i)] = static_cast<float>(std::cos(angle)), turn[n(p * 64 + 2 * i + 1)] = static_cast<float>(std::sin(angle));
        }
    const int64_t all = pos0 + rows;
    const Floats k = normal(n(all * kv * D)), v = normal(n(all * kv * D)), qg = normal(n(static_cast<int64_t>(rows) * heads * 2 * D)), qn = normal(D, 1.0f, 0.2f), kn = normal(D, 1.0f, 0.2f);
    const auto turned = [&](const float* x, const Floats& norm, int64_t pos) {
        Doubles y(D);
        double sum = 0;
        for (int i = 0; i < D; ++i) sum += static_cast<double>(x[i]) * x[i];
        for (int i = 0; i < D; ++i) y[n(i)] = x[i] / std::sqrt(sum / D + 1e-6) * norm[n(i)];
        for (int i = 0; i < 32; ++i) {
            const double c = turn[n(pos * 64 + 2 * i)], s = turn[n(pos * 64 + 2 * i + 1)], a = y[n(i)], b = y[n(i + 32)];
            y[n(i)] = a * c - b * s, y[n(i + 32)] = a * s + b * c;
        }
        return y;
    };
    Dev<float> d_turn(turn), d_k(k), d_v(v), d_qg(qg), d_qn(qn), d_kn(kn);
    Dev<uint16_t> ck(attention::Cache::values(kv, cells, form)), cv(attention::Cache::values(kv, cells, form));
    attention::Shape s;
    s.heads = heads, s.kv_heads = kv, s.eps = 1e-6f, s.turn = d_turn.p, s.rot = 64;
    const attention::Cache c{ck.p, cv.p, cells, 0, 0, form};
    attention::store(s, c, d_k.p, d_v.p, d_kn.p, 0, static_cast<int>(all), nullptr);
    const std::string name = "attention, " + std::to_string(rows) + " rows from position " + std::to_string(pos0) + (int8 ? ", int8 cells" : "");
    // The scores are checked against the keys the card holds: a key may round to the FP16 value beside the reference's, and
    // an int8 cell's is a code times its group's scale, half a scale from the reference at most, the scale no more than the
    // FP16 value above the group's largest / 127.
    const std::vector<uint16_t> held = ck.host(), held_v = cv.host();
    std::vector<Doubles> keys;
    double off = 0;
    for (int64_t i = 0; i < all * kv; ++i) {
        keys.push_back(turned(&k[n(i * D)], kn, i / kv));
        for (int d = 0; d < D; ++d) {
            double& x = keys.back()[n(d)];
            const size_t cell = n(i % kv * cells + i / kv);
            const double h = held_value(held, cell, d, form);
            if (int8) {
                const double scale = __half2float(__ushort_as_half(held[cell * n(attention::cell_words(form)) + n(D / 2 + d / attention::kGroup)]));
                double top = 0;
                for (int j = d / attention::kGroup * attention::kGroup; j < (d / attention::kGroup + 1) * attention::kGroup; ++j) top = std::max(top, std::fabs(keys.back()[n(j)]));
                // d's own value may be the card's already, which is within the group's largest all the same
                off = std::max({off, std::fabs(h - x) - 0.5 * scale * (1 + 1e-6), scale - top / 127 * (1 + 0x1p-9) - 1e-7});
            } else {
                off = std::max(off, std::fabs(h - x) - 0x1p-11 * std::max(std::fabs(x), 0x1p-14));   // past half a step
            }
            x = h;
        }
    }
    char line[64];
    std::snprintf(line, sizeof line, int8 ? ": the keys are codes within half a scale, off by %.1g" : ": the keys are the FP32 values' nearest FP16, off by %.1g", off);
    expect(off <= 1e-6, name + line);
    Doubles want(n(static_cast<int64_t>(rows) * heads * D));
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < heads; ++h) {
            const int64_t i = static_cast<int64_t>(r) * heads + h;
            const Doubles q = turned(&qg[n(i * 2 * D)], qn, pos0 + r);
            Doubles score(n(pos0 + r + 1));
            double top = -INFINITY, sum = 0;
            for (size_t c = 0; c < score.size(); ++c) {
                for (int d = 0; d < D; ++d) score[c] += q[n(d)] * keys[c * kv + n(h / per)][n(d)];
                top = std::max(top, score[c] /= 16);
            }
            for (double& x : score) sum += x = std::exp(x - top);
            for (size_t c = 0; c < score.size(); ++c)
                for (int d = 0; d < D; ++d) want[n(i * D + d)] += score[c] / sum * held_value(held_v, n(h / per) * n(cells) + c, d, form);
            for (int d = 0; d < D; ++d) want[n(i * D + d)] *= sigmoid(qg[n((2 * i + 1) * D + d)]);
        }
    Dev<float> q(want.size()), out(want.size());
    Dev<uint8_t> scratch(attention::scratch_bytes(s, cells));
    const auto run = [&](int from, int count, bool cores) {
        const size_t i = n(static_cast<int64_t>(from) * heads * D);
        attention::queries(s, d_qg.p + 2 * i, d_qn.p, pos0 + from, count, q.p + i, nullptr);
        attention::attend(s, c, q.p + i, d_qg.p + 2 * i, pos0 + from, count, cores, scratch.p, out.p + i, nullptr);
    };
    run(0, rows, false);
    const Floats few = out.host();
    expect_near(few, want, 1e-5, name);
    expect_same_on_cards(few, name);
    for (int r = 0, w = 1; r < rows; r += w, w = w % 5 + 1) run(r, std::min(w, rows - r), false);
    expect(out.host() == few, name + ": the same bits in calls of 1 to 5 rows");
    /// A card's share when cards divide the heads: one key/value head with a cache of its own, and its query heads.
    const auto shares = [&](bool cores, const Floats& whole) {
        /// Of rows of `count` heads of `unit` values each, `some` heads from `first`.
        const auto of = [&](const Floats& from, int count, int unit, int first, int some) {
            Floats part;
            for (size_t row = 0; row < from.size() / n(count * unit); ++row)
                part.insert(part.end(), from.begin() + static_cast<int64_t>((row * n(count) + n(first)) * n(unit)), from.begin() + static_cast<int64_t>((row * n(count) + n(first + some)) * n(unit)));
            return part;
        };
        const std::vector<uint16_t> all_k = ck.host(), all_v = cv.host();
        bool same = true;
        for (int h = 0; h < kv; ++h) {
            attention::Shape part = s;
            part.heads = per, part.kv_heads = 1;
            Dev<float> p_k(of(k, kv, D, h, 1)), p_v(of(v, kv, D, h, 1)), p_qg(of(qg, heads, 2 * D, h * per, per)), p_q(n(static_cast<int64_t>(rows) * per * D)), p_out(p_q.n);
            Dev<uint16_t> p_ck(attention::Cache::values(1, cells, form)), p_cv(attention::Cache::values(1, cells, form));
            const attention::Cache pc{p_ck.p, p_cv.p, cells, 0, 0, form};
            attention::store(part, pc, p_k.p, p_v.p, d_kn.p, 0, static_cast<int>(all), nullptr);
            attention::queries(part, p_qg.p, d_qn.p, pos0, rows, p_q.p, nullptr);
            attention::attend(part, pc, p_q.p, p_qg.p, pos0, rows, cores, scratch.p, p_out.p, nullptr);
            const size_t head = attention::Cache::values(1, cells, form);
            same = same && p_out.host() == of(whole, heads, D, h * per, per) && std::memcmp(p_ck.host().data(), all_k.data() + n(h) * head, head * 2) == 0 &&
                   std::memcmp(p_cv.host().data(), all_v.data() + n(h) * head, head * 2) == 0;
        }
        return same;
    };
    expect(shares(false, few), name + ": a share of the heads alone has the bits it has among all");
    /// Heads reserved apart, as a K/V that grows a head at a time has them (Cache::k_next, v_next): the second head's cells
    /// begin past the first's, by another way for the keys than for the values.
    const size_t head = attention::Cache::values(1, cells, form), gap_k = 3 * n(D), gap_v = 7 * n(D);   // multiples of 16 bytes
    Dev<uint16_t> a_ck(n(kv) * (head + gap_k)), a_cv(n(kv) * (head + gap_v));
    attention::Cache apart{a_ck.p, a_cv.p, cells, 0, 0, form};
    apart.k_next = static_cast<int64_t>(head + gap_k), apart.v_next = static_cast<int64_t>(head + gap_v);
    attention::store(s, apart, d_k.p, d_v.p, d_kn.p, 0, static_cast<int>(all), nullptr);
    const auto with_apart = [&](bool cores) {
        attention::queries(s, d_qg.p, d_qn.p, pos0, rows, q.p, nullptr);
        attention::attend(s, apart, q.p, d_qg.p, pos0, rows, cores, scratch.p, out.p, nullptr);
        return out.host();
    };
    {
        const std::vector<uint16_t> all_k = ck.host(), all_v = cv.host(), got_k = a_ck.host(), got_v = a_cv.host();
        bool same = true;
        for (size_t h = 0; h < n(kv); ++h)
            same = same && std::memcmp(got_k.data() + h * (head + gap_k), all_k.data() + h * head, head * 2) == 0 &&
                   std::memcmp(got_v.data() + h * (head + gap_v), all_v.data() + h * head, head * 2) == 0;
        expect(same, name + ": heads reserved apart hold the cells of heads end to end");
    }
    expect(with_apart(false) == few, name + ": heads reserved apart give the same bits");
    if (!attention::has_cores()) return;
    expect(with_apart(true) == [&] { run(0, rows, true); return out.host(); }(), name + ", a prompt's: heads reserved apart give the same bits");
    run(0, rows, true);
    const Floats prompt = out.host();
    expect_near(prompt, want, 2e-3, name + ", a prompt's");
    expect_same_on_cards(prompt, name + ", a prompt's");
    for (int r = 0, w = 37; r < rows; r += w, w = w % 5 + 1) run(r, std::min(w, rows - r), true);
    expect(out.host() == prompt, name + ", a prompt's: the same bits in calls of 37 and of 1 to 5 rows");
    expect(shares(true, prompt), name + ", a prompt's: a share of the heads alone has the bits it has among all");
}

void joins() {
    constexpr int rows = 3, n = 1024, vocab = 5000;
    const auto at = [](int r, int i) { return static_cast<size_t>(r) * n + static_cast<size_t>(i); };
    const Floats x = normal(at(rows, 0)), u = normal(at(rows, 0)), w = normal(n);
    Doubles sum(x.size()), norm(x.size());
    for (int r = 0; r < rows; ++r) {
        double square = 0;
        for (int i = 0; i < n; ++i) sum[at(r, i)] = static_cast<double>(x[at(r, i)]) + u[at(r, i)], square += sum[at(r, i)] * sum[at(r, i)];
        for (int i = 0; i < n; ++i) norm[at(r, i)] = sum[at(r, i)] / std::sqrt(square / n + 1e-6) * w[static_cast<size_t>(i)];
    }
    Dev<float> dx(x), du(u), dw(w), out(x.size());
    basalt::oldgpu::add_norm(dx.p, du.p, dw.p, rows, n, 1e-6f, out.p, nullptr);
    expect_near(dx.host(), sum, 1e-6, "add_norm, the sum");
    expect_near(out.host(), norm, 1e-6, "add_norm");
    // a layer whose rows a block drafter reads adds first
    Dev<float> ax(x), aout(x.size());
    basalt::oldgpu::add(ax.p, du.p, static_cast<int64_t>(x.size()), nullptr);
    basalt::oldgpu::add_norm(ax.p, nullptr, dw.p, rows, n, 1e-6f, aout.p, nullptr);
    expect(ax.host() == dx.host() && aout.host() == out.host(), "add, then add_norm without an update: the bits of add_norm with it");
    Floats l = normal(static_cast<size_t>(rows) * vocab);
    l[4321] = l[1234] = 9.0f, l[vocab + 4999] = 8.0f, l[2 * vocab] = 7.0f;
    Dev<float> dl(l), chance(rows);
    Dev<int32_t> best(rows);
    basalt::oldgpu::likeliest(dl.p, rows, vocab, best.p, chance.p, nullptr);
    expect(best.host() == std::vector<int32_t>({1234, 4999, 0}), "likeliest");
    for (const float bad : {INFINITY, NAN}) {
        Floats odd = l;
        odd[vocab + 77] = bad;
        Dev<float> dodd(odd), its_chance(rows);
        Dev<int32_t> its_best(rows);
        basalt::oldgpu::likeliest(dodd.p, rows, vocab, its_best.p, its_chance.p, nullptr);
        expect(its_best.host() == std::vector<int32_t>({1234, -1, 0}), "likeliest: none in a row with infinity or NaN");
    }
    Doubles logs;
    for (int r = 0; r < rows; ++r) {
        double s = 0;
        const float* row = l.data() + static_cast<size_t>(r) * vocab;
        for (int i = 0; i < vocab; ++i) s += std::exp(static_cast<double>(row[i]));
        logs.push_back(*std::max_element(row, row + vocab) - std::log(s));
    }
    expect_near(chance.host(), logs, 1e-5, "likeliest, the chance");
}

/// Microseconds a call of each kernel at Qwen3.8-27B's sizes, for a window's rows and a chunk's.
void bench() {
    const auto n = [](int64_t v) { return static_cast<size_t>(v); };
    cudaEvent_t a, b;
    cudaEventCreate(&a), cudaEventCreate(&b);
    const auto time = [&](auto&& call) {
        constexpr int kTimes = 20;
        call();
        cudaEventRecord(a);
        for (int i = 0; i < kTimes; ++i) call();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        return ms * 1000 / kTimes;
    };
    constexpr int kRows[] = {1, 4, 512}, kMost = 512, E = 5120, kDepth = 8192;
    const auto line = [&](const char* name, auto&& call) {
        std::printf("  %-34s", name);
        for (const int rows : kRows) std::printf("  %4d rows %8.1f us", rows, time([&] { call(rows); }));
        std::printf("\n");
        std::fflush(stdout);
    };
    {
        const gdn::Shape s{16, 48, 1e-6f};
        const int C = s.channels(), V = s.width(), HV = s.v_heads;
        Dev<float> raw(normal(n(kMost) * n(C))), h(raw.n), z(normal(n(kMost) * n(V))), o(z.n), ab(normal(n(kMost) * n(2 * HV))), history(s.history_floats()), state(s.state_floats());
        Dev<float> taps(normal(n(C) * 4, 0.2f, 0.5f)), dt(normal(n(HV), -3.0f)), ssm_a(normal(n(HV), -4.0f)), norm(normal(gdn::kDim, 1.0f, 0.1f));
        const gdn::Weights w{taps.p, dt.p, ssm_a.p, norm.p};
        line("gated delta net, the inputs", [&](int rows) { gdn::inputs(s, w, raw.p, history.p, rows, h.p, nullptr); });
        line("gated delta net, the scan", [&](int rows) { gdn::scan(s, w, h.p, ab.p, state.p, state.p, rows, o.p, nullptr); });
        line("gated delta net, the close", [&](int rows) { gdn::close(s, w, z.p, rows, o.p, nullptr); });
        if (attention::has_cores()) {
            Dev<uint8_t> work(basalt::oldgpu::gdn_chunk_bytes(kMost, s.k_heads, s.v_heads));
            line("gated delta net, in chunks of 16", [&](int rows) {
                basalt::oldgpu::gdn_chunk_solve(nullptr, {raw.p, reinterpret_cast<const uint8_t*>(taps.p), basalt::backend::QuantFormat::F32, 16, history.p, s.eps, ab.p, ab.p + HV,
                                                          dt.p, ssm_a.p, state.p, o.p, work.p, rows, s.k_heads, s.v_heads, 2 * HV, true});
            });
        }
        {   // the two gates' rows: BF16, 2 HV x E
            const std::vector<float> wf = normal(n(2 * HV) * E, 0.0f, 0.02f);
            std::vector<uint16_t> wb(wf.size());
            for (size_t i = 0; i < wf.size(); ++i) {
                uint32_t b;
                std::memcpy(&b, &wf[i], 4);
                wb[i] = static_cast<uint16_t>(b >> 16);
            }
            Dev<uint16_t> dw(wb);
            Dev<float> gx(normal(n(kMost) * E)), gy(n(kMost) * n(2 * HV));
            basalt::backend::mx::Bf16 m{dw.p, 2 * HV, E, 0};
            basalt::backend::mx::bf16_top(wb.data(), m);
            std::string err;
            line("the gates' BF16 rows", [&](int rows) { basalt::backend::mx::bf16_rows(nullptr, m, gx.p, gy.p, rows, err); });
            uint32_t bits = 2166136261u;
            for (const float f : gy.host()) {
                uint32_t b;
                std::memcpy(&b, &f, 4);
                bits = (bits ^ b) * 16777619u;
            }
            std::printf("  the gates' BF16 rows, bits of %d rows: %08x\n", kMost, bits);
        }
    }
    {
        Dev<float> turn(n(kDepth + kMost) * 64), norm(normal(attention::kDim, 1.0f, 0.1f));
        attention::Shape s;
        s.heads = 24, s.kv_heads = 4, s.eps = 1e-6f, s.turn = turn.p, s.rot = 64;
        const int64_t cells = kDepth + kMost;
        const size_t width = n(s.heads) * attention::kDim;
        Dev<uint16_t> k(attention::Cache::values(s.kv_heads, cells)), v(k.n);
        const attention::Cache c{k.p, v.p, cells};
        Dev<uint8_t> scratch(attention::scratch_bytes(s, cells));
        Dev<float> qg(normal(n(kMost) * width * 2)), q(n(kMost) * width), out(q.n), kv(normal(n(kMost) * n(s.kv_heads) * attention::kDim));
        line("attention, the cells", [&](int rows) { attention::store(s, c, kv.p, kv.p, norm.p, kDepth, rows, nullptr); });
        line("attention, the queries", [&](int rows) { attention::queries(s, qg.p, norm.p, kDepth, rows, q.p, nullptr); });
        line("attention after 8192 cells", [&](int rows) { attention::attend(s, c, q.p, qg.p, kDepth, rows, rows > attention::kFewRows && attention::has_cores(), scratch.p, out.p, nullptr); });
    }
    Dev<float> x(normal(n(kMost) * E)), u(x.n), w(normal(E)), gate(normal(n(kMost) * 17408)), up(gate.n);
    line("add and norm", [&](int rows) { basalt::oldgpu::add_norm(x.p, u.p, w.p, rows, E, 1e-6f, up.p, nullptr); });
    {   // the bits of one call on fresh rows, to compare two builds
        Dev<float> fx(normal(n(kMost) * E)), fu(normal(n(kMost) * E)), fo(fx.n);
        basalt::oldgpu::add_norm(fx.p, fu.p, w.p, kMost, E, 1e-6f, fo.p, nullptr);
        uint32_t bits = 2166136261u;
        for (const Floats& v : {fx.host(), fo.host()})
            for (const float f : v) {
                uint32_t b;
                std::memcpy(&b, &f, 4);
                bits = (bits ^ b) * 16777619u;
            }
        std::printf("  add and norm, bits of %d rows: %08x\n", kMost, bits);
    }
    line("SwiGLU", [&](int rows) { basalt::oldgpu::swiglu(gate.p, up.p, static_cast<int64_t>(rows) * 17408, nullptr); });
    cudaEventDestroy(a), cudaEventDestroy(b);
}

}  // namespace

int main(int argc, char** argv) try {
    const bool timed = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::printf("no card\n"), 77;
    for (int c = 0; c < cards; ++c) {
        cudaSetDevice(c);
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, c);
        std::printf("%s\n", p.name);
        rng.seed(11);
        if (timed) {
            bench();
            continue;
        }
        joins();
        recurrent();
        attend(7, 0);
        attend(3, 700);
        attend(70, 0);
        attend(131, 317);
        attend(5, 300, attention::Cells::int8);
        attend(131, 317, attention::Cells::int8);
    }
    if (failures) std::printf("%d failed\n", failures);
    return failures ? 1 : 0;
} catch (const std::exception& e) {
    return std::printf("FAIL %s\n", e.what()), 1;
}
