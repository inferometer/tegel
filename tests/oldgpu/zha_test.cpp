// tests/oldgpu/zha_test.cpp - the index over a long chat's keys (oldgpu/zha.hpp) against the same steps in double precision on
// the host, and what must not change a bit: how a prompt is cut, how many tokens a call has, a copy of the conversation, a
// step back, equal chunks (needs a GPU).
#include "oldgpu/zha.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace basalt::oldgpu::zha;

constexpr int kHeads = 2, kRel = 16, kLayers = 2, kRows = 512;
constexpr double kNone = -std::numeric_limits<double>::infinity();
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += !ok;
}
void must(cudaError_t e) {
    if (e != cudaSuccess) std::printf("  FAIL %s\n", cudaGetErrorString(e)), std::exit(1);
}
template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t n) : n(n) { must(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T))); }
    explicit Dev(const std::vector<T>& v) : Dev(v.size()) { must(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    Dev(const Dev&) = delete;
    ~Dev() { cudaFree(p); }
    std::vector<T> host() const {
        std::vector<T> v(n);
        must(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};
/// Of a normal half.
float half(uint16_t h) {
    if ((h & 0x7fff) == 0) return 0.0f;
    return std::ldexp((h & 0x8000 ? -1.0f : 1.0f) * (1.0f + static_cast<float>(h & 1023) / 1024.0f), ((h >> 10) & 31) - 15);
}

/// A chat's keys, values and queries. `same`: every chunk has the keys and values of the first.
struct Chat {
    int64_t n;
    std::vector<uint16_t> k, v;
    std::vector<float> q, rel, table, sinks, refs;
    Chat(int64_t n, unsigned seed, bool same, bool plain_refs) : n(n) {
        std::mt19937 rng(seed);
        const size_t row = kHeads * kDim;
        const auto fill = [&](std::vector<uint16_t>& to) {
            to.resize(static_cast<size_t>(n) * row);
            for (size_t i = 0; i < to.size(); ++i) {
                const uint32_t r = rng();
                to[i] = same && i >= kChunk * row ? to[i - kChunk * row] : static_cast<uint16_t>((r & 0x8000) | (12 + (r >> 16) % 4) << 10 | (r & 1023));
            }
        };
        fill(k), fill(v);
        std::normal_distribution<float> g;
        const auto normal = [&](std::vector<float>& to, size_t count, float by) {
            to.resize(count);
            for (float& x : to) x = by * g(rng);
        };
        normal(table, kRecent * kRel, 0.3f), normal(refs, kLayers * kHeads * kRefs * kDim, plain_refs ? 0.0f : 2.0f);
    }
    /// The queries of rows [pos, pos + rows): the same for a row in any call.
    void ask(int64_t pos, int rows) {
        constexpr int heads = kHeads * kPer;
        q.clear(), rel.clear(), sinks.clear();
        for (int64_t p = pos; p < pos + rows; ++p) {
            std::mt19937 rng(static_cast<unsigned>(p) * 7919u + 3u);
            std::normal_distribution<float> g;
            for (int i = 0; i < heads * kDim; ++i) q.push_back(3.0f * g(rng));
            for (int i = 0; i < heads * kRel; ++i) rel.push_back(0.5f * g(rng));
            for (int i = 0; i < heads; ++i) sinks.push_back(g(rng));
        }
    }
};

/// An index and its rings, fed as a runtime does it.
struct Bench {
    Shape s;
    Index index;
    Dev<uint8_t> rings, lent;
    Dev<float> table;
    bool lends;
    Bench(const Chat& c, int64_t context, bool cores, bool lends = false)
        : s(shape(context, cores)), rings(Index::ring_bytes(s) * kLayers), lent(lends ? Index::staged_bytes(s) : 1), table(c.table), lends(lends) {
        std::string err;
        if (!index.open(s, c.refs.data(), 0, nullptr, err)) std::printf("  FAIL %s\n", err.c_str()), std::exit(1);
        for (int l = 0; l < kLayers; ++l) index.place_ring(l, rings.p + static_cast<size_t>(l) * Index::ring_bytes(s));
        if (lends) index.lend(lent.p);
    }
    static Shape shape(int64_t context, bool cores) {
        Shape s;
        s.kv_heads = kHeads, s.layers = kLayers, s.context = context, s.rows = kRows, s.n_rel = kRel, s.extent = kRecent, s.cores = cores;
        return s;
    }
    std::vector<float> feed(Chat& c, int layer, int64_t pos, int rows, bool prompt, bool goes_on = false) {
        const size_t row = kHeads * kDim;
        // the cells of a call begin somewhere in a small ring, as a runtime's scratch does
        std::vector<uint16_t> k(kRows * row), v(kRows * row);
        for (int r = 0; r < rows; ++r) {
            const size_t to = static_cast<size_t>((pos + r) % kRows) * row, from = static_cast<size_t>(pos + r) * row;
            std::copy_n(c.k.begin() + static_cast<std::ptrdiff_t>(from), row, k.begin() + static_cast<std::ptrdiff_t>(to));
            std::copy_n(c.v.begin() + static_cast<std::ptrdiff_t>(from), row, v.begin() + static_cast<std::ptrdiff_t>(to));
        }
        c.ask(pos, rows);
        const Dev<uint16_t> dk(k), dv(v);
        const Dev<float> q(c.q), rel(c.rel), sinks(c.sinks);
        Dev<float> out(c.q.size());
        Feed f;
        f.k = dk.p, f.v = dv.p, f.cells = kRows, f.q = q.p, f.rel = rel.p, f.table = table.p, f.sinks = sinks.p, f.out = out.p;
        f.pos = pos, f.rows = rows, f.prompt = prompt, f.goes_on = goes_on;
        index.attend(layer, f);
        return out.host();
    }
    /// Reads [from, to) in calls of `step` rows; the last call's output.
    std::vector<float> read(Chat& c, int layer, int64_t from, int64_t to, int step) {
        std::vector<float> last;
        for (int64_t p = from; p < to; p += step) last = feed(c, layer, p, static_cast<int>(std::min<int64_t>(step, to - p)), true, p > from);
        return last;
    }
};

// ---- the reference -----------------------------------------------------------------------------------------------------

using Row = std::array<double, kDim>;
/// As an fp16 number holds it.
double as_half(double x) {
    if (x == 0.0) return 0.0;
    int e = 0;
    const double m = std::frexp(x, &e);
    return std::ldexp(std::nearbyint(std::ldexp(m, 11)), e - 11);
}
/// 32 values at a time in steps of the largest / `most`. The rows' rule, in floats: fp16 values often lie halfway between two
/// steps, where another way to divide takes the other one.
Row rounded(const Row& x, int most) {
    Row y{};
    for (int b = 0; b < kDim; b += 32) {
        float high = 0.0f;
        for (int i = b; i < b + 32; ++i) high = std::max(high, std::abs(static_cast<float>(x[i])));
        const float d = high / static_cast<float>(most), by = d > 0.0f ? 1.0f / d : 0.0f;
        for (int i = b; i < b + 32; ++i) y[i] = static_cast<double>(std::lrintf(static_cast<float>(x[i]) * by)) * as_half(d);
    }
    return y;
}
double dot(const float* q, const Row& k) {
    double s = 0.0;
    for (int i = 0; i < kDim; ++i) s += q[i] * k[i];
    return s / std::sqrt(static_cast<double>(kDim));
}
/// A query's factors in fp16, as a prompt's scores have them: which chunk is the last one chosen can depend on it.
std::array<float, kDim> in_halves(const float* q) {
    std::array<float, kDim> y;
    for (int i = 0; i < kDim; ++i) y[i] = static_cast<float>(as_half(q[i] / std::sqrt(static_cast<double>(kDim))) * std::sqrt(static_cast<double>(kDim)));
    return y;
}

class Reference {
public:
    Reference(const Chat& c, int layer) : c_(c), refs_(c.refs.data() + static_cast<size_t>(layer) * kHeads * kRefs * kDim) {}
    /// Rows [t0, t1) choose together: one, or a tile of a prompt.
    std::vector<double> attend(int64_t t0, int64_t t1, const float* q, const float* rel, const float* sinks) {
        std::vector<double> out;
        const bool prompt = t1 - t0 > 1;
        const auto far = [](int64_t p) { return static_cast<int>(std::max<int64_t>(1, p + 1 - kRecent) / kChunk) - 1; };
        for (int g = 0; g < kHeads; ++g) {
            const int n = std::max(0, far(t1 - 1));
            build(g, n);
            std::vector<double> mark(static_cast<size_t>(n) + 1, kNone);
            std::vector<std::vector<double>> score;
            std::vector<std::vector<int>> best;
            for (int64_t p = t0; p < t1; ++p)
                for (int h = 0; h < kPer; ++h) {
                    const float* x = query(q, p - t0, g, h);
                    const std::array<float, kDim> halves = in_halves(x);
                    std::vector<double> s(static_cast<size_t>(n) + 1, kNone);
                    std::vector<int> which(static_cast<size_t>(n) + 1, 0);
                    double top = kNone;
                    for (int i = 1; i <= far(p); ++i) {
                        for (int r = 0; r < kRefs; ++r) {
                            const Sum& y = sums_[g][static_cast<size_t>(i)][r];
                            if (const double v = (prompt ? dot(halves.data(), y.k16) : dot(x, y.k)) + y.bias; v > s[i]) s[i] = v, which[i] = r;
                        }
                        top = std::max(top, s[i]);
                    }
                    for (int i = 1; i <= far(p); ++i) mark[i] = std::max(mark[i], s[i] - top);
                    score.push_back(s), best.push_back(which);
                }
            const int want = std::min(n, kMost);
            std::vector<int> order;
            for (int i = 1; i <= n; ++i) order.push_back(i);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return mark[a] > mark[b]; });
            std::vector<bool> chosen(static_cast<size_t>(n) + 1, false);
            for (int i = 0; i < want; ++i) chosen[static_cast<size_t>(order[i])] = true;
            std::map<std::pair<int64_t, int>, std::array<Row, 2>> held;   // a position's key and value, in 4 or 8 bits
            for (int64_t p = t0; p < t1; ++p)
                for (int h = 0; h < kPer; ++h) {
                    const size_t at = static_cast<size_t>(p - t0) * kPer + h, head = static_cast<size_t>(p - t0) * kHeads * kPer + g * kPer + h;
                    std::vector<std::pair<double, const Row*>> terms;
                    const int64_t first = std::max<int64_t>(1, p + 1 - kRecent) / kChunk * kChunk;
                    const auto key = [&](int64_t j, int most) {
                        const auto [row, fresh] = held.try_emplace({j, most});
                        if (fresh) row->second = {rounded(cell(c_.k, j, g), most), rounded(cell(c_.v, j, g), most)};
                        double s = dot(query(q, p - t0, g, h), row->second[0]);
                        if (p - j < kRecent)
                            for (int i = 0; i < kRel; ++i) s += static_cast<double>(rel[head * kRel + i]) * c_.table[static_cast<size_t>(p - j) * kRel + i];
                        terms.emplace_back(s, &row->second[1]);
                    };
                    const int own_far = std::max(0, far(p));
                    // a chunk that a tile's first row reads as a recent one lies in the ring for all its rows
                    const int64_t ring = std::max<int64_t>(1, t0 + 1 - kRecent) / kChunk;
                    if (first > 0)
                        for (int j = 0; j < kChunk; ++j) key(j, 7);
                    for (int i = 1; i <= own_far; ++i) {
                        if (chosen[static_cast<size_t>(i)])
                            for (int j = 0; j < kChunk; ++j) key(static_cast<int64_t>(i) * kChunk + j, i >= ring ? 127 : 7);
                        else terms.emplace_back(score[at][static_cast<size_t>(i)], &sums_[g][static_cast<size_t>(i)][best[at][static_cast<size_t>(i)]].v);
                    }
                    for (int64_t j = first; j <= p; ++j) key(j, 127);
                    double high = sinks[head], all = 0.0;
                    for (const auto& [s, v] : terms) high = std::max(high, s);
                    all = std::exp(sinks[head] - high);
                    Row y{};
                    for (const auto& [s, v] : terms) {
                        const double e = std::exp(s - high);
                        all += e;
                        for (int i = 0; i < kDim; ++i) y[i] += e * (*v)[i];
                    }
                    outs_.resize(static_cast<size_t>(t1 - t0) * kHeads * kPer);
                    for (int i = 0; i < kDim; ++i) outs_[head][i] = y[i] / all;
                }
        }
        for (const Row& r : outs_) out.insert(out.end(), r.begin(), r.end());
        outs_.clear();
        return out;
    }

private:
    struct Sum {
        Row k{}, v{}, k16{};   ///< k16: the key as a prompt's products read it
        double bias = 0.0;
    };
    static const float* query(const float* q, int64_t row, int g, int h) { return q + (static_cast<size_t>(row) * kHeads * kPer + g * kPer + h) * kDim; }
    static Row cell(const std::vector<uint16_t>& of, int64_t p, int g) {
        Row x;
        for (int i = 0; i < kDim; ++i) x[i] = half(of[(static_cast<size_t>(p) * kHeads + g) * kDim + i]);
        return x;
    }
    void build(int g, int n) {
        for (int c = static_cast<int>(sums_[g].size()); c <= n; ++c) {
            std::array<Sum, kRefs> made;
            std::vector<Row> k, v;
            for (int j = 0; j < kChunk; ++j) k.push_back(rounded(cell(c_.k, static_cast<int64_t>(c) * kChunk + j, g), 7)), v.push_back(rounded(cell(c_.v, static_cast<int64_t>(c) * kChunk + j, g), 7));
            for (int r = 0; r < kRefs; ++r) {
                const float* q = refs_ + (g * kRefs + r) * kDim;
                std::vector<double> s;
                for (const Row& x : k) s.push_back(dot(q, x));
                const double high = *std::max_element(s.begin(), s.end());
                double all = 0.0;
                Row a{}, b{};
                for (int j = 0; j < kChunk; ++j) {
                    const double e = std::exp(s[j] - high);
                    all += e;
                    for (int i = 0; i < kDim; ++i) a[i] += e * k[j][i], b[i] += e * v[j][i];
                }
                for (int i = 0; i < kDim; ++i) a[i] /= all, b[i] /= all;
                made[r].bias = high + std::log(all) - dot(q, a);
                made[r].k = rounded(a, 7), made[r].v = rounded(b, 7);
                for (int i = 0; i < kDim; ++i) made[r].k16[i] = as_half(made[r].k[i]);
            }
            sums_[g].push_back(made);
        }
    }
    const Chat& c_;
    const float* refs_;
    std::vector<std::array<Sum, kRefs>> sums_[kHeads];
    std::vector<Row> outs_;
};

/// The error's rms by the reference's.
double off_by(const std::vector<float>& x, const std::vector<double>& y) {
    double e = 0.0, all = 0.0;
    for (size_t i = 0; i < y.size(); ++i) e += (x[i] - y[i]) * (x[i] - y[i]), all += y[i] * y[i];
    return x.size() == y.size() && all > 0.0 && std::isfinite(e) ? std::sqrt(e / all) : INFINITY;
}

/// What a prompt's tile at `pos` and the token after it should give.
struct Expected {
    int64_t pos;
    std::vector<double> tile, token;
    Expected(Chat& c, int64_t pos) : pos(pos) {
        Reference ref(c, kLayer);
        c.ask(pos, kTile), tile = ref.attend(pos, pos + kTile, c.q.data(), c.rel.data(), c.sinks.data());
        c.ask(pos + kTile, 1), token = ref.attend(pos + kTile, pos + kTile + 1, c.q.data(), c.rel.data(), c.sinks.data());
    }
    static constexpr int kLayer = 1;
};

void against_reference(Chat& c, const Expected& e, bool cores, const char* what) {
    Bench b(c, c.n, cores, true);
    b.read(c, e.kLayer, 0, e.pos, kRows);
    const std::string where = std::string(what) + " at " + std::to_string(e.pos) + (cores ? ", tensor cores" : ", plain");
    const double t = off_by(b.feed(c, e.kLayer, e.pos, kTile, true), e.tile);
    check(t < (cores ? 1e-2 : 5e-3), "a prompt's tile " + where + ": off by " + std::to_string(t));
    const double o = off_by(b.feed(c, e.kLayer, e.pos + kTile, 1, false), e.token);
    check(o < 2e-3, "a written token " + where + ": off by " + std::to_string(o));
}

/// Token by token from `from` on.
std::vector<float> write(Bench& b, Chat& c, int layer, int64_t from, int n, int at_once) {
    std::vector<float> all;
    for (int i = 0; i < n; i += at_once) {
        const std::vector<float> y = b.feed(c, layer, from + i, at_once, false);
        all.insert(all.end(), y.begin(), y.end());
    }
    return all;
}
bool same(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && !a.empty() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0; }

void same_bits(Chat& c, int64_t n, bool cores, const char* what) {
    const std::string kind = std::string(", ") + what + (cores ? ", tensor cores" : ", plain");
    Bench whole(c, c.n, cores, true), cut(c, c.n, cores), copy(c, c.n, cores);
    const std::vector<float> a = whole.read(c, 0, 0, n, kRows), piece = cut.read(c, 0, 0, n, 192);
    const size_t row = kHeads * kPer * kDim, tail = std::min(a.size(), piece.size()) / row / 2 * row;
    check(std::memcmp(a.data() + a.size() - tail, piece.data() + piece.size() - tail, tail * sizeof(float)) == 0, "a prompt cut otherwise, with memory lent and without" + kind);
    whole.read(c, 1, 0, n, kRows);

    // the conversation as a server copies it: the rows in RAM and the ring
    for (int l = 0; l < kLayers; ++l) {
        Index::Part from[Index::kParts], to[Index::kParts];
        whole.index.parts(l, from), copy.index.parts(l, to);
        must(cudaDeviceSynchronize());
        for (int i = 0; i < Index::kParts; ++i) std::memcpy(to[i].at, from[i].at, from[i].row_bytes * static_cast<size_t>(n));
    }
    must(cudaMemcpy(copy.rings.p, whole.rings.p, whole.rings.n, cudaMemcpyDeviceToDevice));
    copy.index.rows_written();
    const std::vector<uint8_t> state = whole.rings.host();
    const std::vector<float> w = write(whole, c, 1, n, 96, 1);
    check(same(w, write(copy, c, 1, n, 96, 1)), "a restored conversation writes on" + kind);
    must(cudaMemcpy(whole.rings.p, state.data(), state.size(), cudaMemcpyHostToDevice));
    check(same(w, write(whole, c, 1, n, 96, 8)), "a step back, and eight tokens a call" + kind);
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::puts("no CUDA device: skipped"), 77;
    cudaDeviceProp prop{};
    must(cudaGetDeviceProperties(&prop, 0));
    const bool has_cores = prop.major * 10 + prop.minor >= 75;
    std::printf("%s\n", prop.name);
    Chat few(22000, 1, false, false), means(22000, 2, false, true), equal(22000, 3, true, false), many(110000, 4, false, false);
    const Expected none(few, 256), first(few, 1088), all(few, 8320), some(few, 21056), mean(means, 21056), most(many, 109056);
    for (int cores = 0; cores <= (has_cores ? 1 : 0); ++cores) {
        against_reference(few, none, cores != 0, "before any chunk is far");
        against_reference(few, first, cores != 0, "with the first ones");
        against_reference(few, all, cores != 0, "every chunk chosen");
        against_reference(few, some, cores != 0, "a few not chosen");
        against_reference(means, mean, cores != 0, "plain means");
        against_reference(many, most, cores != 0, "most not chosen");
        same_bits(few, 20000, cores != 0, "a few not chosen");
        same_bits(equal, 20000, cores != 0, "equal chunks");
    }
    std::string err;
    Shape far = Bench::shape(kMaxContext + 1, false);
    check(!Index::refused(far).empty(), "a context over the limit is refused: " + Index::refused(far));
    std::puts(failures == 0 ? "all passed" : "FAILED");
    return failures == 0 ? 0 : 1;
}
