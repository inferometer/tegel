// src/models/inkling2/oldgpu/kernels_parity.cpp - the older cards' attention and layer steps against sums in double on the
// host, on every visible card, and the rows of a call against the same rows one by one, to the bit.
#include "models/inkling2/oldgpu/kernels.hpp"
#include "oldgpu/attend.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace basalt::models::inkling2::oldgpu;

constexpr int kEmbd = 2304, kHeads = 24, kKv = 8, kRel = 16, kExtent = 1024, kRank = 64, kKvRow = kKv * kHeadDim;
constexpr float kEps = 1e-6f, kClip = 22.627417f;
const Clip kNoClips[2] = {};

int failures = 0;
void good(cudaError_t e) {
    if (e != cudaSuccess) std::printf("CUDA: %s\n", cudaGetErrorString(e)), std::exit(1);
}

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n;
    explicit Dev(size_t count) : n(count) { good(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    explicit Dev(const std::vector<T>& v) : Dev(v.size()) { good(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    Dev(const Dev&) = delete;
    ~Dev() { cudaFree(p); }
    std::vector<T> host() const {
        std::vector<T> v(n);
        good(cudaDeviceSynchronize());
        good(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};
using Floats = std::vector<float>;
/// Mapped host memory, for the kernels' copies.
struct Mapped {
    float* p = nullptr;
    size_t n;
    explicit Mapped(size_t count) : n(count) { good(cudaMallocHost(reinterpret_cast<void**>(&p), n * sizeof(float))); }
    Mapped(const Mapped&) = delete;
    ~Mapped() { cudaFreeHost(p); }
    Floats host() const { return good(cudaDeviceSynchronize()), Floats(p, p + n); }
};

std::mt19937 rng(11);
Floats normal(size_t n, float s = 1.0f, float mean = 0.0f) {
    std::normal_distribution<float> d(mean, s);
    Floats v(n);
    for (float& x : v) x = d(rng);
    return v;
}
float half(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 31 ? NAN : e ? std::ldexp(1024.0f + m, e - 25) : std::ldexp(static_cast<float>(m), -24);
    return h & 0x8000 ? -v : v;
}

void check(const std::string& what, const Floats& got, const std::vector<double>& ref, double tol) {
    double worst = 0, rel = 0;
    bool finite = true;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs(got[i] - ref[i]);
        finite &= std::isfinite(got[i]);
        worst = std::max(worst, d), rel = std::max(rel, d / std::max(std::fabs(ref[i]), 1e-3));
    }
    const bool ok = finite && worst <= tol && !ref.empty();
    failures += !ok;
    std::printf("  %s %-52s max abs %.2e  max rel %.2e  (room %.1e)%s\n", ok ? "ok  " : "FAIL", what.c_str(), worst, rel, tol, finite ? "" : "  not finite");
}
void same(const std::string& what, const Floats& a, const Floats& b, const char* how = ", rows alone") {
    size_t differ = a.size() == b.size() ? 0 : 1;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) differ += std::memcmp(&a[i], &b[i], 4) != 0;
    failures += differ != 0;
    std::printf("  %s %-52s %zu of %zu values differ\n", differ ? "FAIL" : "ok  ", (what + how).c_str(), differ, a.size());
}
Floats join(std::vector<Floats> v) {
    Floats out;
    for (const Floats& x : v) out.insert(out.end(), x.begin(), x.end());
    return out;
}

double norm_of(const float* x, int n) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(x[i]) * x[i];
    return s;
}
double rms(const float* x, int n) { return std::sqrt(norm_of(x, n) / n + kEps); }

void test_rows() {
    const int rows = 5;
    const Floats x = normal(rows * kEmbd, 3.0f), w = normal(kEmbd, 0.3f, 1.0f), m = normal(kEmbd * 128, 0.05f);
    Dev<float> dx(x), dw(w), dm(m), y(rows * kEmbd), y1(rows * kEmbd), y2(rows * kEmbd), p(rows * 128), p1(rows * 128);
    Mapped copy(rows * kEmbd);
    const auto norm = [&](float* to, int r, int n) {   // two at once
        const Norm c[2] = {{dx.p + r * kEmbd, dw.p, to + r * kEmbd}, {dx.p + r * kEmbd, dw.p, y2.p + r * kEmbd, copy.p + r * kEmbd}};
        norm_rows(c, 2, n, kEmbd, kEps, nullptr);
    };
    norm(y.p, 0, rows);
    f32_rows(dm.p, dx.p, p.p, kEmbd, 128, rows, nullptr);
    for (int r = 0; r < rows; ++r) norm(y1.p, r, 1), f32_rows(dm.p, dx.p + r * kEmbd, p1.p + r * 128, kEmbd, 128, 1, nullptr);
    std::vector<double> ry(rows * kEmbd), rp(rows * 128, 0.0);
    for (int r = 0; r < rows; ++r) {
        const float* xr = &x[r * kEmbd];
        for (int i = 0; i < kEmbd; ++i) ry[r * kEmbd + i] = xr[i] / rms(xr, kEmbd) * w[i];
        for (int o = 0; o < 128; ++o)
            for (int i = 0; i < kEmbd; ++i) rp[r * 128 + o] += static_cast<double>(m[o * kEmbd + i]) * xr[i];
    }
    check("norm", y.host(), ry, 5e-6), same("norm", y.host(), y1.host()), same("norm, the second", y.host(), y2.host()), same("norm, the copy", y.host(), copy.host());
    check("router product", p.host(), rp, 5e-5), same("router product", p.host(), p1.host());
    {   // a chunk's kernel: rows that repeat the five have their bits, in a last tile that is not full too
        constexpr int many = 301;
        Floats lx(many * kEmbd);
        for (int r = 0; r < many; ++r) std::memcpy(&lx[r * kEmbd], &x[r % rows * kEmbd], kEmbd * sizeof(float));
        const Dev<float> dl(lx);
        Dev<float> lp(many * 128);
        f32_rows(dm.p, dl.p, lp.p, kEmbd, 128, many, nullptr);
        const Floats got = lp.host(), want = p.host();
        Floats again(many * 128);
        for (int r = 0; r < many; ++r) std::memcpy(&again[r * 128], &want[r % rows * 128], 128 * sizeof(float));
        same("router product, a chunk of 301 rows", again, got, "");
    }

    Floats l = normal(4096, 40.0f);
    Dev<float> dl(l), g(l), a(normal(4096));
    const Floats before = a.host();
    softcap(dl.p, 30.0f, 4096, nullptr);
    gate_rows(a.p, g.p, 4096, nullptr);
    std::vector<double> rl, ra;
    for (size_t i = 0; i < l.size(); ++i) rl.push_back(30.0 * std::tanh(l[i] / 30.0)), ra.push_back(before[i] / (1.0 + std::exp(-static_cast<double>(l[i]))));
    check("softcap", dl.host(), rl, 1e-5), check("gate", a.host(), ra, 1e-6);
}

/// The convolution of one row, moving `state` [n][3].
void host_conv(const float* x, const Floats& w, const float* taps, int heads, std::vector<double>& state, int n, double* out) {
    const double scale = 1.0 / std::sqrt(taps ? 9.0 : 5.0);
    for (int c = 0; c < n; ++c) {
        double* s = &state[c * 3];
        double y = s[0] * w[4 * c] + s[1] * w[4 * c + 1] + s[2] * w[4 * c + 2] + static_cast<double>(x[c]) * w[4 * c + 3];
        if (taps) {
            const float* t = taps + c / (n / heads) * 4;
            y += static_cast<double>(x[c]) * t[0] + s[2] * t[1] + s[1] * t[2] + s[0] * t[3];
        }
        out[c] = (x[c] + y) * scale;
        s[0] = s[1], s[1] = s[2], s[2] = x[c];
    }
}

void test_conv(bool fresh) {
    const std::vector<int> calls = {1, 7, 1, 2, 3, 40};
    int rows = 0;
    for (const int n : calls) rows += n;
    const Floats x = normal(rows * kEmbd), w = normal(kEmbd * 4, 0.4f), st = normal(kEmbd * 3), o = normal(rows * kEmbd);
    Dev<float> dx(x), dw(w), s(st), s1(st), y(o), y1(o);
    int at = 0;
    for (const int n : calls) conv_rows({dx.p + at * kEmbd, dw.p, s.p, fresh, y.p + at * kEmbd}, n, kEmbd, nullptr), at += n;
    for (int r = 0; r < rows; ++r) conv_rows({dx.p + r * kEmbd, dw.p, s1.p, fresh, y1.p + r * kEmbd}, 1, kEmbd, nullptr);
    std::vector<double> state(st.begin(), st.end()), ref(rows * kEmbd);
    for (int r = 0; r < rows; ++r) {
        host_conv(&x[r * kEmbd], w, nullptr, 1, state, kEmbd, &ref[r * kEmbd]);
        if (!fresh)
            for (int c = 0; c < kEmbd; ++c) ref[r * kEmbd + c] += o[r * kEmbd + c];
    }
    const std::string what = std::string("convolution") + (fresh ? "" : ", added");
    check(what, y.host(), ref, 5e-6), same(what, join({y.host(), s.host()}), join({y1.host(), s1.host()}));
    check(what + ", its state", s.host(), state, 0.0);
}

struct Cache {
    Attend a;
    int cells;
    Dev<uint8_t> k, v;
    Cache(int cells, int window, int ring, Kv kv = Kv::Fp16) : cells(cells), k(cells * kv_cell_bytes(kv, kKv)), v(k.n) {
        good(cudaMemset(k.p, 0xff, k.n)), good(cudaMemset(v.p, 0xff, v.n));   // not a number until written
        a.kv = kv;
        a.n_head = kHeads, a.kv_heads = kKv, a.window = window, a.ring = ring;
        a.k = k.p, a.v = v.p;
    }
    Floats read(bool values) const {
        Floats out;
        const std::vector<uint8_t> at = (values ? v : k).host();
        const auto fp16 = [&](size_t byte) {
            uint16_t h;
            return std::memcpy(&h, &at[byte], 2), half(h);
        };
        for (size_t h = 0; h < at.size(); h += kv_cell_bytes(a.kv, 1))
            for (size_t i = 0; i < kHeadDim; ++i)
                out.push_back(a.kv == Kv::Fp16 ? fp16(h + 2 * i) : static_cast<float>(static_cast<int8_t>(at[h + i])) * fp16(h + kHeadDim + i / kKvGroup * 2));
        return out;
    }
};

/// Both clips of a call that stores zeros.
void test_clips(float alpha, float floor, int64_t pos) {
    const int rows = 6, dims[2] = {kHeadDim, kRel};
    const float limits[2] = {kClip, 8.0f};
    Cache c(64, 64, 64);
    const Floats none(rows * kKvRow, 0.0f), w(kKvRow * 4, 0.0f), st(kKvRow * 3, 0.0f);
    Dev<float> zero(none), dw(w), s1(st), s2(st);
    std::vector<Floats> x, scale;
    std::vector<std::unique_ptr<Dev<float>>> y, y1, ds;
    for (int k = 0; k < 2; ++k) {
        const int n = kHeads * dims[k];
        x.push_back(normal(rows * n)), scale.push_back(normal(n, 0.3f, 1.0f));
        for (int r = 0; r < rows; ++r)   // some within the limit, some past it
            for (int i = 0; i < n; ++i) x[k][r * n + i] *= (r % 2 ? 3.0f : 0.2f) * limits[k] / std::sqrt(static_cast<float>(dims[k]));
        y.push_back(std::make_unique<Dev<float>>(x[k])), y1.push_back(std::make_unique<Dev<float>>(x[k])), ds.push_back(std::make_unique<Dev<float>>(scale[k]));
    }
    const auto run = [&](const std::vector<std::unique_ptr<Dev<float>>>& to, int r, int n) {
        const Clip clips[2] = {{to[0]->p + r * kHeads * dims[0], ds[0]->p, dims[0], kHeads, limits[0], alpha, floor}, {to[1]->p + r * kHeads * dims[1], ds[1]->p, dims[1], kHeads, limits[1], alpha, floor}};
        store_kv({zero.p, zero.p, dw.p, dw.p, nullptr, nullptr, s1.p, s2.p, kClip, kEps}, c.a, clips, pos + r, n, nullptr);
    };
    run(y, 0, rows);
    for (int r = 0; r < rows; ++r) run(y1, r, 1);
    for (int k = 0; k < 2; ++k) {
        const int dim = dims[k], n = kHeads * dim;
        std::vector<double> ref(rows * n);
        for (int r = 0; r < rows; ++r)
            for (int h = 0; h < kHeads; ++h) {
                double ss = 0;
                for (int i = 0; i < dim; ++i) {
                    const double v = static_cast<double>(x[k][r * n + h * dim + i]) * scale[k][h * dim + i];
                    ref[r * n + h * dim + i] = v, ss += v * v;
                }
                const double tau = floor > 0 ? 1.0 + static_cast<double>(alpha) * std::log(std::max(1.0, (pos + r + 1.0) / floor)) : 1.0;
                for (int i = 0; i < dim; ++i) ref[r * n + h * dim + i] *= std::min(1.0, limits[k] / (std::sqrt(ss) + 1e-6)) * tau;
            }
        const std::string what = "clip of " + std::to_string(dim) + (floor > 0 ? " with tau, position " + std::to_string(pos) : "");
        check(what, y[k]->host(), ref, 2e-5 * limits[k]), same(what, y[k]->host(), y1[k]->host());
    }
}

void test_store(bool taps, Kv kv) {
    const std::vector<int> calls = {1, 9, 1, 30};
    const int rows = 41, ring = 64;
    const int64_t pos = 50;   // the rows cross the ring's end
    const Floats k = normal(rows * kKvRow, 2.5f), v = normal(rows * kKvRow), kw = normal(kKvRow * 4, 0.4f), vw = normal(kKvRow * 4, 0.4f), st = normal(kKvRow * 3),
                 kt = normal(rows * kKv * 4, 0.3f), vt = normal(rows * kKv * 4, 0.3f);
    Dev<float> dk(k), dv(v), dkw(kw), dvw(vw), dkt(kt), dvt(vt), ks(st), vs(st), ks1(st), vs1(st);
    Cache c(ring, ring, ring, kv), c1(ring, ring, ring, kv);
    const auto store = [&](Cache& to, float* kst, float* vst, int at, int n) {
        KvStore s;
        s.k = dk.p + at * kKvRow, s.v = dv.p + at * kKvRow, s.k_conv = dkw.p, s.v_conv = dvw.p, s.k_state = kst, s.v_state = vst;
        if (taps) s.k_taps = dkt.p + at * kKv * 4, s.v_taps = dvt.p + at * kKv * 4;
        s.limit = kClip, s.eps = kEps;
        store_kv(s, to.a, kNoClips, pos + at, n, nullptr);
    };
    int at = 0;
    for (const int n : calls) store(c, ks.p, vs.p, at, n), at += n;
    for (int r = 0; r < rows; ++r) store(c1, ks1.p, vs1.p, r, 1);
    std::vector<double> sk(st.begin(), st.end()), sv = sk, y(kKvRow), rk(ring * kKvRow, 0.0), rv = rk;
    Floats gk = c.read(false), gv = c.read(true);
    const Floats both = join({gk, gv, ks.host(), vs.host()}), both1 = join({c1.read(false), c1.read(true), ks1.host(), vs1.host()});
    for (int r = 0; r < rows; ++r)
        for (const bool values : {false, true}) {
            host_conv(&(values ? v : k)[r * kKvRow], values ? vw : kw, taps ? &(values ? vt : kt)[r * kKv * 4] : nullptr, kKv, values ? sv : sk, kKvRow, y.data());
            for (int h = 0; h < kKv; ++h) {
                double ss = 0;
                for (int i = 0; i < kHeadDim; ++i) ss += y[h * kHeadDim + i] * y[h * kHeadDim + i];
                const double f = values ? 1.0 / std::sqrt(ss / kHeadDim + kEps) : std::min(1.0, kClip / (std::sqrt(ss) + 1e-6));
                for (int i = 0; i < kHeadDim; ++i) (values ? rv : rk)[(pos + r) % ring * kKvRow + h * kHeadDim + i] = y[h * kHeadDim + i] * f;
            }
        }
    for (int cell = 0; cell < ring; ++cell)   // cells no row has reached
        if (const int64_t p = cell + ((pos - cell + ring - 1) / ring) * ring; p >= pos + rows)
            for (int i = 0; i < kKvRow; ++i) gk[cell * kKvRow + i] = gv[cell * kKvRow + i] = 0.0f;
    double room[2] = {8e-3, 4e-3};
    if (kv == Kv::Int8)   // half a step of the largest group, and what the scale's own rounding moves its largest codes
        for (const bool values : {false, true}) {
            double top = 0;
            for (const double x : values ? rv : rk) top = std::max(top, std::fabs(x));
            room[values] = top * (0.5 / 127 + 1.0 / 2048);
        }
    const std::string what = std::string("keys and values") + (taps ? ", taps" : "") + (kv == Kv::Int8 ? ", int8" : "");
    check(what + ": keys", gk, rk, room[0]), check(what + ": values", gv, rv, room[1]), same(what, both, both1);
}

/// A mix, and beside it in the call one of two of its states for a query; `normed`: with norms, and its last state made by a
/// convolution, added to what lies there.
void test_mix(int n_state, int n_query, bool normed) {
    const int rows = 5;
    const size_t n = static_cast<size_t>(rows) * kEmbd;
    std::vector<Floats> s;
    std::vector<std::unique_ptr<Dev<float>>> ds;
    const Floats q = normal(n_query * kEmbd), w = normal(n_query * kEmbd, 0.3f, 1.0f), cx = normal(n), cw = normal(kEmbd * 4, 0.4f), cst = normal(kEmbd * 3);
    Dev<float> dq(q), dw(w), dcx(cx), dcw(cw), st(cst), st1(cst), out(n_query * n), out1(n_query * n), other(n), other1(n);
    for (int k = 0; k < n_state; ++k) s.push_back(normal(n, 0.5f + static_cast<float>(k), 0.1f * static_cast<float>(k))), ds.push_back(std::make_unique<Dev<float>>(s.back()));
    Dev<float> last(s.back()), last1(s.back());
    Mapped copy(n);   // of the first query's
    const auto run = [&](Dev<float>& last_at, Dev<float>& state, Dev<float>& to, Dev<float>& beside, int r, int m) {
        Mix c[2];
        c[0].n_state = n_state, c[0].n_query = n_query, c[0].query = dq.p;
        for (int k = 0; k < n_state; ++k) c[0].state[k] = ds[k]->p + r * kEmbd;
        for (int j = 0; j < n_query; ++j) c[0].out[j] = to.p + j * n + r * kEmbd, c[0].norm[j] = normed ? dw.p + j * kEmbd : nullptr;
        if (normed) c[0].state[n_state - 1] = last_at.p + r * kEmbd, c[0].conv = {dcx.p + r * kEmbd, dcw.p, state.p, false, last_at.p + r * kEmbd};
        c[0].copy = copy.p + r * kEmbd;
        c[1].n_state = std::min(n_state, 2), c[1].query = dq.p, c[1].out[0] = beside.p + r * kEmbd;
        for (int k = 0; k < c[1].n_state; ++k) c[1].state[k] = ds[k]->p + r * kEmbd;
        mix_rows(c, 2, m, kEmbd, kEps, kEps, nullptr);
    };
    run(last, st, out, other, 0, rows);
    for (int r = 0; r < rows; ++r) run(last1, st1, out1, other1, r, 1);
    const auto mixed = [&](int states, int j, std::vector<double>& ref) {
        for (int r = 0; r < rows; ++r) {
            std::vector<double> e, inv, y(kEmbd, 0.0);
            double sum = 0, ss = 0;
            for (int k = 0; k < states; ++k) {
                const float* x = &s[k][r * kEmbd];
                double d = 0;
                for (int i = 0; i < kEmbd; ++i) d += static_cast<double>(x[i]) * q[j * kEmbd + i];
                inv.push_back(1.0 / rms(x, kEmbd));
                e.push_back(std::exp(d * inv.back() / std::sqrt(static_cast<double>(kEmbd))));
                sum += e.back();
            }
            for (int i = 0; i < kEmbd; ++i) {
                for (int k = 0; k < states; ++k) y[i] += e[k] / sum * inv[k] * s[k][r * kEmbd + i];
                ss += y[i] * y[i];
            }
            for (int i = 0; i < kEmbd; ++i) ref.push_back(normed && ref.size() < n_query * n ? y[i] / std::sqrt(ss / kEmbd + kEps) * w[j * kEmbd + i] : y[i]);
        }
    };
    std::vector<double> side, ref;
    if (!normed) mixed(std::min(n_state, 2), 0, side);
    if (normed) {
        std::vector<double> state(cst.begin(), cst.end()), y(kEmbd);
        for (int r = 0; r < rows; ++r) {
            host_conv(&cx[r * kEmbd], cw, nullptr, 1, state, kEmbd, y.data());
            for (int i = 0; i < kEmbd; ++i) s.back()[r * kEmbd + i] += static_cast<float>(y[i]);
        }
    }
    for (int j = 0; j < n_query; ++j) mixed(n_state, j, ref);
    const std::string what = "depth mix of " + std::to_string(n_state) + " for " + std::to_string(n_query) + (normed ? ", convolution and norms" : "");
    check(what, out.host(), ref, 2e-5), same(what, join({out.host(), other.host(), last.host(), st.host()}), join({out1.host(), other1.host(), last1.host(), st1.host()}));
    Floats first = out.host();
    first.resize(n), same(what + ", the copy", first, copy.host());
    if (!normed) check(what + ", the one beside it", other.host(), side, 2e-5);
}

void test_control(int count) {
    const int rows = 6;
    const size_t n = static_cast<size_t>(rows) * kEmbd;
    const Floats cur = normal(count * n), msg = normal(count * n, 2.0f), down = normal(count * kRank * 2 * kEmbd, 0.02f), gain = normal(count * kRank * kEmbd, 0.2f),
                 forget = normal(count * kRank * kEmbd, 0.2f);
    Dev<float> dc(cur), dm(msg), dd(down), dg(gain), df(forget), work(count * rows * kRank), y(count * n), y1(count * n);
    const auto run = [&](float* out, int r, int m) {
        Control c[4];
        for (int j = 0; j < count; ++j) {
            const size_t at = j * n + r * kEmbd;
            c[j] = {dc.p + at, dm.p + at, dd.p + j * kRank * 2 * kEmbd, dg.p + j * kRank * kEmbd, df.p + j * kRank * kEmbd, out + at};
        }
        control_rows(c, count, m, kEmbd, kRank, kEps, work.p, nullptr);
    };
    run(y.p, 0, rows);
    for (int r = 0; r < rows; ++r) run(y1.p, r, 1);
    std::vector<double> ref;
    for (int j = 0; j < count; ++j)
        for (int r = 0; r < rows; ++r) {
            const float *c = &cur[j * n + r * kEmbd], *m = &msg[j * n + r * kEmbd];
            const double ic = 1.0 / rms(c, kEmbd), im = 1.0 / rms(m, kEmbd);
            std::vector<double> z(kRank, 0.0);
            for (int o = 0; o < kRank; ++o)
                for (int i = 0; i < kEmbd; ++i) {
                    const float* w = &down[(j * kRank + o) * 2 * kEmbd];
                    z[static_cast<size_t>(o)] += w[i] * ic * c[i] + w[kEmbd + i] * im * m[i];
                }
            for (int o = 0; o < kEmbd; ++o) {
                double g = 0, f = 0;
                for (int i = 0; i < kRank; ++i) g += gain[(j * kEmbd + o) * kRank + i] * z[static_cast<size_t>(i)], f += forget[(j * kEmbd + o) * kRank + i] * z[static_cast<size_t>(i)];
                ref.push_back((1.0 - std::tanh(f)) * c[o] + std::tanh(g) * m[o]);
            }
        }
    const std::string what = "controllers, " + std::to_string(count) + " at once";
    check(what, y.host(), ref, 5e-5), same(what, y.host(), y1.host());
    // Two calls: every count of rows a token's kernel takes, and a chunk's block that holds one row.
    for (int m = 2; m < rows; ++m) {
        good(cudaMemset(y1.p, 0, count * n * sizeof(float)));
        run(y1.p, 0, m), run(y1.p, m, rows - m);
        same(what + ", " + std::to_string(m) + " and " + std::to_string(rows - m) + " rows", y.host(), y1.host());
    }
}

constexpr uint64_t kNoBits = 0xcbf29ce484222325ull;
/// `h` with the bits of `v` after it.
uint64_t fold(uint64_t h, const Floats& v) {
    for (const float x : v) {
        uint32_t b;
        std::memcpy(&b, &x, 4);
        for (int i = 0; i < 4; ++i) h = (h ^ (b >> 8 * i & 0xff)) * 0x100000001b3ull;
    }
    return h;
}

/// The controllers' bits, as the tiles of the down product and the chains of the up product give them: every card computes the same.
void test_control_bits() {
    constexpr int count = 4, rows = 6;
    constexpr uint64_t kBits = 0xdd25cde26dac59e3ull;
    uint32_t state = 7;
    const auto values = [&](size_t n, float scale) {
        Floats v(n);
        for (float& x : v) state = state * 1664525u + 1013904223u, x = (static_cast<float>(state >> 8 & 0xffff) - 32768.0f) / 32768.0f * scale;
        return v;
    };
    const size_t n = static_cast<size_t>(rows) * kEmbd;
    const Dev<float> cur(values(count * n, 1.0f)), msg(values(count * n, 2.0f)), down(values(count * kRank * 2 * kEmbd, 0.02f)), gain(values(count * kRank * kEmbd, 0.2f)),
        forget(values(count * kRank * kEmbd, 0.2f));
    Dev<float> work(count * rows * kRank), y(count * n);
    Control c[count];
    for (int j = 0; j < count; ++j) c[j] = {cur.p + j * n, msg.p + j * n, down.p + j * kRank * 2 * kEmbd, gain.p + j * kRank * kEmbd, forget.p + j * kRank * kEmbd, y.p + j * n};
    control_rows(c, count, rows, kEmbd, kRank, kEps, work.p, nullptr);
    {   // a chunk of many rows that repeat the six: each has its row's bits in every block and group of the up product
        constexpr int many = 300;
        const Floats one_cur = cur.host(), one_msg = msg.host(), want = y.host();
        const size_t big = static_cast<size_t>(many) * kEmbd, row = kEmbd * sizeof(float);
        Floats lc(count * big), lm(count * big);
        for (int j = 0; j < count; ++j)
            for (int r = 0; r < many; ++r) {
                std::memcpy(&lc[j * big + static_cast<size_t>(r) * kEmbd], &one_cur[j * n + static_cast<size_t>(r % rows) * kEmbd], row);
                std::memcpy(&lm[j * big + static_cast<size_t>(r) * kEmbd], &one_msg[j * n + static_cast<size_t>(r % rows) * kEmbd], row);
            }
        const Dev<float> lcd(lc), lmd(lm);
        Dev<float> lw(count * many * kRank), ly(count * big);
        Control d[count];
        for (int j = 0; j < count; ++j) d[j] = {lcd.p + j * big, lmd.p + j * big, c[j].down, c[j].gain, c[j].forget, ly.p + j * big};
        control_rows(d, count, many, kEmbd, kRank, kEps, lw.p, nullptr);
        const Floats got = ly.host();
        int others = 0;
        for (int j = 0; j < count; ++j)
            for (int r = 0; r < many; ++r)
                others += std::memcmp(&got[j * big + static_cast<size_t>(r) * kEmbd], &want[j * n + static_cast<size_t>(r % rows) * kEmbd], row) != 0;
        failures += others != 0;
        std::printf("  %s controllers, %d rows that repeat six: %d with other bits\n", others == 0 ? "ok" : "FAIL", many, others);
    }
    const uint64_t h = fold(kNoBits, y.host());
    failures += h != kBits;
    std::printf("  %s %-52s %016llx\n", h == kBits ? "ok  " : "FAIL", "controllers, the bits of every card", static_cast<unsigned long long>(h));
}

uint64_t chunk_bits = kNoBits;   ///< of every prompt attention over FP16 cells so far, without tensor cores

uint64_t chunk_bits_int8 = kNoBits;   ///< and over int8 cells
/// Rows [pos, pos + rows) over a cache every cell of which holds its position's key and value.
void test_attend(int64_t pos, int rows, int window, Kv kv = Kv::Fp16) {
    const int ring = window > 0 ? window + 512 : 0, cells = window > 0 ? ring : static_cast<int>(pos) + rows;
    Cache c(cells, window, ring, kv);
    const int64_t first = window > 0 ? std::max<int64_t>(0, pos + rows - ring) : 0;
    const int filled = static_cast<int>(pos + rows - first);
    {
        const Floats k = normal(static_cast<size_t>(filled) * kKvRow, 1.2f), v = normal(k.size()), id(kKvRow * 4, 0.0f), none(kKvRow * 3, 0.0f);
        Dev<float> dk(k), dv(v), w(id), s1(none), s2(none);
        store_kv({dk.p, dv.p, w.p, w.p, nullptr, nullptr, s1.p, s2.p, kClip, kEps}, c.a, kNoClips, first, filled, nullptr);
        good(cudaDeviceSynchronize());
    }
    const Floats hk = c.read(false), hv = c.read(true);
    const size_t n = static_cast<size_t>(rows) * kHeads;
    const Floats q = normal(n * kHeadDim, 1.2f), r = normal(n * kRel, 1.5f), sink = normal(n, 2.0f, 1.0f), gate = normal(n * kHeadDim), table = normal(kExtent * kRel, 0.3f);
    Dev<float> dq(q), dr(r), ds(sink), dg(gate), dt(table), y(n * kHeadDim), y1(n * kHeadDim), work(attend_work_floats(8, kHeads));
    const auto run = [&](float* out, int at, int m, Way way) {
        const size_t h = static_cast<size_t>(at) * kHeads;
        attend(c.a, dq.p + h * kHeadDim, {dr.p + h * kRel, dt.p, kRel, kExtent}, ds.p + h, dg.p + h * kHeadDim, pos + at, m, out + h * kHeadDim, work.p, way, nullptr);
    };
    std::vector<int> checked;
    for (int t = 0; t < rows; t += std::max(1, rows / 6)) checked.push_back(t);
    if (checked.back() != rows - 1) checked.push_back(rows - 1);
    std::vector<double> ref;
    for (const int t : checked)
        for (int h = 0; h < kHeads; ++h) {
            const size_t th = static_cast<size_t>(t) * kHeads + static_cast<size_t>(h);
            const int64_t p = pos + t, lo = window > 0 ? std::max<int64_t>(0, p - window + 1) : 0;
            std::vector<double> l;
            double top = sink[th], sum = 0;
            for (int64_t j = lo; j <= p; ++j) {
                const float* k = &hk[static_cast<size_t>(ring > 0 ? j % ring : j) * kKvRow + static_cast<size_t>(h / kPerGroup) * kHeadDim];
                double d = 0;
                for (int i = 0; i < kHeadDim; ++i) d += static_cast<double>(q[th * kHeadDim + i]) * k[i];
                d /= std::sqrt(static_cast<double>(kHeadDim));
                if (p - j < kExtent)
                    for (int i = 0; i < kRel; ++i) d += static_cast<double>(table[static_cast<size_t>(p - j) * kRel + i]) * r[th * kRel + i];
                l.push_back(d), top = std::max(top, d);
            }
            std::vector<double> o(kHeadDim, 0.0);
            for (int64_t j = lo; j <= p; ++j) {
                const float* v = &hv[static_cast<size_t>(ring > 0 ? j % ring : j) * kKvRow + static_cast<size_t>(h / kPerGroup) * kHeadDim];
                const double w = std::exp(l[static_cast<size_t>(j - lo)] - top);
                sum += w;
                for (int i = 0; i < kHeadDim; ++i) o[static_cast<size_t>(i)] += w * v[i];
            }
            sum += std::exp(sink[th] - top);
            for (int i = 0; i < kHeadDim; ++i) ref.push_back(o[static_cast<size_t>(i)] / sum / (1.0 + std::exp(-static_cast<double>(gate[th * kHeadDim + i]))));
        }
    const auto picked = [&](const Dev<float>& d) {
        const Floats all = d.host();
        Floats some;
        for (const int t : checked) some.insert(some.end(), all.begin() + t * kHeads * kHeadDim, all.begin() + (t + 1) * kHeads * kHeadDim);
        return some;
    };
    const std::string what = std::string(window > 0 ? "window" : "full") + ", " + std::to_string(rows) + " rows at " + std::to_string(pos) + (kv == Kv::Int8 ? ", int8" : "");
    if (rows <= 64) {
        for (int t = 0; t < rows; t += 8) run(y.p, t, std::min(8, rows - t), Way::Rows);
        for (int t = 0; t < rows; ++t) run(y1.p, t, 1, Way::Rows);
        check("attention, " + what, picked(y), ref, 2e-5), same("attention, " + what, y.host(), y1.host());
    }
    const auto divided = [&](Way way, const std::string& name) {   // the rows of y in two calls, at an odd one
        const int m = rows / 2 | 1;
        run(y1.p, 0, m, way), run(y1.p, m, rows - m, way);
        same(name + what, y.host(), y1.host(), ", in two calls");
    };
    run(y.p, 0, rows, Way::Chunk);
    check("prompt attention, " + what, picked(y), ref, 7.5e-3);
    divided(Way::Chunk, "prompt attention, ");
    (kv == Kv::Fp16 ? chunk_bits : chunk_bits_int8) = fold(kv == Kv::Fp16 ? chunk_bits : chunk_bits_int8, y.host());
    if (!basalt::oldgpu::attention::has_cores()) return;
    run(y.p, 0, rows, Way::Cores);   // rounds queries, weights and values to FP16
    check("prompt attention on tensor cores, " + what, picked(y), ref, 7.5e-3);
    divided(Way::Cores, "prompt attention on tensor cores, ");
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::printf("no CUDA card\n"), 77;
    for (int d = 0; d < cards; ++d) {
        good(cudaSetDevice(d));
        cudaDeviceProp p;
        good(cudaGetDeviceProperties(&p, d));
        std::printf("%s\n", p.name);
        rng.seed(11);   // every card gets the same inputs
        test_rows();
        test_clips(0.0f, 0.0f, 0), test_clips(0.1f, 8192.0f, 8188), test_clips(0.1f, 8192.0f, 100000);
        for (const bool fresh : {true, false}) test_conv(fresh);
        for (const bool taps : {false, true}) test_store(taps, Kv::Fp16);
        for (const bool normed : {false, true}) {
            for (int n = 1; n <= kMaxStates; ++n) test_mix(n, 1, normed);
            test_mix(2, 3, normed), test_mix(4, 3, normed), test_mix(2, 4, normed);
        }
        for (const int n : {1, 3}) test_control(n);
        test_control_bits();
        test_attend(0, 5, 0), test_attend(0, 5, 1024), test_attend(1020, 9, 1024), test_attend(1500, 40, 1024), test_attend(5000, 9, 0);
        test_attend(0, 512, 1024), test_attend(1400, 512, 1024), test_attend(3000, 512, 0);
        // as the first kernel gave them, on every card
        constexpr uint64_t kChunkBits = 0x66f92b9e81a2c6b5;
        failures += chunk_bits != kChunkBits;
        std::printf("  %s %-52s %016llx\n", chunk_bits == kChunkBits ? "ok  " : "FAIL", "prompt attention, the bits of the first kernel", static_cast<unsigned long long>(chunk_bits));
        chunk_bits = kNoBits;
        for (const auto& [pos, rows, window] : {std::tuple(0, 5, 0), std::tuple(0, 5, 1024), std::tuple(1500, 40, 1024), std::tuple(5000, 9, 0), std::tuple(1400, 512, 1024), std::tuple(3000, 512, 0)})
            test_attend(pos, rows, window, Kv::Int8);
        // over int8 cells too: the accuracy gate's verdict on int8 K/V holds for a faster kernel only if it writes these
        constexpr uint64_t kChunkBitsInt8 = 0x3738fd50d88c362d;
        failures += chunk_bits_int8 != kChunkBitsInt8;
        std::printf("  %s %-52s %016llx\n", chunk_bits_int8 == kChunkBitsInt8 ? "ok  " : "FAIL", "prompt attention over int8 cells, the bits", static_cast<unsigned long long>(chunk_bits_int8));
        chunk_bits_int8 = kNoBits;
        for (const bool taps : {false, true}) test_store(taps, Kv::Int8);
        // where a step of keys meets an edge: a window that opens in a later tile of its step, a ring's end within a step, a last step
        // of one tile or of one key, the bias's extent within a step; both kinds of cells
        for (const auto& [pos, rows, window] : {std::tuple(1055, 70, 1024), std::tuple(1521, 33, 1024), std::tuple(3040, 130, 1024), std::tuple(31, 34, 0), std::tuple(1024, 65, 0), std::tuple(4128, 97, 0)})
            test_attend(pos, rows, window), test_attend(pos, rows, window, Kv::Int8);
        const uint64_t edge_bits = (chunk_bits ^ chunk_bits_int8) * 0x100000001b3ull;
        constexpr uint64_t kEdgeBits = 0x92d1c39049044967;
        failures += edge_bits != kEdgeBits;
        std::printf("  %s %-52s %016llx\n", edge_bits == kEdgeBits ? "ok  " : "FAIL", "prompt attention, the bits at the edges", static_cast<unsigned long long>(edge_bits));
        chunk_bits = chunk_bits_int8 = kNoBits;
    }
    std::printf("%s\n", failures == 0 ? "all ok" : (std::to_string(failures) + " checks FAILED").c_str());
    return failures == 0 ? 0 : 1;
}
