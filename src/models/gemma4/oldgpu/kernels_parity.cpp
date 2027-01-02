// src/models/gemma4/oldgpu/kernels_parity.cpp - Gemma 4's old-card kernels on every visible card: the glue and prepare()
// and attend() against their host twins bit for bit, attend() also against a plain reference in double precision (window layers of the 26B
// and the 31B, full layers whose keys are their values, at depths that take one tile, several parts and several tiles a
// part), each row with the same bits alone and among others, a drafter's row (queries turned at the anchor, keys up to
// the position before), and every FP32 result of one card against the first card's.
// Exit 77 without a card.
#include "models/gemma4/oldgpu/kernels.hpp"
#include "oldgpu/gqa_cores.hpp"

#include "models/gemma4/oldgpu/row_math.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace basalt::models::gemma4::oldgpu;
using basalt::models::gemma4::LayerShape;

constexpr size_t kScratch = size_t{12} << 20;   ///< floats: the stage's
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

using Floats = std::vector<float>;
using Halves = std::vector<uint16_t>;

Floats normal(std::mt19937& rng, size_t n, float s = 1.0f, float mean = 0.0f) {
    std::normal_distribution<float> d(mean, s);
    Floats v(n);
    for (float& x : v) x = d(rng);
    return v;
}
template <class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0; }

/// The largest difference over the largest reference value, of all values.
double off(const Floats& got, const Floats& want) {
    double top = 0, err = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        top = std::max(top, static_cast<double>(std::fabs(want[i])));
        err = std::max(err, std::isfinite(got[i]) ? static_cast<double>(std::fabs(got[i] - want[i])) : static_cast<double>(INFINITY));
    }
    return err / std::max(top, 1e-30);
}

/// What the first card gave under a name: FP32 kernels give the same bits on every card of a run.
std::map<std::string, Floats> first_card;
void as_first_card(const std::string& name, const Floats& v) {
    const auto it = first_card.find(name);
    if (it == first_card.end()) return (void) first_card.emplace(name, v);
    expect(same(it->second, v), name + ": the first card's bits");
}

void glue() {
    std::mt19937 rng(41);
    for (const int n : {2816, 5376, 1024}) {   // the 26B, the 31B, the assistant drafter
        const int rows = 7;
        const std::string tag = " (width " + std::to_string(n) + ")";
        const Floats x = normal(rng, static_cast<size_t>(rows) * n, 3.0f), y = normal(rng, x.size(), 0.5f), routed = normal(rng, x.size(), 20.0f);
        const Floats w1 = normal(rng, static_cast<size_t>(n), 0.3f, 1.0f), w2 = normal(rng, w1.size(), 0.3f, 1.0f), w3 = normal(rng, w1.size(), 0.3f, 1.0f),
                     w4 = normal(rng, w1.size(), 0.3f, 1.0f);
        const Floats scalar = {0.731f};
        const Dev<float> dw1(w1), dw2(w2), dw3(w3), dw4(w4), dscalar(scalar), dy(y), drouted(routed);
        const float eps = 1e-6f;
        {
            const Dev<float> dx(x);
            Dev<float> out(x.size()), plain(x.size());
            norm_rows(dx.p, dw1.p, rows, n, eps, out.p, nullptr);
            norm_rows(dx.p, nullptr, rows, n, eps, plain.p, nullptr);
            Floats h(x.size()), hp(x.size());
            norm_rows_host(x.data(), w1.data(), rows, n, eps, h.data());
            norm_rows_host(x.data(), nullptr, rows, n, eps, hp.data());
            expect(same(out.host(), h) && same(plain.host(), hp), "norm_rows = host" + tag);
            as_first_card("norm" + tag, out.host());
        }
        {
            Dev<float> dx(x), m(x.size()), r(x.size()), e(x.size());
            AfterAttention a;
            a.x = dx.p, a.y = dy.p, a.w_post = dw1.p, a.ffn_norm = dw2.p, a.pre_ffw2 = dw3.p, a.mlp_in = m.p, a.router_in = r.p, a.expert_in = e.p, a.eps = eps;
            after_attention(a, rows, n, nullptr);
            Floats hx = x, hm(x.size()), hr(x.size()), he(x.size());
            AfterAttention b = a;
            b.x = hx.data(), b.y = y.data(), b.w_post = w1.data(), b.ffn_norm = w2.data(), b.pre_ffw2 = w3.data(), b.mlp_in = hm.data(), b.router_in = hr.data(), b.expert_in = he.data();
            after_attention_host(b, rows, n);
            expect(same(dx.host(), hx) && same(m.host(), hm) && same(r.host(), hr) && same(e.host(), he), "after_attention = host" + tag);
            // a row alone has the bits it has among others
            Dev<float> one(Floats(x.begin() + 3 * n, x.begin() + 4 * n)), m1(static_cast<size_t>(n));
            AfterAttention c = a;
            c.x = one.p, c.y = dy.p + 3 * n, c.mlp_in = m1.p, c.router_in = nullptr, c.expert_in = nullptr;
            after_attention(c, 1, n, nullptr);
            expect(same(m1.host(), Floats(hm.begin() + 3 * n, hm.begin() + 4 * n)), "after_attention: a row alone" + tag);
            as_first_card("after_attention" + tag, m.host());
        }
        for (const bool moe : {true, false}) {
            Dev<float> dx(x), next(x.size());
            FfnEnd f;
            f.x = dx.p, f.mlp = dy.p, f.routed = moe ? drouted.p : nullptr, f.n1 = dw1.p, f.n2 = dw2.p, f.n_post = dw3.p, f.scalar = dscalar.p, f.next_w = dw4.p, f.next = next.p, f.eps = eps;
            ffn_end(f, rows, n, nullptr);
            Floats hx = x, hn(x.size());
            FfnEnd g = f;
            g.x = hx.data(), g.mlp = y.data(), g.routed = moe ? routed.data() : nullptr, g.n1 = w1.data(), g.n2 = w2.data(), g.n_post = w3.data(), g.scalar = scalar.data(), g.next_w = w4.data(),
            g.next = hn.data();
            ffn_end_host(g, rows, n);
            expect(same(dx.host(), hx) && same(next.host(), hn), std::string("ffn_end = host, ") + (moe ? "with experts" : "dense") + tag);
            as_first_card(std::string("ffn_end ") + (moe ? "moe" : "dense") + tag, next.host());
        }
        {
            const int experts = 128;
            const Floats w = normal(rng, static_cast<size_t>(experts) * n, 0.05f);
            const Dev<float> dw(w), dx(x);
            Dev<float> out(static_cast<size_t>(rows) * experts);
            router_logits(dw.p, dx.p, rows, experts, n, out.p, nullptr);
            Floats h(out.n);
            router_logits_host(w.data(), x.data(), rows, experts, n, h.data());
            expect(same(out.host(), h), "router_logits = host" + tag);
            as_first_card("router" + tag, out.host());
            // a prompt's rows take another kernel: these seven eleven times over, which is not whole tiles
            constexpr int kTimes = 11;
            Floats many, want;
            for (int i = 0; i < kTimes; ++i) many.insert(many.end(), x.begin(), x.end()), want.insert(want.end(), h.begin(), h.end());
            const Dev<float> dm(many);
            Dev<float> out_many(want.size());
            router_logits(dw.p, dm.p, kTimes * rows, experts, n, out_many.p, nullptr);
            expect(same(out_many.host(), want), "router_logits of " + std::to_string(kTimes * rows) + " rows = host" + tag);
        }
    }
    const Floats gate = normal(rng, 100003, 4.0f), up = normal(rng, gate.size(), 4.0f);
    {
        const Dev<float> dg(gate), du(up);
        Dev<float> out(gate.size());
        gelu_mul(dg.p, du.p, static_cast<int64_t>(gate.size()), out.p, nullptr);
        Floats h(gate.size());
        gelu_mul_host(gate.data(), up.data(), static_cast<int64_t>(gate.size()), h.data());
        expect(same(out.host(), h), "gelu_mul = host");
        double worst = 0;
        for (size_t i = 0; i < gate.size(); ++i) {
            const double x = gate[i], want = 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))) * up[i];
            worst = std::max(worst, std::fabs(h[i] - want) / std::max(1.0, std::fabs(want)));
        }
        expect(worst < 2e-6, "gelu_mul against the formula in double precision: off by " + std::to_string(worst));
    }
    {
        Floats logits = normal(rng, 262144 + 5, 25.0f);
        Dev<float> d(logits);
        softcap_values(d.p, static_cast<int64_t>(logits.size()), 30.0f, nullptr);
        Floats h = logits;
        softcap_values_host(h.data(), static_cast<int64_t>(h.size()), 30.0f);
        expect(same(d.host(), h), "softcap_values = host");
        double worst = 0;
        for (size_t i = 0; i < h.size(); ++i) worst = std::max(worst, std::fabs(h[i] - 30.0 * std::tanh(logits[i] / 30.0)));
        expect(worst < 2e-5, "softcap_values against 30 tanh(x / 30): off by " + std::to_string(worst));
    }
}

struct Layer {
    const char* name;
    LayerShape sh;
    double base;
    int64_t cap;        ///< cells
    int64_t pos0;       ///< the tested rows' first position
    int rows;
};

/// Queries whose highest score by far lies at an edge of the keys a row sees: the heads take in turn its last key, the first one
/// behind it, its first key and the one before (where there is none, the first key of its last tile). Random queries give a
/// single key of thousands next to no weight; here a key lost, or one too many, decides the head's result.
Floats edge_queries(const Layer& l, const Attend& host) {
    const LayerShape& sh = l.sh;
    Floats q(static_cast<size_t>(l.rows) * sh.n_head * sh.hd);
    std::vector<double> key(static_cast<size_t>(sh.hd));
    for (int r = 0; r < l.rows; ++r) {
        const int64_t last = l.pos0 + r, first = sh.window > 0 ? std::max<int64_t>(last - sh.window + 1, 0) : 0;
        const int64_t edges[4] = {last, last + 1, first, first > 0 ? first - 1 : last / 256 * 256};
        for (int head = 0; head < sh.n_head; ++head) {
            reference_key(host, edges[head % 4], head / (sh.n_head / sh.n_kv), key.data());
            double square = 0.0;
            for (const double x : key) square += x * x;
            float* to = q.data() + (static_cast<size_t>(r) * sh.n_head + head) * sh.hd;
            for (int i = 0; i < sh.hd; ++i) to[i] = static_cast<float>(60.0 / square * key[static_cast<size_t>(i)]);   // a score of 60; the random keys' stay far below
        }
    }
    return q;
}

/// The attention of the rows `q_last` over the layer's filled cells against the reference and against itself. `a` has the
/// card's cells and tables, `ref` the host's.
void compare(const Layer& l, Attend a, Attend ref, const Dev<float>& scratch, const Floats& q_last, const std::string& tag) {
    const LayerShape& sh = l.sh;
    const int qd = sh.n_head * sh.hd;
    const Dev<float> dq(q_last);
    Dev<float> out(q_last.size());
    a.q = dq.p, a.out = out.p;
    // in the calls a stage makes of a chunk's rows, which the scratch divides
    int calls = 0;
    for (int r = 0; r < l.rows; ++calls) {
        Attend b = a;
        b.q += static_cast<size_t>(r) * qd, b.pos0 += r, b.out += static_cast<size_t>(r) * qd;
        const int n = attend_rows_at_once(b, l.rows - r, scratch.n);
        attend(b, n, scratch.p, nullptr);
        r += n;
    }
    const Floats got = out.host();
    bool bits = true;
    for (const int r : {0, l.rows / 3, l.rows - 1}) {
        Floats one(static_cast<size_t>(qd));
        Attend b = ref;
        b.q = q_last.data() + static_cast<size_t>(r) * qd, b.pos0 = l.pos0 + r, b.out = one.data();
        attend_host(b, 1);
        bits = bits && std::memcmp(one.data(), got.data() + static_cast<size_t>(r) * qd, one.size() * sizeof(float)) == 0;
    }
    expect(bits, "attend = host" + tag);
    Floats want(got.size());
    ref.q = q_last.data(), ref.out = want.data();
    attend_reference(ref, l.rows);
    const double err = off(got, want);
    expect(err < 2e-4, "attend against the reference, " + std::to_string(calls) + " calls" + tag + ": off by " + std::to_string(err) + " of the largest");
    // each row alone: its own grid of parts, its own bits
    bool alone = true;
    for (const int r : {0, l.rows / 2, l.rows - 1}) {
        Dev<float> one(static_cast<size_t>(qd));
        Attend b = a;
        b.q = dq.p + static_cast<size_t>(r) * qd, b.pos0 = l.pos0 + r, b.out = one.p;
        attend(b, 1, scratch.p, nullptr);
        alone = alone && same(one.host(), Floats(got.begin() + static_cast<size_t>(r) * qd, got.begin() + static_cast<size_t>(r + 1) * qd));
    }
    expect(alone, "attend: a row alone has the bits it has in a window" + tag);
    as_first_card("attend" + tag, got);

    // a chunk's rows on FP16 tensor cores (oldgpu/gqa_cores.hpp): queries, derived keys and weights rounded to FP16
    {
        namespace gqa = basalt::oldgpu::gqa;
        gqa::Cores c;
        c.q = dq.p, c.pos0 = l.pos0, c.k_weight = a.k_norm, c.rope = a.rope, c.kv = a.kv;
        c.sh.n_head = sh.n_head, c.sh.n_kv = sh.n_kv, c.sh.hd = sh.hd, c.sh.rot = sh.rot, c.sh.window = sh.window;
        const char* why = nullptr;
        if (gqa::cores_can(c, why)) {
            for (const bool two : {false, true}) {   // rounded once, and in two terms as the few rows are
                const std::string name = two ? "attend_on_cores in two terms" : "attend_on_cores";
                Dev<float> chunk(q_last.size());
                c.out = chunk.p;
                gqa::attend_on_cores(c, l.rows, two, nullptr);
                const Floats on_cores = chunk.host();
                const double e1 = off(on_cores, want);
                expect(e1 < (two ? 2e-4 : 2e-2), name + " against the reference" + tag + ": off by " + std::to_string(e1) + " of the largest");
                bool alone = true;
                for (const int r : {0, l.rows / 2, l.rows - 1}) {
                    Dev<float> one(static_cast<size_t>(qd));
                    gqa::Cores b = c;
                    b.q = dq.p + static_cast<size_t>(r) * qd, b.pos0 = l.pos0 + r, b.out = one.p;
                    gqa::attend_on_cores(b, 1, two, nullptr);
                    alone = alone && same(one.host(), Floats(on_cores.begin() + static_cast<size_t>(r) * qd, on_cores.begin() + static_cast<size_t>(r + 1) * qd));
                }
                expect(alone, name + ": a row alone has the bits it has in a chunk" + tag);
                if (const int m = l.rows / 2 | 1; m < l.rows) {   // two calls divided at an odd row
                    Dev<float> parts2(q_last.size());
                    gqa::Cores b = c;
                    b.out = parts2.p;
                    gqa::attend_on_cores(b, m, two, nullptr);
                    b.q += static_cast<size_t>(m) * qd, b.pos0 += m, b.out += static_cast<size_t>(m) * qd;
                    gqa::attend_on_cores(b, l.rows - m, two, nullptr);
                    expect(same(parts2.host(), on_cores), name + ": the same bits in two calls" + tag);
                }
                as_first_card(name + tag, on_cores);
                if (two) {   // a gate that is open (its sigmoid is 1) keeps a call from the plan of RTX 30 cards (gqa_cores_teams.hpp)
                    const Dev<float> open(Floats(q_last.size(), INFINITY));
                    Dev<float> gated(q_last.size());
                    gqa::Cores b = c;
                    b.gate = open.p, b.out = gated.p;
                    gqa::attend_on_cores(b, l.rows, two, nullptr);
                    expect(same(gated.host(), on_cores), name + ": the same bits by either plan of a block" + tag);
                }
            }
            // a few rows: the keys in parts, a row's parts its own; two FP16 terms, so close to the FP32 kernel
            const int few = std::min(l.rows, 8);
            Dev<float> room(gqa::cores_scratch_floats(c, few)), window(static_cast<size_t>(few) * qd);
            gqa::Cores w = c;
            w.out = window.p;
            gqa::attend_few_on_cores(w, few, room.p, nullptr);
            const Floats in_window = window.host();
            const double e2 = off(in_window, Floats(want.begin(), want.begin() + static_cast<size_t>(few) * qd));
            expect(e2 < 2e-4, "attend_few_on_cores against the reference" + tag + ": off by " + std::to_string(e2) + " of the largest");
            alone = true;
            for (const int r : {0, few / 2, few - 1}) {
                Dev<float> one(static_cast<size_t>(qd));
                gqa::Cores b = c;
                b.q = dq.p + static_cast<size_t>(r) * qd, b.pos0 = l.pos0 + r, b.out = one.p;
                gqa::attend_few_on_cores(b, 1, room.p, nullptr);
                alone = alone && same(one.host(), Floats(in_window.begin() + static_cast<size_t>(r) * qd, in_window.begin() + static_cast<size_t>(r + 1) * qd));
            }
            expect(alone, "attend_few_on_cores: a row alone has the bits it has in a window" + tag);
            as_first_card("attend_few_on_cores" + tag, in_window);
        }
    }
}

/// Fills the layer's cells for positions [0, pos0 + rows] through prepare() in pieces, on the card and on the host, and compares
/// both; the last position is behind every tested row. Then the attention of the `rows` rows from pos0 on.
void attention(const Layer& l, std::mt19937& rng) {
    const LayerShape& sh = l.sh;
    const int hd = sh.hd, qd = sh.n_head * hd, kd = sh.n_kv * hd;
    const std::string tag = std::string(" (") + l.name + ", position " + std::to_string(l.pos0) + ")";
    const int64_t positions = l.pos0 + l.rows + 1;
    Floats lo(basalt::oldgpu::gqa::rope_lo_floats(hd)), hi(basalt::oldgpu::gqa::rope_hi_floats(hd, positions));
    basalt::oldgpu::gqa::rope_tables(hd, sh.rot, l.base, positions, lo.data(), hi.data());
    const Floats q_norm = normal(rng, static_cast<size_t>(hd), 0.2f, 1.0f), k_norm = normal(rng, static_cast<size_t>(hd), 0.2f, 1.0f);
    const Dev<float> dlo(lo), dhi(hi), dqn(q_norm), dkn(k_norm);
    const size_t cells = static_cast<size_t>(l.cap) * kd;
    Dev<uint16_t> dk(sh.one ? 1 : cells), dv(cells);
    Halves hk(sh.one ? 1 : cells), hv(cells);
    // the rows before the tested ones in pieces of at most 64 (a ring holds its window and 64 more)
    const int piece = 64;
    Floats q_last;
    bool prepared = true;
    for (int64_t at = 0; at < positions;) {
        const bool tested = at == l.pos0;
        const int n = static_cast<int>(tested ? l.rows : at < l.pos0 ? std::min<int64_t>(piece, l.pos0 - at) : 1);
        const Floats q = normal(rng, static_cast<size_t>(n) * qd, 2.0f), k = normal(rng, static_cast<size_t>(n) * kd, 2.0f), v = normal(rng, static_cast<size_t>(n) * kd, 2.0f);
        const Dev<float> dq(q), dkk(k), dvv(v);
        Dev<float> out(q.size());
        Prepare p;
        p.q = dq.p, p.k = dkk.p, p.v = dvv.p, p.q_norm = dqn.p, p.k_norm = dkn.p, p.pos0 = at, p.rope = {dlo.p, dhi.p}, p.sh = sh;
        p.kv = {sh.one ? nullptr : dk.p, dv.p, l.cap}, p.q_out = out.p;
        prepare(p, n, nullptr);
        Floats hout(q.size());
        Prepare h = p;
        h.q = q.data(), h.k = k.data(), h.v = v.data(), h.q_norm = q_norm.data(), h.k_norm = k_norm.data(), h.rope = {lo.data(), hi.data()};
        h.kv = {sh.one ? nullptr : hk.data(), hv.data(), l.cap}, h.q_out = hout.data();
        prepare_host(h, n);
        prepared = prepared && same(out.host(), hout);
        if (tested) {
            q_last = out.host();
            // the cells alone (a prompt's last layer): over cells that hold other rows' values
            const Halves k_all = dk.host(), v_all = dv.host();
            const Dev<uint16_t> k2(Halves(k_all.size(), 0x3c00)), v2(Halves(v_all.size(), 0x3c00));
            Prepare c = p;
            c.q = nullptr, c.q_norm = nullptr, c.q_out = nullptr, c.cells_only = true, c.kv = {sh.one ? nullptr : k2.p, v2.p, l.cap};
            prepare(c, n, nullptr);
            const Halves k_got = k2.host(), v_got = v2.host();
            bool cells_same = true;
            for (int64_t pos = at; pos < at + n; ++pos) {
                const size_t from = static_cast<size_t>(pos % l.cap) * kd, bytes = static_cast<size_t>(kd) * 2;
                cells_same = cells_same && std::memcmp(&v_got[from], &v_all[from], bytes) == 0 && (sh.one || std::memcmp(&k_got[from], &k_all[from], bytes) == 0);
            }
            expect(cells_same, "prepare: the cells alone have the same bits" + tag);
        }
        at += n;
    }
    expect(prepared && same(dv.host(), hv) && (sh.one || same(dk.host(), hk)), "prepare = host, queries and cells" + tag);
    as_first_card("prepared queries" + tag, q_last);

    Attend a;
    a.pos0 = l.pos0, a.k_norm = dkn.p, a.rope = {dlo.p, dhi.p}, a.sh = sh, a.kv = {sh.one ? nullptr : dk.p, dv.p, l.cap};
    Attend ref = a;
    ref.k_norm = k_norm.data(), ref.rope = {lo.data(), hi.data()}, ref.kv = {sh.one ? nullptr : hk.data(), hv.data(), l.cap};
    const Dev<float> scratch(std::max(attend_scratch_floats(sh), kScratch));
    compare(l, a, ref, scratch, q_last, tag);
    compare(l, a, ref, scratch, edge_queries(l, ref), tag + ", weight on the edge keys");

    // a drafter's row: one query row turned at the anchor's position, the keys up to the position before it
    if (l.pos0 > 0) {
        const Floats q = normal(rng, static_cast<size_t>(qd), 2.0f);
        const Dev<float> dq1(q);
        Dev<float> turned(q.size()), o(q.size());
        Prepare p;
        p.q = dq1.p, p.q_norm = dqn.p, p.pos0 = l.pos0, p.turn_at = l.pos0, p.rope = {dlo.p, dhi.p}, p.sh = sh, p.kv = a.kv, p.q_out = turned.p, p.q_only = true;
        prepare(p, 1, nullptr);
        const Halves before = dv.host();
        Attend d = a;
        d.q = turned.p, d.pos0 = l.pos0, d.seen = l.pos0 - 1, d.out = o.p;
        attend(d, 1, scratch.p, nullptr);
        const Floats tq = turned.host();
        Floats w(q.size());
        Attend dr = ref;
        dr.q = tq.data(), dr.pos0 = l.pos0, dr.seen = l.pos0 - 1, dr.out = w.data();
        attend_reference(dr, 1);
        const double e2 = off(o.host(), w);
        expect(e2 < 2e-4 && same(before, hv), "a drafter's row: queries alone, keys up to the position before" + tag + ": off by " + std::to_string(e2));
    }
}

void attentions() {
    std::mt19937 rng(7);
    const auto shape = [](int heads, int kv, int hd, int rot, int window, bool one) {
        LayerShape s;
        s.n_head = heads, s.n_kv = kv, s.hd = hd, s.rot = rot, s.window = window, s.one = one;
        return s;
    };
    const LayerShape window26 = shape(16, 8, 256, 128, 1024, false), full26 = shape(16, 2, 512, 64, 0, true);
    const LayerShape window31 = shape(32, 16, 256, 128, 1024, false), full31 = shape(32, 4, 512, 64, 0, true);
    const LayerShape draft_window = shape(16, 8, 256, 128, 1024, false);   // the assistant reads the 26B's own caches
    const Layer layers[] = {
        {"26B window layer, ring of 1536", window26, 1e4, 1536, 0, 5},          // the first rows: fewer keys than a tile
        {"26B window layer, ring of 1536", window26, 1e4, 1536, 700, 16},       // inside the window, three tiles
        {"26B window layer, ring of 1536", window26, 1e4, 1536, 3000, 64},      // the ring has wrapped, five tiles, a window's first key inside a tile
        {"26B full layer, keys from values", full26, 1e6, 4096, 0, 3},
        {"26B full layer, keys from values", full26, 1e6, 4096, 1500, 8},       // six tiles
        {"26B full layer, keys from values", full26, 1e6, 20480, 20000, 4},     // 79 tiles: two tiles a part
        {"31B window layer", window31, 1e4, 1536, 1300, 4},
        {"31B full layer", full31, 1e6, 2048, 900, 4},
        {"drafter over a window cache", draft_window, 1e4, 1536, 1100, 2},
        {"26B full layer, keys from values", full26, 1e6, 20480, 16370, 14},    // up to where a part becomes two tiles
        {"26B full layer, keys from values", full26, 1e6, 20480, 16360, 40},    // and across it
        {"26B full layer, keys from values", full26, 1e6, 4096, 3000, 2},       // two rows: blocks of 16 queries
        {"26B full layer, keys from values", full26, 1e6, 20480, 20002, 2},     // and in parts of two tiles
        {"26B window layer, ring of 1536", window26, 1e4, 1536, 5000, 7},       // the window layers' blocks of 16 queries, 5 to 8 rows
        // chunks: more rows than a block of the tensor-core kernel has (32 and 4 of the 26B's), and not whole blocks
        {"26B window layer, a chunk's group", window26, 1e4, 1536, 2000, 64},
        {"26B window layer, a chunk's first rows", window26, 1e4, 1536, 0, 50},
        {"26B window layer, a chunk's piece of 512", window26, 1e4, 1536, 2100, 512},   // every cell beyond the window written before it is read
        {"26B window layer, a piece at the start", window26, 1e4, 1536, 0, 300},
        {"26B full layer, a chunk", full26, 1e6, 4096, 1000, 21},
        {"31B full layer, a chunk", full31, 1e6, 4096, 1500, 9},
    };
    for (const Layer& l : layers) attention(l, rng);
}

void parts_grid() {
    using basalt::models::gemma4::oldgpu::row::parts_of;
    bool ok = true;
    for (const int64_t pos : {int64_t{0}, int64_t{255}, int64_t{256}, int64_t{16383}, int64_t{16384}, int64_t{131071}, int64_t{262143}}) {
        const auto full = parts_of(pos, -1, 0), window = parts_of(pos, -1, 1024);
        ok = ok && full.n >= 1 && full.n <= 64 && full.first == 0 && full.last == pos && (full.per & (full.per - 1)) == 0 &&
             (pos / 256 / full.per - full.part0 + 1) == full.n;
        ok = ok && window.per == 1 && window.n <= 5 && window.last - window.first + 1 == std::min<int64_t>(pos + 1, 1024);
    }
    expect(ok, "a row's parts: at most 64 on the grid, a window layer's at most 5");
}

}  // namespace

int main() try {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::printf("no card\n"), 77;
    parts_grid();
    for (int d = 0; d < cards; ++d) {
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, d);
        cudaSetDevice(d);
        std::printf("%s (sm_%d%d)\n", p.name, p.major, p.minor);
        glue();
        attentions();
        const cudaError_t e = cudaGetLastError();
        expect(e == cudaSuccess, std::string("CUDA state ") + cudaGetErrorString(e));
    }
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures != 0;
} catch (const std::exception& e) {
    std::printf("FAILED: %s\n", e.what());
    return 1;
}
