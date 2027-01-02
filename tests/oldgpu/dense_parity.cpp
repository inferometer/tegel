// tests/oldgpu/dense_parity.cpp - the dense products of every weight type against the scalar decoder and an FP64 sum, on every
// visible card, and each row alone against the same row among others. `--bench`: their speed on a large matrix instead.
// `--halves`: a layer's shapes against half their output rows. `--hosted`: MLPs in host memory, a few rows on the CPU, over the
// link, and on both at once.
#include "backend/common/lowbit_decode.hpp"
#include "backend/common/lowbit_geometry.hpp"
#include "oldgpu/blocks.hpp"
#include "oldgpu/dense.hpp"
#include "oldgpu/host_mlp.hpp"
#include "oldgpu/pack_form.hpp"
#include "random_blocks.hpp"

#include "basalt/kernels/nvfp4_planes.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
using basalt::backend::QuantFormat;
using basalt::oldgpu::Dense, basalt::oldgpu::Matrix, basalt::oldgpu::matrix_bytes, basalt::oldgpu::matrix_tail;
namespace lowbit = basalt::backend::lowbit;

struct Type {
    QuantFormat f;
    const char* name;
    double coarse;       ///< the error 8-bit activations may leave, over a row's largest value
};
using enum QuantFormat;
const Type kTypes[] = {
    {Q2_K, "Q2_K", 3e-2},    {Q3_K, "Q3_K", 2e-2},      {Q4_K, "Q4_K", 2e-2},       {Q5_K, "Q5_K", 2e-2},     {Q6_K, "Q6_K", 2e-2},
    {Q8_0, "Q8_0", 1e-3},    {Q5_0, "Q5_0", 2e-2},      {Q5_1, "Q5_1", 2e-2},       {Q4_0, "Q4_0", 2e-2},     {Q4_1, "Q4_1", 2e-2},
    {Q2_0, "Q2_0", 2e-2},    {IQ1_S, "IQ1_S", 2e-2},    {IQ1_M, "IQ1_M", 2e-2},     {IQ2_XXS, "IQ2_XXS", 2e-2}, {IQ2_XS, "IQ2_XS", 2e-2},
    {IQ2_S, "IQ2_S", 2e-2},  {IQ3_XXS, "IQ3_XXS", 2e-2}, {IQ3_S, "IQ3_S", 2e-2},    {IQ4_NL, "IQ4_NL", 2e-2}, {IQ4_XS, "IQ4_XS", 2e-2},
    {NVFP4, "NVFP4", 2e-2},  {MXFP4, "MXFP4", 2e-2},    {MXFP8, "MXFP8", 5e-3},
};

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

std::mt19937 rng(7);

std::vector<uint8_t> weights(const Type& t, int n_out, int n_in) {
    std::vector<uint8_t> w = oldgpu_test::random_rows(t.f, n_out, n_in, rng());
    w.resize(matrix_bytes(static_cast<int>(t.f), n_out, n_in));
    return w;
}

std::vector<float> normal(size_t n) {
    std::normal_distribution<float> d;
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}

void parity(const Type& t, int n_in, int n_out) {
    constexpr int rows = 67;
    std::vector<uint8_t> w = weights(t, n_out, n_in);
    const std::vector<float> x = normal(static_cast<size_t>(rows) * n_in);
    const int elems = lowbit::block_elems(t.f), bytes = lowbit::block_bytes(t.f);
    std::vector<double> want(static_cast<size_t>(rows) * n_out);
    std::vector<double> row(n_in);
    for (int o = 0; o < n_out; ++o) {
        const uint8_t* p = w.data() + static_cast<size_t>(o) * (n_in / elems) * bytes;
        for (int i = 0; i < n_in; ++i) row[i] = lowbit::decode_elem(t.f, p + i / elems * bytes, i % elems);
        for (int r = 0; r < rows; ++r) {
            double a = 0;
            for (int i = 0; i < n_in; ++i) a += row[i] * x[static_cast<size_t>(r) * n_in + i];
            want[static_cast<size_t>(r) * n_out + o] = a;
        }
    }
    Matrix m;
    m.type = static_cast<int>(t.f), m.n_out = n_out, m.n_in = n_in, m.tail = matrix_tail(m.type, n_in);
    expect(basalt::oldgpu::find_top(w.data(), m), std::string(t.name) + "     the weights' range");
    w.resize(w.size() + m.tail, 0);
    Dev<uint8_t> dw(w);
    Dev<float> dx(x), out(want.size());
    m.w = dw.p;
    Dense d;
    Dense::Room room;
    room.rows = rows, room.half_cores = true;
    room.need(m.type, n_in);
    std::string err;
    if (!d.open(room, err)) return expect(false, err);
    d.load(m);
    const auto error = [&](const std::vector<float>& got) {
        double worst = 0;
        for (int r = 0; r < rows; ++r) {
            double top = 0, e = 0;
            for (int o = 0; o < n_out; ++o) {
                const size_t i = static_cast<size_t>(r) * n_out + o;
                top = std::max(top, std::fabs(want[i]));
                e = std::max(e, std::isfinite(got[i]) ? std::fabs(got[i] - want[i]) : INFINITY);
            }
            worst = std::max(worst, e / top);
        }
        return worst;
    };
    // The matrix as two, their outputs side by side: two cards' shares of the output rows, cut in half and elsewhere.
    const auto divided = [&](int cut, bool cores, const std::vector<float>& whole) {
        Matrix a = m, b = m;
        a.n_out = cut, b.n_out = n_out - cut, b.w += matrix_bytes(m.type, cut, n_in);
        d.load(a), d.load(b);
        cudaMemset(out.p, 0, out.n * sizeof(float));
        const bool ran = a.int8 == m.int8 && b.int8 == m.int8 && d.run(nullptr, a, dx.p, out.p, rows, cores, err, false, n_out) &&
                         d.run(nullptr, b, dx.p, out.p + cut, rows, cores, err, true, n_out);
        return ran && out.host() == whole;
    };
    const std::string shape = std::string(t.name) + " " + std::to_string(n_out) + " x " + std::to_string(n_in);
    char line[160];
    bool ran = d.run(nullptr, m, dx.p, out.p, rows, false, err);
    const std::vector<float> few = out.host();
    double e = error(few);
    std::snprintf(line, sizeof line, "%s, rows   error %.2g %s", shape.c_str(), e, err.c_str());
    expect(ran && e < 3e-6, line);
    bool same = true;
    for (const auto& [at, n] : {std::pair{0, 1}, {5, 2}, {30, 3}, {66, 1}, {40, 4}, {2, 64}}) {
        same = same && d.run(nullptr, m, dx.p + static_cast<size_t>(at) * n_in, out.p, n, false, err);
        same = same && std::memcmp(out.host().data(), few.data() + static_cast<size_t>(at) * n_out, static_cast<size_t>(n) * n_out * 4) == 0;
    }
    expect(same, std::string(t.name) + "     a row has the same bits among 1, 2, 3, 4, 64 and 67");
    const bool blocks = matrix_bytes(m.type, 1, 256) > 0;
    for (const int cut : {n_out / 2, n_out * 3 / 8})
        if (blocks) expect(divided(cut, false, few), shape + ": shares of " + std::to_string(cut) + " and " + std::to_string(n_out - cut) + " rows side by side");
    ran = d.run(nullptr, m, dx.p, out.p, rows, true, err);
    const std::vector<float> chunk = out.host();
    e = error(chunk);
    uint64_t sum = 0;   // for comparing cards of different machines
    for (const float v : chunk) {
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        sum = (sum ^ bits) * 0x100000001B3ull;
    }
    std::snprintf(line, sizeof line, "%s, chunk  error %.2g%s, bits %016llx %s", shape.c_str(), e, m.int8 ? "" : " (FP32: no tiles)", static_cast<unsigned long long>(sum), err.c_str());
    expect(ran && e < t.coarse, line);
    same = true;
    for (const auto& [at, n] : {std::pair{0, 1}, {1, 40}, {41, 3}, {44, 23}}) {
        same = same && d.run(nullptr, m, dx.p + static_cast<size_t>(at) * n_in, out.p, n, true, err);
        same = same && std::memcmp(out.host().data(), chunk.data() + static_cast<size_t>(at) * n_out, static_cast<size_t>(n) * n_out * 4) == 0;
    }
    expect(same, std::string(t.name) + "     a chunk's row has the same bits in chunks of 1, 40, 3 and 23");
    // An infinite input or a NaN leaves no number in its row's outputs, and the other rows as they were, in every arithmetic.
    Dense codes;   // few rows by 8-bit activations, for the types that have them
    Dense::Room low = room;
    low.few = rows, low.few_types = ~uint64_t{0};
    if (!codes.open(low, err)) return expect(false, err);
    ran = codes.run(nullptr, m, dx.p, out.p, rows, false, err);
    const std::vector<float> coded = out.host();
    struct Way {
        const char* name;
        Dense& by;
        const std::vector<float>& clean;
        bool cores;
    };
    for (const Way& way : {Way{"rows", d, few, false}, {"rows by 8 bits", codes, coded, false}, {"chunk", d, chunk, true}})
        for (const float bad : {INFINITY, -INFINITY, NAN}) {
            const int row = 41, at = n_in - 5;
            cudaMemcpy(dx.p + static_cast<size_t>(row) * n_in + at, &bad, 4, cudaMemcpyHostToDevice);
            ran = way.by.run(nullptr, m, dx.p, out.p, rows, way.cores, err);
            cudaMemcpy(dx.p + static_cast<size_t>(row) * n_in + at, &x[static_cast<size_t>(row) * n_in + at], 4, cudaMemcpyHostToDevice);
            const std::vector<float> got = out.host();
            int numbers = 0, others = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                if (i / n_out == static_cast<size_t>(row)) numbers += std::isfinite(got[i]);
                else others += std::memcmp(&got[i], &way.clean[i], 4) != 0;
            }
            std::snprintf(line, sizeof line, "%s, %s  with an input of %g: %d outputs of its row still a number, %d of others changed", shape.c_str(), way.name, bad, numbers, others);
            expect(ran && numbers == 0 && others == 0, line);
        }
    const std::vector<float> factors = normal(n_out);
    Dev<float> each(factors);
    Matrix scaled = m;
    scaled.scale = 0.37f, scaled.scales = each.p;
    ran = d.run(nullptr, scaled, dx.p, out.p, rows, false, err);
    std::vector<float> want_scaled = few;
    for (size_t i = 0; i < few.size(); ++i) want_scaled[i] = few[i] * 0.37f * factors[i % n_out];
    expect(ran && out.host() == want_scaled, std::string(t.name) + "     with a scale, and one for each output");
    for (const int cut : {n_out / 2, n_out * 3 / 8})
        if (blocks) expect(divided(cut, true, chunk), shape + ": a chunk's shares of " + std::to_string(cut) + " and " + std::to_string(n_out - cut) + " rows side by side");
    if (m.type != basalt::oldgpu::kMxfp8) return;
    Dense beside;   // a card without tensor cores takes part
    room.half_cores = false;
    ran = beside.open(room, err) && beside.run(nullptr, m, dx.p, out.p, rows, true, err);
    expect(ran && out.host() == few, std::string(t.name) + "     a chunk without tensor cores has the bits of rows " + err);
}

/// A chunk in longer pieces (Room::piece) has the bits of pieces of kPiece rows.
void long_pieces() {
    constexpr int rows = 2500, n_in = 2688, n_out = 3712;
    const std::vector<float> x = normal(static_cast<size_t>(rows) * n_in);
    Dev<float> dx(x), out(static_cast<size_t>(rows) * n_out);
    for (const Type& t : kTypes) {
        if (static_cast<int>(t.f) != basalt::oldgpu::kQ8) continue;
        std::vector<uint8_t> w = weights(t, n_out, n_in);
        Matrix m;
        m.type = static_cast<int>(t.f), m.n_out = n_out, m.n_in = n_in, m.tail = matrix_tail(m.type, n_in);
        w.resize(w.size() + m.tail, 0);
        Dev<uint8_t> dw(w);
        m.w = dw.p;
        std::vector<float> got[2];
        std::string err;
        bool ran = true;
        for (const int i : {0, 1}) {
            Dense d;
            Dense::Room room;
            room.rows = rows, room.piece = i == 0 ? Dense::kPiece : 4 * Dense::kPiece;
            room.need(m.type, n_in);
            if (!(ran = ran && d.open(room, err))) break;
            d.load(m);
            ran = d.run(nullptr, m, dx.p, out.p, rows, true, err);
            got[i] = out.host();
        }
        expect(ran && std::memcmp(got[0].data(), got[1].data(), got[0].size() * 4) == 0,
               std::string(t.name) + "     " + std::to_string(rows) + " rows have the same bits in pieces of 512 and 2,048 " + err);
    }
}

/// MLPs in host memory: the CPU's rows against the card's, and their copies on the card in the order of three chunks.
void host_mlps() {
    using basalt::oldgpu::HostMlps, basalt::oldgpu::Mlp;
    constexpr int E = 512, F = 1024, rows = 3, n = std::size(kTypes);
    std::string err;
    Dense d;
    Dense::Room room;
    room.rows = rows;
    std::vector<std::vector<uint8_t>> kept;
    std::vector<Mlp> mlps;   // each type in each place
    HostMlps host;
    size_t place = 0;
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        Mlp m;
        int at = 0;
        for (Matrix* x : {&m.gate, &m.up, &m.down}) {
            const Type& t = kTypes[(i + at) % n];
            x->type = static_cast<int>(t.f), x->n_out = at == 2 ? E : F, x->n_in = at == 2 ? F : E;
            kept.push_back(weights(t, x->n_out, x->n_in));
            x->w = kept.back().data();
            x->scale = 1.0f - 0.3f * static_cast<float>(at);
            room.need(x->type, x->n_in);
            ++at;
        }
        basalt::oldgpu::share_with_cpu(m);
        mlps.push_back(m);
        place = std::max(place, HostMlps::bytes(m));
        ok = ok && host.add(m, err, i % 2 == 0);   // every second one as if the driver locked no more memory
    }
    ok = ok && d.open(room, err) && host.open(d, place, err);
    const std::vector<float> x = normal(static_cast<size_t>(rows) * E);
    Dev<float> dx(x), up(static_cast<size_t>(rows) * F), gate(static_cast<size_t>(rows) * F), out(x.size());
    for (int chunk = 0; chunk < 2 && ok; ++chunk)
        for (int i = 0; i < n && ok; ++i) {
            Mlp m;
            ok = host.on_card(i, nullptr, m, err) && d.run(nullptr, m.up, dx.p, up.p, rows, false, err) && d.run(nullptr, m.gate, dx.p, gate.p, rows, false, err);
            basalt::oldgpu::swiglu(gate.p, up.p, static_cast<int64_t>(rows) * F, nullptr);
            ok = ok && d.run(nullptr, m.down, up.p, out.p, rows, false, err) && host.used(i, nullptr, err);
            std::vector<float> y(x.size());
            ok = ok && host.run(i, x.data(), y.data(), rows, 0, err);
            if (chunk == 0 || !ok)
                expect(ok && out.host() == y && std::isfinite(y[0]) && y[0] != 0.0f, std::string("an MLP of ") + kTypes[i].name + ", " + kTypes[(i + 1) % n].name + " and " +
                                                                                          kTypes[(i + 2) % n].name + ": the CPU's bits are the card's " + err);
            else if (out.host() != y) expect(false, std::string("an MLP of ") + kTypes[i].name + " streamed again");
        }
    // a few rows, round after round as a model's tokens take them: whoever computes an MLP, the bits are the CPU's
    std::vector<std::vector<float>> want(static_cast<size_t>(n), std::vector<float>(x.size()));
    for (int i = 0; i < n && ok; ++i) ok = host.run(i, x.data(), want[static_cast<size_t>(i)].data(), rows, 0, err);
    int on_card = 0, same = 0;
    for (int round = 0; round < 6 && ok; ++round)
        for (int i = 0; i < n && ok; ++i) {
            Mlp m;
            bool card = false;
            std::vector<float> y(x.size());
            ok = host.few(i, rows, nullptr, m, card, err);
            if (ok && card) {
                ok = d.run(nullptr, m.up, dx.p, up.p, rows, false, err) && d.run(nullptr, m.gate, dx.p, gate.p, rows, false, err);
                basalt::oldgpu::swiglu(gate.p, up.p, static_cast<int64_t>(rows) * F, nullptr);
                ok = ok && d.run(nullptr, m.down, up.p, out.p, rows, false, err) && host.used(i, nullptr, err);
                y = out.host();
            } else if (ok) {
                ok = host.run(i, x.data(), y.data(), rows, 0, err);
            }
            on_card += card, same += y == want[static_cast<size_t>(i)];
        }
    expect(ok && same == 6 * n, "a few rows of " + std::to_string(n) + " MLPs in six rounds, " + std::to_string(on_card) + " of them on the card: the CPU's bits " + err);
    Mlp none;
    bool card = false;
    expect(!host.few(0, HostMlps::kFew + 1, nullptr, none, card, err), "more than a few rows are refused");
}

/// MLPs of a model's shape in host memory, `n` of them one after another as a token's layers take them: milliseconds an MLP
/// on the CPU alone, over the link alone and with few(), for 1 to 16 rows in the order a drafter may ask for them.
void hosted(const Type& t, int n_ff, int n_embd, int n) {
    using basalt::oldgpu::HostMlps, basalt::oldgpu::Mlp;
    constexpr int kRows = 16, kRounds = 4;
    std::string err;
    Dense d;
    Dense::Room room;
    room.rows = kRows;
    room.need(static_cast<int>(t.f), n_embd), room.need(static_cast<int>(t.f), n_ff);
    HostMlps host;
    size_t place = 0;
    bool ok = true;
    const std::vector<uint8_t> wide = weights(t, n_ff, n_embd), narrow = weights(t, n_embd, n_ff);
    for (int i = 0; i < n && ok; ++i) {
        Mlp m;
        for (Matrix* x : {&m.gate, &m.up, &m.down}) {
            x->type = static_cast<int>(t.f), x->n_out = x == &m.down ? n_embd : n_ff, x->n_in = x == &m.down ? n_ff : n_embd;
            x->w = x == &m.down ? narrow.data() : wide.data();   // add() makes each MLP its own copy
        }
        basalt::oldgpu::share_with_cpu(m);
        place = HostMlps::bytes(m);
        ok = host.add(m, err);
    }
    ok = ok && d.open(room, err) && host.open(d, place, err);
    if (!ok) return expect(false, err);
    const std::vector<float> x = normal(static_cast<size_t>(kRows) * n_embd);
    std::vector<float> y(x.size());
    Dev<float> dx(x), up(static_cast<size_t>(kRows) * n_ff), gate(static_cast<size_t>(kRows) * n_ff), out(x.size());
    const auto on_card = [&](const Mlp& m, int i, int rows) {
        ok = ok && d.run(nullptr, m.up, dx.p, up.p, rows, false, err) && d.run(nullptr, m.gate, dx.p, gate.p, rows, false, err);
        basalt::oldgpu::swiglu(gate.p, up.p, static_cast<int64_t>(rows) * n_ff, nullptr);
        ok = ok && d.run(nullptr, m.down, up.p, out.p, rows, false, err) && host.used(i, nullptr, err);
    };
    std::printf("  %-7s %d MLPs of %.0f MB, ms an MLP", t.name, n, static_cast<double>(place) / 1e6);
    for (const int rows : {1, 2, 3, 4, 6, 8, 16}) {
        double ms[3];
        int cards = 0;
        for (int mode = 0; mode < 3 && ok; ++mode) {   // the CPU, the link, both
            for (int round = -1; round < kRounds && ok; ++round) {   // one round first, untimed
                const auto from = std::chrono::steady_clock::now();
                for (int i = 0; i < n && ok; ++i) {
                    Mlp m;
                    bool card = mode == 1;
                    if (mode == 1) ok = host.on_card(i, nullptr, m, err);
                    if (mode == 2) ok = host.few(i, rows, nullptr, m, card, err);
                    if (!ok) break;
                    if (card) on_card(m, i, rows);
                    else ok = cudaStreamSynchronize(nullptr) == cudaSuccess && host.run(i, x.data(), y.data(), rows, 0, err);
                    cards += mode == 2 && round == kRounds - 1 && card;
                }
                cudaStreamSynchronize(nullptr);
                if (round == kRounds - 1) ms[mode] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count() / n;
            }
        }
        std::printf("   %d row%s: CPU %.2f link %.2f both %.2f (%d on the card)", rows, rows > 1 ? "s" : "", ms[0], ms[1], ms[2], cards);
    }
    std::printf("\n");
    std::fflush(stdout);
    if (!ok) expect(false, err);
}

/// Matrices in the forms of newer cards' packs: the blocks they become hold the same values.
void forms() {
    constexpr int64_t rows = 256, cols = 768;
    const auto e4m3 = [](uint8_t c) {   // no code is NaN
        const int e = (c >> 3) & 15, m = c & 7;
        const double v = e == 0 ? std::ldexp(m, -9) : std::ldexp(8 + m, e - 10);
        return c & 128 ? -v : v;
    };
    for (const QuantFormat f : {NVFP4_PLANES, F8_E4M3, I8}) {
        std::vector<uint8_t> from(f == NVFP4_PLANES ? rows * cols / 64 * 36 : rows * cols);
        for (uint8_t& b : from) b = static_cast<uint8_t>(rng()), b = f != I8 && (b & 127) == 127 ? 1 : b;
        const int type = static_cast<int>(f), blocks = basalt::oldgpu::block_type(type), elems = lowbit::block_elems(static_cast<QuantFormat>(blocks)),
                  bytes = lowbit::block_bytes(static_cast<QuantFormat>(blocks));
        bool same = basalt::oldgpu::has_blocks(type, rows, cols);
        std::vector<uint8_t> to(matrix_bytes(blocks, rows, cols));
        same = same && basalt::oldgpu::form_bytes(type, rows, cols) == from.size();
        basalt::oldgpu::to_blocks(type, from.data(), rows, cols, 0, 100, to.data());
        basalt::oldgpu::to_blocks(type, from.data(), rows, cols, 100, rows - 100, to.data() + matrix_bytes(blocks, 100, cols));
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t c = 0; c < cols; ++c) {
                const size_t i = static_cast<size_t>(r * cols + c);
                double want = f == I8 ? static_cast<int8_t>(from[i]) : f == F8_E4M3 ? e4m3(from[i]) : 0.0;
                if (f == NVFP4_PLANES) {
                    constexpr double kE2m1[] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
                    const int code = from[i / 2] >> (4 * (i % 2)) & 15;
                    const uint8_t scale = from[basalt::kernels::nvfp4p::scale_offset(rows, cols) + static_cast<size_t>(basalt::kernels::nvfp4p::scale_index(r, c / 16, cols))];
                    want = kE2m1[code & 7] * (code & 8 ? -1 : 1) * e4m3(scale & 127);
                }
                const uint8_t* block = to.data() + (static_cast<size_t>(r) * cols + c) / elems * bytes;
                same = same && lowbit::decode_elem(static_cast<QuantFormat>(blocks), block, static_cast<int>(c % elems)) == want;
            }
        expect(same, std::string("type ") + std::to_string(type) + " as blocks of type " + std::to_string(blocks) + ": the same values");
    }
}

/// One line a type: the weights' GB/s for 1, 2 and 4 rows, and a chunk's products in 1e12 multiplications a second.
void bench(const Type& t, bool chunks) {
    constexpr int n_out = 17408, n_in = 5120, rows = 512;
    const std::vector<uint8_t> w = weights(t, n_out, n_in);
    Dev<uint8_t> dw(w);
    Dev<float> dx(normal(static_cast<size_t>(rows) * n_in)), out(static_cast<size_t>(rows) * n_out);
    Matrix m;
    m.type = static_cast<int>(t.f), m.w = dw.p, m.n_out = n_out, m.n_in = n_in;
    basalt::oldgpu::find_top(w.data(), m);
    Dense d;
    Dense::Room room;
    room.rows = rows, room.half_cores = true;
    room.need(m.type, n_in);
    std::string err;
    if (!d.open(room, err)) return expect(false, err);
    d.load(m);
    cudaEvent_t a, b;
    cudaEventCreate(&a), cudaEventCreate(&b);
    const auto time = [&](int n, bool cores, int times) {
        if (!d.run(nullptr, m, dx.p, out.p, n, cores, err)) return 0.0f;
        cudaEventRecord(a);
        for (int i = 0; i < times; ++i) d.run(nullptr, m, dx.p, out.p, n, cores, err);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        return ms / static_cast<float>(times);
    };
    const double gb = static_cast<double>(w.size()) / 1e6;
    std::printf("  %-8s %6.1f MB  rows 1: %4.0f GB/s  2: %4.0f  4: %4.0f", t.name, gb, gb / time(1, false, 60), gb / time(2, false, 40), gb / time(4, false, 30));
    if (chunks) std::printf("   chunk of %d: %5.1f T/s%s", rows, static_cast<double>(n_out) * n_in * rows / 1e9 / time(rows, true, 4), m.int8 ? "" : " (no tiles)");
    std::printf("\n");
    std::fflush(stdout);
    cudaEventDestroy(a), cudaEventDestroy(b);
}

/// A matrix of a layer's shape against its first half, which is one card's share when two cards divide the output rows:
/// microseconds for 1 and 4 rows, and for a chunk.
void halves(const Type& t, int n_out, int n_in) {
    constexpr int rows = 512;
    const std::vector<uint8_t> w = weights(t, n_out, n_in);
    Dev<uint8_t> dw(w);
    Dev<float> dx(normal(static_cast<size_t>(rows) * n_in)), out(static_cast<size_t>(rows) * n_out);
    Matrix m;
    m.type = static_cast<int>(t.f), m.w = dw.p, m.n_out = n_out, m.n_in = n_in;
    Dense d;
    Dense::Room room;
    room.rows = rows, room.half_cores = true;
    room.need(m.type, n_in);
    std::string err;
    if (!d.open(room, err)) return expect(false, err);
    Matrix half = m;
    half.n_out = n_out / 2;
    d.load(m), d.load(half);
    cudaEvent_t a, b;
    cudaEventCreate(&a), cudaEventCreate(&b);
    const auto us = [&](const Matrix& x, int n, bool cores, int times) {
        float best = 0;
        for (int rep = 0; rep < 5; ++rep) {   // the fastest of five batches: another user of the card slows some
            cudaEventRecord(a);
            for (int i = 0; i < times; ++i) d.run(nullptr, x, dx.p, out.p, n, cores, err, false, n_out);
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            if (rep == 0 || ms < best) best = ms;
        }
        return 1e3 * best / static_cast<float>(times);
    };
    us(m, 1, false, 4);
    std::printf("  %-6s %5d x %5d %6.1f MB  whole, half in us: 1 row %6.1f %6.1f  4 rows %6.1f %6.1f  chunk of %d %7.0f %7.0f\n", t.name, n_out, n_in,
                static_cast<double>(w.size()) / 1e6, us(m, 1, false, 40), us(half, 1, false, 40), us(m, 4, false, 30), us(half, 4, false, 30), rows,
                us(m, rows, true, 3), us(half, rows, true, 3));
    std::fflush(stdout);
    cudaEventDestroy(a), cudaEventDestroy(b);
}

}  // namespace

int main(int argc, char** argv) {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::printf("no card\n"), 77;
    const bool timed = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    const bool divided = argc > 1 && std::strcmp(argv[1], "--halves") == 0;
    const bool in_host = argc > 1 && std::strcmp(argv[1], "--hosted") == 0;
    if (!timed && !divided && !in_host) forms();
    for (int c = 0; c < cards; ++c) {
        cudaSetDevice(c);
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, c);
        std::printf("%s\n", p.name);
        if (in_host) {   // Muse Glimmer's MLP and Qwen3.8-27B's, in their packs' main types
            hosted(kTypes[17], 19968, 6656, 12);
            hosted(kTypes[1], 17408, 5120, 12);
            continue;
        }
        if (!timed && !divided) host_mlps(), long_pieces();
        for (const Type& t : kTypes) {
            if ((timed || divided) && argc > 2 && std::strstr(argv[2], t.name) == nullptr) continue;
            if (timed) bench(t, true);
            else if (divided)
                for (const auto& [n_out, n_in] : {std::pair{17408, 5120}, {5120, 17408}, {5120, 5120}, {6144, 5120}}) halves(t, n_out, n_in);
            else
                for (const int n_in : {1536, 1408, 2112})   // whole tiles, half a one at the end, and a quarter (Gemma 4's dense MLP)
                    for (const int n_out : {136, 256})   // the int8 tiles for any number of rows, and those for a multiple of 128, which a model's matrices take
                        if (matrix_bytes(static_cast<int>(t.f), 1, n_in) > 0 && (t.f != MXFP8 || n_in % 128 == 0)) parity(t, n_in, n_out);   // MXFP8's blocks are 128 values
        }
    }
    if (failures) std::printf("%d failed\n", failures);
    return failures ? 1 : 0;
}
