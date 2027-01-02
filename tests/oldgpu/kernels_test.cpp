// tests/oldgpu/kernels_test.cpp - the kernels the models share against host references, on every visible card.
#include "backend/common/cpu_expert_quant.hpp"
#include "backend/common/lowbit_geometry.hpp"
#include "basalt/core/device.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "oldgpu/routing.hpp"
#include "oldgpu/row_experts.hpp"
#include "oldgpu/rows.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace basalt;
using namespace basalt::oldgpu;

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += !ok;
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

std::mt19937 rng(11);
std::vector<float> normal(size_t n, float s = 1.0f) {
    std::normal_distribution<float> d(0.0f, s);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}

void router(int n, int k) {
    const int rows = 6;
    std::vector<float> l = normal(static_cast<size_t>(rows) * n, 2.0f);
    const std::vector<float> bias = normal(static_cast<size_t>(n), 0.1f);
    std::fill_n(l.begin() + n, n, 0.5f);   // equal logits: the bias decides
    Dev<float> dl(l), db(bias), w(static_cast<size_t>(rows) * k);
    Dev<int32_t> ids(static_cast<size_t>(rows) * k);
    route(dl.p, db.p, rows, n, k, 3.16f, ids.p, w.p, nullptr);
    const std::vector<int32_t> gi = ids.host();
    const std::vector<float> gw = w.host();
    bool chosen = true;
    double worst = 0;
    for (int r = 0; r < rows; ++r) {
        std::vector<int> o(static_cast<size_t>(n));
        std::iota(o.begin(), o.end(), 0);
        const auto s = [&](int e) { return 1.0 / (1.0 + std::exp(-static_cast<double>(l[static_cast<size_t>(r) * n + e]))); };
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return s(a) + bias[a] > s(b) + bias[b]; });
        double sum = 0;
        for (int j = 0; j < k; ++j) chosen &= gi[static_cast<size_t>(r) * k + j] == o[j], sum += s(o[j]);
        for (int j = 0; j < k; ++j) worst = std::max(worst, std::fabs(gw[static_cast<size_t>(r) * k + j] - 3.16 * s(o[j]) / sum));
    }
    check(chosen && worst < 1e-6, "router, " + std::to_string(k) + " of " + std::to_string(n) + ": choices in order, weights to " + std::to_string(worst));
}

void pairs_sum(int rows, int k, int width) {
    const size_t values = static_cast<size_t>(rows) * k * width;
    const std::vector<float> e = normal(values), w = normal(static_cast<size_t>(rows) * k);
    std::vector<uint8_t> off(static_cast<size_t>(rows) * k);
    std::vector<float> card = e, want(static_cast<size_t>(rows) * width);
    float* host = nullptr;
    cudaHostAlloc(reinterpret_cast<void**>(&host), values * 4, cudaHostAllocMapped);
    std::fill(host, host + values, NAN);
    for (size_t p = 0; p < off.size(); ++p)
        if ((off[p] = rng() & 1)) std::copy_n(&e[p * width], width, host + p * width), std::fill_n(&card[p * width], width, NAN);
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < k; ++j)
            for (int c = 0; c < width; ++c) {
                float& o = want[static_cast<size_t>(r) * width + c];
                o = std::fma(w[static_cast<size_t>(r) * k + j], e[(static_cast<size_t>(r) * k + j) * width + c], o);
            }
    Dev<float> de(card), dw(w), out(want.size());
    Dev<uint8_t> doff(off);
    Dev<float> told(want.size());
    if (rows * k <= 64) combine_pairs(de.p, host, off.data(), dw.p, rows, k, width, told.p, nullptr, true);
    combine_pairs(de.p, host, doff.p, dw.p, rows, k, width, out.p, nullptr);
    if (rows * k <= 64) check(told.host() == want, "and where the launch says which are which");
    check(out.host() == want, std::to_string(rows) + " rows of " + std::to_string(k) + " pairs on the card and in host memory sum to the host's bits");
    cudaFreeHost(host);
}

using backend::QuantFormat;
constexpr QuantFormat kTypes[] = {QuantFormat::Q8_0,    QuantFormat::Q4_K,  QuantFormat::Q5_K,   QuantFormat::Q6_K,
                                  QuantFormat::IQ2_XXS, QuantFormat::IQ2_XS, QuantFormat::IQ2_S,  QuantFormat::IQ3_XXS,
                                  QuantFormat::IQ3_S,   QuantFormat::IQ4_NL, QuantFormat::IQ4_XS, QuantFormat::Q2_0,
                                  QuantFormat::Q2_K,    QuantFormat::Q3_K,   QuantFormat::Q4_0,   QuantFormat::Q4_1,
                                  QuantFormat::Q5_0,    QuantFormat::Q5_1,   QuantFormat::IQ1_S,  QuantFormat::IQ1_M,
                                  QuantFormat::NVFP4,   QuantFormat::MXFP4,  QuantFormat::MXFP8};

void rows_from_the_host() {
    const int width = 768;
    bool equal = true;
    for (const int rows : {1, 5, 1000}) {
        const std::vector<float> from = normal(static_cast<size_t>(rows) * width);
        std::vector<int32_t> to(static_cast<size_t>(rows));
        std::iota(to.begin(), to.end(), 0);
        std::shuffle(to.begin(), to.end(), rng);
        float* host = nullptr;
        cudaHostAlloc(reinterpret_cast<void**>(&host), from.size() * 4, cudaHostAllocMapped);
        std::copy(from.begin(), from.end(), host);
        Dev<int32_t> places(to);
        Dev<float> out(from.size());
        land_rows(host, out.p, places.p, rows, width, nullptr);
        const std::vector<float> got = out.host();
        for (size_t r = 0; r < to.size(); ++r) equal &= std::memcmp(&got[static_cast<size_t>(to[r]) * width], &from[r * width], width * 4) == 0;
        cudaFreeHost(host);
    }
    check(equal, "1, 5 and 1000 rows from host memory in their places");
}

void a_table_from_the_host() {
    bool equal = true;
    for (const int words : {1, 255, 256, 70001}) {
        int32_t* host = nullptr;
        cudaHostAlloc(reinterpret_cast<void**>(&host), static_cast<size_t>(words) * 4, cudaHostAllocMapped);
        for (int i = 0; i < words; ++i) host[i] = static_cast<int32_t>(rng());
        Dev<int32_t> out(std::vector<int32_t>(static_cast<size_t>(words) + 1, 7));   // one word more, which stays
        fetch(host, out.p, static_cast<size_t>(words) * 4, nullptr);
        const std::vector<int32_t> got = out.host();
        equal &= std::memcmp(got.data(), host, static_cast<size_t>(words) * 4) == 0 && got.back() == 7;
        cudaFreeHost(host);
    }
    check(equal, "tables of 1 to 70,001 words from host memory, and nothing behind them");
}

void relu2_while_rounding() {
    const int rows = 37, width = 1856;
    const std::vector<float> x = normal(static_cast<size_t>(rows) * width);
    std::vector<float> h = x;
    for (float& v : h) v = v > 0.0f ? v * v : 0.0f;
    const Dev<float> dx(x), dh(h);
    bool equal = true;
    for (const int type : {2, 8, 10, 12}) {   // Q4_0, Q8_0, Q2_K and Q4_K: a type of every layout
        const std::vector<uint8_t> none(prefill::mmq::q8_bytes(rows, width));
        const Dev<uint8_t> once(none), apart(none);
        prefill::mmq::quantize(dx.p, nullptr, once.p, type, width, width, rows, nullptr, nullptr, true);
        prefill::mmq::quantize(dh.p, nullptr, apart.p, type, width, width, rows, nullptr);
        equal &= once.host() == apart.host() && once.host() != none;
    }
    check(equal, "hidden rows squared while they are rounded: the codes of rows squared before");
}

/// Rows of random codes with scales of about 0.01: hidden values reach thousands, and a sum of 32 is beyond FP16.
void random_rows(QuantFormat f, uint8_t* to, int rows, int cols) {
    const int bytes = backend::lowbit::block_bytes(f);
    const bool two = f == QuantFormat::Q4_K || f == QuantFormat::Q5_K || f == QuantFormat::Q2_K || f == QuantFormat::Q4_1 || f == QuantFormat::Q5_1;
    const int at = f == QuantFormat::Q6_K ? 208 : f == QuantFormat::Q3_K ? 108 : f == QuantFormat::Q2_K ? 80 : 0;
    for (int64_t b = 0; b < static_cast<int64_t>(rows) * (cols / backend::lowbit::block_elems(f)); ++b, to += bytes) {
        for (int i = 0; i < bytes; ++i) to[i] = static_cast<uint8_t>(rng());
        if (f == QuantFormat::MXFP4) {   // a power of two
            to[0] = static_cast<uint8_t>(116 + rng() % 6);
            continue;
        }
        if (f == QuantFormat::NVFP4 || f == QuantFormat::MXFP8) {   // four scales, and no code that is not a number
            for (int i = 0; i < 4; ++i) to[i] = static_cast<uint8_t>(f == QuantFormat::NVFP4 ? 40 + rng() % 20 : 108 + rng() % 5);
            for (int i = 4; f == QuantFormat::MXFP8 && i < bytes; ++i) to[i] = (to[i] & 127) == 127 ? 0 : to[i];
            continue;
        }
        for (int i = 0; i <= (two ? 1 : 0); ++i) {
            const auto scale = static_cast<uint16_t>(0x2000 + rng() % 0x400);
            if (f == QuantFormat::IQ1_M) {   // its nibbles lie at the top of the last four words
                for (int n = 0; n < 4; ++n) to[49 + 2 * n] = static_cast<uint8_t>((to[49 + 2 * n] & 15) | ((scale >> (4 * n)) & 15) << 4);
                continue;
            }
            std::memcpy(to + at + 2 * i, &scale, 2);
        }
    }
}

int beside_checks = 0;   // experts whose integer products the CPU repeated
int once_checks = 0;     // experts whose rounded products ran again with the rows rounded once
int ram_form_checks = 0;   // of them, those the CPU also read in the RAM tier's form

/// Experts of two types, a card's against the CPU's. `n_ff` > 0: that hidden width, for a matrix that can lie by columns. `gate`:
/// the gate rows' type when it is not `up`. `bound`: of the rounded products' error against the exact ones.
void experts(QuantFormat up, QuantFormat down, bool gated, ExpertActivation act, int rows = 11, int n_ff = 0, QuantFormat gate = QuantFormat::Unknown, double bound = 0.05) {
    const bool mixed = gate != QuantFormat::Unknown;
    if (!mixed) gate = up;
    // blocks of 32: an odd number of them, so that every other row may begin half a word late
    const auto cols = [](QuantFormat f, int odd, int narrow, int wide) {
        const int block = backend::lowbit::block_elems(f);
        return block <= 32 ? odd : block <= 64 ? narrow : wide;
    };
    ExpertShape s;
    s.n_in = mixed ? 768 : cols(up, 1120, 576, 768), s.n_ff = n_ff > 0 ? n_ff : cols(down, 1056, 1088, 512), s.n_expert = 3, s.n_used = 2, s.gated = gated;
    const auto matrix = [](QuantFormat f, int rows, int n) { return static_cast<size_t>(rows) * (n / backend::lowbit::block_elems(f)) * backend::lowbit::block_bytes(f); };
    ExpertLayer l;
    l.up_type = static_cast<int>(up), l.down_type = static_cast<int>(down);
    if (mixed) l.gate_type = static_cast<int>(gate);
    l.up_at = gated ? matrix(gate, s.n_ff, s.n_in) : 0, l.down_at = l.up_at + matrix(up, s.n_ff, s.n_in);
    const size_t scales = scale_tail(l.up_type, l.down_type), matrices = l.down_at + matrix(down, s.n_in, s.n_ff);
    l.bytes = matrices + scales;
    l.tail = prefill::mmq::read_past_bytes(l.down_type, s.n_ff);
    s.layers = {l};
    const size_t stride = (l.bytes + l.tail + 255) / 256 * 256;
    std::vector<uint8_t> w(stride * 3);
    for (int e = 0; e < 3; ++e)
        if (mixed) random_rows(gate, &w[e * stride], s.n_ff, s.n_in), random_rows(up, &w[e * stride + l.up_at], s.n_ff, s.n_in);
        else random_rows(up, &w[e * stride], s.n_ff * (gated ? 2 : 1), s.n_in);
    for (int e = 0; e < 3; ++e) random_rows(down, &w[e * stride + l.down_at], s.n_in, s.n_ff);
    for (int e = 0; e < 3 && scales != 0; ++e) {
        const float k[4] = {0.011f + 0.001f * static_cast<float>(e), 0.013f, 0.017f - 0.003f * static_cast<float>(e), 0.0f};
        std::memcpy(&w[e * stride + matrices], k, sizeof k);
    }
    const int pairs = rows * s.n_used;   // 11 rows: runs of every length
    std::vector<int32_t> ids(pairs);
    std::vector<std::vector<int32_t>> of(3);
    for (int p = pairs - 1; p >= 0; --p) ids[p] = p < 14 ? 1 : p % 3, of[ids[p]].push_back(p);
    const std::vector<float> x = normal(static_cast<size_t>(rows) * s.n_in, 1.5f);
    std::vector<float> host(static_cast<size_t>(pairs) * s.n_in);
    const std::string name = std::string(gated ? "gated " : "") + (act.up_softcap > 0 ? "capped " : "") + (act.gelu ? "GELU " : act.gate_max > 0 ? "limited " : "") + (mixed ? backend::quant_format_name(gate) + std::string(" + ") : "") + backend::quant_format_name(up) + " / " + backend::quant_format_name(down);

    const RowExperts model(s, act, "test", core::device_tensor_cores());
    std::string err;
    ExpertModel::Host h;
    const uint8_t* const blobs[] = {w.data(), w.data() + stride, w.data() + 2 * stride};
    h.blobs = blobs, h.ids = ids.data(), h.x = x.data(), h.out = host.data(), h.rows = rows;
    const bool ran = model.on_cpu(h, err);
    Dev<uint8_t> dw(w);
    Dev<float> dx(x), out(host.size());
    const bool rounds = model.rounds();
    const auto product = model.make(pairs, 2 * pairs, rounds, nullptr, err);
    if (!ran || !product) return check(false, name + ": " + err);
    std::vector<ExpertProduct::Work> work;
    for (int e = 0; e < 3; ++e) work.push_back({dw.p + e * stride, &of[e]});
    ExpertProduct::Launch run;
    run.work = &work, run.x = dx.p, run.out = out.p;
    product->begin();
    const bool same = product->exact(nullptr, run, err) && std::memcmp(out.host().data(), host.data(), host.size() * 4) == 0;
    double size = 0, off = 0;
    for (const float v : host) size += static_cast<double>(v) * v;
    std::string rounded = "no rounded products";
    if (rounds && product->rounded(nullptr, run, err)) {
        const std::vector<float> got = out.host();
        for (size_t i = 0; i < got.size(); ++i) off += std::pow(static_cast<double>(got[i]) - host[i], 2);
        rounded = "the rounded products' error " + std::to_string(std::sqrt(off / size));
        // the same pairs with their rows rounded once for the layer, in one launch and an expert a launch
        product->begin();
        run.rows = rows;
        bool once = product->rounded(nullptr, run, err) && std::memcmp(out.host().data(), got.data(), got.size() * 4) == 0;
        product->begin();
        for (int e = 0; e < 3 && once; ++e) {
            const std::vector<ExpertProduct::Work> one{work[static_cast<size_t>(e)]};
            ExpertProduct::Launch part = run;
            part.work = &one;
            once = product->rounded(nullptr, part, err);
        }
        once = once && std::memcmp(out.host().data(), got.data(), got.size() * 4) == 0;
        if (!once) off = size;
        rounded += once ? ", the same bits with the rows rounded once" : ", OTHER BITS with the rows rounded once";
        ++once_checks;
        if (product->beside_pairs(0) >= pairs) {   // the same experts in host memory, their products on the CPU
            std::vector<ExpertProduct::Work> in_host;
            for (int e = 0; e < 3; ++e) in_host.push_back({w.data() + e * stride, &of[e]});
            Dev<float> beside(host.size());
            ExpertProduct::Launch b;
            b.work = &in_host, b.x = dx.p, b.out = beside.p;
            double cpu_us = 0, steps_us = 0;
            const bool ran_beside = product->beside_begin(nullptr, b, err) && product->beside_end(nullptr, cpu_us, steps_us, err);
            const bool bits = ran_beside && std::memcmp(beside.host().data(), got.data(), got.size() * 4) == 0;
            if (!bits) off = size;
            rounded += bits ? ", the same bits with the CPU's products" : ", OTHER BITS with the CPU's products";
            ++beside_checks;
            if (const core::ExpertForm* form = model.ram_form(0)) {   // and as the RAM tier holds them
                std::vector<uint8_t> in_ram = w, room;
                for (int e = 0; e < 3; ++e) form->from_file(&in_ram[e * stride], room), in_host[static_cast<size_t>(e)].blob = &in_ram[e * stride];
                Dev<float> again(host.size());
                b.out = again.p, b.ram_form = true;
                const bool ran_again = product->beside_begin(nullptr, b, err) && product->beside_end(nullptr, cpu_us, steps_us, err);
                const bool as_well = ran_again && std::memcmp(again.host().data(), got.data(), got.size() * 4) == 0;
                if (!as_well) off = size;
                rounded += as_well ? ", and in RAM's form" : ", OTHER BITS in RAM's form";
                ++ram_form_checks;
            }
        }
    }
    check(same && std::isfinite(size) && size > 0 && std::sqrt(off / size) < bound && err.empty(), name + (same ? ": the CPU's bits; " : ": OTHER BITS than the CPU's; ") + rounded + " " + err);
}

/// A layer whose every launch has one expert, with 1, 5 or 9 pairs: the launches that leave the most bytes of their tables unused.
/// The tables are counted for exactly these pairs.
void one_expert_a_launch(QuantFormat type) {
    ExpertShape s;
    s.n_in = 768, s.n_ff = 512, s.n_expert = 24, s.n_used = 1, s.gated = true;
    const auto matrix = [&](int rows, int n) { return static_cast<size_t>(rows) * (n / backend::lowbit::block_elems(type)) * backend::lowbit::block_bytes(type); };
    ExpertLayer l;
    l.up_type = l.down_type = static_cast<int>(type);
    const size_t one = matrix(s.n_ff, s.n_in), scales = scale_tail(l.up_type, l.down_type), matrices = 2 * one + matrix(s.n_in, s.n_ff);
    l.up_at = one, l.down_at = 2 * one, l.bytes = matrices + scales;
    l.tail = prefill::mmq::read_past_bytes(l.down_type, s.n_ff);
    s.layers = {l};
    const size_t stride = (l.bytes + l.tail + 255) / 256 * 256;
    std::vector<uint8_t> w(stride * s.n_expert);
    std::vector<std::vector<int32_t>> of(s.n_expert);
    std::vector<int32_t> ids;
    for (int e = 0; e < s.n_expert; ++e) {
        random_rows(type, &w[e * stride], 2 * s.n_ff, s.n_in), random_rows(type, &w[e * stride + l.down_at], s.n_in, s.n_ff);
        const float k[4] = {0.011f + 0.001f * static_cast<float>(e), 0.013f, 0.017f, 0.0f};
        if (scales != 0) std::memcpy(&w[e * stride + matrices], k, sizeof k);
        for (int i = 0; i < 1 + 4 * (e % 3); ++i) of[e].push_back(static_cast<int32_t>(ids.size())), ids.push_back(e);
    }
    const int pairs = static_cast<int>(ids.size());
    const std::vector<float> x = normal(static_cast<size_t>(pairs) * s.n_in, 1.5f);
    std::vector<float> host(x.size());
    const RowExperts model(s, {4.0f, 25.0f}, "test", core::device_tensor_cores());
    const std::string name = std::string("one ") + backend::quant_format_name(type) + " expert a launch, 1, 5 and 9 pairs";
    std::string err;
    std::vector<const uint8_t*> blobs;
    for (int e = 0; e < s.n_expert; ++e) blobs.push_back(&w[e * stride]);
    ExpertModel::Host h;
    h.blobs = blobs.data(), h.ids = ids.data(), h.x = x.data(), h.out = host.data(), h.rows = pairs;
    const bool ran = model.on_cpu(h, err);
    const auto product = model.make(pairs, pairs, true, nullptr, err);
    if (!ran || !product || !model.rounds()) return check(ran && product, name + ": " + (err.empty() ? "no rounded products" : err));
    Dev<uint8_t> dw(w);
    Dev<float> dx(x), out(host.size());
    product->begin();
    bool launched = true;
    for (int e = 0; e < s.n_expert && launched; ++e) {
        const std::vector<ExpertProduct::Work> work = {{dw.p + e * stride, &of[e]}};
        ExpertProduct::Launch run;
        run.work = &work, run.x = dx.p, run.out = out.p;
        launched = product->rounded(nullptr, run, err);
    }
    if (!launched) return check(false, name + ": " + err);
    const std::vector<float> got = out.host();
    double size = 0, off = 0;
    for (size_t i = 0; i < got.size(); ++i) size += static_cast<double>(host[i]) * host[i], off += std::pow(static_cast<double>(got[i]) - host[i], 2);
    check(size > 0 && std::sqrt(off / size) < 0.05, name + ": the rounded products' error " + std::to_string(std::sqrt(off / size)));
}

/// What has no product is refused when the tier opens, not in a run.
void refused(const char* what, QuantFormat up, QuantFormat down, int n_in, int n_ff, bool gated, ExpertActivation act, QuantFormat gate = QuantFormat::Unknown) {
    ExpertShape s;
    s.n_in = n_in, s.n_ff = n_ff, s.n_expert = 1, s.n_used = 1, s.gated = gated;
    ExpertLayer l;
    l.up_type = static_cast<int>(up), l.down_type = static_cast<int>(down);
    const auto rows = [](QuantFormat f, int n, int cols) { return static_cast<size_t>(n * backend::common::cpu_detail::format_row_bytes(f, cols)); };
    if (gate != QuantFormat::Unknown) l.gate_type = static_cast<int>(gate);
    const size_t one = rows(up, n_ff, n_in);
    l.up_at = gated ? rows(gate != QuantFormat::Unknown ? gate : up, n_ff, n_in) : 0, l.down_at = l.up_at + one, l.bytes = l.down_at + rows(down, n_in, n_ff);
    s.layers = {l};
    std::string err;
    const bool made = RowExperts(s, act, "test", false).make(1, 1, false, nullptr, err) != nullptr;
    check(!made && !err.empty(), std::string(what) + " refused: " + err);
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::printf("no card\n"), 77;
    for (int d = 0; d < cards; ++d) {
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, d);
        cudaSetDevice(d);
        std::printf("%s (sm_%d%d)\n", p.name, p.major, p.minor);
        router(512, 10), router(128, 6);
        pairs_sum(5, 8, 2304), pairs_sum(2, 16, 2052), pairs_sum(70, 8, 2816), pairs_sum(3, 1, 256);
        for (const int k : {3, 4, 6}) pairs_sum(5, k, 2304);
        rows_from_the_host();
    a_table_from_the_host();
        relu2_while_rounding();
        for (const QuantFormat f : kTypes) {
            experts(f, f, true, {});
            if (f != QuantFormat::NVFP4) experts(f, QuantFormat::Q8_0, false, {});
        }
        experts(QuantFormat::NVFP4, QuantFormat::NVFP4, true, {4.0f, 25.0f}), experts(QuantFormat::MXFP8, QuantFormat::Q8_0, true, {4.0f, 25.0f});
        experts(QuantFormat::MXFP8, QuantFormat::MXFP8, true, {4.0f, 25.0f}, 200);
        one_expert_a_launch(QuantFormat::MXFP8), one_expert_a_launch(QuantFormat::Q8_0);
        experts(QuantFormat::IQ4_NL, QuantFormat::IQ3_S, true, {4.0f, 25.0f});
        experts(QuantFormat::IQ3_S, QuantFormat::IQ4_NL, false, {0.0f, 16.0f}), experts(QuantFormat::Q4_K, QuantFormat::Q4_K, false, {0.0f, 16.0f});
        refused("one cap of two", QuantFormat::Q8_0, QuantFormat::Q8_0, 576, 1088, true, {4.0f, 0.0f});
        refused("NVFP4 without a gate", QuantFormat::NVFP4, QuantFormat::NVFP4, 512, 512, false, {});
        refused("NVFP4 beside another type", QuantFormat::NVFP4, QuantFormat::Q8_0, 512, 512, true, {});
        refused("a width of 1.25 blocks", QuantFormat::Q8_0, QuantFormat::Q8_0, 576, 40, true, {});
        experts(QuantFormat::IQ2_XS, QuantFormat::Q2_0, true, {}, 200);   // more items than travel with a launch
        // the newer models' gated forms: hard limits, wide and so tight that most values meet them, and GELU; every type on the
        // card against the CPU, then a few with many rows and with the CPU's integer products
        {
            ExpertActivation limits, tight, gelu;
            limits.gate_max = limits.up_limit = 10.0f, tight.gate_max = 0.5f, tight.up_limit = 0.25f, gelu.gelu = true;
            for (const QuantFormat f : kTypes) {
                if (f == QuantFormat::NVFP4) continue;   // a tail of scales has neither
                // These random matrices give gate and up values far beyond either pair of limits, so most outputs sit at a limit and
                // the rounded products' error is measured against a much smaller sum than without limits: 0.02 to 0.13 on an RTX
                // 3070 where the same types without limits stay under 0.05. That reading is not proven; the bound here is wide, the
                // exact products' bits are what these cases check, and a model's rounded path needs its own KLD run.
                experts(f, f, true, tight, 11, 0, QuantFormat::Unknown, 0.25), experts(f, f, true, gelu);
                experts(f, f, true, limits, 11, 0, QuantFormat::Unknown, 0.25);
            }
            experts(QuantFormat::IQ4_NL, QuantFormat::IQ3_S, true, limits, 11, 0, QuantFormat::Unknown, 0.25), experts(QuantFormat::IQ2_XS, QuantFormat::Q2_0, true, tight, 200, 0, QuantFormat::Unknown, 0.25);
            experts(QuantFormat::Q4_K, QuantFormat::Q8_0, true, gelu, 200), experts(QuantFormat::IQ4_NL, QuantFormat::IQ4_NL, true, limits, 200, 0, QuantFormat::Unknown, 0.25);
            ExpertActivation one = limits, both = limits, capped = limits;
            one.up_limit = 0.0f, both.gelu = true, capped.gate_softcap = 4.0f, capped.up_softcap = 25.0f;
            refused("one limit of two", QuantFormat::Q8_0, QuantFormat::Q8_0, 576, 1088, true, one);
            refused("limits with GELU", QuantFormat::Q8_0, QuantFormat::Q8_0, 576, 1088, true, both);
            refused("limits with soft caps", QuantFormat::Q8_0, QuantFormat::Q8_0, 576, 1088, true, capped);
            refused("limits without a gate", QuantFormat::Q8_0, QuantFormat::Q8_0, 576, 1088, false, limits);
            refused("NVFP4 with limits", QuantFormat::NVFP4, QuantFormat::NVFP4, 512, 512, true, limits);
        }
        // the CPU's integer products beside the link: ungated, capped, and many rows an expert
        experts(QuantFormat::Q4_0, QuantFormat::Q4_0, false, {}), experts(QuantFormat::IQ4_NL, QuantFormat::IQ4_NL, false, {0.0f, 16.0f});
        experts(QuantFormat::IQ4_NL, QuantFormat::IQ4_NL, true, {4.0f, 25.0f}, 200), experts(QuantFormat::Q4_0, QuantFormat::Q4_0, false, {}, 200);
        // gate rows of another type than the up rows: every type on either side, then the pairs of public files and the two forms
        // of rounded input, with caps and with many rows an expert
        for (size_t i = 0; i < std::size(kTypes); ++i) {
            const QuantFormat gate = kTypes[i], up = kTypes[(i + 1) % std::size(kTypes)], other = kTypes[(i + 2) % std::size(kTypes)];
            if (gate != QuantFormat::NVFP4) experts(up == QuantFormat::NVFP4 ? other : up, QuantFormat::Q8_0, true, {}, 11, 0, gate);
        }
        for (const QuantFormat gate : {QuantFormat::IQ1_S, QuantFormat::IQ1_M, QuantFormat::IQ2_S, QuantFormat::Q4_K})
            for (const int rows : {11, 200}) experts(QuantFormat::IQ2_XS, QuantFormat::IQ2_XXS, true, {4.0f, 25.0f}, rows, 0, gate);
        experts(QuantFormat::IQ1_S, QuantFormat::Q4_K, true, {4.0f, 25.0f}, 200, 0, QuantFormat::Q5_K);
        refused("a gate in NVFP4 alone", QuantFormat::Q8_0, QuantFormat::Q8_0, 512, 512, true, {}, QuantFormat::NVFP4);
        // NemoChonk's kind: MXFP4 after a squared ReLU, whose down matrix RAM holds by columns
        experts(QuantFormat::MXFP4, QuantFormat::MXFP4, false, {0.0f, 16.0f}, 11, 1024), experts(QuantFormat::MXFP4, QuantFormat::MXFP4, false, {0.0f, 16.0f}, 200, 1280);
    }
    std::printf("%d kinds of experts with the CPU's integer products, %d of them in RAM's form too\n", beside_checks, ram_form_checks);
    std::printf("%d kinds of experts with their rows rounded once\n", once_checks);
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures != 0;
}
