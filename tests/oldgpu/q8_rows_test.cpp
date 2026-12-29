// tests/oldgpu/q8_rows_test.cpp - oldgpu::q8_product against the same arithmetic written plainly from its definition
// (q8_rows.hpp): every type it takes, 1 to 64 rows, bit for bit, so a row's result cannot depend on the rows beside it.
// --times [N_OUT N_IN]: also the time of 1 to 16 rows under steady load at 4096 x 4096 or at that shape, beside the FP32 rows'.
// Type names at the end: those types alone.
#include "oldgpu/q8_rows.hpp"
#include "oldgpu/row_product.hpp"

#include "backend/common/cpu_expert_quant.hpp"
#include "random_blocks.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace oldgpu_test;
namespace cpu = basalt::backend::common::cpu_detail;
using enum QuantFormat;

void ck(cudaError_t e) {
    if (e != cudaSuccess) std::printf("%s\n", cudaGetErrorString(e)), std::exit(1);
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n, const void* from = nullptr) {
        ck(cudaMalloc(&p, n));
        if (from != nullptr) ck(cudaMemcpy(p, from, n, cudaMemcpyHostToDevice));
    }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

/// Span s of a row as the definition sees it: for each of its 256 values the whole number of steps of `unit`, and for a type
/// with minima the whole number of steps of `unit_min` it lies lower. Q2_K, Q4_K and Q5_K are read here from their layout
/// (ggml-quants.c), the others from the engine's CPU decoder; both must agree with that decoder.
struct Steps {
    float unit[8] = {}, unit_min = 0.0f;   // a unit a group of 32
    int32_t v[256] = {}, m[256] = {};
    bool mins = false;
};
size_t g_far = 0;   // values that are not the decoder's
Steps steps(QuantFormat f, const uint8_t* b) {
    Steps t;
    const auto f16 = [&](size_t at) { return basalt::kernels::f32_from_f16(static_cast<uint16_t>(b[at] | (b[at + 1] << 8))); };
    const int per = lowbit::block_elems(f), bytes = lowbit::block_bytes(f);
    const auto decoded = [&](int i) { return cpu::decode_elem(f, b + static_cast<size_t>(i / per) * static_cast<size_t>(bytes), i % per); };
    const auto six = [&](int j, int& scale, int& least) {   // get_scale_min_k4
        const uint8_t* q = b + 4;
        if (j < 4) scale = q[j] & 63, least = q[j + 4] & 63;
        else scale = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4), least = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    };
    if (f == Q2_K || f == Q4_K || f == Q5_K) {
        t.mins = true;
        const float d = f == Q2_K ? f16(80) : f16(0);
        t.unit_min = f == Q2_K ? f16(82) : f16(2);
        for (int i = 0; i < 256; ++i) {
            int scale = 0, least = 0, q = 0;
            if (f == Q2_K) scale = b[i / 16] & 15, least = b[i / 16] >> 4, q = (b[16 + 32 * (i / 128) + i % 32] >> (2 * (i % 128 / 32))) & 3;
            else {
                six(i / 32, scale, least);
                const int chunk = i / 64, l = i % 32, upper = (i % 64) / 32;
                q = (b[(f == Q5_K ? 48 : 16) + 32 * chunk + l] >> (4 * upper)) & 15;
                if (f == Q5_K) q |= ((b[16 + l] >> (2 * chunk + upper)) & 1) << 4;
            }
            t.unit[i / 32] = d, t.v[i] = scale * q, t.m[i] = least;
            const float is = d * static_cast<float>(scale * q) - t.unit_min * static_cast<float>(least), want = decoded(i);
            g_far += !(std::fabs(is - want) <= 1e-5f * (std::fabs(d * static_cast<float>(scale * q)) + std::fabs(t.unit_min * static_cast<float>(least))) + 1e-30f);
        }
        return t;
    }
    if (f == NVFP4) {   // two scales a group: the unit is the smaller power of two, or the larger over 2^12 (q8_fp4.cuh)
        constexpr int kTwice[8] = {0, 1, 2, 3, 4, 6, 8, 12};
        for (int g = 0; g < 8; ++g) {
            const uint8_t* block = b + 36 * (g / 2);
            int e[2], m[2];
            for (int h = 0; h < 2; ++h) {
                const int bits = block[2 * (g % 2) + h] & 127;
                e[h] = std::max(bits >> 3, 1), m[h] = (bits & 7) | (bits >= 8 ? 8 : 0);
            }
            const int least = std::max(std::min(e[0], e[1]), std::max(e[0], e[1]) - 12);
            t.unit[g] = std::ldexp(1.0f, least - 11);
            for (int i = 0; i < 32; ++i) {
                const int h = i / 16, code = (block[4 + 16 * (g % 2) + 8 * h + i % 8] >> (4 * (i % 16 / 8))) & 15;
                const int factor = e[h] >= least ? m[h] << (e[h] - least) : m[h] >> (least - e[h]);
                t.v[32 * g + i] = (code & 8 ? -1 : 1) * kTwice[code & 7] * factor;
                // the decoder's value, but for a scale's bits below the unit, and but for the code that is no number
                const bool whole = e[h] >= least && (block[2 * (g % 2) + h] & 127) != 127;
                const float want = decoded(32 * g + i);
                g_far += whole && !(std::fabs(t.unit[g] * static_cast<float>(t.v[32 * g + i]) - want) <= 1e-5f * std::fabs(want) + 1e-30f);
            }
        }
        return t;
    }
    for (int g = 0; g < 8; ++g) {
        uint32_t h = b[0] | (static_cast<uint32_t>(b[1]) << 8);
        if (f == IQ1_M) h = (b[49] >> 4) | (b[51] & 0xF0u) | ((b[53] & 0xF0u) << 4) | ((b[55] & 0xF0u) << 8);
        float unit = basalt::kernels::f32_from_f16(static_cast<uint16_t>(h)) * (f == IQ3_S || f == IQ4_XS ? 1.0f : f == IQ3_XXS ? 0.25f : 0.125f);
        if (f == Q3_K) unit = f16(108);
        if (f == Q6_K) unit = f16(208);
        if (f == Q8_0 || f == IQ4_NL) unit = f16(static_cast<size_t>(g) * static_cast<size_t>(bytes));
        t.unit[g] = unit;
        for (int i = 32 * g; i < 32 * g + 32; ++i) {
            const float want = decoded(i);
            t.v[i] = unit != 0.0f ? static_cast<int32_t>(std::lround(want / unit)) : 0;
            g_far += !(std::fabs(unit * static_cast<float>(t.v[i]) - want) <= 1e-5f * std::fabs(want) + 1e-30f);
        }
    }
    return t;
}

std::vector<float> reference(QuantFormat f, const std::vector<uint8_t>& w, int n_out, int n_in, const std::vector<float>& x, int rows) {
    const size_t N = static_cast<size_t>(n_in), spans = N / 256, groups = N / 32;
    std::vector<int32_t> code(static_cast<size_t>(rows) * N);
    std::vector<float> d(static_cast<size_t>(rows) * groups), out(static_cast<size_t>(rows) * static_cast<size_t>(n_out));
    for (size_t g = 0; g < d.size(); ++g) {
        float most = 0.0f;
        for (size_t i = 0; i < 32; ++i) most = std::max(most, std::fabs(x[32 * g + i]));
        const float to_code = most > 0.0f ? 127.0f / most : 0.0f;
        d[g] = most / 127.0f;
        for (size_t i = 0; i < 32; ++i) code[32 * g + i] = static_cast<int32_t>(std::rint(x[32 * g + i] * to_code));
    }
    std::vector<Steps> row(spans);
    const size_t span_bytes = static_cast<size_t>(256 / lowbit::block_elems(f)) * static_cast<size_t>(lowbit::block_bytes(f));
    for (size_t o = 0; o < static_cast<size_t>(n_out); ++o) {
        for (size_t s = 0; s < spans; ++s) row[s] = steps(f, w.data() + o * static_cast<size_t>(row_bytes(f, n_in)) + s * span_bytes);
        for (size_t r = 0; r < static_cast<size_t>(rows); ++r) {
            float chain[128] = {};   // (span mod 16, group)
            for (size_t s = 0; s < spans; ++s)
                for (size_t g = 0; g < 8; ++g) {
                    int32_t whole = 0, lower = 0;
                    for (size_t i = 32 * g; i < 32 * (g + 1); ++i) whole += row[s].v[i] * code[r * N + 256 * s + i], lower += row[s].m[i] * code[r * N + 256 * s + i];
                    const float scale = d[r * groups + 8 * s + g];
                    float& c = chain[8 * (s % 16) + g];
                    c = std::fma(row[s].unit[g] * scale, static_cast<float>(whole), c);
                    if (row[s].mins) c = std::fma(-(row[s].unit_min * scale), static_cast<float>(lower), c);
                }
            for (size_t width = 32; width > 1; width /= 2)   // each quarter of the chains by pairs of neighbours
                for (size_t q = 0; q < 4; ++q)
                    for (size_t i = 0; i < width / 2; ++i) chain[32 * q + i] = chain[32 * q + 2 * i] + chain[32 * q + 2 * i + 1];
            out[r * static_cast<size_t>(n_out) + o] = (chain[0] + chain[32]) + (chain[64] + chain[96]);
        }
    }
    return out;
}

bool g_cores = false;   // the card has int8 tensor cores
bool g_copies = false;  // and copies to shared memory without a register

bool check(QuantFormat f, const char* name, int n_out, int n_in, bool times, bool bits = true) {
    constexpr int kRows = 64;
    const size_t far_before = g_far;
    const std::vector<uint8_t> w = random_rows(f, n_out, n_in, 5u * static_cast<unsigned>(f) + static_cast<unsigned>(n_in));
    std::vector<float> x(static_cast<size_t>(kRows) * static_cast<size_t>(n_in));
    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (float& v : x) v = normal(rng);
    std::fill(x.begin(), x.begin() + 256, 0.0f);   // a span without a value
    const std::vector<float> want = bits ? reference(f, w, n_out, n_in, x, kRows) : std::vector<float>();
    const size_t ld = static_cast<size_t>(n_out) + 3;   // the rows of out stand apart
    const Dev dw(w.size(), w.data()), dx(x.size() * 4, x.data()), dy(ld * kRows * 4), room(basalt::oldgpu::q8_codes_bytes(kRows, n_in));
    const auto weights = static_cast<const uint8_t*>(dw.p);
    const auto codes = basalt::oldgpu::q8_codes_at(room.p, kRows, n_in);
    size_t wrong = 0;
    if (basalt::oldgpu::q8_product(nullptr, f, weights + basalt::oldgpu::q8_rows_align(f) / 2, n_out, n_in, codes, 1, static_cast<float*>(dy.p), static_cast<int64_t>(ld)) != cudaErrorInvalidValue)
        std::printf("  a matrix at an odd place is not refused\n"), ++wrong;
    if (bits)
      for (const int way : {0, 1, 2})   // without the tensor cores, and with them where the card has them
        for (const int rows : {1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 17, 31, 64})
            for (const int first : {0, kRows - rows}) {
                const size_t before = wrong;
                ck(cudaMemset(dy.p, 0xff, ld * kRows * 4));
                ck(basalt::oldgpu::q8_codes(nullptr, static_cast<const float*>(dx.p) + static_cast<size_t>(first) * static_cast<size_t>(n_in), rows, n_in, codes));
                if ((way == 1 && !g_cores) || (way == 2 && !g_copies)) continue;
                ck(basalt::oldgpu::q8_product_by(nullptr, f, weights, n_out, n_in, codes, rows, static_cast<float*>(dy.p), static_cast<int64_t>(ld), way));
                std::vector<float> got(ld * kRows);
                ck(cudaMemcpy(got.data(), dy.p, got.size() * 4, cudaMemcpyDeviceToHost));
                for (size_t r = 0; r < kRows; ++r)
                    for (size_t o = 0; o < ld; ++o) {
                        uint32_t have = 0, right = 0xffffffffu;   // untouched past the rows and between them
                        std::memcpy(&have, &got[r * ld + o], 4);
                        if (r < static_cast<size_t>(rows) && o < static_cast<size_t>(n_out)) std::memcpy(&right, &want[(static_cast<size_t>(first) + r) * static_cast<size_t>(n_out) + o], 4);
                        wrong += have != right;
                    }
                if (wrong != before) std::printf("  way %d, %d rows from %d: %zu wrong\n", way, rows, first, wrong - before);
            }
    if (bits) std::printf("%-8s %d x %d: %zu wrong, %zu values not the CPU decoder's\n", name, n_out, n_in, wrong, g_far - far_before);
    else std::printf("%-8s %d x %d, %.1f MB\n", name, n_out, n_in, static_cast<double>(w.size()) / 1e6);
    // The time of a product under steady load, where a card held at its power limit runs slower than in single launches: 32
    // products one behind the other, the middle one of 9 such batches after one that is not counted.
    const auto time = [&](const char* what, const std::function<void(int)>& run) {
        std::printf("  %s:", what);
        for (const int rows : {1, 2, 3, 4, 5, 6, 7, 8, 16}) {
            float ms[10] = {};
            cudaEvent_t a, b;
            ck(cudaEventCreate(&a)), ck(cudaEventCreate(&b));
            for (float& one : ms) {
                ck(cudaEventRecord(a));
                for (int k = 0; k < 32; ++k) run(rows);
                ck(cudaEventRecord(b)), ck(cudaEventSynchronize(b)), ck(cudaEventElapsedTime(&one, a, b));
            }
            ck(cudaEventDestroy(a)), ck(cudaEventDestroy(b));
            std::sort(ms + 1, ms + 10);
            std::printf(" %d %.4f", rows, ms[5] / 32);
        }
        std::printf(" ms\n");
    };
    if (times) {
        std::string err;
        ck(basalt::oldgpu::q8_codes(nullptr, static_cast<const float*>(dx.p), kRows, n_in, codes));
        time("FP32 rows", [&](int n) { basalt::oldgpu::row_product(nullptr, f, weights, n_out, n_in, static_cast<const float*>(dx.p), static_cast<float*>(dy.p), n_out, n, err); });
        time("8 bits   ", [&](int n) { ck(basalt::oldgpu::q8_product_by(nullptr, f, weights, n_out, n_in, codes, n, static_cast<float*>(dy.p), n_out, 0)); });
        if (g_cores) time("its tile ", [&](int n) { ck(basalt::oldgpu::q8_product_by(nullptr, f, weights, n_out, n_in, codes, n, static_cast<float*>(dy.p), n_out, 1)); });
        if (g_copies) time("few rows ", [&](int n) { ck(basalt::oldgpu::q8_product_by(nullptr, f, weights, n_out, n_in, codes, n, static_cast<float*>(dy.p), n_out, 2)); });
        time("its codes", [&](int n) { ck(basalt::oldgpu::q8_codes(nullptr, static_cast<const float*>(dx.p), n, n_in, codes)); });
    }
    return wrong == 0;
}

}  // namespace

int main(int argc, char** argv) {
    cudaDeviceProp card;
    if (cudaGetDeviceProperties(&card, 0) != cudaSuccess) return 77;
    std::printf("%s\n", card.name);
    if (card.major * 10 + card.minor < 61) return std::printf("no byte dot products\n"), 77;
    g_cores = card.major * 10 + card.minor >= 75, g_copies = card.major >= 8;
    const bool times = argc > 1 && std::strcmp(argv[1], "--times") == 0;
    const std::pair<QuantFormat, const char*> types[] = {{IQ1_S, "IQ1_S"}, {IQ1_M, "IQ1_M"}, {IQ2_XXS, "IQ2_XXS"}, {IQ2_XS, "IQ2_XS"}, {IQ2_S, "IQ2_S"}, {IQ3_XXS, "IQ3_XXS"},
                                                         {IQ3_S, "IQ3_S"},   {IQ4_XS, "IQ4_XS"}, {IQ4_NL, "IQ4_NL"},   {Q2_K, "Q2_K"},     {Q3_K, "Q3_K"},   {Q4_K, "Q4_K"},
                                                         {Q5_K, "Q5_K"},     {Q6_K, "Q6_K"},     {Q8_0, "Q8_0"},     {NVFP4, "NVFP4"}};
    const auto wanted = [&](const char* name) {   // type names after the other arguments: those types alone
        bool any = false, it = false;
        for (int a = 1; a < argc; ++a)
            for (const auto& [f, n] : types)
                if (std::strcmp(argv[a], n) == 0) any = true, it = it || std::strcmp(n, name) == 0;
        return it || !any;
    };
    if (times && argc > 3 && std::atoi(argv[2]) > 0) {   // the times of that shape alone, no bits
        for (const auto& [f, name] : types)
            if (wanted(name)) check(f, name, std::atoi(argv[2]), std::atoi(argv[3]), true, false);
        return 0;
    }
    bool ok = !basalt::oldgpu::q8_rows_take(IQ3_S, 4096 + 128);
    for (const auto& [f, name] : types) {
        if (!wanted(name)) continue;
        ok = ok && basalt::oldgpu::q8_rows_take(f, 4096);
        ok = check(f, name, 77, 1280, false) && ok;
        ok = check(f, name, times ? 4096 : 260, 4096, times) && ok;
        ok = check(f, name, 20, 8448, false) && ok;   // over kWordsUpTo of Q4_K and Q5_K
    }
    if (g_far != 0) std::printf("%zu values of the reference are not the CPU decoder's\n", g_far), ok = false;   // each type's own count is on its lines
    std::printf(ok ? "all passed\n" : "FAILED\n");
    return ok ? 0 : 1;
}
