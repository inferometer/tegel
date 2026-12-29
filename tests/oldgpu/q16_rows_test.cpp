// tests/oldgpu/q16_rows_test.cpp - oldgpu::q16_product: every type it takes, 1 to 64 rows, by the one-pass kernel and by the
// tensor cores.  A row has the bits it has alone, whatever stands beside it, and lies within 1e-4 of the exact product with the
// CPU decoder's weights; q8_rows_test.cpp holds the same readers of the weights to the bit.
// --times [N_OUT N_IN]: the time of 1 to 16 rows under steady load at 12288 x 2048 or at that shape, beside FP32 and 8 bits.
// Type names at the end: those types alone.
#include "oldgpu/q16_rows.hpp"
#include "oldgpu/q8_rows.hpp"
#include "oldgpu/row_product.hpp"

#include "backend/common/cpu_expert_quant.hpp"
#include "backend/common/cpu_int16_rows.hpp"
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
namespace og = basalt::oldgpu;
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

constexpr int kRows = 64;

std::vector<float> rows_of(int n_in) {   // ordinary values, a span without any, and a group whose largest value dwarfs the others
    std::vector<float> x(static_cast<size_t>(kRows) * static_cast<size_t>(n_in));
    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (float& v : x) v = normal(rng);
    std::fill(x.begin(), x.begin() + 256, 0.0f);
    x[static_cast<size_t>(n_in) + 5] = -4000.0f;
    return x;
}

bool check(QuantFormat f, const char* name, int n_out, int n_in, bool copies) {
    const size_t N = static_cast<size_t>(n_in), M = static_cast<size_t>(n_out), ld = M + 3;   // the rows of out stand apart
    const std::vector<uint8_t> w = random_rows(f, n_out, n_in, 5u * static_cast<unsigned>(f) + static_cast<unsigned>(n_in));
    const std::vector<float> x = rows_of(n_in);
    const Dev dw(w.size(), w.data()), dx(x.size() * 4, x.data()), dy(ld * kRows * 4), room(og::q16_codes_bytes(kRows, n_in));
    const auto weights = static_cast<const uint8_t*>(dw.p);
    const auto run = [&](int way, int first, int rows) {
        const og::Q16Codes codes = og::q16_codes_at(room.p, rows, n_in);
        ck(cudaMemset(dy.p, 0xff, ld * kRows * 4));
        ck(og::q16_codes(nullptr, static_cast<const float*>(dx.p) + static_cast<size_t>(first) * N, rows, n_in, codes));
        ck(og::q16_product_by(nullptr, f, weights, n_out, n_in, codes, rows, static_cast<float*>(dy.p), static_cast<int64_t>(ld), way));
        std::vector<float> got(ld * kRows);
        ck(cudaMemcpy(got.data(), dy.p, got.size() * 4, cudaMemcpyDeviceToHost));
        return got;
    };
    std::vector<float> want(M * kRows);
    for (int r = 0; r < kRows; ++r) std::copy_n(run(0, r, 1).begin(), M, want.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(r) * M));
    size_t wrong = 0;
    for (const int way : {0, 2, -1}) {
        if (way == 2 && !copies) continue;
        for (const int rows : {1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16, 17, 31, 64})
            for (const int first : {0, kRows - rows}) {
                const size_t before = wrong;
                const std::vector<float> got = run(way, first, rows);
                for (size_t r = 0; r < kRows; ++r)
                    for (size_t o = 0; o < ld; ++o) {
                        uint32_t have = 0, right = 0xffffffffu;   // untouched past the rows and between them
                        std::memcpy(&have, &got[r * ld + o], 4);
                        if (r < static_cast<size_t>(rows) && o < M) std::memcpy(&right, &want[(static_cast<size_t>(first) + r) * M + o], 4);
                        wrong += have != right;
                    }
                if (wrong != before) std::printf("  way %d, %d rows from %d: %zu wrong\n", way, rows, first, wrong - before);
            }
    }
    // the CPU's rows (its experts') have the card's bits, whatever stands beside them
    namespace bc = basalt::backend::common;
    if (n_in > 2048) {   // a row of more groups has other chains there
    } else if (bc::int16_rows_take(f, n_in)) {
        struct alignas(64) Line { std::byte b[64]; };
        std::vector<Line> store(static_cast<size_t>(bc::int16_row_bytes(n_in)) / 64 * kRows);
        std::vector<bc::Int16Row> codes(kRows);
        std::vector<float> mine(M * kRows);
        for (int r = 0; r < kRows; ++r) {
            codes[static_cast<size_t>(r)] = bc::int16_row_at(store.data() + store.size() / kRows * static_cast<size_t>(r), n_in);
            bc::int16_codes(x.data() + static_cast<size_t>(r) * N, n_in, codes[static_cast<size_t>(r)]);
        }
        size_t apart = 0;
        for (const int rows : {1, 2, 3, 5, kRows}) {
            std::vector<float*> to(static_cast<size_t>(rows));
            for (size_t r = 0; r < to.size(); ++r) to[r] = mine.data() + r * M;
            bc::int16_rows(f, w.data(), row_bytes(f, n_in), n_in, codes.data(), rows, to.data(), n_out);
            for (size_t i = 0; i < to.size() * M; ++i) apart += std::memcmp(&mine[i], &want[i], 4) != 0;
        }
        if (apart != 0) std::printf("  CPU: %zu wrong\n", apart);
        wrong += apart;
    } else {
        std::printf("  no rows of the CPU\n");
    }
    // against the exact product, the first four rows: the root of the squares' sum over a row
    const size_t per = static_cast<size_t>(lowbit::block_elems(f)), bytes = static_cast<size_t>(lowbit::block_bytes(f)), stride = static_cast<size_t>(row_bytes(f, n_in));
    double worst = 0.0;
    std::vector<double> off(4), all(4);
    for (size_t o = 0; o < M; ++o) {
        double sum[4] = {};
        for (size_t i = 0; i < N; ++i) {
            const double v = cpu::decode_elem(f, w.data() + o * stride + i / per * bytes, static_cast<int>(i % per));
            for (size_t r = 0; r < 4; ++r) sum[r] += v * static_cast<double>(x[r * N + i]);
        }
        for (size_t r = 0; r < 4; ++r) off[r] += std::pow(static_cast<double>(want[r * M + o]) - sum[r], 2), all[r] += sum[r] * sum[r];
    }
    for (size_t r = 0; r < 4; ++r) worst = std::max(worst, std::sqrt(off[r] / all[r]));
    std::printf("%-8s %d x %d: %zu wrong, relative error %.1e\n", name, n_out, n_in, wrong, worst);
    return wrong == 0 && worst < 1e-4;
}

void times(QuantFormat f, const char* name, int n_out, int n_in, bool copies) {
    const std::vector<uint8_t> w = random_rows(f, n_out, n_in, 3);
    const std::vector<float> x = rows_of(n_in);
    const Dev dw(w.size(), w.data()), dx(x.size() * 4, x.data()), dy(static_cast<size_t>(n_out) * 16 * 4), room(og::q16_codes_bytes(16, n_in)), room8(og::q8_codes_bytes(16, n_in));
    const auto weights = static_cast<const uint8_t*>(dw.p);
    const auto in = static_cast<const float*>(dx.p);
    const auto out = static_cast<float*>(dy.p);
    const og::Q16Codes codes = og::q16_codes_at(room.p, 16, n_in);
    const og::Q8Codes codes8 = og::q8_codes_at(room8.p, 16, n_in);
    ck(og::q16_codes(nullptr, in, 16, n_in, codes)), ck(og::q8_codes(nullptr, in, 16, n_in, codes8));
    std::string err;
    std::vector<std::pair<const char*, std::function<void(int)>>> ways = {
        {"FP32", [&](int n) { og::row_product(nullptr, f, weights, n_out, n_in, in, out, n_out, n, err); }},
        {"8 bits", [&](int n) { ck(og::q8_product(nullptr, f, weights, n_out, n_in, codes8, n, out, n_out)); }},
        {"16 bits, one pass", [&](int n) { ck(og::q16_product_by(nullptr, f, weights, n_out, n_in, codes, n, out, n_out, 0)); }}};
    if (copies) ways.emplace_back("16 bits, tensor cores", [&](int n) { ck(og::q16_product_by(nullptr, f, weights, n_out, n_in, codes, n, out, n_out, 2)); });
    std::printf("%-8s %d x %d, us\n", name, n_out, n_in);
    // steady load, the ways in turn; the middle one of 8 batches of 16 after one that is not counted
    for (const int rows : {1, 2, 3, 4, 5, 6, 8, 12, 16}) {
        std::vector<std::vector<float>> ms(ways.size());
        cudaEvent_t a, b;
        ck(cudaEventCreate(&a)), ck(cudaEventCreate(&b));
        for (int turn = 0; turn < 9; ++turn)
            for (size_t k = 0; k < ways.size(); ++k) {
                float one = 0.0f;
                ck(cudaEventRecord(a));
                for (int i = 0; i < 16; ++i) ways[k].second(rows);
                ck(cudaEventRecord(b)), ck(cudaEventSynchronize(b)), ck(cudaEventElapsedTime(&one, a, b));
                if (turn > 0) ms[k].push_back(one / 16 * 1e3f);
            }
        ck(cudaEventDestroy(a)), ck(cudaEventDestroy(b));
        std::printf("  %2d rows", rows);
        for (size_t k = 0; k < ways.size(); ++k) std::sort(ms[k].begin(), ms[k].end()), std::printf("  %s %.1f", ways[k].first, ms[k][4]);
        std::printf("\n");
    }
}

}  // namespace

int main(int argc, char** argv) {
    cudaDeviceProp card;
    if (cudaGetDeviceProperties(&card, 0) != cudaSuccess) return 77;
    std::printf("%s\n", card.name);
    if (card.major * 10 + card.minor < 61) return std::printf("no byte dot products\n"), 77;
    const bool copies = card.major >= 8, timed = argc > 1 && std::strcmp(argv[1], "--times") == 0;
    const std::pair<QuantFormat, const char*> types[] = {{IQ1_S, "IQ1_S"}, {IQ1_M, "IQ1_M"}, {IQ2_XXS, "IQ2_XXS"}, {IQ2_XS, "IQ2_XS"}, {IQ2_S, "IQ2_S"}, {IQ3_XXS, "IQ3_XXS"},
                                                         {IQ3_S, "IQ3_S"},   {IQ4_XS, "IQ4_XS"}, {IQ4_NL, "IQ4_NL"},   {Q2_K, "Q2_K"},     {Q3_K, "Q3_K"},   {Q4_K, "Q4_K"},
                                                         {Q5_K, "Q5_K"},     {Q6_K, "Q6_K"},     {Q8_0, "Q8_0"}};
    bool any = false, ok = !og::q16_rows_take(IQ3_S, 4096 + 128);
    for (int a = 1; a < argc; ++a)
        for (const auto& t : types) any = any || std::strcmp(argv[a], t.second) == 0;
    const bool shape = timed && argc > 3 && std::atoi(argv[2]) > 0;
    for (const auto& [f, name] : types) {
        const char* const it = name;
        if (any && std::none_of(argv + 1, argv + argc, [&](const char* a) { return std::strcmp(a, it) == 0; })) continue;
        if (timed) {
            times(f, name, shape ? std::atoi(argv[2]) : 12288, shape ? std::atoi(argv[3]) : 2048, copies);
            continue;
        }
        ok = og::q16_rows_take(f, 4096) && ok;
        for (const auto& [n_out, n_in] : {std::pair{77, 1280}, std::pair{66, 2816}, std::pair{260, 4096}}) ok = check(f, name, n_out, n_in, copies) && ok;
    }
    std::printf(ok ? "all passed\n" : "FAILED\n");
    return ok ? 0 : 1;
}
