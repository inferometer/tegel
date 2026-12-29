// tests/oldgpu/rows_joined_bench.cu - what a written token's products cost on one card when matrices that share their
// activations are read apart, and when they are read as one matrix (they lie one after the other, as a model can load
// them): row_product on the shapes of Qwen3.8-27B and of Muse's k + v.  Both ways must give the same bits.  Not a test.
//
//     oldgpu_rows_joined_bench [quick] [TYPE]...     NVFP4 without a type; `quick` times nothing twice (a check of the bits)
#include "oldgpu/row_product.hpp"

#include "random_blocks.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {
using namespace oldgpu_test;
struct RowTarget {
    const uint8_t* w;
    int n_out;
    float* out;
};
QuantFormat kType = QuantFormat::NVFP4;

void ck(cudaError_t e) {
    if (e != cudaSuccess) std::printf("%s\n", cudaGetErrorString(e)), std::exit(1);
}

struct Set {
    const char* name;
    int n_in;
    std::vector<int> n_out;
};
struct Place {   // one copy of a set on the card
    std::vector<RowTarget> m;
};
/// `rows` rows of a place's matrices; `together` as one matrix.
void product(const Place& p, int n_in, const float* x, int64_t ld, int rows, bool together) {
    std::string err;
    bool ok = true;
    int all = 0;
    for (const RowTarget& m : p.m) all += m.n_out;
    if (together) ok = basalt::oldgpu::row_product(nullptr, kType, p.m[0].w, all, n_in, x, p.m[0].out, ld, rows, err);
    else
        for (const RowTarget& m : p.m) ok = ok && basalt::oldgpu::row_product(nullptr, kType, m.w, m.n_out, n_in, x, m.out, ld, rows, err);
    if (!ok) std::printf("%s\n", err.c_str()), std::exit(1);
}

int reps = 41;
/// Microseconds of the median of `reps` passes of f over the copies, a copy's share, after one pass that warms up: a
/// card's clock moves and a neighbour slows some passes, so the fastest pass is no measure.
double us_of(int copies, const std::function<void(int)>& f) {
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a)), ck(cudaEventCreate(&b));
    std::vector<float> ms(static_cast<size_t>(reps));
    for (int i = -1; i < reps; ++i) {
        ck(cudaEventRecord(a));
        for (int c = 0; c < copies; ++c) f(c);
        ck(cudaEventRecord(b));
        ck(cudaEventSynchronize(b));
        if (i >= 0) ck(cudaEventElapsedTime(&ms[static_cast<size_t>(i)], a, b));
    }
    ck(cudaGetLastError());
    cudaEventDestroy(a), cudaEventDestroy(b);
    std::nth_element(ms.begin(), ms.begin() + reps / 2, ms.end());
    return 1e3 * ms[static_cast<size_t>(reps / 2)] / copies;
}

}  // namespace

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::strcmp(argv[1], "quick") == 0;
    if (quick) reps = 1;
    cudaDeviceProp card;
    if (cudaGetDeviceProperties(&card, 0) != cudaSuccess) return std::printf("no CUDA device: skipped\n"), 77;
    constexpr size_t kRoom = size_t{320} << 20;
    std::vector<QuantFormat> types;
    for (int i = quick ? 2 : 1; i < argc; ++i) {
        bool known = false;
        for (int f = 0; f < 64 && !known; ++f)
            if (std::strcmp(argv[i], quant_format_name(static_cast<QuantFormat>(f))) == 0) types.push_back(static_cast<QuantFormat>(f)), known = true;
        if (!known) return std::printf("%s: no such type\n", argv[i]), 1;
    }
    if (types.empty()) types.push_back(QuantFormat::NVFP4);
    constexpr int kMostRows = 8, kMostIn = 17408, kMostOut = 2 * 17408;
    uint8_t* w = nullptr;
    float *x = nullptr, *y = nullptr;
    ck(cudaMalloc(&w, kRoom)), ck(cudaMalloc(&x, size_t{kMostRows} * kMostIn * 4)), ck(cudaMalloc(&y, size_t{kMostRows} * kMostOut * 4));
    {
        std::vector<float> hx(size_t{kMostRows} * kMostIn);
        std::mt19937 rng(3);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        for (float& v : hx) v = normal(rng);
        ck(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    }
    std::printf("%s, %d SMs. us are a set's, the median of %d passes over copies that miss the caches; GB/s of packed weights.\n", card.name,
                card.multiProcessorCount, reps);

    const std::vector<Set> sets = {{"MLP gate + up", 5120, {17408, 17408}},  {"MLP down", 17408, {5120}},          {"attention q + k + v", 5120, {12288, 1024, 1024}},
                                   {"GDN qkv + gate", 5120, {10240, 6144}},  {"attention o, GDN out", 6144, {5120}}, {"attention k + v", 5120, {1024, 1024}},
                                   {"Muse k + v", 6656, {256, 256}}};
    bool same = true;
    for (const QuantFormat type : types)
    for (const Set& set : sets) {
        kType = type;
        const int64_t rb = row_bytes(kType, set.n_in);
        size_t bytes = 0, outs = 0;
        std::vector<size_t> at;
        for (const int n : set.n_out) at.push_back(bytes), bytes += static_cast<size_t>(n * rb), outs += static_cast<size_t>(n);   // one after the other
        const size_t step = (bytes + 255) / 256 * 256;
        const int copies = static_cast<int>(kRoom / step);
        std::vector<Place> place(static_cast<size_t>(copies));
        for (size_t i = 0; i < set.n_out.size(); ++i) {
            const std::vector<uint8_t> one = random_rows(kType, set.n_out[i], set.n_in, 5u + static_cast<unsigned>(i));
            ck(cudaMemcpy(w + at[i], one.data(), static_cast<size_t>(set.n_out[i] * rb), cudaMemcpyHostToDevice));
        }
        for (int c = 0; c < copies; ++c) {
            if (c > 0) ck(cudaMemcpy(w + c * step, w, bytes, cudaMemcpyDeviceToDevice));
            size_t o = 0;
            for (size_t i = 0; i < set.n_out.size(); o += static_cast<size_t>(set.n_out[i++])) place[static_cast<size_t>(c)].m.push_back({w + c * step + at[i], set.n_out[i], y + o});
        }
        const int64_t ld = static_cast<int64_t>(outs);
        const double mb = static_cast<double>(outs) * static_cast<double>(rb) / 1e6;
        std::printf("== %s, %s: %zu matri%s of %d values a row, %.1f MB, %d copies\n", quant_format_name(kType), set.name, set.n_out.size(), set.n_out.size() == 1 ? "x" : "ces", set.n_in, mb, copies);
        const auto bits = [&](int rows, bool together) {
            ck(cudaMemset(y, 0xff, static_cast<size_t>(ld) * kMostRows * 4));
            product(place[0], set.n_in, x, ld, rows, together);
            std::vector<uint32_t> got(static_cast<size_t>(ld) * static_cast<size_t>(rows));
            ck(cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost));
            uint32_t sum = 2166136261u;
            for (const uint32_t v : got) sum = (sum ^ v) * 16777619u;
            return sum;
        };
        // twice, the second time in the other order: a card that warms or changes its clock shows as two unlike columns
        constexpr int kRows[] = {1, 2, 4, 8};
        std::string line[4];
        for (int pass = 0; pass < (quick ? 1 : 2); ++pass)
            for (int k = 0; k < 4; ++k) {
                const int i = pass == 0 ? k : 3 - k, rows = kRows[i];
                char text[160];
                if (pass == 0) {
                    const bool ok = set.n_out.size() == 1 || bits(rows, false) == bits(rows, true);
                    same = same && ok;
                    std::snprintf(text, sizeof text, "  %d row%s %s", rows, rows == 1 ? " " : "s", ok ? "" : "OTHER BITS ");
                    line[i] = text;
                }
                for (const bool together : {false, true}) {
                    if (together && set.n_out.size() == 1) continue;
                    const double us = us_of(copies, [&](int c) { product(place[static_cast<size_t>(c)], set.n_in, x, ld, rows, together); });
                    std::snprintf(text, sizeof text, "%s %7.1f us %3.0f GB/s", together ? ", as one" : " |", us, mb / us * 1e3);
                    line[i] += text;
                }
            }
        for (const std::string& l : line) std::printf("%s\n", l.c_str());
    }
    std::printf("%s\n", same ? "ALL BITS SAME" : "BITS DIFFER");
    return same ? 0 : 1;
}
