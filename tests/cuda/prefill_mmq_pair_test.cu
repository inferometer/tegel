// prefill_mmq_pair_test - the gate and up products and the SwiGLU in one kernel (moe_mmq.hpp, run_pair) against the three launches it
// stands for (gather_q8, Context::run, swiglu_clamped_quantize), byte for byte:
//   - every type it takes for the gate and up rows, with a down type of each layout of codes, 512 and 640 hidden values;
//   - experts of 0 to 1,576 rows around the tiles' edges, their rows scattered in the chunk; 200 experts in one launch;
//   - ordinary rows, and rows that make hidden values infinite, not numbers, beyond FP16 and tiny.
// A product of 200 experts in one launch, which finds each tile's expert, against a launch an expert over flat weights.
// And its SiLU (mmq_pair.cuh, compiled as the kernel is) against g / (1 + expf(-g)) for all 2^32 values of g.
// --bench: microseconds of both ways for one case. Exit 77 without a CUDA device.
#include "basalt/prefill/moe_mmq.hpp"

#include "../common/card_below.hpp"
#include "../oldgpu/random_blocks.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

/// prefill_mmq_pair_silu.cu: how many of silu[i] at the values of bits first + i the kernel's own functions miss.
void count_other_silu(const float* silu, uint32_t first, int n, unsigned* misses);

namespace {
namespace mmq = basalt::prefill::mmq;
using basalt::backend::QuantFormat;
constexpr int N = 2048, kRows = 8192;   // values of an activation row, rows of the chunk

void cu(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
template <class T>
T* device(const std::vector<T>& v) {
    void* p = nullptr;
    cu(cudaMalloc(&p, v.size() * sizeof(T) + 65536), "alloc");
    cu(cudaMemset(p, 0, v.size() * sizeof(T) + 65536), "clear");
    cu(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "copy");
    return static_cast<T*>(p);
}

__global__ void silu_kernel(float* to, uint32_t first) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float g = __uint_as_float(first + i);
    to[i] = g / (1.0f + expf(-g));
}

bool every_silu() {
    constexpr int kAtOnce = 1 << 26;
    float* values = nullptr;
    cu(cudaMalloc(&values, sizeof(float) * kAtOnce), "alloc");
    unsigned* misses = device(std::vector<unsigned>(1));
    for (uint64_t first = 0; first < uint64_t{1} << 32; first += kAtOnce) {
        silu_kernel<<<kAtOnce / 256, 256>>>(values, static_cast<uint32_t>(first));
        count_other_silu(values, static_cast<uint32_t>(first), kAtOnce, misses);
    }
    unsigned n = 0;
    cu(cudaMemcpy(&n, misses, sizeof n, cudaMemcpyDeviceToHost), "count");
    cudaFree(values), cudaFree(misses);
    std::printf("SiLU of all 2^32 values: %u differ\n", n);
    return n == 0;
}

struct Format { const char* name; QuantFormat f; };
struct Case { int n; int64_t items; int most; const int32_t *rows, *bounds; };

bool many_experts(mmq::Context& context, const Format& type, int w_rows, int w_cols, const int32_t* identity, std::mt19937& rng) {
    constexpr int kMany = 200;
    const int t = static_cast<int>(type.f);
    std::vector<int32_t> bounds{0};
    for (int e = 0; e < kMany; ++e) bounds.push_back(bounds.back() + (e % 11 == 6 ? 0 : 1 + static_cast<int>(rng() % (e % 20 == 3 ? 300 : 40))));
    const int64_t items = bounds.back();
    std::vector<float> x(static_cast<size_t>(items) * w_cols);
    std::normal_distribution<float> normal;
    for (float& v : x) v = 0.3f * normal(rng);
    const float* const d_x = device(x);
    std::vector<void*> blobs;
    for (int k = 0; k < 8; ++k) blobs.push_back(device(oldgpu_test::random_rows(type.f, w_rows, w_cols, static_cast<unsigned>(rng()))));
    std::vector<const void*> w;
    for (int e = 0; e < kMany; ++e) w.push_back(blobs[static_cast<size_t>(e * 5 % 8)]);
    const size_t values = static_cast<size_t>(items) * w_rows;
    float *const together = device(std::vector<float>(values)), *const alone = device(std::vector<float>(values));
    void* const xq = device(std::vector<uint8_t>(mmq::q8_bytes(items, w_cols)));
    mmq::Product p;
    p.type = t, p.w_rows = w_rows, p.w_cols = w_cols, p.expert_bytes = mmq::matrix_bytes(t, w_rows, w_cols), p.xq = xq, p.ids = identity, p.ld_dst = w_rows;
    mmq::quantize(d_x, nullptr, xq, t, w_cols, w_cols, items, nullptr);
    p.w_ptrs = device(w), p.n = kMany, p.bounds = device(bounds), p.total_rows = items, p.max_rows = 300, p.dst = together;
    context.run(p, nullptr);
    p.w_ptrs = nullptr, p.n = 1;
    for (int e = 0; e < kMany; ++e) {
        const int32_t n = bounds[static_cast<size_t>(e) + 1] - bounds[static_cast<size_t>(e)];
        if (n == 0) continue;
        mmq::quantize(d_x + static_cast<size_t>(bounds[static_cast<size_t>(e)]) * w_cols, nullptr, xq, t, w_cols, w_cols, n, nullptr);
        p.w = w[static_cast<size_t>(e)], p.bounds = device(std::vector<int32_t>{0, n}), p.total_rows = p.max_rows = n, p.dst = alone + static_cast<size_t>(bounds[static_cast<size_t>(e)]) * w_rows;
        context.run(p, nullptr);
    }
    std::vector<float> a(values), b(values);
    cu(cudaMemcpy(a.data(), together, values * 4, cudaMemcpyDeviceToHost), "read"), cu(cudaMemcpy(b.data(), alone, values * 4, cudaMemcpyDeviceToHost), "read");
    const bool same = std::memcmp(a.data(), b.data(), values * 4) == 0;
    std::printf("%s, %d by %d, %d experts of %lld rows in one launch: %s\n", type.name, w_rows, w_cols, kMany, static_cast<long long>(items), same ? "the bits of a launch each" : "OTHER BITS");
    return same;
}
const Format kPairs[] = {{"IQ1_S", QuantFormat::IQ1_S}, {"IQ1_M", QuantFormat::IQ1_M}, {"IQ2_XXS", QuantFormat::IQ2_XXS}, {"IQ2_XS", QuantFormat::IQ2_XS}, {"IQ2_S", QuantFormat::IQ2_S},
    {"IQ3_XXS", QuantFormat::IQ3_XXS}, {"IQ3_S", QuantFormat::IQ3_S}, {"IQ4_NL", QuantFormat::IQ4_NL}, {"IQ4_XS", QuantFormat::IQ4_XS}, {"Q2_0", QuantFormat::Q2_0}, {"Q2_K", QuantFormat::Q2_K},
    {"Q3_K", QuantFormat::Q3_K}, {"Q4_0", QuantFormat::Q4_0}, {"Q4_1", QuantFormat::Q4_1}, {"Q4_K", QuantFormat::Q4_K}, {"Q5_0", QuantFormat::Q5_0}, {"Q5_1", QuantFormat::Q5_1}, {"Q5_K", QuantFormat::Q5_K},
    {"Q6_K", QuantFormat::Q6_K}, {"Q8_0", QuantFormat::Q8_0}, {"MXFP4", QuantFormat::MXFP4}};
const Format kDown[] = {{"IQ4_XS", QuantFormat::IQ4_XS}, {"Q4_K", QuantFormat::Q4_K}, {"Q2_K", QuantFormat::Q2_K}};   // a layout of codes each

}  // namespace

int main(int argc, char** argv) {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::puts("SKIP: no CUDA device"), 77;
    if (basalt::test::card_below(6, 0, "the MMQ kernels")) return 77;
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    std::mt19937 rng(11);
    mmq::Context context;
    std::vector<int32_t> own(kRows);
    std::iota(own.begin(), own.end(), 0);
    const int32_t* identity = device(own);
    void *packed = device(std::vector<uint8_t>(mmq::q8_bytes(kRows, N))), *want = device(std::vector<uint8_t>(mmq::q8_bytes(kRows, 768))), *got = device(std::vector<uint8_t>(mmq::q8_bytes(kRows, 768)));
    float* gate_up = device(std::vector<float>(size_t{kRows} * 2 * 640));

    // the chunk: ordinary rows, and one in 16 of another size
    std::vector<float> values(size_t{kRows} * N);
    std::normal_distribution<float> normal;
    for (int r = 0; r < kRows; ++r) {
        const float sizes[] = {1e-24f, 1e-12f, 1e4f, 1e18f, 1e37f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()};
        const float size = r % 16 == 3 && !bench ? sizes[r / 16 % 7] : 0.3f;
        for (int i = 0; i < N; ++i) values[static_cast<size_t>(r) * N + i] = (std::isfinite(size) || i % 640 == 7 ? size : 0.3f) * normal(rng);
    }
    const float* x = device(values);

    std::vector<std::vector<int>> cases = {{1, 0, 63, 64, 65, 127, 128, 129, 1576, 31, 32, 33, 700}, {}};
    for (int e = 0; e < 200; ++e) cases[1].push_back(e % 9 == 4 ? 0 : 1 + e * 37 % 71);
    if (bench) cases = {{1, 17, 63, 64, 65, 127, 128, 129, 190, 256, 300, 480, 700, 1576}};
    std::vector<Case> launches;
    for (const auto& counts : cases) {
        std::vector<int32_t> rows, bounds{0};
        for (const int n : counts) {
            std::shuffle(own.begin(), own.end(), rng);
            rows.insert(rows.end(), own.begin(), own.begin() + n);
            bounds.push_back(static_cast<int32_t>(rows.size()));
        }
        launches.push_back({static_cast<int>(counts.size()), static_cast<int64_t>(rows.size()), *std::max_element(counts.begin(), counts.end()), device(rows), device(bounds)});
    }

    bool ok = bench || every_silu();
    if (!bench) {
        ok = many_experts(context, {"IQ4_XS", QuantFormat::IQ4_XS}, 1024, N, identity, rng) && ok;
        ok = many_experts(context, {"Q4_K", QuantFormat::Q4_K}, N, 512, identity, rng) && ok;
    }
    int checked = 0;
    if (!mmq::pair_covers(static_cast<int>(QuantFormat::IQ4_XS), static_cast<int>(QuantFormat::Q4_K), N, 512, 1)) {
        std::puts("SKIP: the kernel needs int8 tensor cores");
        return ok ? 77 : 1;
    }
    if (mmq::pair_covers(static_cast<int>(QuantFormat::IQ4_XS), static_cast<int>(QuantFormat::Q4_K), N, 576, 1)) {
        std::puts("FAIL: it takes 576 hidden values, whose last block of codes it would leave half written");
        ok = false;
    }
    for (const Format& type : kPairs) {
        const int t = static_cast<int>(type.f);
        void* xq = device(std::vector<uint8_t>(mmq::q8_bytes(kRows, N)));
        mmq::quantize(x, nullptr, xq, t, N, N, kRows, nullptr);
        for (const int F : {512, 640}) {
            std::vector<const void*> experts;
            std::vector<void*> owned;
            for (int e = 0; e < 8; ++e) owned.push_back(device(oldgpu_test::random_rows(type.f, 2 * F, N, static_cast<unsigned>(rng()))));
            for (int e = 0; e < 200; ++e) experts.push_back(owned[static_cast<size_t>(e * 5 % 8)]);
            const void* const* w = device(experts);
            for (const Format& down : kDown)
                for (const Case& c : launches) {
                    const int d = static_cast<int>(down.f);
                    if (!mmq::pair_covers(t, d, N, F, c.n)) { std::printf("%s is not covered\n", type.name), ok = false; continue; }
                    const auto three = [&] {
                        mmq::Product p;
                        p.w_ptrs = w, p.type = t, p.w_rows = 2 * F, p.w_cols = N, p.expert_bytes = mmq::matrix_bytes(t, 2 * F, N), p.n = c.n;
                        p.xq = packed, p.bounds = c.bounds, p.ids = identity, p.total_rows = c.items, p.max_rows = c.most, p.dst = gate_up, p.ld_dst = 2 * F;
                        mmq::gather_q8(xq, kRows, c.rows, packed, c.items, N, nullptr);
                        context.run(p, nullptr);
                        mmq::swiglu_clamped_quantize(gate_up, nullptr, want, d, c.items, F, 0.0f, nullptr, nullptr, true);
                    };
                    const auto one = [&] {
                        mmq::Pair p;
                        p.w_ptrs = w, p.type = t, p.down_type = d, p.w_cols = N, p.n_ff = F, p.n = c.n, p.xq = xq, p.xq_rows = kRows;
                        p.rows = c.rows, p.bounds = c.bounds, p.total_rows = c.items, p.out = got;
                        mmq::run_pair(p, nullptr);
                    };
                    if (bench) {
                        const auto micros = [](const auto& f) {
                            for (int i = 0; i < 10; ++i) f();
                            cu(cudaDeviceSynchronize(), "warm");
                            const auto t0 = std::chrono::steady_clock::now();
                            for (int i = 0; i < 50; ++i) f();
                            cu(cudaDeviceSynchronize(), "run");
                            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 50;
                        };
                        const double a = micros(three), b = micros(one), b2 = micros(one), a2 = micros(three);
                        std::printf("%-8s %d values, down %-6s: three launches %.1f and %.1f us, one %.1f and %.1f\n", type.name, F, down.name, a, a2, b, b2);
                        continue;
                    }
                    const size_t bytes = static_cast<size_t>(c.items * mmq::q8_blocks(F)) * 144, guard = 4096;
                    std::vector<uint8_t> a(bytes), b(bytes + guard);
                    cu(cudaMemset(want, 0xa5, bytes), "fill"), cu(cudaMemset(got, 0x5a, bytes + guard), "fill");
                    three(), one();
                    cu(cudaMemcpy(a.data(), want, bytes, cudaMemcpyDeviceToHost), "read"), cu(cudaMemcpy(b.data(), got, bytes + guard, cudaMemcpyDeviceToHost), "read");
                    const size_t off = static_cast<size_t>(std::mismatch(a.begin(), a.end(), b.begin()).first - a.begin());
                    const bool beyond = std::any_of(b.begin() + static_cast<std::ptrdiff_t>(bytes), b.end(), [](uint8_t v) { return v != 0x5a; });
                    if (off != bytes || beyond) {
                        std::printf("%s, %d values, down %s, %d experts: %s at byte %zu (row %zu, block %zu)\n", type.name, F, down.name, c.n, beyond ? "writes past the end" : "differs", off,
                                    off / 144 % static_cast<size_t>(c.items), off / 144 / static_cast<size_t>(c.items));
                        ok = false;
                    }
                    ++checked;
                }
            for (void* p : owned) cudaFree(p);
            cudaFree(const_cast<void**>(w));
        }
        cudaFree(xq);
    }
    if (!bench) std::printf("%d launches compared: %s\n", checked, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}
