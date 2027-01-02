// tests/oldgpu/attention_bench.cpp - the attention kernels alone on one card, with the shapes two models give them: Gemma 4
// 26B's full layers (16 query heads over 2 key heads of 512, keys derived from the values) and window layers (16 over 8 of
// 256, window 1,024), Muse Glimmer 1.5's global and window layers (32 over 2 of 128, window 2,048). A prompt's launch of
// 512 rows that ends at 2,048, 8,192 and 16,384 keys, and a few written rows at 304, 2,048, 8,192 and 32,768.
//
//     oldgpu_attention_bench [gemma|muse [written]]   a line a case and arm: microseconds a launch, the fastest of five
//                                                     batches; with `written`, the written rows' lines alone
//
// Random cells and queries: the times are the kernels', the values say nothing about a model.
#include "models/gemma4/oldgpu/kernels.hpp"
#include "models/museglimmer/oldgpu/kernels.hpp"
#include "oldgpu/card_rates.hpp"
#include "oldgpu/gqa_cores.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {
namespace g4 = basalt::models::gemma4::oldgpu;
namespace muse = basalt::models::museglimmer::oldgpu;
namespace gqa = basalt::oldgpu::gqa;

void ck(cudaError_t e) {
    if (e != cudaSuccess) std::printf("%s\n", cudaGetErrorString(e)), std::exit(1);
}
template <class T>
T* dev(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)));
    return p;
}
template <class T>
T* dev(const std::vector<T>& v) {
    T* p = dev<T>(v.size());
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

uint16_t half_of(float x) {   // of a normal value of ordinary size, rounded to nearest
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const int e = static_cast<int>((u >> 23) & 255) - 127 + 15;
    if (e <= 0) return static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t m = (u & 0x7fffffu) + 0x1000u;
    return static_cast<uint16_t>(((u >> 16) & 0x8000u) | static_cast<uint32_t>((e + (m >> 23)) << 10) | ((m & 0x7fffffu) >> 13));
}

std::mt19937 rng(11);
std::vector<float> normal(size_t n, float s) {
    std::normal_distribution<float> d(0.0f, s);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}
/// `n` FP16 values of deviation 1, drawn from a table of 65,536.
uint16_t* cells(size_t n) {
    static const std::vector<float> table = normal(65536, 1.0f);
    std::vector<uint16_t> v(n);
    uint32_t s = 12345u + static_cast<uint32_t>(n);
    for (uint16_t& x : v) s = s * 1664525u + 1013904223u, x = half_of(table[s >> 16]);
    return dev(v);
}

/// Microseconds a call of `f`, which only enqueues: the fastest of five batches of about `ms` milliseconds each.
double us_of(const std::function<void()>& f, double ms = 40.0) {
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a)), ck(cudaEventCreate(&b));
    const auto batch = [&](int n) {
        ck(cudaEventRecord(a));
        for (int i = 0; i < n; ++i) f();
        ck(cudaEventRecord(b));
        ck(cudaEventSynchronize(b));
        float t = 0.0f;
        ck(cudaEventElapsedTime(&t, a, b));
        return static_cast<double>(t) / n;
    };
    const double first = batch(1);
    const int n = static_cast<int>(std::clamp(ms / std::max(first, 1e-3), 1.0, 2000.0));
    double best = first;
    for (int i = 0; i < 5; ++i) best = std::min(best, batch(n));
    cudaEventDestroy(a), cudaEventDestroy(b);
    return best * 1000.0;
}

/// A line: the case, the arm, the time, and the products of scores and sums a second it stands for (calculated).
void line(const char* layer, int rows, int64_t keys, const char* arm, double us, double products) {
    timespec now;
    clock_gettime(CLOCK_REALTIME, &now);
    std::printf("%02d:%02d:%02d.%03d %-13s %4d rows %6lld keys  %-26s %10.1f us  %8.2f us/row  %6.2f T products/s (calculated)\n", static_cast<int>(now.tv_sec / 3600 % 24), static_cast<int>(now.tv_sec / 60 % 60), static_cast<int>(now.tv_sec % 60),
                static_cast<int>(now.tv_nsec / 1000000), layer, rows, static_cast<long long>(keys), arm, us,
                us / rows, products / us * 1e-6);
    std::fflush(stdout);
}

constexpr int64_t kDepths[] = {2048, 8192, 16384};
constexpr int64_t kWritten[] = {304, 2048, 8192, 32768};   ///< the keys a few written rows are timed at
constexpr int64_t kMost = 32768;
bool g_prompts = true;   ///< false: the written rows' lines alone
constexpr int kPrompt = 512;

void gemma(const char* name, int n_head, int n_kv, int hd, int rot, int window, bool one, std::initializer_list<int> written) {
    basalt::models::gemma4::LayerShape sh;
    sh.n_head = n_head, sh.n_kv = n_kv, sh.hd = hd, sh.rot = rot, sh.window = window, sh.one = one;
    const int64_t positions = kMost, cap = window > 0 ? window + kPrompt : positions;
    std::vector<float> lo(gqa::rope_lo_floats(hd)), hi(gqa::rope_hi_floats(hd, positions));
    gqa::rope_tables(hd, rot, one ? 1e6 : 1e4, positions, lo.data(), hi.data());
    const size_t qd = static_cast<size_t>(n_head) * hd;
    g4::Attend a;
    a.rope = {dev(lo), dev(hi)}, a.sh = sh, a.k_norm = dev(normal(static_cast<size_t>(hd), 1.0f));
    a.kv.cap = cap, a.kv.v = cells(static_cast<size_t>(cap) * n_kv * hd), a.kv.k = one ? nullptr : cells(static_cast<size_t>(cap) * n_kv * hd + 1);
    a.q = dev(normal(kPrompt * qd, 4.0f / std::sqrt(static_cast<float>(hd))));
    a.out = dev<float>(kPrompt * qd);
    const auto work = [&](int rows, int64_t end) {   // products of a launch's scores and sums
        double keys = 0;
        for (int r = 0; r < rows; ++r) keys += static_cast<double>(window > 0 ? std::min<int64_t>(window, end - rows + r + 1) : end - rows + r + 1);
        return keys * n_head * hd * 2;
    };
    constexpr size_t kScratch = size_t{12} << 20;   // floats: the stage's
    float* scratch = dev<float>(kScratch);
    const auto rows_fp32 = [&](int rows, int64_t end) {
        const auto all = [&] {   // in the calls a stage makes of them
            for (int r = 0; r < rows;) {
                g4::Attend b = a;
                b.q += static_cast<size_t>(r) * qd, b.pos0 = end - rows + r, b.out += static_cast<size_t>(r) * qd;
                const int n = g4::attend_rows_at_once(b, rows - r, kScratch);
                g4::attend(b, n, scratch, nullptr);
                r += n;
            }
        };
        line(name, rows, end, "FP32", us_of(all), work(rows, end));
    };
    if (g_prompts)
        for (const int64_t end : kDepths) rows_fp32(kPrompt, end);
    for (const int64_t end : kWritten)
        for (const int rows : written) rows_fp32(rows, end);
    gqa::Cores c;
    c.q = a.q, c.k_weight = a.k_norm, c.rope = a.rope, c.kv = a.kv, c.out = a.out;
    c.sh.n_head = n_head, c.sh.n_kv = n_kv, c.sh.hd = hd, c.sh.rot = rot, c.sh.window = window;
    const char* why = nullptr;
    if (!gqa::cores_can(c, why)) return (void) std::printf("%s: %s\n", name, why);
    if (g_prompts)
        for (const int64_t end : kDepths) c.pos0 = end - kPrompt, line(name, kPrompt, end, "cores", us_of([&] { gqa::attend_on_cores(c, kPrompt, false, nullptr); }), work(kPrompt, end));
    if (g_prompts)
        for (const int64_t end : kDepths) c.pos0 = end - kPrompt, line(name, kPrompt, end, "cores, two terms", us_of([&] { gqa::attend_on_cores(c, kPrompt, true, nullptr); }), work(kPrompt, end));
    float* parts = dev<float>(gqa::cores_scratch_floats(c, 16));
    for (const int64_t end : kWritten)
        for (const int rows : written)
            c.pos0 = end - rows, line(name, rows, end, "cores, keys in parts", us_of([&] { gqa::attend_few_on_cores(c, rows, parts, nullptr); }), work(rows, end));
}

void museglimmer(const char* name, int window, std::initializer_list<int> written) {
    constexpr int n_head = 32, n_kv = 2, hd = gqa::kDim;
    gqa::Shape sh;
    sh.n_head = n_head, sh.n_kv = n_kv, sh.hd = hd, sh.rot = window > 0 ? hd / 2 : 0, sh.window = window;
    const int64_t positions = kMost, cap = window > 0 ? (window + kPrompt + gqa::kKeys - 1) / gqa::kKeys * gqa::kKeys : positions;
    const size_t qd = static_cast<size_t>(n_head) * hd;
    gqa::Attend a;
    a.sh = sh, a.kv.cap = cap, a.kv.k = cells(static_cast<size_t>(cap) * n_kv * hd), a.kv.v = cells(static_cast<size_t>(cap) * n_kv * hd + 1);
    a.q = dev(normal(kPrompt * qd, 4.0f / std::sqrt(static_cast<float>(hd))));
    a.gate = dev(normal(kPrompt * qd, 1.0f));
    a.out = dev<float>(kPrompt * qd);
    const auto work = [&](int rows, int64_t end) {
        double keys = 0;
        for (int r = 0; r < rows; ++r) keys += static_cast<double>(window > 0 ? std::min<int64_t>(window, end - rows + r + 1) : end - rows + r + 1);
        return keys * n_head * hd * 2;
    };
    void* scratch = dev<uint8_t>(gqa::attend_scratch_bytes(16, positions, n_kv));
    for (const int64_t end : kDepths) {
        a.pos0 = end - kPrompt;
        if (g_prompts && muse::attend_cores()) line(name, kPrompt, end, "base tensor-core chunk", us_of([&] { muse::attend_chunk(a, kPrompt, nullptr); }), work(kPrompt, end));
    }
    for (const int64_t end : kWritten)
        for (const int rows : written) {
            a.pos0 = end - rows;
            line(name, rows, end, "base FP32 rows", us_of([&] { gqa::attend_rows(a, rows, scratch, nullptr); }), work(rows, end));
        }
    gqa::Cores c;
    c.q = a.q, c.gate = a.gate, c.sh = sh, c.kv = a.kv, c.out = a.out;
    const char* why = nullptr;
    if (!gqa::cores_can(c, why)) return (void) std::printf("%s: %s\n", name, why);
    float* parts = dev<float>(gqa::cores_scratch_floats(c, 16));
    for (const int64_t end : kWritten)
        for (const int rows : written)
            c.pos0 = end - rows, line(name, rows, end, "cores, keys in parts", us_of([&] { gqa::attend_few_on_cores(c, rows, parts, nullptr); }), work(rows, end));
}

}  // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return std::printf("no card\n"), 77;
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, 0));
    std::printf("%s (sm_%d%d), %d multiprocessors\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    const basalt::oldgpu::CoreSums cores = basalt::oldgpu::core_sum_rates(nullptr, basalt::oldgpu::kClockWait);
    std::printf("the cores alone: %.1f T products/s with FP32 sums, %.1f with FP16 sums\n", cores.wide * 1e-12, cores.half * 1e-12);
    const std::string only = argc > 1 ? argv[1] : "";
    g_prompts = !(argc > 2 && std::string(argv[2]) == "written");
    if (only.empty() || only == "gemma") {
        gemma("gemma full", 16, 2, 512, 64, 0, true, {1, 2, 4, 8});
        gemma("gemma window", 16, 8, 256, 128, 1024, false, {1, 2, 4, 8});
    }
    if (only.empty() || only == "muse") {
        museglimmer("muse global", 0, {1, 2, 4, 8, 16});
        museglimmer("muse window", 2048, {1, 2, 4, 8, 16});
    }
    return 0;
}
