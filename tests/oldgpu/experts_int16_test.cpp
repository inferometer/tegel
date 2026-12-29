// tests/oldgpu/experts_int16_test.cpp - routed experts with inputs in 16 bits (row_experts_int16.hpp): the card has the bits of
// the CPU's rows and expert_math's activations for every type, whatever else is in the launch.
#include "backend/common/cpu_int16_rows.hpp"
#include "backend/common/expert_math.hpp"
#include "oldgpu/row_experts_int16.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "random_blocks.hpp"

namespace {

namespace og = basalt::oldgpu;
namespace mx = basalt::backend::mx;
namespace bc = basalt::backend::common;
namespace em = basalt::backend::expert_math;
using Q = basalt::backend::QuantFormat;

constexpr int kRows = 8, kExperts = 12;

void ck(cudaError_t e) {
    if (e == cudaSuccess) return;
    std::printf("CUDA: %s\n", cudaGetErrorString(e));
    std::exit(1);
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

/// n rows of x's codes and the products with a matrix, as the CPU's experts have them.
std::vector<float> host_rows(Q f, const uint8_t* w, int n_out, int n_in, const std::vector<float>& x) {
    struct alignas(64) Line { std::byte b[64]; };
    const size_t n = x.size() / static_cast<size_t>(n_in);
    std::vector<Line> store(static_cast<size_t>(bc::int16_row_bytes(n_in)) / 64 * n);
    std::vector<bc::Int16Row> codes(n);
    std::vector<float> y(n * static_cast<size_t>(n_out));
    std::vector<float*> to(n);
    for (size_t r = 0; r < n; ++r) {
        codes[r] = bc::int16_row_at(store.data() + store.size() / n * r, n_in);
        bc::int16_codes(x.data() + r * static_cast<size_t>(n_in), n_in, codes[r]);
        to[r] = y.data() + r * static_cast<size_t>(n_out);
    }
    bc::int16_rows(f, w, oldgpu_test::row_bytes(f, n_in), n_in, codes.data(), static_cast<int>(n), to.data(), n_out);
    return y;
}

struct Case {
    Q gate, up, down;
    int n_in, n_ff;
    bool gated;
    og::ExpertActivation act;
};

bool check(const Case& c) {
    const auto type = [](Q f) { return static_cast<int>(basalt::backend::quant_format_type(f)); };
    og::ExpertShape e;
    e.n_in = c.n_in, e.n_ff = c.n_ff, e.gated = c.gated;
    og::ExpertLayer l;
    const auto bytes = [](Q f, int rows, int cols) { return static_cast<size_t>(oldgpu_test::row_bytes(f, cols) * rows + 15) / 16 * 16; };
    l.gate_type = c.gated ? type(c.gate) : -1, l.up_type = type(c.up), l.down_type = type(c.down);
    l.up_at = c.gated ? bytes(c.gate, c.n_ff, c.n_in) : 0, l.down_at = l.up_at + bytes(c.up, c.n_ff, c.n_in), l.bytes = l.down_at + bytes(c.down, c.n_in, c.n_ff);
    const std::string name = std::string(basalt::backend::quant_format_name(c.gate)) + "+" + basalt::backend::quant_format_name(c.up) + "+" + basalt::backend::quant_format_name(c.down);
    if (!og::experts_int16_take(e, l)) return std::printf("%s %d x %d: not taken\n", name.c_str(), c.n_in, c.n_ff), false;
    std::vector<uint8_t> blobs(l.bytes * kExperts);
    const auto put = [&](Q f, int rows, int cols, size_t at, unsigned seed) {
        const auto w = oldgpu_test::random_rows(f, rows, cols, seed);
        std::memcpy(blobs.data() + at, w.data(), static_cast<size_t>(oldgpu_test::row_bytes(f, cols) * rows));
    };
    for (unsigned i = 0; i < kExperts; ++i) {
        if (c.gated) put(c.gate, c.n_ff, c.n_in, i * l.bytes, 3 * i + 1);
        put(c.up, c.n_ff, c.n_in, i * l.bytes + l.up_at, 3 * i + 2), put(c.down, c.n_in, c.n_ff, i * l.bytes + l.down_at, 3 * i + 3);
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    std::vector<float> x(static_cast<size_t>(kRows * c.n_in));
    for (auto& v : x) v = nd(rng);
    const Dev dw(blobs.size(), blobs.data()), dx(x.size() * 4, x.data());
    size_t wrong = 0;
    for (const mx::Runs runs : {mx::Runs{0, 0, 0, 1}, mx::Runs{0, 0, 0, 8}, mx::Runs{0, 1, 3, 5}, mx::Runs{0, 2, 0, 0}, mx::Runs{0, 6, 12, 24}}) {
        const int n = runs.items();
        std::vector<mx::Item> items;
        std::vector<int> expert;
        const auto run = [&](int len) {
            const int ex = static_cast<int>(rng() % kExperts), first = static_cast<int>(rng() % kRows);
            for (int j = 0; j < len; ++j) {
                const int dst = n - 1 - static_cast<int>(items.size());
                items.push_back({static_cast<const uint8_t*>(dw.p) + static_cast<size_t>(ex) * l.bytes, (first + j) % kRows, dst}), expert.push_back(ex);
            }
        };
        for (int i = 0; i < runs.n4; ++i) run(4);
        for (int i = 0; i < runs.n2; ++i) run(2);
        for (int i = 0; i < runs.n1; ++i) run(1);
        const size_t N = static_cast<size_t>(c.n_in), H = static_cast<size_t>(c.n_ff), S = static_cast<size_t>(n);
        void* pinned = nullptr;
        ck(cudaMallocHost(&pinned, S * sizeof(mx::Item)));
        std::copy_n(items.data(), n, static_cast<mx::Item*>(pinned));
        const Dev dh(S * H * 4), dy(S * N * 4), codes(og::experts_int16_bytes(e, kRows, n)), on_card(S * sizeof(mx::Item));
        std::string err;
        if (!og::row_experts_int16(nullptr, e, l, c.act, static_cast<const mx::Item*>(pinned), static_cast<mx::Item*>(on_card.p), runs, static_cast<const float*>(dx.p), kRows,
                                   static_cast<float*>(dh.p), static_cast<float*>(dy.p), codes.p, err))
            return std::printf("%s: %s\n", name.c_str(), err.c_str()), false;
        std::vector<float> y(S * N);
        ck(cudaMemcpy(y.data(), dy.p, y.size() * 4, cudaMemcpyDeviceToHost));
        ck(cudaFreeHost(pinned));
        for (size_t i = 0; i < S; ++i) {
            const uint8_t* b = blobs.data() + static_cast<size_t>(expert[i]) * l.bytes;
            const std::vector<float> in(x.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(items[i].row) * N), x.begin() + static_cast<ptrdiff_t>((static_cast<size_t>(items[i].row) + 1) * N));
            std::vector<float> h = host_rows(c.up, b + l.up_at, c.n_ff, c.n_in, in);
            if (c.gated) {
                const std::vector<float> g = host_rows(c.gate, b, c.n_ff, c.n_in, in);
                for (size_t j = 0; j < H; ++j) h[j] = c.act.gelu ? em::gelu_tanh(g[j]) * h[j] : em::silu(g[j]) * h[j];
            } else {
                for (float& v : h) v = c.act.up_softcap > 0.0f ? em::relu2_capped(v, c.act.up_softcap) : (v > 0.0f ? v * v : 0.0f);
            }
            const std::vector<float> want = host_rows(c.down, b + l.down_at, c.n_in, c.n_ff, h);
            for (size_t j = 0; j < N; ++j) wrong += std::memcmp(&want[j], &y[static_cast<size_t>(items[i].dst) * N + j], 4) != 0;
        }
    }
    std::printf("%-24s %d x %d%s: %zu wrong\n", name.c_str(), c.n_in, c.n_ff, c.gated ? "" : ", no gate", wrong);
    return wrong == 0;
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return 77;
    cudaDeviceProp card;
    ck(cudaGetDeviceProperties(&card, 0));
    std::printf("%s\n", card.name);
    if (card.major * 10 + card.minor < 61) return 77;   // no byte dot products
    using enum Q;
    const og::ExpertActivation silu{}, gelu{.gelu = true}, capped{.up_softcap = 6.0f};
    bool ok = true;
    for (const Q f : {IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0}) ok = check({f, f, f, 2048, 512, true, silu}) && ok;
    ok = check({IQ4_XS, IQ4_XS, Q4_K, 2048, 512, true, silu}) && ok;
    ok = check({IQ2_XXS, IQ3_XXS, IQ4_NL, 2816, 704, true, gelu}) && ok;     // Gemma 4's widths: the down rows are whole groups, not whole spans
    ok = check({IQ2_XXS, IQ2_XXS, Q8_0, 2816, 704, true, gelu}) && ok;
    ok = check({Q4_K, Q4_K, Q4_K, 2560, 1280, false, silu}) && ok;            // 40 groups a down row
    ok = check({Q3_K, Q3_K, IQ4_XS, 2048, 768, false, capped}) && ok;         // 24
    std::printf(ok ? "all passed\n" : "FAILED\n");
    return ok ? 0 : 1;
}
