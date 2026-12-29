// tests/oldgpu/nvfp4_few_bench.cu - NVFP4 weights with a few rows of activations, the ways there are: row_product (FP32
// activations, what the 27B's draft windows run today), and the 8-bit activations of q8_rows.hpp read by q8_fp4.cuh, by
// chains and by q8_few_kernel (RTX 30 on).  On the shapes of Qwen3.8-27B.  The two 8-bit ways must give the same bits, and
// they must lie near the FP32 product.  Not a test.
//
//     oldgpu_nvfp4_few_bench [quick] [SHAPE [FROM TO]]     `quick` times nothing twice (a check of the values); SHAPE 0 to 6: that
//                                                          shape alone, with windows of FROM to TO rows (a card's short ticket)
#include "oldgpu/q8_fp4.cuh"
#include "oldgpu/row_product.hpp"

#include "random_blocks.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {
using namespace oldgpu_test;
using basalt::oldgpu::Q8Codes;
namespace row = basalt::oldgpu::row;
constexpr QuantFormat kType = QuantFormat::NVFP4;

void ck(cudaError_t e) {
    if (e != cudaSuccess) std::printf("%s\n", cudaGetErrorString(e)), std::exit(1);
}

struct Call {
    const uint8_t* w;
    int n_out, n_in;
    const float* x;
    Q8Codes codes;
    float* out;
    int rows;
};

void by_floats(const Call& c) {
    std::string err;
    if (!basalt::oldgpu::row_product(nullptr, kType, c.w, c.n_out, c.n_in, c.x, c.out, c.n_out, c.rows, err)) std::printf("%s\n", err.c_str()), std::exit(1);
}
bool rtx30 = false;   // the card under test: the chains' read goes by it
template <int V>
void chain(const Call& c, int at, int n) {
    const Q8Codes x{c.codes.codes + static_cast<int64_t>(at) * c.n_in, c.codes.d + static_cast<int64_t>(at) * (c.n_in / row::kGroup), nullptr};
    row::q8_chain_launch<kType, V>(nullptr, rtx30, c.w, row_bytes(kType, c.n_in), c.n_out, c.n_in, x, nullptr, c.out + static_cast<int64_t>(at) * c.n_out, c.n_out, n);
}
void by_chains(const Call& c) {
    for (int at = 0; at < c.rows; at += 8) switch (std::min(8, c.rows - at)) {
            case 1: chain<1>(c, at, 1); break;
            case 2: chain<2>(c, at, 2); break;
            case 3: chain<3>(c, at, 3); break;
            case 4: chain<4>(c, at, 4); break;
            case 5: chain<5>(c, at, 5); break;
            case 6: chain<6>(c, at, 6); break;
            case 7: chain<7>(c, at, 7); break;
            default: chain<8>(c, at, 8); break;
        }
}
void by_few(const Call& c) {
    const dim3 blocks(static_cast<unsigned>((c.n_out + 15) / 16));
    if (c.rows > 8) row::q8_few_kernel<kType, 2, Q8Codes><<<blocks, 128>>>(c.w, row_bytes(kType, c.n_in), c.n_out, c.n_in, c.codes, nullptr, c.out, c.n_out, c.rows);
    else row::q8_few_kernel<kType, 1, Q8Codes><<<blocks, 128>>>(c.w, row_bytes(kType, c.n_in), c.n_out, c.n_in, c.codes, nullptr, c.out, c.n_out, c.rows);
}

int reps = 41;
/// Microseconds of the median of `reps` passes of f over the copies, a copy's share, after one pass that warms up.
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
    const int only = argc > 1 + quick ? std::atoi(argv[1 + quick]) : -1;
    const int from = argc > 3 + quick ? std::atoi(argv[2 + quick]) : 1, to = argc > 3 + quick ? std::atoi(argv[3 + quick]) : 16;
    cudaDeviceProp card;
    if (cudaGetDeviceProperties(&card, 0) != cudaSuccess) return std::printf("no CUDA device: skipped\n"), 77;
    const bool few = rtx30 = card.major >= 8;
    constexpr size_t kRoom = size_t{320} << 20;
    constexpr int kMostRows = 16, kMostIn = 17408, kMostOut = 17408;
    uint8_t* w = nullptr;
    float *x = nullptr, *y = nullptr;
    void* codes_room = nullptr;
    ck(cudaMalloc(&w, kRoom)), ck(cudaMalloc(&x, size_t{kMostRows} * kMostIn * 4)), ck(cudaMalloc(&y, size_t{kMostRows} * kMostOut * 4));
    ck(cudaMalloc(&codes_room, basalt::oldgpu::q8_codes_bytes(kMostRows, kMostIn)));
    std::vector<float> hx(size_t{kMostRows} * kMostIn);
    {
        std::mt19937 rng(3);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        for (float& v : hx) v = normal(rng);
        ck(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    }
    std::printf("%s, %d SMs. us are a matrix's, the median of %d passes over copies that miss the caches. floats: row_product; chains, few: 8-bit activations.\n",
                card.name, card.multiProcessorCount, reps);
    struct Shape {
        const char* name;
        int n_out, n_in;
    };
    const Shape shapes[] = {{"MLP gate, up", 17408, 5120}, {"MLP down", 5120, 17408}, {"attention q", 12288, 5120}, {"GDN qkv", 10240, 5120},
                            {"GDN gate", 6144, 5120},      {"attention o, GDN out", 5120, 6144}, {"attention k, v", 1024, 5120}};
    bool good = true;
    for (const Shape& s : shapes) {
        if (only >= 0 && &s != &shapes[only % 7]) continue;
        const int64_t rb = row_bytes(kType, s.n_in);
        const size_t bytes = static_cast<size_t>(s.n_out * rb), step = (bytes + 255) / 256 * 256;
        const int copies = static_cast<int>(std::min<size_t>(kRoom / step, 64));
        {
            std::vector<uint8_t> one = random_rows(kType, s.n_out, s.n_in, 7u);
            std::mt19937 rng(11);
            // scales a trained matrix has: near one another (the 8-bit way's whole factors hold a ratio up to 2^12)
            for (size_t b = 0; b + 36 <= bytes; b += 36)
                for (int i = 0; i < 4; ++i) one[b + static_cast<size_t>(i)] = static_cast<uint8_t>((6 + rng() % 3) * 8 + rng() % 8);
            ck(cudaMemcpy(w, one.data(), bytes, cudaMemcpyHostToDevice));
        }
        for (int c = 1; c < copies; ++c) ck(cudaMemcpy(w + c * step, w, bytes, cudaMemcpyDeviceToDevice));
        const Q8Codes codes = basalt::oldgpu::q8_codes_at(codes_room, kMostRows, s.n_in);
        ck(basalt::oldgpu::q8_codes(nullptr, x, kMostRows, s.n_in, codes));
        std::printf("== %s: %d rows of %d values, %.1f MB, %d copies; the codes of 1 row %.1f us, of 8 rows %.1f us\n", s.name, s.n_out, s.n_in, static_cast<double>(bytes) / 1e6, copies,
                    us_of(1, [&](int) { ck(basalt::oldgpu::q8_codes(nullptr, x, 1, s.n_in, codes)); }), us_of(1, [&](int) { ck(basalt::oldgpu::q8_codes(nullptr, x, 8, s.n_in, codes)); }));
        ck(basalt::oldgpu::q8_codes(nullptr, x, kMostRows, s.n_in, codes));
        const auto values = [&](int rows, void (*way)(const Call&)) {
            ck(cudaMemset(y, 0xff, size_t{kMostRows} * kMostOut * 4));
            way({w, s.n_out, s.n_in, x, codes, y, rows});
            std::vector<float> got(static_cast<size_t>(s.n_out) * static_cast<size_t>(rows));
            ck(cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost));
            return got;
        };
        for (const int rows : {1, 2, 3, 4, 5, 6, 7, 8, 12, 16}) {
            if (rows < from || rows > to) continue;
            const std::vector<float> f = values(rows, by_floats), c = values(rows, by_chains);
            double diff = 0.0, size = 0.0;
            for (size_t i = 0; i < f.size(); ++i) diff += (static_cast<double>(f[i]) - c[i]) * (static_cast<double>(f[i]) - c[i]), size += static_cast<double>(f[i]) * f[i];
            const double off = std::sqrt(diff / size);
            bool same = true;
            if (few) {
                const std::vector<float> t = values(rows, by_few);
                same = std::memcmp(t.data(), c.data(), t.size() * 4) == 0;
            }
            good = good && same && off < 0.02;
            std::string line;
            char text[160];
            for (int pass = 0; pass < (quick ? 1 : 2); ++pass) {   // twice, the second time in the other order
                double us[3] = {};
                void (*const ways[3])(const Call&) = {by_floats, by_chains, by_few};
                for (int k = 0; k < 3; ++k) {
                    const int i = pass == 0 ? k : 2 - k;
                    if (i == 2 && !few) continue;
                    us[i] = us_of(copies, [&](int copy) { ways[i]({w + copy * step, s.n_out, s.n_in, x, codes, y, rows}); });
                }
                std::snprintf(text, sizeof text, "   floats %7.1f  chains %7.1f  few %7.1f us", us[0], us[1], us[2]);
                line += text;
            }
            std::printf("  %2d rows:%s   8-bit against floats %.4f of the size; few and chains %s\n", rows, line.c_str(), off, !few ? "(no few here)" : same ? "same bits" : "OTHER BITS");
        }
    }
    std::printf(good ? "ALL VALUES GOOD\n" : "VALUES WRONG\n");
    return good ? 0 : 1;
}
