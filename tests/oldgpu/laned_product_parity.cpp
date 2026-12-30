// tests/oldgpu/laned_product_parity.cpp - products with matrices in lanes (src/oldgpu/laned_product.hpp). On the host: the
// layout gives back every weight, FP32 values that are BF16 are told from others, and the sums agree with plain ones in
// double precision. Then on every visible card, bit for bit: the kernels against the host's sums and against the kernels
// they took the place of (laned_before.hpp), in Hy4's shapes, 1 to 1,030 rows, inputs and outputs with strides; nothing
// written beside the outputs; a row alone has its bits; BF16 and FP32 lanes of the same values agree. Exit 77 without a
// card when the host part passed. `time`: the kernels' times beside the former ones', on an idle card.
#include "laned_before.hpp"
#include "oldgpu/laned_product.hpp"
#include "parity_card.hpp"

using namespace basalt::oldgpu;
using namespace parity;
namespace {

constexpr int kF32 = 0, kBf16 = 30;

struct Shape {
    int heads, n_out, n_in;
    float scale;
};
std::string name_of(const Shape& s, int type) {
    return std::string(type == kBf16 ? "BF16" : "FP32") + " " + std::to_string(s.heads) + " x " + std::to_string(s.n_in) + " -> " + std::to_string(s.n_out);
}
size_t values(const Shape& s) { return static_cast<size_t>(s.heads) * static_cast<size_t>(s.n_out) * static_cast<size_t>(s.n_in); }

/// Weights that are BF16 values.
std::vector<float> weights(const Shape& s, std::mt19937& rng) {
    std::vector<float> w = bell(values(s), 0.05f, rng);
    for (float& v : w) {
        uint32_t u;
        std::memcpy(&u, &v, 4);
        u &= 0xffff0000u;
        std::memcpy(&v, &u, 4);
    }
    return w;
}
std::vector<uint8_t> bf16(const std::vector<float>& w) {
    std::vector<uint8_t> b(w.size() * 2);
    for (size_t i = 0; i < w.size(); ++i) std::memcpy(b.data() + 2 * i, reinterpret_cast<const uint8_t*>(&w[i]) + 2, 2);
    return b;
}
std::vector<uint8_t> lanes(int from, const void* w, const Shape& s, int type) {
    std::vector<uint8_t> to(laned_bytes(type, s.heads, s.n_out, s.n_in), 0xff);
    lay_lanes(from, static_cast<const uint8_t*>(w), {type, nullptr, s.heads, s.n_out, s.n_in}, to.data());
    return to;
}

void host_part() {
    std::mt19937 rng(5);
    check(laned_bytes(kBf16, 1, 512, 3072) == 3145728 && laned_bytes(kF32, 1, 16, 3072) == 393216 && laned_bytes(kBf16, 64, 512, 192) == 12582912, "the lanes' bytes: outputs in whole 32s");
    check(laned_bytes(8, 1, 512, 3072) == 0 && laned_bytes(kF32, 1, 512, 96) == 0 && laned_bytes(kF32, 0, 512, 64) == 0, "other types and shapes are refused");
    std::vector<float> some = weights({1, 40, 3200, 1.0f}, rng);
    check(exact_bf16(some.data(), some.size()) && exact_bf16(some.data(), 0), "BF16 values are told");
    for (const size_t at : {size_t{0}, size_t{65535}, size_t{65536}, some.size() - 1}) {
        const float keep = some[at];
        some[at] = 1.00001f;
        check(!exact_bf16(some.data(), some.size()), "one other value is told, at " + std::to_string(at));
        some[at] = keep;
    }
    for (const Shape& s : {Shape{1, 16, 64, 0.5f}, Shape{3, 40, 192, 1.0f}, Shape{2, 32, 128, 1.0f}}) {
        const std::vector<float> w = weights(s, rng), x = bell(static_cast<size_t>(2 * s.heads * s.n_in), 1.0f, rng);
        const std::vector<uint8_t> b = bf16(w);
        std::vector<std::vector<float>> all;
        for (const auto& [from, type] : {std::pair{kF32, kF32}, {kF32, kBf16}, {kBf16, kBf16}, {kBf16, kF32}}) {
            const std::vector<uint8_t> l = lanes(from, from == kF32 ? static_cast<const void*>(w.data()) : b.data(), s, type);
            std::vector<float> y(static_cast<size_t>(2 * s.heads * s.n_out));
            laned_product_host({type, l.data(), s.heads, s.n_out, s.n_in}, s.scale, x.data(), s.n_in, s.heads * s.n_in, y.data(), s.n_out, s.heads * s.n_out, 2);
            all.push_back(y);
        }
        for (const std::vector<float>& y : all) check(std::memcmp(y.data(), all[0].data(), y.size() * 4) == 0, name_of(s, kF32) + ": every way into the lanes gives the same sums");
        double far = 0.0;
        for (int r = 0; r < 2; ++r)
            for (int h = 0; h < s.heads; ++h)
                for (int o = 0; o < s.n_out; ++o) {
                    double acc = 0.0;
                    for (int c = 0; c < s.n_in; ++c) acc += static_cast<double>(w[static_cast<size_t>((h * s.n_out + o) * s.n_in + c)]) * x[static_cast<size_t>((r * s.heads + h) * s.n_in + c)];
                    far = std::max(far, std::abs(acc * s.scale - all[0][static_cast<size_t>((r * s.heads + h) * s.n_out + o)]));
                }
        check(far < 1e-5, name_of(s, kF32) + ": against sums in double precision, " + std::to_string(far));
    }
}

/// A former kernel's product with the same values.
void former(const Shape& s, const float* w32, const uint8_t* w16, const float* x, int64_t x_head, int64_t x_row, float* y, int64_t y_head, int64_t y_row, int rows) {
    if (s.heads == 1) before::f32_rows(w32, s.n_out, s.n_in, s.scale, x, x_row, rows, y, y_row, nullptr);
    else before::bf16_heads(w16, s.heads, s.n_out, s.n_in, x, x_head, x_row, y, y_head, y_row, rows, nullptr);
    cu(cudaGetLastError(), "a former kernel");
}

void run(const Shape& s, int rows, std::mt19937& rng) {
    const std::vector<float> w = weights(s, rng);
    const std::vector<uint8_t> b = bf16(w);
    const int64_t x_head = s.n_in + 64, x_row = s.heads * x_head + 4, y_head = s.n_out + 5, y_row = s.heads * y_head + 3;   // other values lie between
    const std::vector<float> x = bell(static_cast<size_t>(rows * x_row), 1.0f, rng), mark(static_cast<size_t>(rows * y_row), -7.0f);
    Dev<float> d_x(x), d_y(mark), d_w32(w);
    Dev<uint8_t> d_w16(b);
    std::vector<float> want = mark;
    for (const int type : {kBf16, kF32}) {
        const std::string name = name_of(s, type) + ", " + std::to_string(rows) + " rows";
        const std::vector<uint8_t> l = lanes(kF32, w.data(), s, type);
        Dev<uint8_t> d_l(l);
        const LanedMatrix m{type, d_l.p, s.heads, s.n_out, s.n_in};
        if (type == kBf16) laned_product_host({type, l.data(), s.heads, s.n_out, s.n_in}, s.scale, x.data(), x_head, x_row, want.data(), y_head, y_row, rows);
        d_y.put(mark);
        laned_product(m, s.scale, d_x.p, x_head, x_row, d_y.p, y_head, y_row, rows, nullptr);
        cu(cudaDeviceSynchronize(), "laned_product");
        const std::vector<float> y = d_y.get();
        check(std::memcmp(y.data(), want.data(), y.size() * 4) == 0, name + ": the host's bits, and nothing written beside the outputs");
        int differ = 0;
        for (int r = 0; r < rows; r += std::max(1, rows / 4)) {
            d_y.put(mark);
            laned_product(m, s.scale, d_x.p + r * x_row, x_head, x_row, d_y.p, y_head, y_row, 1, nullptr);
            const std::vector<float> one = d_y.get();
            differ += std::memcmp(one.data(), y.data() + r * y_row, static_cast<size_t>(y_row) * 4) != 0;
        }
        check(differ == 0, name + ": a row alone has the bits it has among others");
    }
    d_y.put(mark);
    former(s, d_w32.p, d_w16.p, d_x.p, x_head, x_row, d_y.p, y_head, y_row, rows);
    cu(cudaDeviceSynchronize(), "a former kernel");
    check(std::memcmp(d_y.get().data(), want.data(), want.size() * 4) == 0, name_of(s, kBf16) + ", " + std::to_string(rows) + " rows: the former kernel's bits");
}

constexpr float kIndexScale = 0.0220970869f;   // 1 / sqrt(128 x 16)

void times() {
    std::mt19937 rng(9);
    for (const Shape& s : {Shape{1, 512, 3072, 1.0f}, Shape{1, 16, 3072, kIndexScale}, Shape{64, 512, 192, 1.0f}, Shape{64, 256, 512, 1.0f}, Shape{32, 512, 192, 1.0f}, Shape{32, 256, 512, 1.0f}}) {
        const std::vector<float> w = weights(s, rng);
        Dev<float> d_w32(w), d_x(bell(static_cast<size_t>(128 * s.heads * s.n_in), 1.0f, rng)), d_y(static_cast<size_t>(128 * s.heads * s.n_out));
        Dev<uint8_t> d_w16(bf16(w)), d_l(lanes(kF32, w.data(), s, kBf16));
        const LanedMatrix m{kBf16, d_l.p, s.heads, s.n_out, s.n_in};
        const int64_t xr = static_cast<int64_t>(s.heads) * s.n_in, yr = static_cast<int64_t>(s.heads) * s.n_out;
        for (const int rows : {1, 2, 8, 128}) {
            const double old = us_of([&] { former(s, d_w32.p, d_w16.p, d_x.p, s.n_in, xr, d_y.p, s.n_out, yr, rows); });
            const double now = us_of([&] { laned_product(m, s.scale, d_x.p, s.n_in, xr, d_y.p, s.n_out, yr, rows, nullptr); });
            std::printf("time %-26s %4d rows: former %8.1f us, lanes %8.1f us\n", name_of(s, kBf16).c_str(), rows, old, now);
        }
        if (s.heads > 1 || s.n_out < 512) continue;
        Dev<float> d_x4(bell(static_cast<size_t>(4096 * xr), 1.0f, rng)), d_y4(static_cast<size_t>(4096 * yr));   // the router over a prompt's chunk
        std::printf("time %-26s 4096 rows: lanes %8.1f us\n", name_of(s, kBf16).c_str(), us_of([&] { laned_product(m, s.scale, d_x4.p, s.n_in, xr, d_y4.p, s.n_out, yr, 4096, nullptr); }));
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "time") return on_cards(times);
    host_part();
    std::printf("host part: %s\n", failures ? "FAILED" : "passed");
    return on_cards([] {
        std::mt19937 rng(1);
        for (const int rows : {1, 2, 3, 7, 8, 9, 70, 128}) {
            run({1, 512, 3072, 1.0f}, rows, rng);        // the router
            run({1, 16, 3072, kIndexScale}, rows, rng);   // the indexer's head weights
            run({3, 40, 64, 1.0f}, rows, rng);
        }
        run({1, 512, 3072, 1.0f}, 1030, rng);             // the router over a prompt's chunk, its last block not full
        for (const int rows : {1, 2, 9, 33, 128}) {
            run({64, 512, 192, 1.0f}, rows, rng);         // a head's plain query values into the latent
            run({64, 256, 512, 1.0f}, rows, rng);         // a head's latent sum into its values
            run({32, 512, 192, 1.0f}, rows, rng);
            run({32, 256, 512, 1.0f}, rows, rng);
        }
    });
}
