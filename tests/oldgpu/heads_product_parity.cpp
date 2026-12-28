// tests/oldgpu/heads_product_parity.cpp - products per head over a 3-D tensor (src/oldgpu/heads_product.hpp) against the
// host reference on every visible card: F32, BF16 and Q8_0 rows, Hy4's two shapes (192 -> 512 and 512 -> 256) and a small
// one, 1 to 70 rows, strided inputs and outputs, and a row's bits independent of the rows beside it. Exit 77 without a card.
#include "oldgpu/heads_product.hpp"
#include "parity_card.hpp"

using namespace basalt::oldgpu;
using namespace parity;
namespace {

std::vector<uint8_t> tensor(int type, int heads, int n_out, int n_in, std::mt19937& rng) {
    const size_t n = static_cast<size_t>(heads) * n_out * n_in;
    std::vector<uint8_t> w(heads_matrix_bytes(type, heads, n_out, n_in));
    if (type == 0) {
        const std::vector<float> v = bell(n, 0.05f, rng);
        std::memcpy(w.data(), v.data(), n * 4);
    } else if (type == 30) {
        const std::vector<float> v = bell(n, 0.05f, rng);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u;
            std::memcpy(&u, &v[i], 4);
            const uint16_t h = static_cast<uint16_t>(u >> 16);
            std::memcpy(w.data() + 2 * i, &h, 2);
        }
    } else {   // Q8_0: an FP16 step between 2^-10 and 2^-6, then 32 bytes
        std::uniform_int_distribution<int> byte(-127, 127), step(0, 1023), ex(5, 9);
        for (size_t b = 0; b < n / 32; ++b) {
            const uint16_t d = static_cast<uint16_t>((ex(rng) << 10) | step(rng));
            std::memcpy(w.data() + b * 34, &d, 2);
            for (int i = 0; i < 32; ++i) w[b * 34 + 2 + i] = static_cast<uint8_t>(static_cast<int8_t>(byte(rng)));
        }
    }
    return w;
}

void run(int type, int heads, int n_out, int n_in, int rows, unsigned seed) {
    const std::string name = "type " + std::to_string(type) + ", " + std::to_string(heads) + " x " + std::to_string(n_in) + " -> " + std::to_string(n_out) + ", " +
                             std::to_string(rows) + " rows";
    std::mt19937 rng(seed);
    const std::vector<uint8_t> w = tensor(type, heads, n_out, n_in, rng);
    const int64_t x_head = n_in + 64, x_row = heads * x_head + 3, y_head = n_out + 32, y_row = heads * y_head + 5;   // other values lie between
    const std::vector<float> x = bell(static_cast<size_t>(rows) * x_row, 1.0f, rng);
    Dev<uint8_t> d_w(w);
    Dev<float> d_x(x), d_y(static_cast<size_t>(rows) * y_row), d_one(static_cast<size_t>(y_row));
    HeadsMatrix m{type, d_w.p, heads, n_out, n_in};
    heads_product(m, d_x.p, x_head, x_row, d_y.p, y_head, y_row, rows, nullptr);
    cu(cudaDeviceSynchronize(), "heads_product");
    const std::vector<float> y = d_y.get();
    std::vector<double> want(y.size(), 0.0);
    HeadsMatrix hm = m;
    hm.w = w.data();
    heads_product_reference(hm, x.data(), x_head, x_row, want.data(), y_head, y_row, rows);
    double w_rel = 0.0;
    int touched = 0;
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < heads; ++h) {
            const size_t at = static_cast<size_t>(r) * y_row + static_cast<size_t>(h) * y_head;
            // against the size of a head's outputs: one near zero is the difference of sums as large as the others
            double ss = 0.0;
            for (int o = 0; o < n_out; ++o) ss += want[at + static_cast<size_t>(o)] * want[at + static_cast<size_t>(o)];
            w_rel = std::max(w_rel, worst(y.data() + at, want.data() + at, static_cast<size_t>(n_out), std::sqrt(ss / n_out) + 1e-6));
            for (int i = n_out; i < y_head; ++i) touched += y[at + i] != 0.0f;
        }
    check(w_rel < 2e-5, name + ": against the reference, worst error over the outputs' size " + std::to_string(w_rel * 1e6) + "e-6");
    check(touched == 0, name + ": nothing written between the heads' outputs");
    int differ = 0;
    for (int r = 0; r < rows; r += std::max(1, rows / 4)) {
        heads_product(m, d_x.p + static_cast<size_t>(r) * x_row, x_head, x_row, d_one.p, y_head, y_row, 1, nullptr);
        const std::vector<float> one = d_one.get();
        for (int h = 0; h < heads; ++h)
            differ += std::memcmp(one.data() + static_cast<size_t>(h) * y_head, y.data() + static_cast<size_t>(r) * y_row + static_cast<size_t>(h) * y_head, static_cast<size_t>(n_out) * 4) != 0;
    }
    check(differ == 0, name + ": a row alone has the bits it has among others");
}

}  // namespace

int main() {
    check(heads_matrix_bytes(8, 32, 512, 192) == 3342336 && heads_matrix_bytes(8, 32, 256, 512) == 4456448, "Q8_0 sizes are those of Hy4.1-flash's attn_k_b and attn_v_b");
    check(heads_matrix_bytes(12, 32, 512, 192) == 0 && heads_matrix_bytes(8, 32, 512, 100) == 0 && heads_matrix_bytes(8, 32, 512, 1024) == 0, "other types and widths are refused");
    return on_cards([] {
        unsigned seed = 1;
        for (const int type : {0, 30, 8}) {
            run(type, 32, 512, 192, 1, seed++);
            run(type, 64, 512, 192, 9, seed++);
            run(type, 32, 256, 512, 70, seed++);
            run(type, 8, 40, 64, 17, seed++);
        }
    });
}
