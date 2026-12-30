// tests/oldgpu/hyper_parity.cpp - hyper-connections (src/oldgpu/hyper.hpp). On the host: the coefficients against the
// formulas in double precision, the Sinkhorn mix's columns summing to 1, collapse and expand against plain loops, a row's
// bits independent of the rows beside it. Then on every visible card: each kernel against the host functions, bit for
// bit, both forms, widths 128 to 5,120, 1 to 300 rows. Exit 77 without a card when the host part passed.
// `time`: a few rows in one block each and spread over the card.
#include "oldgpu/hyper.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace basalt::oldgpu;
namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) { ++failures; std::printf("FAIL %s\n", what.c_str()); }
}
void cu(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("CUDA error in %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

struct Case {
    hyper::Shape s;
    int rows = 0;
    std::vector<float> x, fn, scale, base, f;
};
Case make(int n, int rows, int sinkhorn, int mixes, unsigned seed) {
    Case c;
    c.s.n = n, c.s.sinkhorn = sinkhorn, c.s.mixes = mixes, c.rows = rows;
    if (sinkhorn == 0) c.s.rms_eps = 1e-5f;
    std::mt19937 rng(seed);
    std::normal_distribution<float> bell(0.0f, 1.0f);
    const size_t flat = static_cast<size_t>(hyper::kStreams) * n;
    c.x.resize(rows * flat), c.fn.resize(mixes * flat), c.f.resize(static_cast<size_t>(rows) * n);
    for (float& v : c.x) v = 3.0f * bell(rng);
    for (float& v : c.fn) v = 0.05f * bell(rng);
    for (float& v : c.f) v = bell(rng);
    c.scale = {0.7f, 1.3f, 2.1f};
    for (int i = 0; i < mixes; ++i) c.base.push_back(0.5f * bell(rng));
    return c;
}

double sigmoid(double v) { return 1.0 / (1.0 + std::exp(-v)); }

/// The coefficients of row r in double precision.
std::vector<double> reference(const Case& c, int r) {
    const int flat = hyper::kStreams * c.s.n;
    const float* x = c.x.data() + static_cast<size_t>(r) * flat;
    double ss = 0.0;
    for (int i = 0; i < flat; ++i) ss += static_cast<double>(x[i]) * x[i];
    const double rs = 1.0 / std::sqrt(ss / flat + c.s.rms_eps);
    std::vector<double> m(static_cast<size_t>(c.s.mixes)), out(24, 0.0);
    for (int k = 0; k < c.s.mixes; ++k) {
        double d = 0.0;
        for (int i = 0; i < flat; ++i) d += static_cast<double>(x[i]) * c.fn[static_cast<size_t>(k) * flat + i];
        m[static_cast<size_t>(k)] = d * rs;
    }
    for (int i = 0; i < 4; ++i) out[i] = sigmoid(m[i] * c.scale[0] + c.base[i]) + c.s.eps;
    if (c.s.mixes == 4) return out;
    if (c.s.sinkhorn == 0) {
        for (int i = 4; i < 8; ++i) out[i] = c.s.magnitude * sigmoid(m[i] * c.scale[1] + c.base[i]) + c.s.eps;
        for (int e = 0; e < 16; ++e) out[8 + e] = e / 4 == e % 4 ? 1.0 : 0.0;
        return out;
    }
    for (int i = 4; i < 8; ++i) out[i] = 2.0 * sigmoid(m[i] * c.scale[1] + c.base[i]);
    double v[16];
    for (int e = 0; e < 16; ++e) v[e] = m[8 + e] * c.scale[2] + c.base[8 + e];
    for (int s = 0; s < 4; ++s) {
        double top = v[4 * s], sum = 0.0;
        for (int d = 1; d < 4; ++d) top = std::fmax(top, v[4 * s + d]);
        for (int d = 0; d < 4; ++d) v[4 * s + d] = std::exp(v[4 * s + d] - top), sum += v[4 * s + d];
        for (int d = 0; d < 4; ++d) v[4 * s + d] = v[4 * s + d] / sum + c.s.eps;
    }
    for (int it = 0; it < c.s.sinkhorn; ++it) {
        if (it > 0)
            for (int s = 0; s < 4; ++s) {
                const double sum = v[4 * s] + v[4 * s + 1] + v[4 * s + 2] + v[4 * s + 3] + c.s.eps;
                for (int d = 0; d < 4; ++d) v[4 * s + d] /= sum;
            }
        for (int d = 0; d < 4; ++d) {
            const double sum = v[d] + v[4 + d] + v[8 + d] + v[12 + d] + c.s.eps;
            for (int s = 0; s < 4; ++s) v[4 * s + d] /= sum;
        }
    }
    for (int e = 0; e < 16; ++e) out[8 + e] = v[e];
    return out;
}

void host_checks() {
    for (const auto& [sinkhorn, mixes] : {std::pair{20, 24}, std::pair{0, 8}, std::pair{0, 4}}) {
        const std::string form = sinkhorn ? "Sinkhorn form: " : mixes == 8 ? "identity form: " : "identity head: ";
        const Case c = make(512, 9, sinkhorn, mixes, 7u + static_cast<unsigned>(mixes));
        const int stride = hyper::coef_stride(c.s);
        std::vector<float> coef(static_cast<size_t>(c.rows) * stride);
        hyper::mixes_host(c.s, c.x.data(), c.fn.data(), c.scale.data(), c.base.data(), c.rows, coef.data());
        double worst = 0.0;
        for (int r = 0; r < c.rows; ++r) {
            const std::vector<double> want = reference(c, r);
            for (int i = 0; i < stride; ++i) worst = std::fmax(worst, std::fabs(coef[static_cast<size_t>(r) * stride + i] - want[static_cast<size_t>(i)]));
        }
        check(worst < 2e-5, form + "coefficients within 2e-5 of the formulas, worst " + std::to_string(worst));
        if (sinkhorn) {
            // the last step normalises the columns, so those sum to 1; the rows only as far as 20 rounds bring these random
            // mixes (0.039 off at worst on the first run), which is told, not checked
            double cols = 0.0, rows_off = 0.0;
            for (int r = 0; r < c.rows; ++r) {
                const float* v = coef.data() + static_cast<size_t>(r) * stride + 8;
                for (int d = 0; d < 4; ++d) cols = std::fmax(cols, std::fabs(v[d] + v[4 + d] + v[8 + d] + v[12 + d] - 1.0));
                for (int s = 0; s < 4; ++s) rows_off = std::fmax(rows_off, std::fabs(v[4 * s] + v[4 * s + 1] + v[4 * s + 2] + v[4 * s + 3] - 1.0));
            }
            check(cols < 1e-5, form + "the mix's columns sum to 1 within 1e-5, worst " + std::to_string(cols));
            std::printf("Sinkhorn form: the mix's rows sum to 1 within %.4f\n", rows_off);
        }
        // a row alone has the bits it has among others
        std::vector<float> alone(static_cast<size_t>(stride));
        const size_t flat = static_cast<size_t>(hyper::kStreams) * c.s.n;
        hyper::mixes_host(c.s, c.x.data() + 5 * flat, c.fn.data(), c.scale.data(), c.base.data(), 1, alone.data());
        check(std::memcmp(alone.data(), coef.data() + 5 * static_cast<size_t>(stride), static_cast<size_t>(stride) * 4) == 0, form + "a row's bits are its own");
        if (mixes == 4) continue;
        std::vector<float> in(static_cast<size_t>(c.rows) * c.s.n), out(c.x.size()), same = c.x;
        hyper::collapse_host(c.x.data(), coef.data(), stride, c.rows, c.s.n, in.data());
        hyper::expand_host(c.f.data(), c.x.data(), coef.data(), c.rows, c.s.n, out.data());
        hyper::expand_host(c.f.data(), same.data(), coef.data(), c.rows, c.s.n, same.data());
        check(out == same, form + "expand in place");
        double wc = 0.0, we = 0.0;
        for (int r = 0; r < c.rows; ++r) {
            const float* k = coef.data() + static_cast<size_t>(r) * stride;
            for (int i = 0; i < c.s.n; ++i) {
                double a = 0.0;
                for (int s = 0; s < 4; ++s) a += static_cast<double>(k[s]) * c.x[r * flat + static_cast<size_t>(s) * c.s.n + i];
                wc = std::fmax(wc, std::fabs(a - in[static_cast<size_t>(r) * c.s.n + i]));
                for (int d = 0; d < 4; ++d) {
                    double b = static_cast<double>(k[4 + d]) * c.f[static_cast<size_t>(r) * c.s.n + i];
                    for (int s = 0; s < 4; ++s) b += static_cast<double>(k[8 + 4 * s + d]) * c.x[r * flat + static_cast<size_t>(s) * c.s.n + i];
                    we = std::fmax(we, std::fabs(b - out[r * flat + static_cast<size_t>(d) * c.s.n + i]));
                }
            }
        }
        check(wc < 1e-4 && we < 1e-4, form + "collapse and expand against plain sums");
        if (!sinkhorn) {
            bool keeps = true;   // a stream keeps its own residual: out[d] = x[d] + post[d] f
            for (size_t i = 0; i < static_cast<size_t>(c.s.n) && keeps; ++i)
                for (int d = 0; d < 4; ++d)
                    keeps = keeps && std::fabs(out[static_cast<size_t>(d) * c.s.n + i] - (c.x[static_cast<size_t>(d) * c.s.n + i] + coef[4 + d] * c.f[i])) < 1e-5f;
            check(keeps, form + "each stream keeps its own residual");
        }
    }
}

template <class T>
T* up(const std::vector<T>& v) {
    T* d = nullptr;
    cu(cudaMalloc(reinterpret_cast<void**>(&d), v.size() * sizeof(T)), "cudaMalloc");
    cu(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
std::vector<float> down(const float* d, size_t n, cudaStream_t s) {
    std::vector<float> v(n);
    cu(cudaMemcpyAsync(v.data(), d, n * 4, cudaMemcpyDeviceToHost, s), "download");
    cu(cudaStreamSynchronize(s), "sync");
    return v;
}
bool same(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0; }

void card_parity(int device) {
    cudaStream_t st = nullptr;
    cu(cudaStreamCreate(&st), "stream");
    unsigned seed = 100;
    for (const int n : {128, 2048, 3072, 4096, 5120})
        for (const int rows : {1, 8, 65, 300})
            for (const auto& [sinkhorn, mixes] : {std::pair{20, 24}, std::pair{3, 24}, std::pair{0, 8}, std::pair{0, 4}}) {
                const Case c = make(n, rows, sinkhorn, mixes, ++seed);
                const int stride = hyper::coef_stride(c.s);
                const std::string what = "card " + std::to_string(device) + ": width " + std::to_string(n) + ", " + std::to_string(rows) + " rows, " + std::to_string(mixes) +
                                         " mixes, " + std::to_string(sinkhorn) + " rounds: ";
                std::vector<float> coef(static_cast<size_t>(rows) * stride), in(static_cast<size_t>(rows) * n), out(c.x.size());
                hyper::mixes_host(c.s, c.x.data(), c.fn.data(), c.scale.data(), c.base.data(), rows, coef.data());
                float *dx = up(c.x), *dfn = up(c.fn), *dsc = up(c.scale), *db = up(c.base), *df = up(c.f), *dcoef = up(coef), *din = up(in), *dout = up(out), *dsp = up(out);
                hyper::mixes(c.s, dx, dfn, dsc, db, rows, dcoef, st);
                check(same(down(dcoef, coef.size(), st), coef), what + "mixes");
                if (rows <= hyper::kFewRows) {   // spread over the card
                    float* few = up(std::vector<float>(hyper::kFewFloats + 1, -7.0f));
                    cu(cudaMemsetAsync(dcoef, 0, coef.size() * 4, st), "clearing");
                    hyper::mixes(c.s, dx, dfn, dsc, db, rows, dcoef, st, few);
                    check(same(down(dcoef, coef.size(), st), coef), what + "mixes of a few rows, spread");
                    check(down(few, hyper::kFewFloats + 1, st).back() == -7.0f, what + "nothing written behind the scratch");
                    cudaFree(few);
                }
                hyper::spread(df, rows, n, dsp, st);
                const std::vector<float> sp = down(dsp, out.size(), st);
                bool copies = true;
                for (int r = 0; r < rows && copies; ++r)
                    for (int s = 0; s < 4; ++s) copies = copies && std::memcmp(sp.data() + (static_cast<size_t>(r) * 4 + s) * n, c.f.data() + static_cast<size_t>(r) * n, static_cast<size_t>(n) * 4) == 0;
                check(copies, what + "spread");
                if (mixes != 4) {
                    hyper::collapse_host(c.x.data(), coef.data(), stride, rows, n, in.data());
                    hyper::expand_host(c.f.data(), c.x.data(), coef.data(), rows, n, out.data());
                    hyper::collapse(dx, dcoef, stride, rows, n, din, st);
                    hyper::expand(df, dx, dcoef, rows, n, dout, st);
                    check(same(down(din, in.size(), st), in), what + "collapse");
                    check(same(down(dout, out.size(), st), out), what + "expand");
                    hyper::expand(df, dx, dcoef, rows, n, dx, st);
                    check(same(down(dx, out.size(), st), out), what + "expand in place");
                }
                for (float* p : {dx, dfn, dsc, db, df, dcoef, din, dout, dsp}) cudaFree(p);
            }
    cudaStreamDestroy(st);
}

/// A written token's coefficients: a block a row, and spread over the card.
void times() {
    for (const int rows : {1, 4, 8}) {
        const Case c = make(3072, rows, 0, 8, 1);
        float *dx = up(c.x), *dfn = up(c.fn), *dsc = up(c.scale), *db = up(c.base), *dcoef = up(std::vector<float>(static_cast<size_t>(rows) * hyper::kCoef)),
              *few = up(std::vector<float>(hyper::kFewFloats));
        double us[2] = {1e9, 1e9};
        for (int round = 0; round < 12; ++round) {
            cu(cudaDeviceSynchronize(), "sync");
            const auto from = std::chrono::steady_clock::now();
            for (int i = 0; i < 100; ++i) hyper::mixes(c.s, dx, dfn, dsc, db, rows, dcoef, nullptr, round % 2 ? few : nullptr);
            cu(cudaDeviceSynchronize(), "sync");
            if (round > 1) us[round % 2] = std::min(us[round % 2], std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - from).count() / 100);
        }
        std::printf("time mixes of width 3072, %d rows: former %8.1f us, now %8.1f us\n", rows, us[0], us[1]);
        for (float* p : {dx, dfn, dsc, db, dcoef, few}) cudaFree(p);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const bool timed = argc > 1 && std::string(argv[1]) == "time";
    if (!timed) host_checks();
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) {
        std::printf("hyper_parity: no card; the host checks %s\n", failures == 0 ? "passed" : "FAILED");
        return failures == 0 ? 77 : 1;
    }
    for (int c = 0; c < cards; ++c) {
        cu(cudaSetDevice(c), "cudaSetDevice");
        cudaDeviceProp prop;
        cu(cudaGetDeviceProperties(&prop, c), "properties");
        std::printf("card %d: %s\n", c, prop.name);
        if (timed) times();
        else card_parity(c);
    }
    std::printf("hyper_parity: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
