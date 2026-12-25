// tests/oldgpu/mxfp4_columns_parity.cpp - an MXFP4 matrix by columns against its definition, in host memory and on every visible
// card, there and back, and the experts' products in both forms, a card's and the CPU's. `--bench`: the time of an upload's 16
// matrices.
#include "oldgpu/mxfp4_columns.hpp"
#include "oldgpu/row_experts.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using basalt::oldgpu::Mxfp4Shape;
namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) ++failures;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

std::vector<uint8_t> by_definition(const Mxfp4Shape& m, const uint8_t* rows) {
    std::vector<uint8_t> v(m.bytes());
    const int blocks = m.n_in / 32;
    for (int r = 0; r < m.n_out; ++r)
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* p = rows + (static_cast<size_t>(r) * blocks + b) * 17;
            v[static_cast<size_t>(b) * m.n_out + r] = p[0];
            for (int l = 0; l < 32; ++l) {
                const int code = p[1 + l % 16] >> (l < 16 ? 0 : 4) & 15;
                const size_t column = static_cast<size_t>(blocks) * m.n_out + (static_cast<size_t>(l) * blocks + b) * (m.n_out / 2);
                v[column + r / 32 * 16 + r % 16] |= static_cast<uint8_t>(code << (r % 32 < 16 ? 0 : 4));
            }
        }
    return v;
}

bool good(cudaError_t e) {
    if (e != cudaSuccess) std::printf("  %s\n", cudaGetErrorString(e));
    return e == cudaSuccess;
}

/// Experts of NemoChonk's size, of which most hidden values are zero.
void products() {
    using namespace basalt::oldgpu;
    constexpr int kExperts = 5, kRows = 23, kUsed = 3;   // more pairs than a launch takes, runs of every length
    constexpr int kMxfp4 = 39;
    ExpertShape s;
    s.n_in = 768, s.n_ff = 4096, s.n_expert = kExperts, s.n_used = kUsed;
    ExpertLayer l;
    l.up_type = l.down_type = kMxfp4, l.down_at = Mxfp4Shape{s.n_ff, s.n_in}.bytes(), l.bytes = 2 * l.down_at;
    s.layers = {l};
    const RowExperts model(s, {0.0f, 16.0f}, "test", false);
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    std::vector<uint8_t> rows(kExperts * l.bytes);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = i % 17 == 0 ? static_cast<uint8_t>(116 + rng() % 6) : static_cast<uint8_t>(rng());
    std::vector<float> x(static_cast<size_t>(kRows) * s.n_in);
    for (float& v : x) v = normal(rng);
    for (size_t r = 0; r < kRows; ++r) x[r * s.n_in] = 30.0f;   // times a weight that is mostly negative
    for (size_t e = 0; e < kExperts; ++e)
        for (size_t r = 0; r < static_cast<size_t>(s.n_ff); ++r) {
            uint8_t& c = rows[e * l.bytes + r * (s.n_in / 32) * 17 + 1];
            c = static_cast<uint8_t>((c & 0xf0) | (r % 6 == 0 ? 0x3 : 0xd));
        }
    std::vector<uint8_t> columns = rows, room;
    for (size_t e = 0; e < kExperts; ++e) model.ram_form(0)->from_file(&columns[e * l.bytes], room);
    std::vector<int32_t> ids(kRows * kUsed);
    std::vector<std::vector<int32_t>> of(kExperts);
    for (int p = 0; p < kRows * kUsed; ++p) ids[static_cast<size_t>(p)] = p < 13 ? 0 : p % kExperts, of[static_cast<size_t>(ids[static_cast<size_t>(p)])].push_back(p);
    std::vector<float> want(ids.size() * static_cast<size_t>(s.n_in)), host(want.size());
    std::string err;
    ExpertModel::Host h;
    const uint8_t *by_row[kExperts], *by_col[kExperts];
    for (size_t e = 0; e < kExperts; ++e) by_row[e] = &rows[e * l.bytes], by_col[e] = &columns[e * l.bytes];
    h.blobs = by_row, h.ids = ids.data(), h.x = x.data(), h.out = want.data(), h.rows = kRows;
    bool ok = model.on_cpu(h, err);
    h.blobs = by_col, h.out = host.data(), h.ram_form = true;
    ok = ok && model.on_cpu(h, err);
    expect(ok && std::memcmp(want.data(), host.data(), want.size() * 4) == 0, "the CPU's experts, by columns as by rows " + err);
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess) return;
    for (int g = 0; g < cards; ++g) {
        cudaSetDevice(g);
        uint8_t* blobs[2] = {};
        float *dx = nullptr, *out = nullptr;
        ok = good(cudaMalloc(&dx, x.size() * 4)) && good(cudaMalloc(&out, want.size() * 4)) && good(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        const auto product = model.make(static_cast<int>(ids.size()), static_cast<int>(ids.size()), false, nullptr, err);
        for (const bool by_column : {false, true}) {
            const std::vector<uint8_t>& w = by_column ? columns : rows;
            ok = ok && product && good(cudaMalloc(&blobs[by_column], w.size())) && good(cudaMemcpy(blobs[by_column], w.data(), w.size(), cudaMemcpyHostToDevice));
            std::vector<ExpertProduct::Work> work;
            for (size_t e = 0; e < kExperts; ++e) work.push_back({blobs[by_column] + e * l.bytes, &of[e]});
            ExpertProduct::Launch run;
            run.work = &work, run.x = dx, run.out = out, run.ram_form = by_column;
            if (ok) product->begin();
            ok = ok && product->exact(nullptr, run, err) && good(cudaMemcpy(host.data(), out, host.size() * 4, cudaMemcpyDeviceToHost));
            expect(ok && std::memcmp(want.data(), host.data(), want.size() * 4) == 0, std::string("card ") + std::to_string(g) + "'s experts by " + (by_column ? "columns " : "rows ") + err);
        }
        for (void* p : {static_cast<void*>(blobs[0]), static_cast<void*>(blobs[1]), static_cast<void*>(dx), static_cast<void*>(out)}) cudaFree(p);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess) cards = 0;
    std::mt19937 rng(3);
    for (const Mxfp4Shape m : {Mxfp4Shape{768, 4096}, Mxfp4Shape{32, 256}, Mxfp4Shape{352, 1280}}) {
        const int n = m.n_out == 768 ? 16 : 3;
        const size_t stride = (m.bytes() + 63) / 64 * 64 + 64;
        const std::string name = std::to_string(m.n_out) + " x " + std::to_string(m.n_in);
        std::vector<uint8_t> rows(stride * n), columns(stride * n), mine(m.bytes());
        for (uint8_t& c : rows) c = static_cast<uint8_t>(rng());
        bool host = true;
        for (int i = 0; i < n; ++i) {
            const std::vector<uint8_t> want = by_definition(m, rows.data() + stride * i);
            const auto t0 = std::chrono::steady_clock::now();
            basalt::oldgpu::mxfp4_to_columns(m, rows.data() + stride * i, mine.data());
            if (bench && i == n - 1) std::printf("  host, one thread: %.0f us\n", std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            host = host && mine == want;
            std::memcpy(columns.data() + stride * i, want.data(), want.size());
        }
        expect(host, name + " host: to columns");
        for (int g = 0; g < cards; ++g) {
            cudaSetDevice(g);
            cudaDeviceProp p;
            cudaGetDeviceProperties(&p, g);
            uint8_t *a = nullptr, *b = nullptr;
            if (!good(cudaMalloc(&a, stride * n)) || !good(cudaMalloc(&b, stride * n))) return 1;
            std::vector<uint8_t> back(stride * n);
            const auto check = [&](const std::vector<uint8_t>& from, const std::vector<uint8_t>& want, bool to_rows) {
                bool ok = good(cudaMemcpy(a, from.data(), from.size(), cudaMemcpyHostToDevice)) && good(cudaMemset(b, 0, stride * n));
                const auto t0 = std::chrono::steady_clock::now();
                const int times = bench ? 200 : 1;
                for (int i = 0; i < times; ++i)
                    ok = ok && good(to_rows ? basalt::oldgpu::mxfp4_to_rows(nullptr, m, a, stride, b, stride, n) : basalt::oldgpu::mxfp4_to_columns(nullptr, m, a, stride, b, stride, n));
                ok = ok && good(cudaDeviceSynchronize());
                if (bench) std::printf("  %s: %.1f us a matrix\n", p.name, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / times / n);
                ok = ok && good(cudaMemcpy(back.data(), b, back.size(), cudaMemcpyDeviceToHost));
                for (int i = 0; i < n; ++i) ok = ok && std::memcmp(back.data() + stride * i, want.data() + stride * i, m.bytes()) == 0;
                expect(ok, name + " " + p.name + (to_rows ? ": to rows" : ": to columns"));
            };
            check(rows, columns, false);
            check(columns, rows, true);
            cudaFree(a), cudaFree(b);
        }
    }
    products();
    std::printf(failures == 0 ? "mxfp4_columns_parity: ok\n" : "mxfp4_columns_parity: %d FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
