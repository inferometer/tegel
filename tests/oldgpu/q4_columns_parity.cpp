// tests/oldgpu/q4_columns_parity.cpp - a Q4_0 matrix by columns against its definition, in host memory and on every visible card,
// there and back, an expert's way between the forms as the tier takes it, and the experts' products in both forms, a card's and
// the CPU's. `--bench`: the time of an upload's 16 matrices and of a token's six experts of a layer in both forms.
#include "basalt/kernels/f16_bits.hpp"
#include "oldgpu/q4_by_column.hpp"
#include "oldgpu/q4_columns.hpp"
#include "oldgpu/row_experts.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using basalt::oldgpu::Q4Shape;
namespace {

constexpr int kQ4_0 = 2;
int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) ++failures;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

std::vector<uint8_t> by_definition(const Q4Shape& m, const uint8_t* rows) {
    std::vector<uint8_t> v(m.bytes());
    const int blocks = m.n_in / 32;
    for (int r = 0; r < m.n_out; ++r)
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* p = rows + (static_cast<size_t>(r) * blocks + b) * 18;
            std::memcpy(&v[(static_cast<size_t>(b) * m.n_out + r) * 2], p, 2);
            for (int l = 0; l < 32; ++l) {
                const int code = p[2 + l % 16] >> (l < 16 ? 0 : 4) & 15;
                const size_t column = static_cast<size_t>(blocks) * m.n_out * 2 + (static_cast<size_t>(l) * blocks + b) * (m.n_out / 2);
                v[column + r / 32 * 16 + r % 16] |= static_cast<uint8_t>(code << (r % 32 < 16 ? 0 : 4));
            }
        }
    return v;
}

bool good(cudaError_t e) {
    if (e != cudaSuccess) std::printf("  %s\n", cudaGetErrorString(e));
    return e == cudaSuccess;
}

/// Experts `n_ff` hidden values wide, of which most are zero, over `n_rows` rows: Nemotron Cascade 3's 1,856, and a width over
/// the 1,984 whose scales fit a block's shared memory; more pairs than travel with a launch, and fewer. `bench`: of that
/// model's size, a token's six, and the time of a layer's products on each card in both forms.
void products(bool bench, int n_ff = 1856, int n_rows = 23) {
    using namespace basalt::oldgpu;
    const int kExperts = bench ? 6 : 5, kRows = bench ? 1 : n_rows, kUsed = bench ? 6 : 3;   // runs of every length
    const size_t n_experts = static_cast<size_t>(kExperts);
    ExpertShape s;
    s.n_in = bench ? 2688 : 768, s.n_ff = n_ff, s.n_expert = kExperts, s.n_used = kUsed;
    ExpertLayer l;
    l.up_type = l.down_type = kQ4_0, l.down_at = Q4Shape{s.n_ff, s.n_in}.bytes(), l.bytes = l.down_at + Q4Shape{s.n_in, s.n_ff}.bytes();
    s.layers = {l};
    const RowExperts model(s, {0.0f, 0.0f}, "test", false);
    expect(model.ram_form(0) != nullptr, "ungated Q4_0 experts lie by columns in RAM");
    if (model.ram_form(0) == nullptr) return;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    std::vector<uint8_t> rows(n_experts * l.bytes);
    for (size_t i = 0; i < rows.size(); i += 18) {
        const uint16_t d = basalt::kernels::f16_from_f32(0.001f + 0.00001f * static_cast<float>(rng() % 900));
        std::memcpy(&rows[i], &d, 2);
        for (size_t j = 2; j < 18; ++j) rows[i + j] = static_cast<uint8_t>(rng());
    }
    std::vector<float> x(static_cast<size_t>(kRows) * s.n_in);
    for (float& v : x) v = normal(rng);
    for (int r = 0; r < kRows; ++r) x[static_cast<size_t>(r) * s.n_in] = 300.0f;   // times a weight that is mostly negative
    for (size_t e = 0; e < n_experts; ++e)
        for (size_t r = 0; r < static_cast<size_t>(s.n_ff); ++r) {
            uint8_t& c = rows[e * l.bytes + r * (s.n_in / 32) * 18 + 2];
            c = static_cast<uint8_t>((c & 0xf0) | ((static_cast<uint32_t>(r) * 2654435761u >> 20) % 8 == 0 ? 0xf : 0x0));   // one hidden value in eight is not zero, anywhere
        }
    std::vector<uint8_t> columns = rows, room;
    for (size_t e = 0; e < n_experts; ++e) model.ram_form(0)->from_file(&columns[e * l.bytes], room);
    expect(std::memcmp(columns.data(), rows.data(), l.down_at) == 0 && by_definition({s.n_in, s.n_ff}, &rows[l.down_at]) == std::vector<uint8_t>(&columns[l.down_at], &columns[l.bytes]),
           "RAM's form: the down matrix by columns, the up matrix as it was");
    std::vector<int32_t> ids(kRows * kUsed);
    std::vector<std::vector<int32_t>> of(n_experts);
    for (int p = 0; p < kRows * kUsed; ++p) ids[static_cast<size_t>(p)] = p < 13 && !bench ? 0 : p % kExperts, of[static_cast<size_t>(ids[static_cast<size_t>(p)])].push_back(p);
    std::vector<float> want(ids.size() * static_cast<size_t>(s.n_in)), host(want.size());
    std::string err;
    ExpertModel::Host h;
    std::vector<const uint8_t*> by_row_at, by_col_at;
    for (size_t e = 0; e < n_experts; ++e) by_row_at.push_back(&rows[e * l.bytes]), by_col_at.push_back(&columns[e * l.bytes]);
    const uint8_t* const* by_row = by_row_at.data();
    const uint8_t* const* by_col = by_col_at.data();
    h.blobs = by_row, h.ids = ids.data(), h.x = x.data(), h.out = want.data(), h.rows = kRows;
    bool ok = model.on_cpu(h, err);
    size_t zeros = 0;
    for (const float v : want) zeros += v == 0.0f;
    expect(ok && zeros < want.size() / 2, "the CPU's experts by rows give values " + err);
    if (bench) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) (void) model.on_cpu(h, err);
        const auto t1 = std::chrono::steady_clock::now();
        h.blobs = by_col, h.out = host.data(), h.ram_form = true;
        for (int i = 0; i < 20; ++i) (void) model.on_cpu(h, err);
        const auto us = [](auto a, auto b) { return std::chrono::duration<double, std::micro>(b - a).count() / 20; };
        std::printf("  the CPU, a token's six experts of a layer: %.0f us by rows, %.0f us by columns (not alone on the machine: a hint)\n", us(t0, t1), us(t1, std::chrono::steady_clock::now()));
    }
    h.blobs = by_col, h.out = host.data(), h.ram_form = true;
    ok = ok && model.on_cpu(h, err);
    expect(ok && std::memcmp(want.data(), host.data(), want.size() * 4) == 0, "the CPU's experts, by columns as by rows " + err);
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess) return;
    for (int g = 0; g < cards; ++g) {
        cudaSetDevice(g);
        const std::string card = "card " + std::to_string(g);
        uint8_t *blobs[2] = {}, *scratch = nullptr, *ram = nullptr;
        float *dx = nullptr, *out = nullptr;
        ok = good(cudaMalloc(&dx, x.size() * 4)) && good(cudaMalloc(&out, want.size() * 4)) && good(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        const auto product = model.make(static_cast<int>(ids.size()), static_cast<int>(ids.size()), false, nullptr, err);
        for (const bool by_column : {false, true}) {
            const std::vector<uint8_t>& w = by_column ? columns : rows;
            ok = ok && product && good(cudaMalloc(&blobs[by_column], w.size() + 256)) && good(cudaMemset(blobs[by_column], 0, w.size() + 256)) && good(cudaMemcpy(blobs[by_column], w.data(), w.size(), cudaMemcpyHostToDevice));
            if (by_column && !model.ram_form_on_card()) continue;
            std::vector<ExpertProduct::Work> work;
            for (size_t e = 0; e < n_experts; ++e) work.push_back({blobs[by_column] + e * l.bytes, &of[e]});
            ExpertProduct::Launch run;
            run.work = &work, run.x = dx, run.out = out, run.ram_form = by_column;
            if (ok) product->begin();
            if (bench && ok) {
                (void) cudaDeviceSynchronize();
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; ok && i < 500; ++i) product->begin(), ok = product->exact(nullptr, run, err);
                (void) cudaDeviceSynchronize();
                std::printf("  %s, a token's six experts of a layer by %s: %.1f us\n", card.c_str(), by_column ? "columns" : "rows",
                            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 500);
                product->begin();
            }
            ok = ok && product->exact(nullptr, run, err) && good(cudaMemcpy(host.data(), out, host.size() * 4, cudaMemcpyDeviceToHost));
            expect(ok && std::memcmp(want.data(), host.data(), want.size() * 4) == 0, card + "'s experts by " + (by_column ? "columns " : "rows ") + err);
        }
        if (bench && ok) {   // the parts of the product by columns
            namespace mx = basalt::backend::mx;
            std::vector<mx::Item> items;
            for (size_t e = 0; e < n_experts; ++e) items.push_back({blobs[1] + e * l.bytes, 0, static_cast<int32_t>(e)});
            mx::Item* on_card = nullptr;
            float *hidden = nullptr, *sums = nullptr;
            mx::Runs runs;
            runs.n1 = kExperts;
            ok = good(cudaMalloc(&on_card, items.size() * sizeof(mx::Item))) && good(cudaMemcpy(on_card, items.data(), items.size() * sizeof(mx::Item), cudaMemcpyHostToDevice)) &&
                 good(cudaMalloc(&hidden, n_experts * static_cast<size_t>(s.n_ff) * 4)) && good(cudaMalloc(&sums, by_column_sums(s.n_in) * 4));
            const auto time = [&](const char* what, const auto& run) {
                (void) cudaDeviceSynchronize();
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; ok && i < 500; ++i) ok = run();
                (void) cudaDeviceSynchronize();
                std::printf("    %s: %.1f us\n", what, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 500);
            };
            time("the first products and the activation", [&] { return row_hidden(nullptr, s, l, {0.0f, 0.0f}, items.data(), on_card, runs, dx, hidden, err); });
            time("the second by columns, with the lanes' sum", [&] { return q4_0_by_column(nullptr, {s.n_in, s.n_ff}, items.data(), on_card, kExperts, l.down_at, hidden, sums, out, err); });
            time("the lanes' sum alone", [&] { return by_column_lanes(nullptr, on_card, static_cast<unsigned>(kExperts), sums, s.n_in, out), true; });
            time("six items to the card", [&] { return good(cudaMemcpyAsync(on_card, items.data(), items.size() * sizeof(mx::Item), cudaMemcpyHostToDevice, nullptr)); });
            for (void* p : {static_cast<void*>(on_card), static_cast<void*>(hidden), static_cast<void*>(sums)}) cudaFree(p);
        }
        // the tier's ways: experts on the card from one form to the other in place, and one from the file's form to RAM
        const basalt::core::ExpertForm& form = *model.ram_form(0);
        std::vector<uint8_t> back(rows.size());
        ok = ok && good(cudaMalloc(&scratch, form.scratch_bytes())) && good(cudaMallocHost(&ram, l.bytes));
        ok = ok && good(form.to_ram(nullptr, blobs[0] + 2 * l.bytes, ram, scratch)) && good(cudaDeviceSynchronize());
        expect(ok && std::memcmp(ram, &columns[2 * l.bytes], l.bytes) == 0, card + ": an expert by rows to RAM");
        for (size_t e = 0; ok && e < n_experts; e += basalt::core::ExpertForm::kBatch)
            ok = good(form.turn(nullptr, blobs[0] + e * l.bytes, l.bytes, static_cast<int>(std::min<size_t>(basalt::core::ExpertForm::kBatch, n_experts - e)), true, scratch));
        ok = ok && good(cudaMemcpy(back.data(), blobs[0], back.size(), cudaMemcpyDeviceToHost));
        expect(ok && back == columns, card + ": experts to RAM's form in place");
        for (size_t e = 0; ok && e < n_experts; e += basalt::core::ExpertForm::kBatch)
            ok = good(form.turn(nullptr, blobs[0] + e * l.bytes, l.bytes, static_cast<int>(std::min<size_t>(basalt::core::ExpertForm::kBatch, n_experts - e)), false, scratch));
        ok = ok && good(cudaMemcpy(back.data(), blobs[0], back.size(), cudaMemcpyDeviceToHost));
        expect(ok && back == rows, card + ": and back to the file's");
        for (void* p : {static_cast<void*>(blobs[0]), static_cast<void*>(blobs[1]), static_cast<void*>(dx), static_cast<void*>(out), static_cast<void*>(scratch)}) cudaFree(p);
        cudaFreeHost(ram);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess) cards = 0;
    std::mt19937 rng(3);
    for (const Q4Shape m : {Q4Shape{2688, 1856}, Q4Shape{32, 64}, Q4Shape{352, 1216}}) {
        const int n = m.n_out == 2688 ? 16 : 3;
        const size_t stride = (m.bytes() + 63) / 64 * 64 + 64;
        const std::string name = std::to_string(m.n_out) + " x " + std::to_string(m.n_in);
        std::vector<uint8_t> rows(stride * n), columns(stride * n), mine(m.bytes());
        for (uint8_t& c : rows) c = static_cast<uint8_t>(rng());
        bool host = true;
        for (int i = 0; i < n; ++i) {
            const std::vector<uint8_t> want = by_definition(m, rows.data() + stride * i);
            const auto t0 = std::chrono::steady_clock::now();
            basalt::oldgpu::q4_0_to_columns(m, rows.data() + stride * i, mine.data());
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
                    ok = ok && good(to_rows ? basalt::oldgpu::q4_0_to_rows(nullptr, m, a, stride, b, stride, n) : basalt::oldgpu::q4_0_to_columns(nullptr, m, a, stride, b, stride, n));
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
    products(false);
    products(false, 1856, 5);
    products(false, 2112);
    if (bench) products(true);
    std::printf(failures == 0 ? "q4_columns_parity: ok\n" : "q4_columns_parity: %d FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
