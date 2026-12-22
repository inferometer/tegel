// tests/backend/cpu_expert_bench.cpp - host-CPU microbenchmark for the shared CPU expert engine (no GPU).
//
// NOT A MODEL BENCHMARK: it exercises one Nemotron Cascade 3 MoE layer's routed expert blobs (Q4_0, ungated ReLU^2
// [up|down]) loaded into ordinary host RAM from the .basalt pack, with fixed synthetic activation/routing vectors.
// It measures the isolated CPU expert path (the same engine behind OpTable::cpu) and reports per-call latency,
// effective expert-weight GB/s, and ns per Q4_0 matrix row; it does not run routing, shared expert, Mamba/attention,
// GPU copies, or end-to-end tokens.
//
// Build (standalone, no CUDA):
//   g++ -std=c++20 -O2 -I include -I src -c src/backend/common/cpu_expert_engine.cpp -o engine.o
//   g++ -std=c++20 -O2 -I include -I src -mavx2 -mfma -mf16c -mno-avx512f -c src/backend/common/cpu_expert_avx2.cpp -o avx2.o
//   g++ -std=c++20 -O2 -I include -I src tests/backend/cpu_expert_bench.cpp engine.o avx2.o -pthread -o cpu_expert_bench
// Usage:
//   ./cpu_expert_bench --model /mnt/models/inferrum-models/nemotron-cascade-3/cascade-3-Q4_0-experts-Q8_0.basalt
#include "basalt/backend/stages/cpu.hpp"
#include "basalt/core/model_format.hpp"
#include "backend/common/cpu_expert_run.hpp"
#include "backend/common/cpu_expert_quant.hpp"
#include "backend/common/cpu_expert_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::backend;

namespace {

struct Section {
    std::string name;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct PackInfo {
    uint64_t experts_offset = 0;
    uint64_t experts_bytes = 0;
    int layer = -1;
    int up_type = -1;
    int down_type = -1;
    uint64_t layer_off = 0;
    uint64_t blob_bytes = 0;
};

bool read_pack_layout(const std::string& path, PackInfo& info, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    core::FileHeader h{};
    f.read(reinterpret_cast<char*>(&h), sizeof h);
    if (!f || std::memcmp(h.magic, core::kModelMagic, 8) != 0) {
        err = "not a .basalt pack";
        return false;
    }
    if (h.n_sections > core::kMaxSections) {
        err = "too many sections";
        return false;
    }
    std::vector<Section> sections(static_cast<size_t>(h.n_sections));
    for (uint32_t i = 0; i < h.n_sections; ++i) {
        core::SectionEntry e{};
        f.read(reinterpret_cast<char*>(&e), sizeof e);
        if (!f) {
            err = "truncated section table";
            return false;
        }
        const size_t n = strnlen(e.name, sizeof e.name);
        sections[static_cast<size_t>(i)] = {std::string(e.name, n), e.offset, e.bytes};
        if (sections[static_cast<size_t>(i)].name == "experts") {
            info.experts_offset = e.offset;
            info.experts_bytes = e.bytes;
        }
    }
    const Section* layout_sec = nullptr;
    for (const Section& s : sections) {
        if (s.name == "experts.layout") layout_sec = &s;
    }
    if (layout_sec == nullptr) {
        err = "pack has no experts.layout section";
        return false;
    }
    std::string text(static_cast<size_t>(layout_sec->bytes), '\0');
    f.seekg(static_cast<std::streamoff>(layout_sec->offset));
    f.read(text.data(), static_cast<std::streamsize>(text.size()));
    if (!f) {
        err = "cannot read experts.layout";
        return false;
    }
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        int layer = -1, up = -1, down = -1;
        unsigned long long off = 0, blob = 0;
        if (!(ls >> layer >> up >> down >> off >> blob)) continue;
        if (layer == info.layer) {
            info.up_type = up;
            info.down_type = down;
            info.layer_off = off;
            info.blob_bytes = blob;
            return true;
        }
    }
    err = "layer " + std::to_string(info.layer) + " not listed in experts.layout";
    return false;
}

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

double median_ms(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Old scalar path model: one token row, sequential per expert, scalar decode per element (the behavior of the old
// arch-local cpu_expert.cpp for rows=1). Used only as the timing/parity baseline for the microbenchmark.
std::vector<float> scalar_reference(const CpuExpertPlan& p, const float* x, const int32_t* ids, const float* wts,
                                    int top_k) {
    using namespace common::cpu_detail;
    const int H = p.n_embd, FF = p.n_ff;
    const int64_t up_row = format_row_bytes(p.gate_up_fmt, H);
    const int64_t dn_row = format_row_bytes(p.down_fmt, FF);
    const int64_t up_matrix = static_cast<int64_t>(FF) * up_row;
    const int64_t dn_matrix = static_cast<int64_t>(H) * dn_row;
    const int64_t up_stride = p.up_expert_stride > 0 ? p.up_expert_stride : up_matrix;
    const int64_t down_stride = p.down_expert_stride > 0 ? p.down_expert_stride : dn_matrix;
    const uint8_t* up_blob = static_cast<const uint8_t*>(p.up_weights);
    const uint8_t* down_blob = static_cast<const uint8_t*>(p.down_weights);
    std::vector<float> ff(static_cast<size_t>(FF));
    std::vector<float> out(static_cast<size_t>(H), 0.0f);
    for (int k = 0; k < top_k; ++k) {
        const int e = ids[k];
        if (e < 0 || e >= p.n_expert) continue;
        const float rw = wts[k];
        if (rw == 0.0f) continue;
        const uint8_t* up = up_blob + static_cast<int64_t>(e) * up_stride;
        for (int f = 0; f < FF; ++f) {
            const float u = dot_row(p.gate_up_fmt, up + static_cast<int64_t>(f) * up_row, H, x);
            ff[static_cast<size_t>(f)] = activation_ungated(static_cast<ActivationKind>(p.flags & 7u), u);
        }
        const uint8_t* dn = down_blob + static_cast<int64_t>(e) * down_stride;
        for (int d = 0; d < H; ++d) {
            out[static_cast<size_t>(d)] += rw * dot_row(p.down_fmt, dn + static_cast<int64_t>(d) * dn_row, FF, ff.data());
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model;
    int layer = 1;
    int load_experts = 64;
    int reps = 12;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model = argv[++i];
        else if (a == "--layer" && i + 1 < argc) layer = std::atoi(argv[++i]);
        else if (a == "--load-experts" && i + 1 < argc) load_experts = std::atoi(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (a == "--help") {
            std::printf("usage: %s --model <pack.basalt> [--layer N] [--load-experts N] [--reps N]\n", argv[0]);
            return 0;
        }
    }
    if (model.empty()) {
        std::printf("cpu_expert_bench: --model is required (a Nemotron Cascade 3 Q4_0-experts .basalt pack)\n");
        return 2;
    }
    std::printf("cpu_expert_bench: MICROBENCHMARK ONLY (isolated CPU expert layer call; NOT model throughput)\n");
    PackInfo info;
    info.layer = layer;
    std::string err;
    if (!read_pack_layout(model, info, err)) {
        std::printf("cpu_expert_bench: %s\n", err.c_str());
        return 1;
    }
    // Cascade 3 geometry (from the pack's meta.geometry; fixed here to keep the bench dependency-free).
    const int H = 2688, FF = 1856, N_EXPERT = 128, TOP_K = 6;
    const int elems = 32, block_bytes = 18;
    const int64_t up_row = static_cast<int64_t>(H / elems) * block_bytes;
    const int64_t dn_row = static_cast<int64_t>(FF / elems) * block_bytes;
    const int64_t up_bytes = static_cast<int64_t>(FF) * up_row;
    const int64_t dn_bytes = static_cast<int64_t>(H) * dn_row;
    if (info.up_type != 2 || info.down_type != 2 || info.blob_bytes != static_cast<uint64_t>(up_bytes + dn_bytes)) {
        std::printf("cpu_expert_bench: expected Q4_0 up/down with blob %llu, got types %d/%d blob %llu\n",
                    static_cast<unsigned long long>(up_bytes + dn_bytes), info.up_type, info.down_type,
                    static_cast<unsigned long long>(info.blob_bytes));
        return 1;
    }
    if (load_experts < TOP_K || load_experts > N_EXPERT) load_experts = N_EXPERT;
    if (reps < 1) reps = 1;
    const uint64_t file_off = info.experts_offset + info.layer_off;
    const size_t load_bytes = static_cast<size_t>(load_experts) * static_cast<size_t>(info.blob_bytes);
    std::vector<uint8_t> weights(load_bytes);
    {
        std::ifstream f(model, std::ios::binary);
        f.seekg(static_cast<std::streamoff>(file_off));
        f.read(reinterpret_cast<char*>(weights.data()), static_cast<std::streamsize>(weights.size()));
        if (!f) {
            std::printf("cpu_expert_bench: cannot read %zu expert bytes at file offset %llu\n", weights.size(),
                        static_cast<unsigned long long>(file_off));
            return 1;
        }
    }
    std::printf("loaded %d experts from layer %d into host RAM: %.1f MiB (geometry H=%d FF=%d, up/down Q4_0)\n",
                load_experts, layer, static_cast<double>(load_bytes) / (1024.0 * 1024.0), H, FF);

    CpuExpertPlan p;
    p.n_embd = H;
    p.n_ff = FF;
    p.n_expert = load_experts;
    p.gate_up_fmt = QuantFormat::Q4_0;
    p.down_fmt = QuantFormat::Q4_0;
    p.up_weights = weights.data();
    p.down_weights = weights.data() + up_bytes;
    p.up_expert_stride = static_cast<int64_t>(info.blob_bytes);
    p.down_expert_stride = static_cast<int64_t>(info.blob_bytes);
    p.gated = false;
    p.flags = static_cast<uint32_t>(ActivationKind::ReLU2);

    std::vector<float> x(static_cast<size_t>(H));
    for (int i = 0; i < H; ++i) x[static_cast<size_t>(i)] = static_cast<float>((i * 37 % 101) - 50) / 50.0f;
    std::vector<float> wts(static_cast<size_t>(TOP_K));
    for (int k = 0; k < TOP_K; ++k) wts[static_cast<size_t>(k)] = 1.2f / static_cast<float>(k + 1);
    (void) up_row;
    std::vector<float> out_new(static_cast<size_t>(H));

    // ---- parity on real blob weights: new engine (1 thread) vs old scalar path -----------------------------------
    int32_t parity_ids[TOP_K] = {0, 1, 2, 3, 4, 5};
    const double t_scalar0 = now_ms();
    std::vector<float> out_ref = scalar_reference(p, x.data(), parity_ids, wts.data(), TOP_K);
    const double t_scalar = now_ms() - t_scalar0;
    CpuExpertArgs args;
    args.plan = &p;
    args.x = x.data();
    args.out = out_new.data();
    args.rows = 1;
    args.ids = parity_ids;
    args.weights = wts.data();
    args.top_k = TOP_K;
    args.n_threads = 1;
    Result rr = common::run_cpu_expert(args, "bench");
    float max_abs = 0.0f, max_rel = 0.0f;
    int worst_i = 0;
    float max_ref = 0.0f, max_new = 0.0f;
    for (int i = 0; i < H; ++i) {
        const float d = std::fabs(out_new[static_cast<size_t>(i)] - out_ref[static_cast<size_t>(i)]);
        if (d > max_abs) {
            max_abs = d;
            worst_i = i;
        }
        max_rel = std::max(max_rel, d / std::max(1.0f, std::fabs(out_ref[static_cast<size_t>(i)])));
        max_ref = std::max(max_ref, std::fabs(out_ref[static_cast<size_t>(i)]));
        max_new = std::max(max_new, std::fabs(out_new[static_cast<size_t>(i)]));
    }
    (void) max_ref;
    (void) max_new;
    (void) worst_i;
    std::printf("parity (rows=1 top_k=6, 6 experts): status=%s max_abs=%.6g max_rel=%.6g; old scalar one call %.1f ms\n",
                rr.ok() ? "ok" : rr.message.c_str(), static_cast<double>(max_abs), static_cast<double>(max_rel),
                t_scalar);

    // ---- engine call: rows=1, rotating distinct experts, thread counts ------------------------------------------
    auto bench_engine = [&](int rows, int n_threads, bool same_ids) {
        std::vector<int32_t> ids(static_cast<size_t>(rows) * TOP_K);
        std::vector<float> ws(static_cast<size_t>(rows) * TOP_K);
        std::vector<float> xr(static_cast<size_t>(rows) * H, 0.0f);
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < H; ++i)
                xr[static_cast<size_t>(r) * H + i] = static_cast<float>(((i + 17 * r) * 37 % 101) - 50) / 50.0f;
        }
        std::vector<float> out(static_cast<size_t>(rows) * H);
        std::vector<double> times;
        times.reserve(static_cast<size_t>(reps));
        for (int rep = 0; rep < reps; ++rep) {
            for (int r = 0; r < rows; ++r) {
                for (int k = 0; k < TOP_K; ++k) {
                    const int base =
                        ((rep * TOP_K) + (same_ids ? 0 : r * 7) + k * 5) % load_experts;
                    ids[static_cast<size_t>(r) * TOP_K + k] = base;
                    ws[static_cast<size_t>(r) * TOP_K + k] = wts[static_cast<size_t>(k)];
                }
            }
            CpuExpertArgs a = args;
            a.x = xr.data();
            a.out = out.data();
            a.rows = rows;
            a.ids = ids.data();
            a.weights = ws.data();
            a.n_threads = n_threads;
            const double t0 = now_ms();
            (void) common::run_cpu_expert(a, "bench");
            times.push_back(now_ms() - t0);
        }
        const double med = median_ms(times);
        const double call_bytes = static_cast<double>(same_ids ? TOP_K : rows * TOP_K) *
                                  static_cast<double>(info.blob_bytes);
        const double gbs = call_bytes / (med * 1e6);  // bytes / (ms * 1e6) = GB/s (decimal)
        std::printf("engine rows=%d n_threads=%d shared_ids=%d: median %.2f ms/call, %.1f GB/s expert weights (%s)\n",
                    rows, n_threads, same_ids ? 1 : 0, med, gbs,
                    same_ids ? "rows share the same top-6 expert blobs" : "rotating distinct experts");
    };
    bench_engine(1, 1, false);
    bench_engine(1, 6, false);
    bench_engine(1, 0, false);
    bench_engine(2, 0, true);
    bench_engine(2, 0, false);

    // ---- direct AVX2 kernel microbench over real Q4_0 matrices (single thread, streaming > L3) ------------------
    const int kKernelExperts = std::min(32, load_experts);
    std::vector<float> kout(static_cast<size_t>(std::max(H, FF)));
    float sink = 0.0f;
    // Warm the code path once on expert 0.
    {
        const float* act[1] = {x.data()};
        float* outp[1] = {kout.data()};
        common::cpu_expert_rows_q4_0_avx2(weights.data(), up_row, H, act, 1, outp, FF);
    }
    auto bench_kernel = [&](const char* what, bool up) {
        const int64_t bytes_one = up ? up_bytes : dn_bytes;
        const int rows = up ? FF : H;
        const int cols = up ? H : FF;
        const int64_t row_bytes = up ? up_row : dn_row;
        const float* act[1] = {up ? x.data() : kout.data()};
        float* outp[1] = {kout.data()};
        const double t0 = now_ms();
        for (int rep = 0; rep < 4; ++rep) {
            for (int e = 0; e < kKernelExperts; ++e) {
                const uint8_t* w = weights.data() + static_cast<size_t>(e) * static_cast<size_t>(info.blob_bytes) +
                                   (up ? 0 : up_bytes);
                common::cpu_expert_rows_q4_0_avx2(w, row_bytes, cols, act, 1, outp, rows);
                sink += kout[static_cast<size_t>(e) % static_cast<size_t>(rows)];
            }
        }
        const double ms = now_ms() - t0;
        const double total_rows = 4.0 * kKernelExperts * rows;
        const double total_bytes = 4.0 * kKernelExperts * static_cast<double>(bytes_one);
        std::printf("kernel %s (single thread, 1 token): %.3f ns/row, %.1f GB/s (%d experts streamed)\n", what,
                    ms * 1e6 / total_rows, total_bytes / (ms * 1e6), kKernelExperts);
    };
    bench_kernel("Q4_0 up  rows=1856 cols=2688", true);
    bench_kernel("Q4_0 down rows=2688 cols=1856", false);

    // Scalar single-thread reference over one expert's up+down matrices for direct comparison.
    {
        using namespace common::cpu_detail;
        std::vector<float> ff(static_cast<size_t>(FF));
        std::vector<float> out(static_cast<size_t>(H), 0.0f);
        const double t0 = now_ms();
        const int kScalarExperts = 1;
        for (int e = 0; e < kScalarExperts; ++e) {
            const uint8_t* up = weights.data() + static_cast<size_t>(e) * static_cast<size_t>(info.blob_bytes);
            for (int f = 0; f < FF; ++f) {
                const float u = dot_row(QuantFormat::Q4_0, up + static_cast<int64_t>(f) * up_row, H, x.data());
                ff[static_cast<size_t>(f)] = u > 0.0f ? u * u : 0.0f;
            }
            const uint8_t* dn = up + up_bytes;
            for (int d = 0; d < H; ++d) {
                out[static_cast<size_t>(d)] = dot_row(QuantFormat::Q4_0, dn + static_cast<int64_t>(d) * dn_row, FF, ff.data());
            }
        }
        const double ms = now_ms() - t0;
        const double total_rows = static_cast<double>(kScalarExperts) * (FF + H);
        const double total_bytes = static_cast<double>(kScalarExperts) * static_cast<double>(up_bytes + dn_bytes);
        std::printf("scalar Q4_0 up+down (single thread, 1 token): %.1f ns/row, %.2f GB/s\n", ms * 1e6 / total_rows,
                    total_bytes / (ms * 1e6));
    }
    if (sink == 12345.0f) std::printf("%.3f\n", sink);  // keep outputs live
    return 0;
}
