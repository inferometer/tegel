// tests/backend/cpu_expert_bench.cpp - host microbenchmark of the shared CPU expert engine over a real pack (no GPU).
//
// NOT A MODEL BENCHMARK: it times only the routed experts.  A "token" is one engine call per layer, each running --top-k
// random experts of the mapped pack on one activation row, so the bytes stream from memory as they do in decode.  The
// same bytes are also only read, with the same threads, which is the bound memory sets.
//
// Usage: cpu_expert_bench --model PACK.basalt --embd N --ff N --top-k N [--tokens N] [--threads N] [--gap-us N]
//   --gap-us: idle time before each call, standing in for the card's share of a layer
#include "backend/common/cpu_expert_quant.hpp"
#include "backend/common/cpu_expert_run.hpp"
#include "basalt/backend/stages/cpu.hpp"
#include "basalt/core/model_format.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/mapped_file.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace basalt;
using namespace basalt::backend;

namespace {

struct Layer {
    QuantFormat gu = QuantFormat::Unknown, down = QuantFormat::Unknown;
    const uint8_t* base = nullptr;
    int64_t blob_bytes = 0;
};

std::vector<Layer> read_layers(const platform::MappedFile& f) {
    core::FileHeader h{};
    if (f.size() < core::kHeaderBytes) return {};
    std::memcpy(&h, f.data(), sizeof h);
    if (std::memcmp(h.magic, core::kModelMagic, 8) != 0 || h.n_sections > core::kMaxSections) return {};
    core::SectionEntry experts{}, layout{};
    for (uint32_t i = 0; i < h.n_sections; ++i) {
        core::SectionEntry e{};
        std::memcpy(&e, f.data() + sizeof h + i * sizeof e, sizeof e);
        if (std::strncmp(e.name, "experts", sizeof e.name) == 0) experts = e;
        if (std::strncmp(e.name, "experts.layout", sizeof e.name) == 0) layout = e;
    }
    std::istringstream in(std::string(reinterpret_cast<const char*>(f.data() + layout.offset), layout.bytes));
    std::vector<Layer> out;
    for (std::string line; std::getline(in, line);) {
        std::istringstream ls(line);
        int layer = 0, gu = 0, down = 0;
        uint64_t off = 0;
        int64_t blob = 0;
        if (line.empty() || line[0] == '#' || !(ls >> layer >> gu >> down >> off >> blob)) continue;
        out.push_back({static_cast<QuantFormat>(gu), static_cast<QuantFormat>(down), f.data() + experts.offset + off, blob});
    }
    return out;
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/// Reads every byte of the blobs with `threads` threads and returns the time.
double read_ms(const std::vector<std::pair<const uint8_t*, int64_t>>& blobs, int threads) {
    std::atomic<size_t> next{0};
    std::atomic<uint64_t> sink{0};
    const auto work = [&] {
        uint64_t s = 0;
        for (size_t i; (i = next.fetch_add(1)) < blobs.size();)
            for (int64_t b = 0; b + 8 <= blobs[i].second; b += 64) {
                uint64_t v;
                std::memcpy(&v, blobs[i].first + b, 8);
                s += v;
            }
        sink += s;
    };
    const double t0 = now_ms();
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; ++t) pool.emplace_back(work);
    work();
    for (std::thread& t : pool) t.join();
    return now_ms() - t0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model;
    int embd = 0, ff = 0, top_k = 0, tokens = 24, threads = 0, gap_us = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--model") model = argv[i + 1];
        else if (a == "--embd") embd = std::atoi(argv[i + 1]);
        else if (a == "--ff") ff = std::atoi(argv[i + 1]);
        else if (a == "--top-k") top_k = std::atoi(argv[i + 1]);
        else if (a == "--tokens") tokens = std::atoi(argv[i + 1]);
        else if (a == "--threads") threads = std::atoi(argv[i + 1]);
        else if (a == "--gap-us") gap_us = std::atoi(argv[i + 1]);
    }
    std::string err;
    const auto file = platform::MappedFile::open_ro(model, &err);
    const std::vector<Layer> layers = file ? read_layers(*file) : std::vector<Layer>{};
    if (layers.empty() || embd <= 0 || ff <= 0 || top_k <= 0 || tokens <= 0) {
        std::printf("cpu_expert_bench: needs --model PACK --embd N --ff N --top-k N %s\n", err.c_str());
        return 2;
    }
    const int64_t n_expert = (layers.size() > 1 ? layers[1].base - layers[0].base : 0) / layers[0].blob_bytes;

    std::mt19937 rng(1);
    std::vector<int32_t> ids(static_cast<size_t>(tokens) * layers.size() * static_cast<size_t>(top_k));
    for (size_t i = 0; i < ids.size(); ++i) {
        const auto row = ids.begin() + static_cast<std::ptrdiff_t>(i / static_cast<size_t>(top_k) * static_cast<size_t>(top_k));
        const auto at = ids.begin() + static_cast<std::ptrdiff_t>(i);
        do *at = static_cast<int32_t>(rng() % static_cast<uint32_t>(n_expert));
        while (std::find(row, at, *at) != at);
    }
    std::vector<std::pair<const uint8_t*, int64_t>> blobs;
    double bytes = 0.0;
    for (size_t i = 0; i < ids.size(); ++i) {
        const Layer& l = layers[i / static_cast<size_t>(top_k) % layers.size()];
        blobs.emplace_back(l.base + ids[i] * l.blob_bytes, l.blob_bytes);
        bytes += static_cast<double>(l.blob_bytes);
    }
    const int readers = threads > 0 ? threads : static_cast<int>(std::thread::hardware_concurrency());
    const double first = read_ms(blobs, readers), second = read_ms(blobs, readers);
    std::printf("read only: %.2f ms/token, %.1f GB/s with %d threads (first pass %.2f ms/token)\n", second / tokens,
                bytes / second * 1e-6, readers, first / tokens);

    std::normal_distribution<float> normal(0.0f, 0.5f);
    std::vector<float> x(static_cast<size_t>(embd)), slots(static_cast<size_t>(top_k) * static_cast<size_t>(embd));
    for (float& v : x) v = normal(rng);
    struct Sum { double ms = 0.0, bytes = 0.0; int experts = 0; };
    std::map<std::string, Sum> by_format;
    uint64_t hash = 1469598103934665603ull;
    double total = 0.0;
    for (size_t call = 0; call < static_cast<size_t>(tokens) * layers.size(); ++call) {
        const Layer& l = layers[call % layers.size()];
        CpuExpertPlan p;
        p.n_embd = embd;
        p.n_ff = ff;
        p.n_expert = static_cast<int>(n_expert);
        p.gate_up_fmt = l.gu;
        p.down_fmt = l.down;
        p.gate_up_weights = l.base;
        p.down_weights = l.base + 2 * ff * common::cpu_detail::format_row_bytes(l.gu, embd);
        p.gate_up_expert_stride = p.down_expert_stride = l.blob_bytes;
        CpuExpertArgs a;
        a.plan = &p;
        a.x = x.data();
        a.slot_out = slots.data();
        a.rows = 1;
        a.ids = ids.data() + call * static_cast<size_t>(top_k);
        a.top_k = top_k;
        a.n_threads = threads;
        const double gap_end = now_ms() + gap_us * 1e-3;
        while (now_ms() < gap_end) platform::cpu_relax();
        const double t0 = now_ms();
        const Result r = common::run_cpu_expert(a, "bench");
        const double ms = now_ms() - t0;
        if (!r.ok()) {
            std::printf("cpu_expert_bench: %s\n", r.message.c_str());
            return 1;
        }
        Sum& s = by_format[std::string(quant_format_name(l.gu)) + "/" + quant_format_name(l.down)];
        s.ms += ms;
        s.bytes += static_cast<double>(l.blob_bytes) * top_k;
        s.experts += top_k;
        total += ms;
        for (const float v : slots) {
            uint32_t bits;
            std::memcpy(&bits, &v, 4);
            hash = (hash ^ bits) * 1099511628211ull;
        }
    }
    for (const auto& [name, s] : by_format)
        std::printf("  %-16s %7.1f us/expert  %5.1f GB/s  %6.1f Gweight/s\n", name.c_str(), s.ms * 1e3 / s.experts,
                    s.bytes / s.ms * 1e-6, 3.0 * embd * ff * s.experts / s.ms * 1e-6);
    std::printf("experts: %.2f ms/token, %.1f GB/s, %zu layers, top-%d, %d tokens, output hash %016llx\n", total / tokens,
                bytes / total * 1e-6, layers.size(), top_k, tokens, static_cast<unsigned long long>(hash));
    return 0;
}
