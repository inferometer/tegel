// tests/models/qwen4exp/oldgpu_append_test.cpp - a prompt's K/V appended alone (QsaAttnArgs without outputs) against the same
// appended by the attention that follows it, and against the host's plain loop: every byte of the pools. Exit 77 without a CUDA device.
#include "basalt/backend/cuda/probe.hpp"
#include "basalt/backend/device.hpp"
#include "basalt/models/qwen4exp/backend_ext.hpp"
#include "basalt/models/qwen4exp/backend_ext_host.hpp"
#include "models/qwen4exp/backend_ext_internal.hpp"
#include "models/qwen4exp/backend_ext_prompt.hpp"
#include "models/qwen4exp/backend_ext_prompt_qsa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace basalt;
namespace ext = basalt::models::qwen4exp::backend_ext;

namespace {

int fails = 0, checks = 0;
std::mt19937 rng(20270101);

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) std::printf("FAIL: %s\n", what.c_str()), ++fails;
}
void cu(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("CUDA error in %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

struct Memory {
    std::vector<void*> all;
    ~Memory() {
        for (void* p : all) cudaFree(p);
    }
    template <class T>
    T* get(size_t n) {
        void* p = nullptr;
        cu(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
        all.push_back(p);
        return static_cast<T*>(p);
    }
    template <class T>
    T* put(const std::vector<T>& v) {
        T* p = get<T>(v.size());
        cu(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
        return p;
    }
};

constexpr int64_t H = 16, KV = 2, D = 256, kPage = 4, kCap = 259, kCells = 4096, kBlocks = kCells / kPage;

/// The K/V's pools as bytes, one after the other: values, and in INT8 their scales.
struct Pools {
    std::vector<uint8_t> bytes[4];
    void sizes(ext::QsaKvMode mode) {
        const size_t values = static_cast<size_t>(kCells * KV * D);
        const bool f16 = mode == ext::QsaKvMode::F16;
        for (int i = 0; i < 4; ++i) bytes[i].resize(i < 2 ? values * (f16 ? 2 : 1) : f16 ? 0 : values / 64 * 2);
    }
};
ext::QsaKvPools view(ext::QsaKvMode mode, uint8_t* const (&at)[4], const int32_t* pages) {
    ext::QsaKvPools p;
    p.mode = mode, p.page_table = pages;
    if (mode == ext::QsaKvMode::F16) p.k_pool = reinterpret_cast<uint16_t*>(at[0]), p.v_pool = reinterpret_cast<uint16_t*>(at[1]);
    else p.k_q = reinterpret_cast<int8_t*>(at[0]), p.v_q = reinterpret_cast<int8_t*>(at[1]), p.k_scale = reinterpret_cast<uint16_t*>(at[2]), p.v_scale = reinterpret_cast<uint16_t*>(at[3]);
    return p;
}

void compare(backend::Device& device, cudaStream_t stream, ext::QsaKvMode mode, int rows, int pos) {
    const std::string name = std::string(mode == ext::QsaKvMode::F16 ? "F16" : "INT8") + ", " + std::to_string(rows) + " rows from " + std::to_string(pos);
    const size_t R = static_cast<size_t>(rows);
    ext::QsaAttnPlan plan;
    plan.shape.n_head = H, plan.shape.n_head_kv = KV, plan.shape.head_dim = D, plan.shape.page_size = kPage;
    plan.kv_mode = mode;
    Memory m;
    std::vector<int32_t> pages(static_cast<size_t>(kBlocks));
    std::iota(pages.begin(), pages.end(), 0);
    std::shuffle(pages.begin(), pages.end(), rng);

    // pools that hold something else before, so that a cell too many shows as one too few does
    Pools start;
    start.sizes(mode);
    for (int i = 0; i < 2; ++i)
        for (uint8_t& b : start.bytes[i]) b = static_cast<uint8_t>(rng() & 0x3f);
    std::normal_distribution<float> normal;
    const auto random = [&](size_t n) {
        std::vector<float> v(n);
        for (float& f : v) f = normal(rng);
        return v;
    };
    std::vector<float> k = random(R * KV * D), v = random(R * KV * D);
    k[7] = 1e6f, v[9] = -1e6f;   // past FP16's range
    std::fill_n(v.begin() + 64, 64, 0.0f);
    std::vector<int32_t> ids(R * kCap, -1), steps(R * ext::kQsaStepCount);
    for (int r = 0; r < rows; ++r) {
        const int n = pos + r + 1, width = std::min<int>(n, kCap);
        int32_t* s = steps.data() + r * ext::kQsaStepCount;
        s[ext::kQsaStepPos] = pos + r, s[ext::kQsaStepNKv] = n, s[ext::kQsaStepNBid] = n / static_cast<int>(kPage), s[ext::kQsaStepWidth] = width;
        std::iota(ids.begin() + r * kCap, ids.begin() + r * kCap + width, n - width);
    }

    ext::QsaAttnArgs a;
    a.new_k = m.put(k), a.new_v = m.put(v), a.steps = m.put(steps), a.rows = rows;
    a.stream = backend::Stream::from_native(stream);
    const int32_t* const table = m.put(pages);
    uint8_t* at[4][4] = {};   // the full call's pools, the lone append's, and with both of these a second set that takes the rows too
    for (auto& set : at)
        for (int i = 0; i < 4; ++i) set[i] = start.bytes[i].empty() ? nullptr : m.put(start.bytes[i]);
    const auto run = [&](const ext::QsaAttnArgs& args, const char* what) {
        const backend::Result r = ext::cuda::qsa_prompt_attn_op(device, plan, args);
        check(r.ok(), name + ", " + what + ": " + r.message);
    };
    ext::cuda::prompt_arithmetic(true);
    ext::QsaAttnArgs full = a;
    const uint64_t scratch = std::max(ext::qsa_attn_scratch_bytes(rows, plan.shape, kCap), ext::cuda::prompt_qsa_scratch_bytes(rows, kCap));
    full.q = m.put(random(R * H * D)), full.q_full = m.put(random(R * H * 2 * D)), full.ids = m.put(ids), full.cap = kCap;
    full.attn = m.get<float>(R * H * D), full.attn_gated = m.get<float>(R * H * D);
    full.scratch = {m.get<uint8_t>(scratch), scratch};
    full.pools = view(mode, at[0], table), full.history = view(mode, at[2], table);
    run(full, "with the attention");
    a.pools = view(mode, at[1], table), a.history = view(mode, at[3], table);
    run(a, "alone");
    ext::cuda::prompt_arithmetic(false);
    check(!ext::cuda::qsa_decode_attn_op(device, plan, a).ok(), name + ": a decode call has outputs");
    cu(cudaStreamSynchronize(stream), "the calls");

    Pools host = start;
    uint8_t* const plain[4] = {host.bytes[0].data(), host.bytes[1].data(), host.bytes[2].data(), host.bytes[3].data()};
    ext::QsaAttnArgs h;
    h.new_k = k.data(), h.new_v = v.data(), h.steps = steps.data(), h.rows = rows, h.pools = view(mode, plain, pages.data());
    const backend::Result r = ext::host::qsa_prompt_attn(plan, h);
    check(r.ok(), name + ", the host's: " + r.message);

    for (int set = 0; set < 4; ++set)
        for (int i = 0; i < 4; ++i) {
            std::vector<uint8_t> got(start.bytes[i].size());
            if (got.empty()) continue;
            cu(cudaMemcpy(got.data(), at[set][i], got.size(), cudaMemcpyDeviceToHost), "readback");
            static constexpr const char* kSets[] = {"with the attention", "alone", "with the attention, the second pools", "alone, the second pools"};
            check(got == host.bytes[i], name + ": " + kSets[set] + ", pool " + std::to_string(i));
            check(i > 1 || got != start.bytes[i], name + ": something was written to pool " + std::to_string(i));
        }
}

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    const int ordinal = argc > 1 ? std::atoi(argv[1]) : 0;
    std::unique_ptr<backend::Device> device;
    std::string why;
    if (!backend::cuda::open_cuda_device(ordinal, device, &why).ok()) {
        std::printf("FAIL: open device %d: %s\n", ordinal, why.c_str());
        return 1;
    }
    cu(cudaSetDevice(ordinal), "cudaSetDevice");
    cudaStream_t stream = nullptr;
    cu(cudaStreamCreate(&stream), "stream");
    for (const ext::QsaKvMode mode : {ext::QsaKvMode::F16, ext::QsaKvMode::INT8})
        for (const int rows : {1, 65, 2048})
            for (const int pos : {0, 1027}) compare(*device, stream, mode, rows, pos);
    std::printf("RESULT: %s (%d checks, %d failed)\n", fails == 0 ? "PASS" : "FAIL", checks, fails);
    return fails == 0 ? 0 : 1;
}
