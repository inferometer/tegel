// tests/models/qwen4exp/oldgpu_history_test.cpp - attention over a history in RAM against the same over pools that are all
// on the card: a prompt in pieces, decoded rows and a rewind must give the same bits. Exit 77 without a CUDA device.
#include "basalt/backend/cuda/probe.hpp"
#include "basalt/backend/device.hpp"
#include "basalt/models/qwen4exp/backend_ext.hpp"
#include "models/qwen4exp/backend_ext_internal.hpp"
#include "models/qwen4exp/backend_ext_prompt.hpp"
#include "models/qwen4exp/oldgpu_history.hpp"
#include "models/qwen4exp/oldgpu_history_rule.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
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
namespace oldgpu = basalt::models::qwen4exp::oldgpu;
using oldgpu::History;

namespace {

int fails = 0, checks = 0;
std::mt19937 rng(20261225);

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
        cu(cudaMemset(p, 0, n * sizeof(T)), "cudaMemset");
        all.push_back(p);
        return static_cast<T*>(p);
    }
};
template <class T>
void put(T* to, const std::vector<T>& v) {
    cu(cudaMemcpy(to, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}

constexpr int64_t H = 16, KV = 2, D = 256, kPage = 4, kTop = 2048, kCap = kTop + kPage - 1;
constexpr int kPiece = 512;

/// The cells a row at `pos` selects: all while they fit, else the open block and blocks that the rows around it mostly share.
void select(int pos, int32_t* ids, int32_t* step) {
    const int n = pos + 1, width = std::min<int>(n, kCap), whole = n / static_cast<int>(kPage);
    step[ext::kQsaStepPos] = pos, step[ext::kQsaStepNKv] = n, step[ext::kQsaStepNBid] = whole, step[ext::kQsaStepWidth] = width;
    if (n <= width) {
        std::iota(ids, ids + n, 0);
        return;
    }
    std::vector<int32_t> cells;
    for (int c = whole * static_cast<int>(kPage); c < n; ++c) cells.push_back(c);
    std::vector<char> taken(static_cast<size_t>(whole), 0);
    std::mt19937 shared(static_cast<unsigned>(pos / 32));
    for (int k = 0; static_cast<int>(cells.size()) < width; ++k) {
        const int b = static_cast<int>((k % 8 < 6 ? shared() : rng()) % static_cast<unsigned>(whole));
        if (std::exchange(taken[static_cast<size_t>(b)], 1)) continue;
        for (int c = 0; c < kPage && static_cast<int>(cells.size()) < width; ++c) cells.push_back(b * static_cast<int>(kPage) + c);
    }
    std::sort(cells.begin(), cells.end());
    std::copy(cells.begin(), cells.end(), ids);
}

void conversation(backend::Device& device, cudaStream_t stream, ext::QsaKvMode mode, int64_t places) {
    const std::string name = std::string(mode == ext::QsaKvMode::F16 ? "F16" : "INT8") + ", " + std::to_string(places) + " places";
    const int64_t context = 30000, blocks = (context + kPage - 1) / kPage;
    Memory m;
    ext::QsaAttnPlan plan;
    plan.shape.n_head = H, plan.shape.n_head_kv = KV, plan.shape.head_dim = D, plan.shape.page_size = kPage;
    plan.kv_mode = mode;
    int32_t* in_order = m.get<int32_t>(static_cast<size_t>(blocks));
    std::vector<int32_t> order(static_cast<size_t>(blocks));
    std::iota(order.begin(), order.end(), 0);
    put(in_order, order);
    const size_t values = static_cast<size_t>(blocks * kPage * KV * D);
    ext::QsaKvPools whole;
    whole.mode = mode, whole.page_table = in_order;
    if (mode == ext::QsaKvMode::F16) whole.k_pool = m.get<uint16_t>(values), whole.v_pool = m.get<uint16_t>(values);
    else whole.k_q = m.get<int8_t>(values), whole.v_q = m.get<int8_t>(values), whole.k_scale = m.get<uint16_t>(values / 64), whole.v_scale = m.get<uint16_t>(values / 64);

    History::Shape s;
    s.qsa = plan.shape, s.mode = mode, s.cells = context, s.cap = kCap, s.places = places, s.layers = 2;
    History history;
    std::string err;
    if (!history.open(s, in_order, stream, err)) return check(false, name + ": " + err);

    const size_t P = kPiece;
    float *q = m.get<float>(P * H * D), *qf = m.get<float>(P * H * 2 * D), *k = m.get<float>(P * KV * D), *v = m.get<float>(P * KV * D);
    float *out[2] = {m.get<float>(P * H * D), m.get<float>(P * H * D)}, *gated[2] = {m.get<float>(P * H * D), m.get<float>(P * H * D)};
    int32_t *ids = m.get<int32_t>(P * kCap), *steps = m.get<int32_t>(P * ext::kQsaStepCount);
    const uint64_t sb = ext::qsa_attn_scratch_bytes(kPiece, plan.shape, kCap);
    uint8_t* scratch = m.get<uint8_t>(sb);
    std::normal_distribution<float> normal;
    std::vector<float> random(P * H * 2 * D + 4096);
    for (float& f : random) f = normal(rng);
    const auto rows_of = [&](int layer, int pos, int rows, bool prompt, bool in_pieces) {
        const auto some = [&](float* to, size_t n) { cu(cudaMemcpy(to, random.data() + rng() % 4096, n * 4, cudaMemcpyHostToDevice), "upload"); };
        const size_t R = static_cast<size_t>(rows);
        some(q, R * H * D), some(qf, R * H * 2 * D), some(k, R * KV * D), some(v, R * KV * D);
        std::vector<int32_t> hi(R * kCap, -1), hs(R * ext::kQsaStepCount);
        for (int r = 0; r < rows; ++r) select(pos + r, hi.data() + r * kCap, hs.data() + r * ext::kQsaStepCount);
        put(ids, hi), put(steps, hs);
        ext::cuda::prompt_arithmetic(prompt);
        const auto attend = [&](const ext::QsaKvPools& pools, int from, int to, int way) {
            ext::QsaAttnArgs a;
            if (way == 1) a.history = history.history(layer);
            a.q = q + from * H * D, a.q_full = qf + from * H * 2 * D, a.new_k = k + from * KV * D, a.new_v = v + from * KV * D;
            a.pools = pools, a.ids = ids + from * kCap, a.steps = steps + from * ext::kQsaStepCount, a.cap = kCap;
            a.attn = out[way] + from * H * D, a.attn_gated = gated[way] + from * H * D, a.rows = to - from;
            a.scratch = {scratch, sb}, a.stream = backend::Stream::from_native(stream);
            const auto r = prompt ? ext::cuda::qsa_prompt_attn_op(device, plan, a) : ext::cuda::qsa_decode_attn_op(device, plan, a);
            if (!r.ok()) check(false, name + ": " + r.message);
        };
        attend(whole, 0, rows, 0);
        for (int from = 0, to = rows; from < rows; from = to, to = rows) {
            if (!history.fetch(layer, ids, steps, pos + rows, from, rows, in_pieces, to, err)) return check(false, name + ": " + err);
            attend(history.card(layer), from, to, 1);
        }
        std::vector<float> a(R * H * D), b(a);
        bool ok = true;
        for (float** o : {out, gated}) {
            cu(cudaMemcpy(a.data(), o[0], a.size() * 4, cudaMemcpyDeviceToHost), "readback");
            cu(cudaMemcpy(b.data(), o[1], b.size() * 4, cudaMemcpyDeviceToHost), "readback");
            ok = ok && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
        }
        check(ok, name + ": " + std::to_string(rows) + (prompt ? " prompt" : " decoded") + " rows at " + std::to_string(pos));
    };
    // both layers get the same rows, each all pieces of a chunk before the other's turn
    const auto rows_at = [&](int pos, int rows, bool prompt, int pieces = 1) {
        const std::mt19937 start = rng;
        for (int layer = 0; layer < 2; ++layer) {
            rng = start;
            for (int p = 0; p < pieces; ++p) rows_of(layer, pos + p * rows, rows, prompt, pieces > 1);
        }
    };
    int pos = 0;
    int64_t fetched[2] = {}, pieces[2] = {};   // by pieces on their own and by chunks of four
    for (int i = 0; pos + 4 * kPiece < 24000; ++i) {
        const int n = i % 2 == 0 ? 4 : 1;
        (void) history.fetched();
        rows_at(pos, kPiece, true, n), pos += n * kPiece;
        if (pos > 12000) fetched[n / 4] += history.fetched(), pieces[n / 4] += n;
        for (int k = 0; k < 3; ++k) rows_at(pos, 1, false), ++pos;
    }
    for (const int n : {75, 40, 9}) rows_at(pos, n, true), pos += n;
    for (int i = 0; i < 60; ++i) rows_at(pos, 1 + i % 4, false), pos += 1 + i % 4;
    for (const bool written_over : {false, true}) {   // an edit goes back over cells the card still holds; a chat that returns has others in RAM
        pos -= 150;
        if (written_over) check(history.forget(err), name + ": forget");
        for (int i = 0; i < 30; ++i) rows_at(pos, 1, false), ++pos;
        rows_at(pos, 200, true), pos += 200;
    }
    std::printf("  %s: blocks fetched for a piece of %d rows, two layers, past 12000: %lld on its own, %lld in a chunk of four\n", name.c_str(), kPiece,
                static_cast<long long>(fetched[0] / pieces[0]), static_cast<long long>(fetched[1] / pieces[1]));

    // what one decoded row's fetch takes with none and with all of its blocks on the card
    std::vector<int32_t> hi(kCap), hs(ext::kQsaStepCount);
    select(21000, hi.data(), hs.data());
    put(ids, hi), put(steps, hs);
    for (const bool cold : {true, false}) {
        double us = 0.0;
        for (int i = 0; i < 30; ++i) {
            int to = 0;
            if (cold) check(history.forget(err), name + ": forget");
            cu(cudaStreamSynchronize(stream), "bench");
            const auto t0 = std::chrono::steady_clock::now();
            check(history.fetch(0, ids, steps, 21001, 0, 1, false, to, err), name + ": fetch");
            cu(cudaStreamSynchronize(stream), "bench");
            us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 30;
        }
        std::printf("  %s: a decoded row's fetch, %s: %.1f us\n", name.c_str(), cold ? "none of its blocks on the card" : "all on the card", us);
    }
}

/// A refused allocation leaves nothing behind, and the history can still be opened.
void refused(cudaStream_t stream) {
    History::Shape s;
    s.qsa.n_head = H, s.qsa.n_head_kv = KV, s.qsa.head_dim = D, s.qsa.page_size = kPage;
    s.cells = 24576, s.cap = kCap, s.places = 5120, s.layers = 1;
    const uint64_t bytes = History::bytes(s.qsa, s.mode, s.cells);
    std::vector<int32_t> order(static_cast<size_t>(s.cells / kPage));
    std::iota(order.begin(), order.end(), 0);
    History h;
    std::string err;
    check(!h.take_ram(bytes, err, [](void**, size_t, unsigned) { return cudaErrorMemoryAllocation; }) && !err.empty(), "a refusal is reported");
    check(!h.on() && h.ram_bytes() == 0, "a refusal holds nothing");
    check(h.take_ram(bytes, err) && h.ram_bytes() == bytes && !h.on(), "the RAM is taken before the card's part");
    check(!h.take_ram(bytes, err, [](void**, size_t, unsigned) { return cudaErrorMemoryAllocation; }) && h.ram_bytes() == 0, "a refusal lets go of what was held");
    check(h.take_ram(bytes, err) && h.open(s, order.data(), stream, err) && h.on() && h.ram_bytes() == bytes, "open() uses it");
}

/// Where the K/V of 128K tokens goes: `places` experts are on the card with the K/V in VRAM.
void placements() {
    using oldgpu::HistoryCard;
    const auto belongs = [](const std::vector<HistoryCard>& cards) { return oldgpu::weigh_history(cards).ram(); };
    constexpr double kGib = 1073741824.0, kFast = 15.75e9, kSlow = 7.88e9;
    const auto card = [](double places, double share, double link, double experts, double uses, double blob, double token) {
        HistoryCard c;
        c.kv = 131072 * token * share, c.kept = 20480 * token * share, c.picked = 2052 * token * share;
        c.experts = experts * blob * share, c.used = uses * blob * share, c.link = link, c.room = c.kv + places * blob;
        return c;
    };
    const auto small = [&](double places, double share, double link) { return card(places, share, link, 10240, 320, 1703936, 20480); };
    const auto large = [&](double places, double share, double link) { return card(places, share, link, 24576, 480, 1.78e6, 24576); };
    check(belongs({small(1001, 1, kFast)}), "one card with few experts: RAM");
    for (const double places : {1001, 800, 600}) check(!belongs({small(places, 1, kSlow)}), "the same behind a slow link: VRAM");
    check(!belongs({small(2900, 0.5, kFast), small(2600, 0.5, kSlow)}), "two cards with half the experts: VRAM");
    check(!belongs({large(1700, 0.5, kFast), large(1470, 0.5, kSlow)}), "a large model on two cards: VRAM");
    HistoryCard full = large(0, 1, kSlow);
    full.room -= 0.1 * kGib;
    check(belongs({full}), "a card that cannot hold it: RAM");
}

}  // namespace

int main(int argc, char** argv) {
    placements();
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("SKIP: no CUDA device\n");
        return fails == 0 ? 77 : 1;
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
    refused(stream);
    for (const ext::QsaKvMode mode : {ext::QsaKvMode::F16, ext::QsaKvMode::INT8}) {
        ext::QsaShape s;
        s.n_head = H, s.n_head_kv = KV, s.head_dim = D, s.page_size = kPage;
        conversation(*device, stream, mode, History::least_places(s, kCap));
        conversation(*device, stream, mode, 5120);
    }
    std::printf("RESULT: %s (%d checks, %d failed)\n", fails == 0 ? "PASS" : "FAIL", checks, fails);
    return fails == 0 ? 0 : 1;
}
