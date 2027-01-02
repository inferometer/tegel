// tests/oldgpu/dflash2_test.cpp - the block drafter's context from small made-up weights: a forward that brings more rows than the
// drafter projects at once writes nothing behind its buffer for a tap, and leaves the cells of the same rows given piece by piece,
// also where the caller lends no room for them.
// With all taps from this card, and with the first ones from another. A down matrix is cut only where one product takes its parts. A ring
// little longer than the window gives the drafts of a long one. A head's columns without a token are never drafted. A pass over the rows of two
// conversations waits for a checkpoint of either. On every visible card; exit 77 without one.
#include "basalt/kernels/f16_bits.hpp"
#include "oldgpu/dflash2.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::oldgpu {
/// Gives the drafter another buffer for a tap's rows.
struct Dflash2Test {
    static float* swap_tap(Dflash2& d, float* to) { return std::exchange(d.tmp_, to); }
    static const Dense::Sum& down(const Dflash2& d) { return d.layers_.front().down; }
};
}  // namespace basalt::oldgpu

namespace {
using namespace basalt::oldgpu;

constexpr int kF32 = 0, kQ8_0 = 8, kHalf = 30;   // kHalf: BF16
constexpr int E = 256, kVocab = 300, kRank = 256, kFf = 512, kTaps = 3, kLayers = 2;
constexpr int kPiece = 64, kRows = 2 * kPiece, kChunk = 4 * kPiece;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) ++failures;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}
void must(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL %s\n", what.c_str());
    std::exit(1);
}
void cu(cudaError_t e, const char* what) { must(e == cudaSuccess, std::string(what) + ": " + cudaGetErrorString(e)); }

std::mt19937 rng(28);
std::vector<float> normal(size_t n, float spread) {
    std::normal_distribution<float> bell(0.0f, spread);
    std::vector<float> v(n);
    for (float& x : v) x = bell(rng);
    return v;
}

struct Weights {
    struct Tensor { int type; std::vector<uint8_t> bytes; };
    std::map<std::string, Tensor> all;
    void add(const std::string& name, int type, size_t n) {
        const std::vector<float> v = normal(n, 0.06f);
        Tensor& t = all[name];
        t.type = type;
        if (type == kF32) t.bytes.resize(4 * n), std::memcpy(t.bytes.data(), v.data(), 4 * n);
        for (size_t i = 0; type == kHalf && i < n; ++i) {
            uint32_t bits;
            std::memcpy(&bits, &v[i], 4);
            t.bytes.push_back(static_cast<uint8_t>(bits >> 16)), t.bytes.push_back(static_cast<uint8_t>(bits >> 24));
        }
        for (size_t i = 0; type == kQ8_0 && i < n; ++i) {   // blocks of 32: an FP16 step, then the codes
            const uint16_t step = basalt::kernels::f16_from_f32(0.001f);
            if (i % 32 == 0) t.bytes.push_back(static_cast<uint8_t>(step)), t.bytes.push_back(static_cast<uint8_t>(step >> 8));
            t.bytes.push_back(static_cast<uint8_t>(static_cast<int8_t>(std::clamp(v[i] * 1000.0f, -127.0f, 127.0f))));
        }
    }
    explicit Weights(int type, int ff = kFf) {
        for (int j = 0; j < kTaps; ++j) add("fc." + std::to_string(j) + ".weight", type, E * E);
        for (const char* n : {"hidden_norm.weight", "norm.weight"}) add(n, kF32, E);
        add("selector.hidden.weight", kHalf, E * kRank);
        add("head.weight", kHalf, E * kVocab);   // the target's
        for (const char* n : {"selector.pred", "selector.succ"}) add(n, kHalf, kRank * kVocab);
        for (int i = 0; i < kLayers; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            add(b + "attn_q.weight", type, E * 512), add(b + "attn_k.weight", type, E * 128), add(b + "attn_v.weight", type, E * 128);
            add(b + "attn_output.weight", type, 512 * E), add(b + "ffn_down.weight", type, static_cast<size_t>(ff) * E);
            for (const char* n : {"ffn_gate.weight", "ffn_up.weight"}) add(b + n, type, static_cast<size_t>(ff) * E);
            for (const char* n : {"attn_conv.weight", "ffn_conv.weight"}) add(b + n, kHalf, E * 64);
            for (const char* n : {"attn_norm.weight", "post_attention_norm.weight"}) add(b + n, kF32, E);
            for (const char* n : {"attn_q_norm.weight", "attn_k_norm.weight"}) add(b + n, kF32, 128);
            for (const char* n : {"attn_conv.base", "ffn_conv.base"}) add(b + n, kF32, 4 * E);
        }
    }
};

Dflash2::Setup setup(const Weights& w, int device, cudaStream_t stream, int crossing) {
    Dflash2::Setup s;
    Dflash2Shape& d = s.shape;
    d.layers = kLayers, d.block = 8, d.n_head = 4, d.n_kv = 1, d.hd = 128, d.n_ff = kFf, d.window = 512, d.conv_group = 16, d.rank = kRank, d.top_k = 16;
    d.taps = kTaps, d.rope_base = 1e6f, d.width = E, d.vocab = kVocab;
    s.pack = [&w](const std::string& name, PackTensor& out) {
        const auto at = w.all.find(name);
        if (at == w.all.end()) return false;
        out.type = at->second.type, out.at = at->second.bytes.data(), out.bytes = at->second.bytes.size();
        return true;
    };
    s.context = 2048, s.chunk = kChunk, s.piece = kPiece, s.device = device, s.stream = stream, s.crossing = crossing;
    s.embed = [](const int32_t*, int rows, float* out, std::string&) { return std::fill_n(out, static_cast<size_t>(rows) * E, 0.5f), true; };
    return s;
}

/// The bytes of all cells.
std::vector<uint8_t> context(const Dflash2& d, cudaStream_t stream) {
    cu(cudaStreamSynchronize(stream), "the drafter's work");
    std::vector<basalt::core::DeviceRegion> rings;
    d.rings(rings);
    std::vector<uint8_t> all;
    for (const auto& r : rings) {
        all.resize(all.size() + r.bytes);
        cu(cudaMemcpy(all.data() + all.size() - r.bytes, r.dev, r.bytes, cudaMemcpyDeviceToHost), "cells");
    }
    return all;
}

/// Two forwards of kRows rows, the taps `step` rows at a time; the first `crossing` taps by way of host memory.
std::vector<uint8_t> read(Dflash2& d, const std::vector<float*>& taps, int step, int crossing, float* spare, cudaStream_t stream, cudaStream_t other) {
    std::string err;
    for (int f = 0; f < 2; ++f) {
        const auto give = [&](int j) {
            for (int r = 0; r < kRows; r += step)
                must(d.tap(j, taps[static_cast<size_t>(j)] + static_cast<size_t>(f * kRows + r) * E, r, step, false, j < crossing ? other : nullptr, f, err), "tap: " + err);
        };
        for (int j = 0; j < crossing; ++j) give(j);
        cu(cudaStreamSynchronize(other), "the other card's rows");
        must(d.begin(kRows, false, nullptr, spare, f, err), "begin: " + err);
        for (int j = crossing; j < kTaps; ++j) give(j);
        must(d.commit(kRows, f * kRows, false, err), "commit: " + err);
    }
    return context(d, stream);
}

void long_forwards(int device, int type, int crossing) {
    const std::string name = std::string(type == kHalf ? "BF16" : "Q8_0") + ", " + std::to_string(crossing) + " of " + std::to_string(kTaps) + " taps from another card: ";
    cudaStream_t stream = nullptr, other = nullptr;
    cu(cudaStreamCreate(&stream), "stream"), cu(cudaStreamCreate(&other), "stream");
    constexpr size_t kTap = static_cast<size_t>(kPiece) * E, kAll = 2 * static_cast<size_t>(kRows) * E;
    constexpr uint8_t kMark = 0xA5;
    std::vector<float*> taps(kTaps);
    float *spare = nullptr, *mine = nullptr;
    for (float*& t : taps) {
        const std::vector<float> x = normal(kAll, 1.0f);
        cu(cudaMalloc(reinterpret_cast<void**>(&t), kAll * 4), "rows");
        cu(cudaMemcpy(t, x.data(), kAll * 4, cudaMemcpyHostToDevice), "rows");
    }
    cu(cudaMalloc(reinterpret_cast<void**>(&spare), static_cast<size_t>(kRows) * E * 4), "rows");
    cu(cudaMalloc(reinterpret_cast<void**>(&mine), 3 * kTap * 4), "a tap's rows");   // a piece, and marks for the rest of a forward and more
    cu(cudaMemset(mine, kMark, 3 * kTap * 4), "marks");
    {
        const Weights w(type);
        Dflash2 whole, pieces;
        std::string err;
        must(whole.open(setup(w, device, stream, crossing), err) && pieces.open(setup(w, device, stream, crossing), err), name + "open: " + err);
        float* const own = Dflash2Test::swap_tap(whole, mine);
        const std::vector<uint8_t> got = read(whole, taps, kRows, crossing, spare, stream, other), want = read(pieces, taps, kPiece, crossing, spare, stream, other);
        Dflash2Test::swap_tap(whole, own);
        std::vector<uint8_t> marks(3 * kTap * 4);
        cu(cudaMemcpy(marks.data(), mine, marks.size(), cudaMemcpyDeviceToHost), "marks");
        const auto behind = marks.begin() + static_cast<std::ptrdiff_t>(kTap * 4);
        check(std::any_of(marks.begin(), behind, [](uint8_t b) { return b != kMark; }), name + "a piece of a tap's rows went through the buffer");
        check(std::all_of(behind, marks.end(), [](uint8_t b) { return b == kMark; }), name + "nothing is written behind the buffer");
        check(std::any_of(want.begin(), want.end(), [](uint8_t b) { return b != 0; }), name + "the context has cells");
        check(got == want, name + "the context of the rows given piece by piece");
        if (crossing == kTaps) {
            Dflash2 roomless;
            Dflash2::Setup s = setup(w, device, stream, crossing);
            s.hold = kPiece / 4;   // of three taps: less than a piece, and no divisor of a forward
            must(roomless.open(s, err), name + "open: " + err);
            check(read(roomless, taps, kRows, crossing, nullptr, stream, other) == want, name + "the same context without room of the caller's");
        }
    }
    for (float* t : taps) cudaFree(t);
    cudaFree(spare), cudaFree(mine), cudaStreamDestroy(stream), cudaStreamDestroy(other);
}

/// A down matrix with room for parts is cut only where the card takes them as one product.
void down_parts(int device, int type, bool half_cores) {
    const std::string name = std::string(type == kHalf ? "BF16" : "Q8_0") + (half_cores ? "" : ", a card of the run without FP16 cores") + ": ";
    constexpr int kWide = 4096;
    cudaStream_t stream = nullptr;
    cu(cudaStreamCreate(&stream), "stream");
    {
        const Weights w(type, kWide);
        Dflash2::Setup s = setup(w, device, stream, 0);
        s.shape.n_ff = kWide, s.half_cores = half_cores;
        Dflash2 d;
        std::string err;
        must(d.open(s, err), name + "open: " + err);
        const Dense::Sum& down = Dflash2Test::down(d);
        const bool cut = type != kHalf && half_cores;
        check(down.parts.size() == (cut ? 2 : 1) && down.one == cut, name + (cut ? "the down matrix goes as one product of two parts" : "the down matrix stays whole"));
    }
    cudaStreamDestroy(stream);
}

/// A ring just longer than the window gives the drafts of a ring twice as long, also where the window lies across its end and
/// where the last rows of a forward were dropped.
void short_ring(int device, int type) {
    const std::string name = std::string(type == kHalf ? "BF16" : "Q8_0") + ": ";
    constexpr int kWindow = 2048, kStep = 128, kDropped = 3, kMost = 5120;
    cudaStream_t stream = nullptr;
    cu(cudaStreamCreate(&stream), "stream");
    std::vector<float*> taps(kTaps);
    for (float*& t : taps) {
        const std::vector<float> x = normal(static_cast<size_t>(kMost) * E, 1.0f);
        cu(cudaMalloc(reinterpret_cast<void**>(&t), x.size() * 4), "rows");
        cu(cudaMemcpy(t, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "rows");
    }
    {
        const Weights w(type);
        std::string err;
        Memory own;
        Matrix head;
        own.device = device;
        Dflash2 near, far;
        for (Dflash2* d : {&near, &far}) {
            Dflash2::Setup s = setup(w, device, stream, 0);
            if (d == &near) must(own.matrix(s.pack, "head.weight", kVocab, E, head, err), "the head: " + err);
            s.shape.window = kWindow, s.context = kMost + kStep, s.chunk = d == &near ? kStep : 2 * kWindow, s.head = &head;
            must(d->open(s, err), name + "open: " + err);
        }
        check(near.cells() == kWindow + 256 && far.cells() >= 2 * kWindow, name + "the rings' lengths");
        int at = 0;
        for (const int stop : {1000, 2048, 2304, 2310, 3000, 4351, 4608, kMost}) {
            for (; at < stop; at = std::min(stop, at + kStep))
                for (Dflash2* d : {&near, &far}) {
                    const int n = std::min(kStep, stop - at);
                    must(d->begin(n, false, nullptr, nullptr, 0, err), "begin: " + err);
                    for (int j = 0; j < kTaps; ++j) must(d->tap(j, taps[static_cast<size_t>(j)] + static_cast<size_t>(at) * E, 0, n, false, nullptr, 0, err), "tap: " + err);
                    must(d->commit(n, at, false, err), "commit: " + err);
                }
            for (const int pos : {stop, stop - kDropped}) {
                int32_t ids[2][8] = {};
                float chance[2][8] = {};
                int made[2] = {};
                must(near.draft(7, pos, 7, ids[0], chance[0], made[0], err) && far.draft(7, pos, 7, ids[1], chance[1], made[1], err), "draft: " + err);
                check(made[0] == 7 && made[1] == 7 && std::memcmp(ids[0], ids[1], sizeof ids[0]) == 0 && std::memcmp(chance[0], chance[1], sizeof chance[0]) == 0,
                      name + "the drafts after " + std::to_string(pos) + " rows" + (pos < stop ? ", some dropped" : ""));
            }
            at = stop - kDropped;   // the drafts' own cells lie on the rows from there on
        }
    }
    for (float* t : taps) cudaFree(t);
    cudaStreamDestroy(stream);
}

/// Two conversations in one drafter, a forward of one in between and rows of both in one forward, leave the contexts and make
/// the drafts that a drafter of its own has for each.
void two_chats(int device, int type) {
    const std::string name = std::string(type == kHalf ? "BF16" : "Q8_0") + ", two conversations: ";
    constexpr int kLong = 128, kTogether = 40, kAll = kLong + kTogether + 8;
    cudaStream_t stream = nullptr;
    cu(cudaStreamCreate(&stream), "stream");
    std::vector<float*> taps[2];
    for (std::vector<float*>& of : taps)
        for (int j = 0; j < kTaps; ++j) {
            const std::vector<float> x = normal(static_cast<size_t>(kAll) * E, 1.0f);
            cu(cudaMalloc(reinterpret_cast<void**>(&of.emplace_back()), x.size() * 4), "rows");
            cu(cudaMemcpy(of.back(), x.data(), x.size() * 4, cudaMemcpyHostToDevice), "rows");
        }
    {
        const Weights w(type);
        std::string err;
        Memory own;
        Matrix head;
        own.device = device;
        must(own.matrix(setup(w, device, stream, 0).pack, "head.weight", kVocab, E, head, err), "the head: " + err);
        Dflash2 both, alone[2];
        for (Dflash2* d : {&both, &alone[0], &alone[1]}) {
            Dflash2::Setup s = setup(w, device, stream, 0);
            s.head = &head, s.hold = 64, s.chats = d == &both ? 2 : 1;
            must(d->open(s, err), name + "open: " + err);
        }
        const auto rows = [&](Dflash2& d, int chat, int at, int n) {
            must(d.begin(n, false, nullptr, nullptr, 0, err), "begin: " + err);
            for (int j = 0; j < kTaps; ++j) must(d.tap(j, taps[chat][static_cast<size_t>(j)] + static_cast<size_t>(at) * E, 0, n, false, nullptr, 0, err), "tap: " + err);
            must(d.commit(n, at, false, err), "commit: " + err);
        };
        for (const int c : {0, 1}) {   // the second starts later: its positions are others
            const int first = 32 * c;
            both.select(c);
            for (Dflash2* d : {&both, &alone[c]}) d->forget(first), rows(*d, c, first, kLong - first);
        }
        for (int at = kLong; at < kLong + kTogether; ++at) {
            must(both.begin(2, false, nullptr, nullptr, 0, err), "begin: " + err);
            for (int j = 0; j < kTaps; ++j)
                for (const int c : {0, 1}) must(both.tap(j, taps[c][static_cast<size_t>(j)] + static_cast<size_t>(at) * E, c, 1, false, nullptr, 0, err), "tap: " + err);
            must(both.commit({{0, at}, {1, at}}, false, err), "commit: " + err);
            for (const int c : {0, 1}) rows(alone[c], c, at, 1);
        }
        // the first one's window loses its last rows, with rows of the other waiting beside it
        both.select(0);
        for (Dflash2* d : {&both, &alone[0]}) rows(*d, 0, kLong + kTogether, 8), d->drop(kLong + kTogether + 3);
        both.select(1);
        for (Dflash2* d : {&both, &alone[1]}) rows(*d, 1, kLong + kTogether, 8);
        for (const int c : {0, 1}) {
            const int pos = kLong + kTogether + (c == 0 ? 3 : 8);
            int32_t ids[2][8] = {};
            float chance[2][8] = {};
            int made[2] = {};
            both.select(c);
            must(both.settle(err) && alone[c].settle(err), "settle: " + err);
            check(context(both, stream) == context(alone[c], stream), name + "the context of number " + std::to_string(c + 1));
            must(both.draft(7, pos, 7, ids[0], chance[0], made[0], err) && alone[c].draft(7, pos, 7, ids[1], chance[1], made[1], err), "draft: " + err);
            check(made[0] == 7 && made[1] == 7 && std::memcmp(ids[0], ids[1], sizeof ids[0]) == 0 && std::memcmp(chance[0], chance[1], sizeof chance[0]) == 0,
                  name + "the drafts of number " + std::to_string(c + 1));
        }
    }
    for (std::vector<float*>& of : taps)
        for (float* t : of) cudaFree(t);
    cudaStreamDestroy(stream);
}

/// While a checkpoint of one conversation's context waits to leave the card, a pass writes a row of both, and the other one is the
/// current: the checkpoint has the context as it was at the call. `hold`: the rows join when the waiting ones are settled.
void checkpoint_beside_a_pass(int device, int hold) {
    constexpr int kFirst = 64;
    cudaStream_t stream = nullptr;
    cu(cudaStreamCreate(&stream), "stream");
    std::vector<float*> taps(kTaps);
    for (float*& t : taps) {
        const std::vector<float> x = normal(static_cast<size_t>(kFirst) * E, 1.0f);
        cu(cudaMalloc(reinterpret_cast<void**>(&t), x.size() * 4), "rows");
        cu(cudaMemcpy(t, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "rows");
    }
    {
        const Weights w(kHalf);
        std::string err;
        Memory own;
        Matrix head;
        basalt::core::LeavingState leaving;
        Dflash2 d;
        Dflash2::Setup s = setup(w, device, stream, 0);
        own.device = device;
        must(own.matrix(s.pack, "head.weight", kVocab, E, head, err), "the head: " + err);
        s.head = &head, s.hold = hold, s.chats = 2, s.leaving = &leaving;
        must(d.open(s, err), "open: " + err);
        const auto tap = [&](int rows) {
            must(d.begin(rows, false, nullptr, nullptr, 0, err), "begin: " + err);
            for (int j = 0; j < kTaps; ++j) must(d.tap(j, taps[static_cast<size_t>(j)], 0, rows, false, nullptr, 0, err), "tap: " + err);
        };
        for (const int c : {0, 1}) {
            d.select(c), tap(kFirst);
            must(d.commit(kFirst, 0, false, err), "commit: " + err);
        }
        int64_t at = kFirst;
        for (const int saved : {0, 1}) {
            d.select(saved);
            const std::vector<uint8_t> was = context(d, stream);
            std::vector<basalt::core::DeviceRegion> regions;
            d.rings(regions);
            uint8_t* host = nullptr;
            cu(cudaHostAlloc(reinterpret_cast<void**>(&host), was.size(), cudaHostAllocDefault), "the checkpoint");
            std::atomic<bool> shut{true};
            cu(cudaLaunchHostFunc(leaving.stream(err), [](void* p) { while (static_cast<std::atomic<bool>*>(p)->load()) std::this_thread::yield(); }, &shut), "the hold");
            must(leaving.start({host, regions}, stream, err), "the checkpoint: " + err);
            std::thread opens([&] { std::this_thread::sleep_for(std::chrono::milliseconds(200)), shut.store(false); });
            d.select(1 - saved), tap(2);
            const bool ran = d.commit({{0, at}, {1, at}}, false, err) && d.settle(err);
            opens.join();
            must(ran && leaving.finish(err), "a pass of both: " + err);
            d.select(saved);
            check(context(d, stream) != was && std::memcmp(host, was.data(), was.size()) == 0,
                  "a checkpoint of number " + std::to_string(saved + 1) + " beside a pass of both" + (hold > 0 ? ", whose rows wait" : ""));
            cudaFreeHost(host);
            ++at;
        }
    }
    for (float* t : taps) cudaFree(t);
    cudaStreamDestroy(stream);
}

/// A score whose columns are the vocabulary and more that name no token, with the highest logits of all: the vocabulary's drafts.
void columns_without_token(int device) {
    constexpr int kTop = gqa::kTopRow / 2, kPast = gqa::kTopRow - kTop, kAll = kVocab + kPast;   // both fit the list of the best
    cudaStream_t stream = nullptr;
    cu(cudaStreamCreate(&stream), "stream");
    float* rows = nullptr;
    const std::vector<float> x = normal(static_cast<size_t>(kPiece) * E, 1.0f);
    cu(cudaMalloc(reinterpret_cast<void**>(&rows), x.size() * 4), "rows");
    cu(cudaMemcpy(rows, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "rows");
    {
        const Weights w(kHalf);
        std::string err;
        Memory own;
        Matrix head;
        Dense dense;
        std::vector<int32_t> ids(kAll, -1);
        for (int t = 0; t < kVocab; ++t) ids[static_cast<size_t>(t)] = t;
        own.device = device, own.room.rows = 8;
        Dflash2 whole, listed;
        int32_t made_ids[2][7] = {};
        float chance[2][7] = {};
        int made[2] = {};
        for (const int i : {0, 1}) {
            Dflash2& d = i == 0 ? whole : listed;
            Dflash2::Setup s = setup(w, device, stream, 0);
            s.shape.top_k = kTop;
            if (i == 0) {
                must(own.matrix(s.pack, "head.weight", kVocab, E, head, err) && dense.open(own.room, err), "the head: " + err);
                s.head = &head;
            } else {
                s.head_rows = kAll;
                s.score = [&](const float* y, int n, float* logits, int64_t& columns, const int32_t*& of, std::string& e) {
                    columns = kAll, of = ids.data();
                    return cudaMemset2DAsync(logits + kVocab, kAll * 4, 0x7e, kPast * 4, static_cast<size_t>(n), stream) == cudaSuccess && dense.run(stream, head, y, logits, n, false, e, false, kAll);
                };
            }
            must(d.open(s, err), "open: " + err);
            must(d.begin(kPiece, false, nullptr, nullptr, 0, err), "begin: " + err);
            for (int j = 0; j < kTaps; ++j) must(d.tap(j, rows, 0, kPiece, false, nullptr, 0, err), "tap: " + err);
            must(d.commit(kPiece, 0, false, err) && d.draft(7, kPiece, 7, made_ids[i], chance[i], made[i], err), "draft: " + err);
        }
        check(made[0] == 7 && made[1] == 7 && std::memcmp(made_ids[0], made_ids[1], sizeof made_ids[0]) == 0, "columns without a token are never drafted");
    }
    cudaFree(rows);
    cudaStreamDestroy(stream);
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::printf("SKIP: no CUDA device\n"), 77;
    for (int c = 0; c < cards; ++c) {
        cu(cudaSetDevice(c), "card");
        std::printf("card %d\n", c);
        int major = 0, minor = 0;
        cu(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, c), "card"), cu(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, c), "card");
        for (const int type : {kHalf, kQ8_0})
            for (const int crossing : {0, 2, kTaps}) long_forwards(c, type, crossing);
        for (const int type : {kHalf, kQ8_0}) short_ring(c, type);
        for (const int type : {kHalf, kQ8_0}) two_chats(c, type);
        for (const int hold : {0, 64}) checkpoint_beside_a_pass(c, hold);
        columns_without_token(c);
        for (const int type : {kHalf, kQ8_0})
            for (const bool half_cores : {false, true})
                if (!half_cores || major >= 8 || (major == 7 && minor >= 5)) down_parts(c, type, half_cores);
    }
    std::printf("oldgpu dflash2: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
