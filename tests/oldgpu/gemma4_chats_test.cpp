// tests/oldgpu/gemma4_chats_test.cpp - several conversations in one runtime on the cards, over a small made-up model with
// routed experts of which some are in RAM: each one's logits are those it has in a runtime of its own whoever shares its
// passes, a checkpoint that is on its way while a pass writes over its rings has the bytes of its call, one that is cancelled
// leaves the others as they were, and one that leaves the card gives its room to them. Needs a GPU; with two the layers are
// also divided, so that each card in turn is the one whose room the conversations share.
#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/device.hpp"
#include "models/gemma4/oldgpu/stage.hpp"
#include "oldgpu/growing_kv.hpp"
#include "oldgpu/row_experts.hpp"
#include "oldgpu/staged_model.hpp"
#include "random_blocks.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <set>
#include <thread>
#include <vector>

namespace {
using namespace basalt;
using models::gemma4::Pack;
using models::gemma4::oldgpu::Stage;
using backend::QuantFormat;

constexpr int64_t kContext = 8192;
constexpr int kChunk = 1024, kWindow = 4;

int failures = 0;
bool check(bool ok, const std::string& what, const std::string& why = {}) {
    std::printf("  %s %s%s\n", ok ? "ok  " : "FAIL", what.c_str(), ok || why.empty() ? "" : (": " + why).c_str());
    failures += !ok;
    return ok;
}

/// A model of five layers, three of them with a window that its prompts are longer than.
struct Toy {
    Pack pack;
    std::vector<uint8_t> file;
    std::string path = (std::filesystem::temp_directory_path() / ("gemma4_chats_" + std::to_string(std::random_device{}()))).string();
    std::mt19937 rng{7};

    Toy() {
        auto& g = pack.geo;
        g.n_layers = 5, g.n_embd = 512, g.n_vocab = 1024, g.n_ff = 1024;
        g.n_head = 4, g.n_kv_swa = 2, g.n_kv_full = 1, g.hd_swa = 256, g.hd_full = 512, g.window = 256;
        g.partial_rotary = 0.25f, g.softcap = 30.0f, g.embed_scale = 22.6f;
        g.n_expert = 96, g.n_used = 4, g.n_ff_exp = 256, g.context_length = kContext;
        g.swa = {true, true, false, true, false};
        const int64_t E = g.n_embd;
        matrix("token_embd.weight", g.n_vocab, E), floats("output_norm.weight", E, 1.0f);
        for (int l = 0; l < g.n_layers; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            const auto sh = g.shape(l);
            const int64_t qd = int64_t{sh.n_head} * sh.hd, kd = int64_t{sh.n_kv} * sh.hd;
            matrix(b + "attn_q.weight", qd, E), matrix(b + "attn_k.weight", kd, E), matrix(b + "attn_v.weight", kd, E), matrix(b + "attn_output.weight", E, qd);
            matrix(b + "ffn_gate.weight", g.n_ff, E), matrix(b + "ffn_up.weight", g.n_ff, E), matrix(b + "ffn_down.weight", E, g.n_ff);
            floats(b + "attn_q_norm.weight", sh.hd, 1.0f), floats(b + "attn_k_norm.weight", sh.hd, 1.0f);
            for (const char* n : {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm", "post_ffw_norm_1", "post_ffw_norm_2", "pre_ffw_norm_2"}) floats(b + n + ".weight", E, 1.0f);
            floats(b + "layer_scalar", 1, 1.0f), floats(b + "ffn_gate_inp.weight", int64_t{g.n_expert} * E, 0.0f);
        }
        const uint64_t from = file.size(), up = oldgpu_test::row_bytes(QuantFormat::Q4_0, E) * g.n_ff_exp, down = oldgpu_test::row_bytes(QuantFormat::Q8_0, g.n_ff_exp) * E;
        const uint64_t blob = 2 * up + down + basalt::oldgpu::scale_tail(static_cast<int>(QuantFormat::Q4_0), static_cast<int>(QuantFormat::Q8_0));
        for (int l = 0; l < g.n_layers; ++l) {
            pack.experts.push_back({static_cast<int>(QuantFormat::Q4_0), static_cast<int>(QuantFormat::Q8_0), file.size() - from, blob});
            for (int e = 0; e < g.n_expert; ++e) {
                const size_t at = file.size();
                put(oldgpu_test::random_rows(QuantFormat::Q4_0, 2 * int64_t{g.n_ff_exp}, E, rng())), put(oldgpu_test::random_rows(QuantFormat::Q8_0, E, g.n_ff_exp, rng()));
                file.resize(at + blob);
            }
        }
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
        pack.experts_range = core::FileRange(path, from, file.size() - from);
    }
    ~Toy() {
        std::error_code e;
        std::filesystem::remove(path, e);
    }

private:
    void put(const std::vector<uint8_t>& v) { file.insert(file.end(), v.begin(), v.end()); }
    void name(const std::string& n, int type, size_t from) { pack.tensors[n] = {n, type, {}, from, file.size() - from}, file.resize((file.size() + 63) / 64 * 64); }
    void matrix(const std::string& n, int64_t rows, int64_t cols) {
        const size_t from = file.size();
        put(oldgpu_test::random_rows(QuantFormat::Q8_0, rows, cols, rng()));
        name(n, static_cast<int>(QuantFormat::Q8_0), from);
    }
    void floats(const std::string& n, int64_t count, float mean) {
        std::normal_distribution<float> d(mean, 0.1f);
        std::vector<uint8_t> v(static_cast<size_t>(count) * 4);
        for (int64_t i = 0; i < count; ++i) {
            const float x = d(rng);
            std::memcpy(v.data() + i * 4, &x, 4);
        }
        const size_t from = file.size();
        put(v);
        name(n, static_cast<int>(QuantFormat::F32), from);
    }
};

class Runtime final : public basalt::oldgpu::Staged<Stage> {
public:
    /// `held`: of the experts, beside the room that the K/V and long chunks take of them; below 0: less than that room.
    /// `cut`: the first layer of the second card, if there is one.
    bool open(const Toy& toy, int chats, const std::vector<int>& devices, int cut, double held) {
        const auto& g = toy.pack.geo;
        Stage::Setup a;
        a.pack = &toy.pack, a.file = toy.file.data();
        a.last = g.n_layers, a.context = kContext, a.chunk = kChunk, a.window = kWindow, a.chats = chats;
        a.half_cores = core::devices_tensor_cores(devices);
        a.least_cc = 1000;
        for (const int d : devices) {
            cudaDeviceProp p;
            if (cudaGetDeviceProperties(&p, d) != cudaSuccess) return false;
            a.least_cc = std::min(a.least_cc, p.major * 10 + p.minor);
        }
        for (int e = 0; e < g.n_expert; ++e)
            for (int l = 0; l < g.n_layers; ++l) a.ranked.emplace_back(l, e);
        a.device = devices.front();
        Stage::Setup b = a;
        if (devices.size() > 1) a.last = b.first = cut, b.device = devices[1];
        for (Stage::Setup* s : {&a, &b}) {
            Stage::Need n;
            size_t free = 0, all = 0;
            cudaSetDevice(s->device);
            if (!Stage::need(*s, n, err_) || cudaMemGetInfo(&free, &all) != cudaSuccess) return false;
            const uint64_t taken = n.kv_start + n.weights + n.buffers + static_cast<uint64_t>(static_cast<int64_t>(held * static_cast<double>(n.expert_bytes)));
            s->keep_free = free > taken ? free - taken : 0;
        }
        cudaSetDevice(a.device);
        context_ = kContext, chunk_ = kChunk, window_ = kWindow;
        if (!open_stages(a, devices.size() > 1 ? &b : nullptr, static_cast<size_t>(kChunk) * static_cast<size_t>(g.n_embd), err_)) return false;
        open_chats(chats);
        vocab_ = g.n_vocab;
        return true;
    }
    int64_t vocab() const override { return vocab_; }
    Stage& stage(size_t i) { return *stages_[i]; }
    size_t stages() const { return stages_.size(); }
    /// Some experts have a place on the cards, and some have none.
    bool shares() const {
        int64_t n = 0, all = 0;
        for (const Stage* t : stages_) n += t->experts().slots(), all += t->experts().total();
        std::printf("  %lld of %lld experts have a place\n", static_cast<long long>(n), static_cast<long long>(all));
        return n > 0 && n < all;
    }

private:
    int64_t vocab_ = 0;
};

std::vector<int32_t> text(int chat, int n) {
    std::vector<int32_t> t(static_cast<size_t>(n));
    std::mt19937 rng(static_cast<unsigned>(chat) + 100);
    for (int32_t& x : t) x = static_cast<int32_t>(rng() % 1024);
    return t;
}

bool read(Runtime& m, const std::vector<int32_t>& t, std::vector<float>& out) {
    m.reading(static_cast<int64_t>(t.size()), t.size() > 64);
    int last = 0;
    for (size_t at = 0; at < t.size(); at += static_cast<size_t>(last)) {
        last = static_cast<int>(std::min(t.size() - at, static_cast<size_t>(kChunk)));
        if (at + static_cast<size_t>(last) < t.size()) m.no_logits();
        if (!m.feed(t.data() + at, last, true)) return false;
    }
    return m.settle() && m.logits(last - 1, out);
}

bool same(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0; }

/// The current conversation's rings on stage `i`, now.
std::vector<uint8_t> rings(Runtime& m, size_t i, std::vector<core::DeviceRegion>& r) {
    r.clear();
    Stage& s = m.stage(i);
    s.running_state(r);
    size_t bytes = 0, at = 0;
    for (const core::DeviceRegion& x : r) bytes += x.bytes;
    std::vector<uint8_t> v(bytes);
    std::string err;
    cudaSetDevice(s.device());
    if (!s.drain(err)) return {};
    for (const core::DeviceRegion& x : r) cudaMemcpy(v.data() + at, x.dev, x.bytes, cudaMemcpyDeviceToHost), at += x.bytes;
    return v;
}

/// `cut`, `held`: Runtime::open's. `shares`: the card with experts enough for the conversations' K/V to grow into their places, one
/// whole context's room for all. On a card with fewer every conversation has its whole K/V from the start, and none is refused.
void run(const Toy& toy, const std::vector<int>& devices, int cut, int shares, double held = 0.0) {
    constexpr int kChats = 4;
    const int prompt[kChats] = {1500, 40, 700, 130};
    Runtime m, alone[kChats];
    if (!check(m.open(toy, kChats, devices, cut, held) && m.shares(), "four conversations open", m.error())) return;
    std::vector<float> got, want;
    bool ok = true;
    for (int c = 0; c < kChats; ++c) {
        ok = check(alone[c].open(toy, 1, devices, cut, 0.05 * c), "one opens", alone[c].error()) && ok;
        ok = ok && read(alone[c], text(c, prompt[c]), want) && m.select(c) && read(m, text(c, prompt[c]), got) && same(got, want) && std::set<float>(got.begin(), got.end()).size() > got.size() / 2;   // not all at the cap
    }
    if (!check(ok, "each prompt has the logits it has alone", m.error())) return;

    int64_t written[kChats] = {};
    const auto next = [&](int c) { return static_cast<int32_t>((c * 311 + written[c] * 173) % 1024); };
    const auto pass = [&](const std::vector<int>& who, bool with_alone = true) {
        std::vector<int32_t> tokens;
        std::vector<model::SlotRows> rows;
        for (const int c : who) tokens.push_back(next(c));
        for (size_t i = 0; i < who.size(); ++i) rows.push_back({who[i], &tokens[i], 1});
        bool fine = m.feed_slots(rows);
        for (size_t i = 0; i < who.size() && fine && with_alone; ++i) {
            const int c = who[i];
            fine = m.select(c) && m.logits(0, got) && alone[c].feed(&tokens[i], 1, false) && alone[c].logits(0, want) && same(got, want);
            ++written[c];
        }
        return fine;
    };
    std::mt19937 rng(5);
    std::vector<int> who = {0, 1, 2, 3};
    for (int i = 0; i < 80 && ok; ++i) {
        std::shuffle(who.begin(), who.end(), rng);
        ok = pass({who.begin(), who.begin() + 1 + static_cast<int>(rng() % 4)});
    }
    check(ok, "80 passes of one to four conversations in any order have the logits of each alone", m.error());

    // cancelled between two passes: the others write on, and its next turn is read while they do
    const auto turn = [&](int c, const std::vector<int32_t>& t) { return m.select(c) && read(m, t, got) && read(alone[c], t, want) && same(got, want); };
    ok = ok && pass({0, 1, 2, 3}) && pass({3, 0, 1}) && pass({1, 0, 3}) && turn(2, text(7, 600)) && pass({2, 0, 3, 1});
    check(ok, "a conversation cancelled between two passes leaves the others as alone and has its next turn", m.error());
    // cancelled inside a chunk of its read: what it had is lost, the others' is not
    std::atomic<int> asked{0};
    m.stop_when([&] { return ++asked > 2; });
    ok = ok && m.select(2) && !read(m, text(8, 2000), got) && m.error() == model::kReadStopped;
    m.stop_when({});
    ok = ok && m.settle() && pass({1, 3, 0}) && m.select(2) && (m.trim(0), m.reset()) && alone[2].reset() && turn(2, text(8, 700)) && pass({0, 2, 1, 3});
    check(ok, "one whose read is stopped inside a chunk does too, and a new one takes its place", m.error());

    // a window of one between the passes, and cut
    const std::vector<int32_t> w = {7, 77, 777, 1007};
    ok = ok && m.select(1) && m.feed(w.data(), 4, false) && m.keep(m.position() - 2) && alone[1].feed(w.data(), 2, false) && m.logits(1, got) && alone[1].logits(1, want) && same(got, want);
    check(ok && pass({2, 1, 0}) && pass({1, 3}), "a window that is cut leaves its conversation as alone");

    // conversation 0's checkpoint begins its copy only when the next pass is queued, or waits for it
    std::vector<std::vector<core::DeviceRegion>> regions(m.stages());
    std::vector<std::vector<uint8_t>> was;
    std::vector<uint8_t*> saved;
    std::atomic<bool> shut{true};
    std::string err;
    ok = m.select(0);
    const int64_t at = m.position();
    for (size_t i = 0; i < m.stages(); ++i) {
        was.push_back(rings(m, i, regions[i]));
        saved.push_back(nullptr);
        cudaHostAlloc(reinterpret_cast<void**>(&saved[i]), was[i].size(), cudaHostAllocPortable);
        core::LeavingState& leaving = *m.stage(i).leaving();
        cudaSetDevice(devices[i]);
        const cudaStream_t copies = leaving.stream(err);
        ok = ok && copies != nullptr &&
             cudaLaunchHostFunc(copies, [](void* p) { while (static_cast<std::atomic<bool>*>(p)->load()) std::this_thread::yield(); }, &shut) == cudaSuccess &&
             leaving.start({saved[i], regions[i]}, m.stage(i).stream(), err);
    }
    std::thread opens([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
        shut = false;
    });
    ok = ok && pass({0, 2, 3});   // the stages end on another conversation
    opens.join();
    std::vector<float> first;
    for (size_t i = 0; i < m.stages(); ++i) {
        std::vector<core::DeviceRegion> r;
        cudaSetDevice(devices[i]);
        ok = m.stage(i).leaving()->finish(err) && ok;
        ok = ok && m.select(0) && std::memcmp(saved[i], was[i].data(), was[i].size()) == 0 && rings(m, i, r) != was[i];
    }
    check(ok, "a checkpoint has the state of its call, though a pass of several wrote over it", err);
    // and the conversation goes on from it as it did
    --written[0];
    const int32_t again = next(0);
    ok = ok && m.select(0) && m.logits(0, first);
    ok = ok && m.settle();
    for (size_t i = 0; i < m.stages(); ++i) {
        size_t b = 0;
        cudaSetDevice(devices[i]);
        ok = ok && m.stage(i).drain(err);
        for (const core::DeviceRegion& x : regions[i]) cudaMemcpy(x.dev, saved[i] + b, x.bytes, cudaMemcpyHostToDevice), b += x.bytes;
        cudaFreeHost(saved[i]);
    }
    m.restored(at);
    ok = ok && m.feed(&again, 1, false) && m.logits(0, got) && same(got, first);
    ++written[0];
    check(ok, "and brought back it goes on with the same logits");

    // one context's room for all of them
    ok = m.select(0) && m.hold(7000) && m.select(1);
    const bool refused = ok && !m.hold(5000) && m.refused();
    ok = refused && m.error().find("on CUDA" + std::to_string(shares) + ":") != std::string::npos;
    check(ok, "a conversation is refused the room another one has on card " + std::to_string(shares), refused ? m.error() : "it was not refused");
    ok = ok && m.select(0) && (m.trim(0), m.select(1)) && m.hold(5000);
    check(ok, "and has it once that one left the card", m.error());
    for (int i = 0; i < 20 && ok; ++i) ok = pass({1, 3, 2});
    check(ok, "the others write on with the logits of each alone", m.error());
    ok = ok && m.select(0) && m.reset() && alone[0].reset() && read(m, text(9, 900), got) && read(alone[0], text(9, 900), want) && same(got, want) && pass({3, 0});
    check(ok, "and a new conversation in its place too", m.error());
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return std::puts("no CUDA device: skipped"), 77;
    const Toy toy;
    for (int d = 0; d < n; ++d) std::printf("card %d\n", d), run(toy, {d}, 0, d);
    // the K/V of layers 2 and 4 grows: both on the second card, with room for not quite all of its experts; then one on each
    // card, where the second one's experts are too few to share
    if (n > 1) std::printf("cards 0 and 1, cut at layer 1\n"), run(toy, {0, 1}, 1, 1, -0.25);
    if (n > 1) std::printf("cards 0 and 1, cut at layer 3\n"), run(toy, {0, 1}, 3, 0);
    std::puts(failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
