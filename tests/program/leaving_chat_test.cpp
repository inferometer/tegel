// tests/program/leaving_chat_test.cpp - a model writes on while a checkpoint of its state leaves the cards from where it lies
// (core/leaving_state.hpp): whatever follows the checkpoint, its bytes are the state at its position.
//
//   leaving_chat_test --model PACK [--gpu 0,1 --mtp FILE --spec N --max-running N ...]     (the program's own flags)
//
// Two checks for each thing that can follow. The copies are held up for a moment, and the bytes must be those of a copy made
// at once. Then every few MiB of the state in turn: if they changed, the model must have said so before. The second finds a
// write site that says nothing, which the first misses when the copy happens to be faster.
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/on_device.hpp"
#include "generate/run.hpp"
#include "serve/session_engine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::core {
struct LeavingStateTest {
    /// As if a copy of `part` were under way and one behind it, whose event `never` has not happened, so that nothing is over yet.
    static void watch(LeavingState& s, cudaStream_t model, DeviceRegion part, cudaEvent_t never) {
        cudaEvent_t mine = nullptr;
        cudaEventCreateWithFlags(&mine, cudaEventDisableTiming);
        kept = std::exchange(s.landed_, {mine, never});
        s.parts_ = {{static_cast<const uint8_t*>(part.dev), part.bytes, 0}, {nullptr, 0, 1}};
        s.model_ = model, s.next_ = 0;
        if (s.device_ < 0) cudaGetDevice(&s.device_);
    }
    static bool told(LeavingState& s) {
        const bool yes = s.next_ > 0;
        cudaEventDestroy(s.landed_.front());
        s.landed_ = std::exchange(kept, {}), s.parts_.clear(), s.next_ = 0;
        return yes;
    }
    static inline std::vector<cudaEvent_t> kept;
};
}  // namespace basalt::core

namespace {

using namespace basalt;
using Peek = core::LeavingStateTest;
using Clock = std::chrono::steady_clock;

int g_fail = 0;
bool g_served = false;
void check(bool ok, const std::string& what) {
    if (!ok) std::printf("FAIL %s\n", what.c_str()), std::fflush(stdout), ++g_fail;
}
void must(bool ok, const std::string& what) {
    if (!ok) std::printf("FAIL %s\n", what.c_str()), std::fflush(stdout), std::_Exit(1);
}
void must(const model::Result& r, const std::string& what) { must(r.ok(), what + ": " + r.message); }
void cuda(cudaError_t e, const std::string& what) { must(e == cudaSuccess, what + ": " + cudaGetErrorString(e)); }

struct Card {
    std::vector<core::DeviceRegion> regions;
    cudaStream_t stream = nullptr;
    int device = -1;
    core::LeavingState* leaving = nullptr;
    size_t at = 0;                       ///< of its bytes in the checkpoint
};
std::vector<Card> cards(const core::RunningState& s) {
    std::vector<Card> all;
    size_t at = s.head.size();
    const auto add = [&](const std::vector<core::DeviceRegion>& r, void* stream, int device, core::LeavingState* leaving) {
        if (r.empty()) return;
        if (device < 0) cudaGetDevice(&device);
        all.push_back({r, static_cast<cudaStream_t>(stream), device, leaving, at});
        at += core::RunningState::sum(r);
    };
    add(s.regions, s.stream, -1, s.leaving), add(s.peer_regions, s.peer_stream, s.peer_device, s.peer_leaving);
    for (const auto& c : s.further) add(c.regions, c.stream, c.device, c.leaving);
    return all;
}

/// Each card's free memory: what the driver takes after the load, for the first launch of a kernel, is seen in it.
std::string left() {
    std::string all;
    int n = 0;
    cudaGetDeviceCount(&n);
    for (int d = 0; d < n; ++d) {
        const core::OnDevice on(d);
        size_t free = 0, of = 0;
        cuda(cudaMemGetInfo(&free, &of), "free memory");
        all += (d > 0 ? " + " : ", ") + std::to_string(free >> 20);
    }
    return all + " MiB free";
}

/// Page-locked host bytes.
struct Locked {
    uint8_t* p = nullptr;
    size_t n = 0;
    explicit Locked(size_t bytes) : n(bytes) { cuda(cudaHostAlloc(reinterpret_cast<void**>(&p), bytes, cudaHostAllocPortable), "page-locked memory"); }
    ~Locked() { cudaFreeHost(p); }
    Locked(const Locked&) = delete;
    Locked& operator=(const Locked&) = delete;
};

/// A checkpoint on its way whose copies begin only `kHeld` after the call.
class Held {
public:
    static constexpr std::chrono::milliseconds kHeld{120};
    Held(const core::RunningState& s, uint8_t* host) {
        std::memcpy(host, s.head.data(), s.head.size());
        std::string err;
        for (const Card& c : cards(s)) {
            must(c.leaving != nullptr, "the model says what it writes, on every card");
            const core::OnDevice on(c.device);
            const cudaStream_t copies = c.leaving->stream(err);
            must(copies != nullptr, err);
            cuda(cudaLaunchHostFunc(copies, [](void* p) { while (static_cast<std::atomic<bool>*>(p)->load()) std::this_thread::sleep_for(std::chrono::microseconds(50)); }, &shut_), "the hold");
            all_.push_back(std::make_unique<core::CheckpointDeferral>());
            must(all_.back()->save({{host + c.at, c.regions}}, c.stream, host, err, c.leaving), err);
            must(all_.back()->pending() == host && all_.back()->capacity() == 0, "the save is on its way, without a spare");
        }
        opens_ = std::thread([this] { std::this_thread::sleep_for(kHeld), shut_.store(false); });
    }
    void land() {
        if (opens_.joinable()) opens_.join();
        std::string err;
        for (const auto& d : all_) must(d->finish(err), err);
    }
    ~Held() { land(); }

private:
    std::atomic<bool> shut_{true};
    std::vector<std::unique_ptr<core::CheckpointDeferral>> all_;
    std::thread opens_;
};

struct Chat {
    model::ModelSession& s;
    std::vector<int32_t> text;           ///< the tokens it reads and writes
    int64_t at = 0;                      ///< of the checkpoint
    core::RunningState where;            ///< its state's places there
    std::vector<uint8_t> state;

    void read(int64_t pos, int n, bool more, const std::function<bool()>& stop = {}, const std::vector<int64_t>& keep = {}, const std::function<bool(int64_t)>& kept = {}) {
        model::PrefillRequest p;
        p.tokens = text.data() + pos, p.n_tokens = n, p.pos = pos, p.total_tokens = n, p.more = more, p.stop = stop, p.keep = keep, p.kept = kept;
        must(s.prefill_chunk(p), "a read of " + std::to_string(n) + " tokens at " + std::to_string(pos));
        s.end_prompt();
    }
    void write(int64_t pos, int n, int keep) {
        std::vector<int32_t> rows(static_cast<size_t>(n));
        int32_t next = -1;
        model::DecodeRequest r;
        r.tokens = text.data() + pos, r.n_tokens = n, r.pos = pos, r.next_token = &next, r.row_tokens = rows.data();
        must(s.decode_window(r), "a window of " + std::to_string(n));
        if (keep == n) return;
        model::ModelSession* one = &s;
        must(s.decode_kept(&one, &keep, 1), "rows kept of a window");
    }
    void save(int64_t pos) {
        at = pos;
        where = {};
        must(s.running_state(pos, true, where), "the state");
        state.assign(where.bytes(), 0);
        std::copy(where.head.begin(), where.head.end(), state.begin());
        std::string err;
        must(core::running_copy_out(where, state.data(), err), err);
    }
    void back() {
        where = {};
        must(s.running_state(at, false, where), "the state's place");
        std::string err;
        must(where.bytes() == state.size(), "the state's size");
        const bool in = core::running_copy_in(where, state.data(), err);
        must(in, "the state back: " + err);
        must(s.running_restored(at, state.data()), "the state back");
        must(s.set_history(text.data(), at), "the tokens before it");
        where = {};
        must(s.running_state(at, true, where), "the state again");   // its head tells of the restored one now
    }
};

/// Whether the checkpoint `got` is the state `want`, and where it is not.
void same(const uint8_t* got, const std::vector<uint8_t>& want, const std::string& what) {
    size_t first = want.size(), n = 0;
    for (size_t i = want.size(); i-- > 0;)
        if (got[i] != want[i]) first = i, ++n;
    check(n == 0, what + ": the checkpoint is the state at its position (" + std::to_string(n) + " of " + std::to_string(want.size()) + " bytes differ, the first at " + std::to_string(first) + ")");
}

/// A few MiB of the state, on its card and in the checkpoint.
struct Part {
    size_t card, at;
    core::DeviceRegion r;
};
std::vector<Part> parts_of(const std::vector<Card>& on) {
    std::vector<Part> parts;
    for (size_t k = 0; k < on.size(); ++k) {
        size_t at = on[k].at;
        for (const core::DeviceRegion& r : on[k].regions)
            for (size_t b = 0, n = 0; b < r.bytes; b += n, at += n) {
                n = std::min(core::LeavingState::kStep, r.bytes - b);
                parts.push_back({k, at, {static_cast<uint8_t*>(r.dev) + b, n}});
            }
    }
    return parts;
}

void follows(Chat& c, const std::string& what, const std::function<void()>& run) {
    const auto t0 = Clock::now();
    c.back();
    Locked host(c.state.size());
    {
        Held h(c.where, host.p);
        run();
        h.land();
    }
    same(host.p, c.state, what);

    std::vector<Card> on = cards(c.where);
    std::vector<Part> parts = parts_of(on);
    std::vector<uint8_t> now;
    const auto changed = [&](const Part& p) {
        const core::OnDevice d(on[p.card].device);
        cuda(cudaDeviceSynchronize(), "the card");
        now.resize(p.r.bytes);
        cuda(cudaMemcpy(now.data(), p.r.dev, p.r.bytes, cudaMemcpyDeviceToHost), "a part");
        return std::memcmp(now.data(), c.state.data() + p.at, p.r.bytes) != 0;
    };
    std::vector<size_t> wrote;
    for (size_t i = 0; i < parts.size(); ++i)
        if (changed(parts[i])) wrote.push_back(i);
    check(!wrote.empty(), what + ": it writes the state");
    constexpr size_t kAsked = 24;        // spread over the parts it wrote, for a slow model as many as go into the time
    constexpr std::chrono::seconds kTime{8};
    size_t asked = 0;
    for (size_t k = 0; k < wrote.size() && (asked < 4 || Clock::now() - t0 < kTime); k += std::max<size_t>(1, wrote.size() / kAsked), ++asked) {
        c.back();
        on = cards(c.where), parts = parts_of(on);   // a window may have moved the state
        const Part& p = parts[wrote[k]];
        const Card& card = on[p.card];
        std::atomic<bool> shut{true};
        cudaStream_t aside = nullptr;
        cudaEvent_t never = nullptr;
        {
            const core::OnDevice d(card.device);
            cuda(cudaDeviceSynchronize(), "the card");
            cuda(cudaStreamCreateWithFlags(&aside, cudaStreamNonBlocking), "a stream");
            cuda(cudaEventCreateWithFlags(&never, cudaEventDisableTiming), "an event");
            cuda(cudaLaunchHostFunc(aside, [](void* q) { while (static_cast<std::atomic<bool>*>(q)->load()) std::this_thread::sleep_for(std::chrono::microseconds(50)); }, &shut), "the hold");
            cuda(cudaEventRecord(never, aside), "an event");
            Peek::watch(*card.leaving, card.stream, p.r, never);
        }
        run();
        const bool told = Peek::told(*card.leaving);
        shut.store(false);
        // a run may put off a write that another made, and then has nothing to say
        const bool silent = !told && changed(p);
        const core::OnDevice d(card.device);
        cudaStreamSynchronize(aside), cudaEventDestroy(never), cudaStreamDestroy(aside);
        check(!silent, what + ": card " + std::to_string(card.device) + ", the state's bytes from " + std::to_string(p.at) + " on were written over without a word");
    }
    std::printf("%-44s %zu of %zu parts written, %zu asked, %.1f s%s\n", what.c_str(), wrote.size(), parts.size(), asked, std::chrono::duration<double>(Clock::now() - t0).count(), left().c_str());
    std::fflush(stdout);
}

/// Checkpoints inside a read, which come from copies set aside where the model has them: each against one made at once.
void inside(Chat& c, int n) {
    c.back();
    std::vector<std::unique_ptr<Locked>> held;
    std::vector<std::vector<uint8_t>> made;
    std::unique_ptr<Held> under_way;
    std::vector<int64_t> want;
    for (int64_t p = c.at + 1; p < c.at + n; p += 512) want.push_back(p);
    c.read(c.at, n, false, {}, want, [&](int64_t pos) {
        if (under_way) under_way->land();
        under_way.reset();
        core::RunningState s;
        must(c.s.running_state(pos, true, s), "the state inside a read");
        made.emplace_back(s.bytes());
        std::copy(s.head.begin(), s.head.end(), made.back().begin());
        std::string err;
        must(core::running_copy_out(s, made.back().data(), err), err);
        held.push_back(std::make_unique<Locked>(s.bytes()));
        under_way = std::make_unique<Held>(s, held.back()->p);
        return true;
    });
    if (under_way) under_way->land();
    check(!made.empty(), "a read of several chunks has checkpoints inside");
    for (size_t i = 0; i < made.size(); ++i)
        same(held[i]->p, made[i], "checkpoint " + std::to_string(i + 1) + " inside a read");
    std::printf("%-44s %zu checkpoints%s\n", ("a read of " + std::to_string(n) + " tokens").c_str(), made.size(), left().c_str());
}

}  // namespace

namespace basalt::program::serve {

int run_session(CommonOptions&, core::ModelFile&, const model::ModelAdapter&, model::Started& started) {
    g_served = true;
    model::ModelSession& s = *started.sessions.front();
    must(s.prepare(), "the session");
    std::printf("after the load%s\n", left().c_str());
    Chat c{s, {}, 0, {}, {}};
    c.text.resize(22000);
    for (size_t i = 0; i < c.text.size(); ++i) c.text[i] = static_cast<int32_t>(1000 + (i * 7919 + i * i * 31) % 40000);
    constexpr int kRead = 3000;
    c.read(0, kRead, false);
    c.write(kRead, 1, 1), c.write(kRead + 1, 1, 1);
    const int64_t at = kRead + 2;
    c.save(at);
    std::printf("a state of %.1f MiB on %zu cards, windows of %d tokens, copies of %d%s\n", static_cast<double>(c.state.size()) / 1048576.0, cards(c.where).size(), s.max_window(), s.max_lookup_window(), left().c_str());

    follows(c, "a written token", [&] { c.write(at, 1, 1); });
    follows(c, "a prompt of a few tokens", [&] { c.read(at, 40, false); });
    follows(c, "a long prompt", [&] { c.read(at, 1500, false); });
    int asks = 0;
    follows(c, "a prompt stopped inside", [&] {
        asks = 0;
        model::PrefillRequest p;
        p.tokens = c.text.data() + at, p.n_tokens = 1500, p.pos = at, p.total_tokens = 1500;
        p.stop = [&] { return ++asks > 12; };
        (void) s.prefill_chunk(p);           // stopped before its end: the state is lost until the next restore
        s.end_prompt();
    });
    if (const int w = std::min(s.max_window(), 4); w > 1) {
        follows(c, "a window of which one token stays", [&] { c.write(at, w, 1); });
        follows(c, "two windows, then a token", [&] { c.write(at, w, w), c.write(at + w, w, 2), c.write(at + w + 2, 1, 1); });
        int32_t ids[16];
        float chance[16];
        int made = 0;
        if (s.draft_begin(c.text[static_cast<size_t>(at)], at, w - 1).ok() && s.draft_end(ids, chance, w - 1, made, {}).ok())
            follows(c, "drafts and their window", [&] {
                must(s.draft_begin(c.text[static_cast<size_t>(at)], at, w - 1), "a draft");
                must(s.draft_end(ids, chance, w - 1, made, {}), "a draft");
                c.write(at, w, 2);
            });
    }
    if (const int w = std::min(s.max_lookup_window(), 64); w > s.max_window()) follows(c, "a window of copies, cut", [&] { c.write(at, w, w); });
    if (started.sessions.size() > 1) {
        Chat other{*started.sessions[1], c.text, 0, {}, {}};
        std::reverse(other.text.begin(), other.text.end());
        must(other.s.prepare(), "the second session");
        other.read(0, 600, false);
        int64_t there = 600;
        follows(c, "another chat's token, then this one's", [&] { other.write(there++, 1, 1), c.write(at, 1, 1); });
        if (s.batch_rows() > 1)
            follows(c, "a token of both chats in one pass", [&] {
                int32_t next[2];
                model::DecodeRequest r[2];
                r[0].tokens = c.text.data() + at, r[0].pos = at, r[1].tokens = other.text.data() + there, r[1].pos = there;
                ++there;
                for (int i = 0; i < 2; ++i) r[i].n_tokens = 1, r[i].next_token = &next[i];
                model::ModelSession* both[] = {&s, &other.s};
                must(s.decode_batch(both, r, 2), "a pass of two chats");
            });
    }
    inside(c, 18000);                    // two chunks of the longest size and a rest
    c.back();
    // last: the cells before the checkpoint go
    Locked host(c.state.size());
    {
        Held h(c.where, host.p);
        c.read(0, 1500, false);
    }
    same(host.p, c.state, "a new chat");
    return 0;
}

}  // namespace basalt::program::serve

int main(int argc, char** argv) {
    std::vector<std::string> words(argv, argv + argc);
    words.insert(words.begin() + 1, {"--serve", "--max-context", "24576"});
    std::vector<char*> args;
    for (std::string& w : words) args.push_back(w.data());
    const int code = basalt::program::generate::run(static_cast<int>(args.size()), args.data());
    check(g_served && code == 0, "the model is served");
    std::printf("leaving_chat_test: %s\n", g_fail == 0 ? "ok" : "FAILED");
    return g_fail != 0;
}
