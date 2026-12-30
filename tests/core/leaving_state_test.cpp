// tests/core/leaving_state_test.cpp - a state that leaves a card from where it lies, while its model writes on.
//
// The copies' stream is held up by a host function, so that a write which did not wait for its part would be in the bytes:
// each case has the state as it was at the call. One case leaves the waiting out and must find the later bytes.
#include "basalt/core/checkpoint_transfer.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {
struct LeavingStateTest {
    static size_t parts(const LeavingState& s) { return s.parts_.size(); }
    static size_t next(const LeavingState& s) { return s.next_; }
};
}  // namespace basalt::core

using namespace basalt::core;
using Peek = LeavingStateTest;

namespace {
constexpr size_t kMiB = size_t(1) << 20;

void check(bool value, const char* what) {
    if (!value) std::fprintf(stderr, "FAIL: %s\n", what), std::exit(1);
}
void cuda_check(cudaError_t e) { check(e == cudaSuccess, cudaGetErrorString(e)); }

/// Holds up the work queued on a stream behind it until open().
struct Gate {
    std::atomic<bool> shut{true};
    explicit Gate(cudaStream_t s) {
        cuda_check(cudaLaunchHostFunc(s, [](void* p) { while (static_cast<Gate*>(p)->shut.load()) std::this_thread::yield(); }, this));
    }
    void open() { shut.store(false); }
};

struct State {
    std::vector<DeviceRegion> regions;
    std::vector<uint8_t> now;            ///< each region's byte
    cudaStream_t model = nullptr;
    LeavingState leaving;
    std::string err;
    uint8_t *arena = nullptr, *host = nullptr;
    size_t bytes = 0;

    State() {
        cuda_check(cudaStreamCreateWithFlags(&model, cudaStreamNonBlocking));
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&arena), 64 * kMiB));
        // two pieces back to back, one larger than a step, small ones apart, an empty one; not in the order of their places
        for (const auto& [at, n] : {std::pair{40 * kMiB, 3 * kMiB}, {43 * kMiB, 3 * kMiB}, {8 * kMiB, 9 * kMiB + 77}, {60 * kMiB, size_t{5}}, {61 * kMiB, size_t{0}}, {0 * kMiB, 7 * kMiB}})
            regions.push_back({arena + at, n}), now.push_back(static_cast<uint8_t>(regions.size())), bytes += n;
        cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&host), bytes, cudaHostAllocPortable));
        for (size_t i = 0; i < regions.size(); ++i) write(i, now[i], false);
    }
    ~State() { cudaStreamSynchronize(model), cudaFree(arena), cudaFreeHost(host), cudaStreamDestroy(model); }

    void write(size_t i, uint8_t value, bool says) {
        if (says) leaving.before_write(regions[i].dev, regions[i].bytes);
        if (regions[i].bytes > 0) cuda_check(cudaMemsetAsync(regions[i].dev, value, regions[i].bytes, model));
        now[i] = value;
    }
    bool holds(const std::vector<uint8_t>& want, const uint8_t* at) const {
        for (size_t i = 0; i < regions.size(); at += regions[i++].bytes)
            for (size_t b = 0; b < regions[i].bytes; ++b)
                if (at[b] != want[i]) return false;
        return true;
    }
    cudaStream_t copies() {
        const cudaStream_t s = leaving.stream(err);
        check(s != nullptr, "the copies' stream");
        return s;
    }
};
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return std::puts("no CUDA device: skipped"), 77;
    State s;
    check(s.leaving.finish(s.err), "nothing under way is finished");
    s.leaving.before_write(s.arena, kMiB);   // before the first start: nothing to wait for

    {   // every piece written over while no copy has begun
        const std::vector<uint8_t> was = s.now;
        Gate gate(s.copies());
        check(s.leaving.start({s.host, s.regions}, s.model, s.err), "start");
        check(Peek::parts(s.leaving) == 1 + 1 + 3 + 1 + 2, "each piece leaves on its own, at most a step at a time");
        int elsewhere = 0;
        cuda_check(cudaStreamSynchronize(s.model));
        s.leaving.before_write(&elsewhere, sizeof elsewhere);
        s.leaving.before_write(s.arena + 50 * kMiB, kMiB);
        cuda_check(cudaMemsetAsync(s.arena + 50 * kMiB, 1, kMiB, s.model));
        cuda_check(cudaStreamSynchronize(s.model));
        check(Peek::next(s.leaving) == 0, "a write elsewhere waits for nothing");
        s.write(0, 101, true);
        check(Peek::next(s.leaving) == 1, "a write waits for its own piece and those before it alone");
        s.write(2, 102, true);
        check(Peek::next(s.leaving) == 6, "and the next for its own, with the small one that shares the last one's event");
        s.write(0, 103, true);
        check(Peek::next(s.leaving) == 6, "a piece that was waited for is not waited for again");
        check(cudaStreamQuery(s.model) == cudaErrorNotReady, "the writes wait");
        for (size_t i = 0; i < s.regions.size(); ++i) s.write(i, static_cast<uint8_t>(110 + i), true);
        check(Peek::next(s.leaving) == Peek::parts(s.leaving), "all of it waited for");
        gate.open();
        check(s.leaving.finish(s.err), "finish");
        check(s.holds(was, s.host), "the bytes are the state at the call");
    }
    {   // the same without a word about the writes: the test would see a missing one
        const std::vector<uint8_t> was = s.now;
        Gate gate(s.copies());
        check(s.leaving.start({s.host, s.regions}, s.model, s.err), "start");
        for (size_t i = 0; i < s.regions.size(); ++i) s.write(i, static_cast<uint8_t>(130 + i), false);
        cuda_check(cudaStreamSynchronize(s.model));
        gate.open();
        check(s.leaving.finish(s.err) && s.holds(s.now, s.host) && !s.holds(was, s.host), "without the waiting the bytes are the later ones");
    }
    {   // the model's work before the call is in the bytes, also when it is still under way
        Gate gate(s.model);
        for (size_t i = 0; i < s.regions.size(); ++i) s.write(i, static_cast<uint8_t>(150 + i), true);
        const std::vector<uint8_t> was = s.now;
        check(s.leaving.start({s.host, s.regions}, s.model, s.err), "start");
        for (size_t i = 0; i < s.regions.size(); ++i) s.write(i, static_cast<uint8_t>(160 + i), true);
        gate.open();
        check(s.leaving.finish(s.err) && s.holds(was, s.host), "queued work is a part of the state");
    }
    {   // through the server's transfer: no spare, two saves in a row, another thread that feeds the card during finish()
        CheckpointDeferral d;
        uint8_t* second = nullptr;
        cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&second), s.bytes, cudaHostAllocPortable));
        const std::vector<uint8_t> was = s.now;
        Gate gate(s.copies());
        check(d.save({{s.host, s.regions}}, s.model, s.host, s.err, &s.leaving) && d.pending() == s.host && d.capacity() == 0, "a save without a spare is on its way");
        std::thread feeds([&] {
            cuda_check(cudaSetDevice(0));
            for (size_t i = 0; i < s.regions.size(); ++i) s.write(i, static_cast<uint8_t>(170 + i), true);
            gate.open();
        });
        check(d.finish(s.err) && d.pending() == nullptr, "it lands");
        feeds.join();
        check(s.holds(was, s.host), "with the state at the call");
        const std::vector<uint8_t> later = s.now;
        check(d.save({{second, s.regions}}, s.model, second, s.err, &s.leaving), "the next one");
        for (size_t i = 0; i < s.regions.size(); ++i) s.write(i, static_cast<uint8_t>(180 + i), true);
        check(d.save({{s.host, s.regions}}, s.model, s.host, s.err, &s.leaving), "and one on its heels");
        check(s.holds(later, second), "which let the one before it land first");
        check(d.finish(s.err) && s.holds(s.now, s.host), "both have their own state");
        check(d.restore({{second, s.regions}}, s.model, s.err), "restore without a spare");
        cuda_check(cudaStreamSynchronize(s.model));
        check(checkpoint_copy_out({{s.host, s.regions}}, s.model, s.err) && s.holds(later, s.host), "the state is back");
        std::vector<uint8_t> loose(s.bytes);   // the driver refused to lock the checkpoints' blocks
        check(d.save({{loose.data(), s.regions}}, s.model, loose.data(), s.err, &s.leaving) && d.pending() == nullptr && s.holds(later, loose.data()),
              "into ordinary memory a save is made at once");
        cuda_check(cudaFreeHost(second));
    }
    {   // pieces that are allocations of their own, some of which lie back to back
        std::vector<DeviceRegion> regions;
        size_t bytes = 0, touching = 0;
        for (int i = 0; i < 64; ++i) {
            void* p = nullptr;
            const size_t n = i % 2 ? 2 * kMiB : 64 * 1024;
            cuda_check(cudaMalloc(&p, n));
            cuda_check(cudaMemsetAsync(p, i, n, s.model));
            touching += !regions.empty() && static_cast<uint8_t*>(regions.back().dev) + regions.back().bytes == p;
            regions.push_back({p, n}), bytes += n;
        }
        uint8_t* host = nullptr;
        cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&host), bytes, cudaHostAllocPortable));
        LeavingState leaving;
        bool ok = leaving.start({host, regions}, s.model, s.err) && leaving.finish(s.err);
        const uint8_t* at = host;
        for (size_t i = 0; i < regions.size(); at += regions[i++].bytes)
            for (size_t b = 0; ok && b < regions[i].bytes; ++b) ok = at[b] == i;
        std::printf("%zu of 64 allocations lie behind the one before\n", touching);
        check(ok, "pieces that are allocations of their own");
        for (const DeviceRegion& x : regions) cudaFree(x.dev);
        cudaFreeHost(host);
    }
    std::puts("leaving_state_test: ok");
    return 0;
}
