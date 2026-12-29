// src/oldgpu/side_queues.hpp - more queues of a card, for launches that need nothing of each other. A launch of few blocks leaves most of the
// card idle until the next begins; from several queues the card works on several at once.
#pragma once

#include "oldgpu/side_ways.hpp"

#include <cuda_runtime.h>

#include <string_view>

namespace basalt::oldgpu {

/// What of a few tokens' experts goes into queues of its own (--side-queues).
struct SideUse {
    bool runs = false;     ///< the experts that 4, 2 and 1 tokens share, a queue each
    bool shared = false;   ///< a single token's shared expert, beside the routed ones
    bool shared_few = false;   ///< a window's
};

/// `setting`: on, off or auto. For a model that does not time the ways itself (side_ways.hpp), auto is by what was measured
/// (docs/oldgpu/TECHNIQUES.md, 44). RTX 30 gains by all.
/// An RTX 20 gains at a single token and nothing at a draft window. On a GTX 10 a launch into a second queue costs more than the shared
/// expert saves there, and only the runs of a draft window gain. GTX 16 was not measured: nothing goes aside.
constexpr SideUse side_use(std::string_view setting, int cc_major, bool tensor_cores) {
    if (setting != "auto") return {setting == "on", setting == "on", setting == "on"};
    return {cc_major >= 8 || cc_major == 6, tensor_cores, cc_major >= 8};
}

class SideQueues {
public:
    static constexpr int kQueues = 3;

    SideQueues() = default;
    SideQueues(const SideQueues&) = delete;
    SideQueues& operator=(const SideQueues&) = delete;
    ~SideQueues() { close(); }

    /// On the current card.
    cudaError_t open() {
        cudaError_t e = cudaEventCreateWithFlags(&from_, cudaEventDisableTiming);
        for (Queue& q : queues_) {
            if (e == cudaSuccess) e = cudaStreamCreateWithFlags(&q.stream, cudaStreamNonBlocking);
            if (e == cudaSuccess) e = cudaEventCreateWithFlags(&q.done, cudaEventDisableTiming);
        }
        if (e != cudaSuccess) close();
        return e;
    }
    void close() {
        for (Queue& q : queues_) {
            if (q.done != nullptr) (void) cudaEventDestroy(q.done);
            if (q.stream != nullptr) (void) cudaStreamDestroy(q.stream);
            q = {};
        }
        if (from_ != nullptr) (void) cudaEventDestroy(from_);
        from_ = nullptr;
    }
    bool is_open() const { return from_ != nullptr; }

    cudaStream_t operator[](int k) const { return queues_[k].stream; }
    /// What queue k gets from now on waits for `e`.
    cudaError_t after(int k, cudaEvent_t e) const { return cudaStreamWaitEvent(queues_[k].stream, e, 0); }
    /// What the first `n` queues get from now on waits for all that `main` has.
    cudaError_t fork(cudaStream_t main, int n) const {
        cudaError_t e = cudaEventRecord(from_, main);
        for (int k = 0; k < n && e == cudaSuccess; ++k) e = after(k, from_);
        return e;
    }
    /// What `main` gets from now on waits for all that queue k has.
    cudaError_t join(cudaStream_t main, int k) const {
        const cudaError_t e = cudaEventRecord(queues_[k].done, queues_[k].stream);
        return e == cudaSuccess ? cudaStreamWaitEvent(main, queues_[k].done, 0) : e;
    }
    /// Until every queue is empty.
    cudaError_t wait() const {
        cudaError_t e = cudaSuccess;
        for (const Queue& q : queues_)
            if (e == cudaSuccess && q.stream != nullptr) e = cudaStreamSynchronize(q.stream);
        return e;
    }

private:
    struct Queue {
        cudaStream_t stream = nullptr;
        cudaEvent_t done = nullptr;
    };
    Queue queues_[kQueues];
    cudaEvent_t from_ = nullptr;
};

}  // namespace basalt::oldgpu
