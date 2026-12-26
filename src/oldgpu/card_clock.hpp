// src/oldgpu/card_clock.hpp - the time a card's kernels of one layer take, without their waits for uploads: a pair of events
// around each group of launches that follows such a wait.  Such an event holds the card up for a moment (all launches timed
// made a long read 1 % slower on a GTX 1080), so owners time one layer in kEvery.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::oldgpu {

class CardClock {
public:
    static constexpr int kEvery = 7;   ///< not a divisor of the usual numbers of layers, so that every layer gets its turn
    CardClock() = default;
    ~CardClock() { close(); }
    CardClock(const CardClock&) = delete;
    CardClock& operator=(const CardClock&) = delete;
    void close() {
        for (const Span& s : spans_)
            for (cudaEvent_t e : {s.from, s.to})
                if (e != nullptr) (void) cudaEventDestroy(e);
        spans_.clear(), used_ = 0, open_ = false;
    }

    /// Behind the wait for an upload, before the kernels that read it.  With the stream's card current.
    cudaError_t begin(cudaStream_t s) {
        if (used_ == spans_.size()) {
            Span n;
            cudaError_t e = cudaEventCreate(&n.from);
            if (e == cudaSuccess) e = cudaEventCreate(&n.to);
            spans_.push_back(n);
            if (e != cudaSuccess) return e;
        }
        open_ = true;
        return cudaEventRecord(spans_[used_].from, s);
    }
    bool open() const { return open_; }
    /// Behind those kernels, which computed `rows` rows of `experts`.
    cudaError_t end(cudaStream_t s, int64_t experts, int64_t rows) {
        if (!std::exchange(open_, false)) return cudaSuccess;
        spans_[used_].experts = experts, spans_[used_].rows = rows;
        return cudaEventRecord(spans_[used_++].to, s);
    }

    /// took(experts, rows, microseconds) for each group once all have run; the next layer starts anew.  Returns the sum,
    /// 0 when nothing was timed and below 0 when it still runs.
    template <class Took> double read(const Took& took) {
        const size_t n = std::exchange(used_, 0);
        if (n == 0) return 0.0;
        if (cudaEventQuery(spans_[n - 1].to) != cudaSuccess) return -1.0;
        double all = 0.0;
        for (size_t i = 0; i < n; ++i) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, spans_[i].from, spans_[i].to) != cudaSuccess) return -1.0;
            took(spans_[i].experts, spans_[i].rows, 1e3 * static_cast<double>(ms));
            all += 1e3 * static_cast<double>(ms);
        }
        return all;
    }

private:
    struct Span {
        cudaEvent_t from = nullptr, to = nullptr;
        int64_t experts = 0, rows = 0;
    };
    std::vector<Span> spans_;
    size_t used_ = 0;
    bool open_ = false;
};

}  // namespace basalt::oldgpu
