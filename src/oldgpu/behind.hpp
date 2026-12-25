// src/oldgpu/behind.hpp - a prompt's chunks on a later card, behind the caller: while it runs one, the cards before it work on
// the next. A chunk's rows cross in one of two page-locked host buffers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace basalt::oldgpu {

class Behind {
public:
    /// Runs `rows` rows from position `pos`, which lie at `in`, to their end.
    using Run = std::function<bool(const float* in, int rows, int64_t pos, std::string& err)>;
    Behind() = default;
    ~Behind();
    Behind(const Behind&) = delete;
    Behind& operator=(const Behind&) = delete;
    /// Buffers of `floats` values each.
    bool open(size_t floats, Run run, std::string& err);
    /// A buffer no queued chunk reads, waiting for one; null with `err` after an earlier chunk failed.
    float* buffer(std::string& err);
    /// Queues the rows written to the last buffer().
    void queue(int rows, int64_t pos);
    /// Waits for every queued chunk; false with `err`, once, when one failed.
    bool settle(std::string& err);

private:
    void work();
    struct Job {
        int rows = 0;
        int64_t pos = 0;
    };
    Run run_;
    float* in_[2] = {nullptr, nullptr};
    int64_t queued_ = 0, done_ = 0;      ///< chunk i crosses in in_[i % 2]
    Job jobs_[2];
    bool stop_ = false;
    std::string failed_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread worker_;
};

}  // namespace basalt::oldgpu
