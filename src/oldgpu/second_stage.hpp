// src/oldgpu/second_stage.hpp - the layers after the first card's, on a second card. A prompt's chunks run on it behind the
// first card, so both work at once; each chunk's rows cross in one of two host buffers.
#pragma once

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace basalt::oldgpu {

/// `Stage` has open(Setup, err), take_rows(host, rows, err), forward(rows, pos, how, err), whose
/// `how` is a Stage::Rows, and drain(err).
template <class Stage>
class SecondStage {
public:
    ~SecondStage() {
        if (worker_.joinable()) {
            {
                const std::lock_guard<std::mutex> lock(mu_);
                stop_ = true;
            }
            cv_.notify_all();
            worker_.join();
        }
        for (float* p : rows_) cudaFreeHost(p);
    }

    /// `floats`: a chunk's rows as the stages hand them on.
    bool open(const typename Stage::Setup& s, size_t floats, std::string& err) {
        for (float*& p : rows_)
            if (const cudaError_t e = cudaHostAlloc(reinterpret_cast<void**>(&p), floats * sizeof(float), cudaHostAllocPortable); e != cudaSuccess)
                return err = std::string("the cards' exchange buffers: ") + cudaGetErrorString(e), false;
        if (!stage.open(s, err)) return false;
        worker_ = std::thread([this] { work(); });
        return true;
    }

    /// A buffer no queued chunk reads, or null with `err` when an earlier chunk failed.
    float* buffer(std::string& err) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] { return queued_ - done_ < 2; });
        if (!failed_.empty()) return err = failed_, nullptr;
        return rows_[queued_ % 2];
    }
    /// Runs the rows in the last buffer() behind the caller. Returns the chunk's number, for wait().
    int64_t queue(int rows, int64_t pos, typename Stage::Rows how) {
        int64_t job;
        {
            const std::lock_guard<std::mutex> lock(mu_);
            jobs_[queued_ % 2] = {rows, pos, how};
            job = queued_++;
        }
        cv_.notify_all();
        return job;
    }
    /// Waits for one queued chunk, whose stage wrote into its buffer what the first card reads next; false when a chunk failed.
    bool wait(int64_t job, std::string& err) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] { return done_ > job; });
        if (failed_.empty()) return true;
        err = failed_;
        return false;
    }
    /// Waits for the queued chunks; false when one failed since the last call.
    bool settle(std::string& err) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] { return queued_ == done_; });
        if (failed_.empty()) return true;
        err = std::exchange(failed_, {});
        return false;
    }

    Stage stage;

private:
    struct Job {
        int rows = 0;
        int64_t pos = 0;
        typename Stage::Rows how{};
    };
    void work() {
        std::unique_lock<std::mutex> lock(mu_);
        for (;;) {
            cv_.wait(lock, [&] { return stop_ || done_ < queued_; });
            if (stop_) return;
            const Job j = jobs_[done_ % 2];
            const float* in = rows_[done_ % 2];
            const bool skip = !failed_.empty();
            lock.unlock();
            std::string err;
            const bool ok = skip || (stage.take_rows(in, j.rows, err) && stage.forward(j.rows, j.pos, j.how, err) && stage.drain(err));
            lock.lock();
            if (!ok) failed_ = err;
            ++done_;
            cv_.notify_all();
        }
    }

    float* rows_[2] = {nullptr, nullptr};
    int64_t queued_ = 0, done_ = 0;      ///< chunk i crosses in rows_[i % 2]
    Job jobs_[2];
    bool stop_ = false;
    std::string failed_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread worker_;
};

}  // namespace basalt::oldgpu
