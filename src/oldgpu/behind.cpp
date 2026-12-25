// src/oldgpu/behind.cpp - see behind.hpp.
#include "oldgpu/behind.hpp"

#include <cuda_runtime.h>

#include <utility>

namespace basalt::oldgpu {

Behind::~Behind() {
    if (worker_.joinable()) {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        worker_.join();
    }
    for (float* p : in_) cudaFreeHost(p);
}

bool Behind::open(size_t floats, Run run, std::string& err) {
    for (float*& p : in_)
        if (const cudaError_t e = cudaHostAlloc(reinterpret_cast<void**>(&p), floats * 4, cudaHostAllocPortable); e != cudaSuccess)
            return err = std::string("the cards' exchange buffers: ") + cudaGetErrorString(e), false;
    run_ = std::move(run);
    worker_ = std::thread([this] { work(); });
    return true;
}

float* Behind::buffer(std::string& err) {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [&] { return queued_ - done_ < 2; });
    if (!failed_.empty()) return err = failed_, nullptr;
    return in_[queued_ % 2];
}

void Behind::queue(int rows, int64_t pos) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        jobs_[queued_ % 2] = {rows, pos};
        ++queued_;
    }
    cv_.notify_all();
}

bool Behind::settle(std::string& err) {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [&] { return queued_ == done_; });
    if (failed_.empty()) return true;
    err = std::exchange(failed_, {});
    return false;
}

void Behind::work() {
    std::unique_lock<std::mutex> lock(mu_);
    for (;;) {
        cv_.wait(lock, [&] { return stop_ || done_ < queued_; });
        if (stop_) return;
        const Job j = jobs_[done_ % 2];
        const float* in = in_[done_ % 2];
        const bool skip = !failed_.empty();
        lock.unlock();
        std::string err;
        const bool ok = skip || run_(in, j.rows, j.pos, err);
        lock.lock();
        if (!ok) failed_ = err.empty() ? "a chunk failed" : err;
        ++done_;
        cv_.notify_all();
    }
}

}  // namespace basalt::oldgpu
