// include/basalt/core/copy_crew.hpp - a few threads that copy pieces of memory together.
//
// One thread's memcpy out of pageable memory is slower than the bus; a crew keeps a pinned buffer ahead of it.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::core {

class CopyCrew {
public:
    struct Piece {
        void* to = nullptr;
        const void* from = nullptr;
        size_t bytes = 0;
    };

    CopyCrew() = default;
    ~CopyCrew() { close(); }
    CopyCrew(const CopyCrew&) = delete;
    CopyCrew& operator=(const CopyCrew&) = delete;

    /// `helpers` threads beside the caller.
    void open(int helpers) {
        close();
        stop_ = false;
        for (int i = 0; i < helpers; ++i) threads_.emplace_back([this, seen = round_]() mutable { help(seen); });
    }

    void close() {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        wake_.notify_all();
        for (std::thread& t : threads_) t.join();
        threads_.clear();
    }

    /// Copies every piece and returns when all are done.
    void copy(const std::vector<Piece>& pieces) {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            pieces_ = &pieces;
            next_.store(0, std::memory_order_relaxed);
            busy_ = static_cast<int>(threads_.size());
            ++round_;
        }
        wake_.notify_all();
        take(pieces);
        std::unique_lock<std::mutex> lock(mu_);
        idle_.wait(lock, [&] { return busy_ == 0; });
        pieces_ = nullptr;
    }

private:
    void take(const std::vector<Piece>& pieces) {
        for (size_t i; (i = next_.fetch_add(1, std::memory_order_relaxed)) < pieces.size();)
            std::memcpy(pieces[i].to, pieces[i].from, pieces[i].bytes);
    }
    void help(uint64_t seen) {
        for (;;) {
            const std::vector<Piece>* pieces = nullptr;
            {
                std::unique_lock<std::mutex> lock(mu_);
                wake_.wait(lock, [&] { return stop_ || round_ != seen; });
                if (stop_) return;
                seen = round_;
                pieces = pieces_;
            }
            take(*pieces);
            const std::lock_guard<std::mutex> lock(mu_);
            if (--busy_ == 0) idle_.notify_one();
        }
    }

    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable wake_, idle_;
    std::atomic<size_t> next_{0};
    const std::vector<Piece>* pieces_ = nullptr;   // under mu_
    uint64_t round_ = 0;                           // under mu_
    int busy_ = 0;                                 // under mu_
    bool stop_ = false;                            // under mu_
};

}  // namespace basalt::core
