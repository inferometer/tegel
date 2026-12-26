// src/oldgpu/file_stream.hpp - the experts of a prompt chunk that only the file has, read ahead of the card in the order it
// needs them. A thread fills the parts of a page-locked buffer in turn, around the page cache: a chunk walks through all
// layers, so a cache smaller than that walk has nothing left for the next chunk.
#pragma once

#include "basalt/core/file_reads.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::oldgpu {

class FileStream {
public:
    struct Want {
        size_t key = 0;                ///< rises within a chunk
        uint64_t off = 0, bytes = 0;   ///< in the file
    };
    struct Buffer {
        uint8_t* data = nullptr;
        uint64_t place = 0;            ///< bytes from one expert to the next, whole pages
        int parts = 0, per_part = 0;
        std::function<bool(int part)> sent;   ///< waits, on the reading thread, until the copies out of a part have ended
    };

    FileStream() = default;
    ~FileStream() { close(); }
    FileStream(const FileStream&) = delete;
    FileStream& operator=(const FileStream&) = delete;

    /// `fd` reads `path` through the page cache, for a file system that refuses other reads.
    bool open(const std::string& path, int fd, Buffer buffer, std::string& err) {
        to_ = std::move(buffer);
        if (!reads_.open(path, fd, err, false)) return false;
        try {
            thread_ = std::thread([this] { run(); });
        } catch (const std::exception& e) {
            err = std::string("cannot start the expert read thread: ") + e.what();
            return false;
        }
        return true;
    }
    void close() {
        if (!thread_.joinable()) return;
        {
            const std::lock_guard<std::mutex> lock(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        thread_.join();
        std::string e;
        reads_.wait(e);   // nothing lands in memory that its owner frees next
    }

    /// A new chunk: what the last one did not take is dropped, a failed read with it.
    void restart() {
        std::unique_lock<std::mutex> lock(mu_);
        wants_.clear();
        next_ = cursor_ = 0;
        cv_.wait(lock, [&] { return !busy_; });
        passed_ = landed_ = filled_;
        failed_.clear();
        open_ = -1;
    }
    /// To be read after those added before.
    void add(const std::vector<Want>& next) {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            for (const Want& w : next) wants_.push_back({w, -1, 0});
        }
        cv_.notify_all();
    }
    /// Of those added with a key in [from, to) that are not read yet only `keys` stay, which rise.
    void only(size_t from, size_t to, const std::vector<size_t>& keys) {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto rest = wants_.begin() + static_cast<std::ptrdiff_t>(std::max(next_, cursor_));
        wants_.erase(std::remove_if(rest, wants_.end(), [&](const Item& it) {
            return it.want.key >= from && it.want.key < to && !std::binary_search(keys.begin(), keys.end(), it.want.key);
        }), wants_.end());
    }
    /// The expert's bytes once they have landed; nullptr when it was not added, or with `err` when a read failed. Those added
    /// before it are given up: `leave(part)` queues the copies out of a part that is about to be filled again.
    template <class Leave>
    const uint8_t* take(size_t key, Leave&& leave, std::string& err) {
        std::unique_lock<std::mutex> lock(mu_);
        while (cursor_ < wants_.size() && wants_[cursor_].want.key < key) ++cursor_;
        if (cursor_ == wants_.size() || wants_[cursor_].want.key != key) return nullptr;
        const Item& it = wants_[cursor_];
        if (open_ >= 0 && it.turn != open_) {
            const int part = part_of(open_);
            lock.unlock();
            leave(part);
            lock.lock();
        }
        while (failed_.empty() && (it.turn < 0 || landed_ <= it.turn)) {
            passed_ = std::max(passed_, it.turn < 0 ? filled_ : it.turn);
            cv_.notify_all();
            cv_.wait(lock);
        }
        if (!failed_.empty()) {
            err = failed_;
            return nullptr;
        }
        open_ = it.turn;
        passed_ = std::max(passed_, open_);
        cv_.notify_all();
        return to_.data + static_cast<uint64_t>(it.place) * to_.place;
    }
    /// The part of the last take().
    int part() const { return part_of(open_); }

    /// Between restart() and the first add(): reads straight to where the caller wants them.
    core::FileReads& reads() { return reads_; }
    const core::FileReads& reads() const { return reads_; }

private:
    struct Item {
        Want want;
        int64_t turn;   ///< which filling of a part it came with, -1: not read yet
        int place;
    };
    int part_of(int64_t turn) const { return static_cast<int>(turn % to_.parts); }

    void run() {
        std::unique_lock<std::mutex> lock(mu_);
        for (;;) {
            cv_.wait(lock, [&] { return quit_ || (std::max(next_, cursor_) < wants_.size() && filled_ - passed_ < to_.parts); });
            if (quit_) return;
            const int64_t turn = filled_++;
            const int part = part_of(turn);
            next_ = std::max(next_, cursor_);
            std::vector<core::FileReads::Blob> blobs;
            for (int i = 0; i < to_.per_part && next_ < wants_.size(); ++i, ++next_) {
                Item& it = wants_[next_];
                it.turn = turn;
                it.place = part * to_.per_part + i;
                blobs.push_back({it.want.off, it.want.bytes, to_.data + static_cast<uint64_t>(it.place) * to_.place});
            }
            busy_ = true;
            lock.unlock();
            std::string why;
            if (!to_.sent(part)) why = "the copies out of the expert read buffer failed";
            else reads_.start(blobs), reads_.wait(why);
            lock.lock();
            busy_ = false;
            if (!why.empty()) failed_ = why;
            landed_ = turn + 1;
            cv_.notify_all();
        }
    }

    Buffer to_;
    core::FileReads reads_;
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<Item> wants_;             // under mu_, like all below
    size_t next_ = 0, cursor_ = 0;        // the first not read, the last taken
    int64_t filled_ = 0, landed_ = 0;     // fillings started and done
    int64_t passed_ = 0;                  // those before it are given up
    int64_t open_ = -1;                   // the last take()'s
    bool busy_ = false, quit_ = false;
    std::string failed_;
};

}  // namespace basalt::oldgpu
