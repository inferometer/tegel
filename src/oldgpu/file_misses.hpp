// src/oldgpu/file_misses.hpp - routed experts that only the file has, read for the token that needs them: around the page
// cache, all of a layer's in one batch, into page-locked places that keep the last ones read. For models larger than RAM
// (GLM 5.3 Flash, DeepSeek V4.1 Flash, Hy4, ERNIE 5.5 at their small sizes still lack 9 to 60 GB on our machines).
//
// Why not the mapped file, which RoutedExperts reads such experts through today: with a file several times the RAM the
// page cache competes with the page-locked tier, and a miss faults in a page at a time. Qwen4 with 8 GiB free fell from
// 557 to 215 tok/s that way (docs/oldgpu/TENSOR_TYPES.md, measured there). file_stream.hpp does the same for a prompt
// chunk, whose order is known; this is the part for decoding, where it is not.
//
// What it is and is not: host code, no card. It reads and remembers; where an expert then runs (CPU, or a link to a card)
// and when it earns a RAM place stays the tier's choice, which asks twice() for the second. An expert read here has the
// file's bytes, so the output does not depend on it. Not thread-safe: one caller, the stage's thread.
//
// The interface is agreed with the host ideas (notes/new-ideas-host.md): a faster reader (io_uring, several files, reads a
// layer or a token ahead by a guessed route) replaces the inside and keeps fetch / wait / at / twice.
#pragma once

#include "basalt/core/file_reads.hpp"
#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::oldgpu {

class FileMisses {
public:
    struct Setup {
        core::FileRange file;              ///< the pack's experts section
        int fd = -1;                       ///< of the same file, through the page cache: for a file system that refuses other reads
        std::vector<uint64_t> at, bytes;   ///< by layer: its first expert in `file`, an expert's size
        int64_t n_expert = 0;
        uint8_t* places = nullptr;         ///< page-locked memory for `count` places of `place` bytes each, 4096-aligned; the caller's
        uint64_t place = 0;                ///< whole pages, at least the largest expert rounded up to pages
        int count = 0;                     ///< at least the experts of one fetch(); more keep recent ones: 2 to 4 tokens' worth
        int twice_within = 64;             ///< fetches within which a second read of an expert counts for twice()
    };
    struct Want {
        int32_t layer = 0, expert = 0;
    };
    struct Counts {
        uint64_t asked = 0, read = 0, kept = 0, bytes = 0;   ///< experts asked for, read from the file, found in a place; bytes read
    };

    bool open(const Setup& s, std::string& err) {
        if (s.places == nullptr || s.count < 1 || s.place == 0 || s.place % 4096 != 0 || s.at.size() != s.bytes.size() || s.n_expert < 1)
            return err = "experts from the file: no places, or places that are not whole pages", false;
        for (const uint64_t b : s.bytes)
            if (b > s.place) return err = "experts from the file: an expert of " + std::to_string(b) + " bytes and places of " + std::to_string(s.place), false;
        s_ = s;
        owner_.assign(static_cast<size_t>(s.count), kNobody), used_.assign(static_cast<size_t>(s.count), 0);
        where_.assign(s.at.size() * static_cast<size_t>(s.n_expert), -1), seen_.assign(where_.size(), 0);
        return reads_.open(s.file.path, s.fd, err, false);
    }
    /// Starts on the experts of one layer's rows, each named once. Those a place still has are not read again. False with
    /// `err` when there are more than places, or a read before failed. The places of the fetch before may be written from now on.
    bool fetch(const Want* wants, int n, std::string& err) {
        if (!wait(err)) return false;
        if (n > s_.count) return err = "experts from the file: " + std::to_string(n) + " at once and " + std::to_string(s_.count) + " places", false;
        ++turn_;
        got_.assign(static_cast<size_t>(n), -1);
        std::vector<core::FileReads::Blob> blobs;
        for (int i = 0; i < n; ++i) {   // first those that are here: their places must not be given away below
            const size_t k = key(wants[i]);
            ++counts_.asked;
            if (seen_[k] != 0 && turn_ - seen_[k] <= static_cast<uint64_t>(s_.twice_within)) again_.push_back({wants[i].layer, wants[i].expert});
            seen_[k] = turn_;
            if (const int p = where_[k]; p >= 0) got_[static_cast<size_t>(i)] = p, used_[static_cast<size_t>(p)] = turn_, ++counts_.kept;
        }
        for (int i = 0; i < n; ++i) {
            if (got_[static_cast<size_t>(i)] >= 0) continue;
            int p = 0;   // the place used longest ago
            for (int q = 1; q < s_.count; ++q)
                if (used_[static_cast<size_t>(q)] < used_[static_cast<size_t>(p)]) p = q;
            if (owner_[static_cast<size_t>(p)] != kNobody) where_[owner_[static_cast<size_t>(p)]] = -1;
            const size_t k = key(wants[i]);
            owner_[static_cast<size_t>(p)] = k, where_[k] = p, used_[static_cast<size_t>(p)] = turn_, got_[static_cast<size_t>(i)] = p;
            const uint64_t size = s_.bytes[static_cast<size_t>(wants[i].layer)];
            blobs.push_back({s_.file.offset + s_.at[static_cast<size_t>(wants[i].layer)] + static_cast<uint64_t>(wants[i].expert) * size, size,
                             s_.places + static_cast<uint64_t>(p) * s_.place});
            ++counts_.read, counts_.bytes += size;
        }
        if (!blobs.empty()) reads_.start(blobs), busy_ = true;
        return true;
    }
    /// The last fetch has landed. After a failure the places it wrote are forgotten.
    bool wait(std::string& err) {
        if (!busy_) return true;
        busy_ = false;
        if (reads_.wait(err)) return true;
        for (const int p : got_)
            if (p >= 0 && owner_[static_cast<size_t>(p)] != kNobody) where_[owner_[static_cast<size_t>(p)]] = -1, owner_[static_cast<size_t>(p)] = kNobody, used_[static_cast<size_t>(p)] = 0;
        return false;
    }
    /// Where the i-th expert of the last fetch lies, after wait(), until the next fetch.
    const uint8_t* at(int i) const { return s_.places + static_cast<uint64_t>(got_[static_cast<size_t>(i)]) * s_.place; }
    /// Experts asked for a second time within Setup::twice_within fetches since the last call: the tier's candidates for a RAM place.
    std::vector<Want> twice() { return std::exchange(again_, {}); }
    /// The expert has a place elsewhere now (RAM, a card), or the conversation was reset: its place here is free.
    void forget(int32_t layer, int32_t expert) {
        const size_t k = key({layer, expert});
        if (const int p = where_[k]; p >= 0 && !busy_) where_[k] = -1, owner_[static_cast<size_t>(p)] = kNobody, used_[static_cast<size_t>(p)] = 0;
    }
    const Counts& counts() const { return counts_; }
    bool around_cache() const { return reads_.unbuffered(); }
    /// Reads through the page cache from the next fetch on: for a machine whose free RAM keeps what is read.
    void through_cache(bool yes) { reads_.through_cache(yes); }

private:
    static constexpr size_t kNobody = SIZE_MAX;
    size_t key(const Want& w) const { return static_cast<size_t>(w.layer) * static_cast<size_t>(s_.n_expert) + static_cast<size_t>(w.expert); }

    Setup s_;
    core::FileReads reads_;
    std::vector<size_t> owner_;       ///< by place
    std::vector<uint64_t> used_;      ///< by place: the fetch that last asked for it
    std::vector<int> where_;          ///< by expert: its place, or -1
    std::vector<uint64_t> seen_;      ///< by expert: the fetch that last asked for it, 0: none
    std::vector<int> got_;            ///< by want of the last fetch
    std::vector<Want> again_;
    uint64_t turn_ = 0;
    bool busy_ = false;
    Counts counts_;
};

}  // namespace basalt::oldgpu
