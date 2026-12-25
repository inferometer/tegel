// src/models/qwen4exp/oldgpu_prompt_rows.hpp - the n-gram rows of a conversation's chunks. Each lies on a page of its own in a
// table the system keeps little of in RAM, so new text waits for the drive: a chunk's rows are asked for and read beside the
// layers that do not need them, and the next chunk's asked for while the card computes this one.
#pragma once

#include "basalt/models/qwen4exp/kernels/ngram.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace basalt::models::qwen4exp::oldgpu {

class PromptRows {
public:
    /// Has the drive bring rows into RAM without waiting for them; several threads call it, each for some of a chunk's rows.
    using Ask = std::function<void(const uint32_t* rows, size_t n)>;
    /// Reads the rows of the tokens [from, to) of a chunk, PLE_N_HEADS each, to where the card takes them from; several threads
    /// call it too.
    using Read = std::function<bool(const uint32_t* rows, int from, int to, std::string& err)>;
    /// The bytes the calling thread has had read from the drive so far; 0 when nobody counts, and then nothing is asked for ahead.
    using Drive = std::function<uint64_t()>;
    /// What the prompt's chunks cost the drive.
    struct Tally {
        uint64_t rows = 0;     ///< asked for
        uint64_t asked = 0;    ///< bytes read because they were asked for
        uint64_t missed = 0;   ///< bytes read when a row was needed and not there
    };

    PromptRows() = default;
    ~PromptRows() { stop(); }
    PromptRows(const PromptRows&) = delete;
    PromptRows& operator=(const PromptRows&) = delete;
    void open(const kernels::PleConsts& c, Ask ask, Read read, Drive drive);

    /// The tokens the next chunks are cut from, which stay where they are until the next call. None: no chunk follows, and
    /// what is being asked for ahead ends.
    void coming(std::span<const int32_t> tokens);
    /// How many of them no chunk has taken yet.
    int64_t left() const { return static_cast<int64_t>(coming_.size()); }
    /// Of the chunks since the last coming(), for the caller to read before the next one.
    Tally tally();

    /// The `n` tokens from `pos` on of the conversation `seq`: names their rows and asks for them, on this thread.
    void name(const std::vector<int32_t>& seq, int64_t pos, int n);
    /// Reads the rows named last, on this thread.
    bool read(std::string& err) { return read_rows(err); }

    /// name() and read() beside the caller, for a prompt's chunk; land() follows.
    void begin(const std::vector<int32_t>& seq, int64_t pos, int n);
    /// Waits until they are done. False: `err` says why.
    bool land(std::string& err);
    /// After land(): has the first `n` of the coming tokens' rows asked for beside the caller. Not when the chunk's own lay in
    /// RAM, and no more in this prompt once the system did not keep what was asked for until it was read.
    void ahead(int n);

private:
    struct Chunk {
        int64_t pos = -1;
        std::vector<int32_t> tokens;   ///< the two before the chunk, -1 where there is none, then the chunk's
        std::vector<uint32_t> rows;
        bool asked = false;
        uint64_t from_drive = 0;       ///< the bytes asking for them had read
        int n() const { return static_cast<int>(tokens.size()) - 2; }
        void set(int64_t at, int32_t before2, int32_t before1, const int32_t* t, int count);
    };
    void name_rows(Chunk& c) const;
    void ask_rows(Chunk& c, bool in_parts);
    bool read_rows(std::string& err);
    void stop();

    kernels::PleConsts consts_{};
    Ask ask_;
    Read read_;
    Drive drive_;
    std::span<const int32_t> coming_;
    Chunk now_, next_;
    std::thread reading_, asking_;    ///< begin()'s, which waits for the one of ahead()
    std::atomic<bool> stop_{false};
    bool kept_ = true;                ///< what was asked for in this prompt was there when it was read
    Tally tally_;
    bool read_ok_ = true;
    std::string read_err_;
};

}  // namespace basalt::models::qwen4exp::oldgpu
