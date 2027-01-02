// src/models/qwen4exp/oldgpu_prompt_rows.hpp - the n-gram rows of a conversation's chunks. Each lies on a page of its own in a
// table the system keeps little of in RAM, so new text waits for the drive: a chunk's rows are fetched beside the layers that do
// not need them, and the next chunk's while the card computes this one. Fetched rows are copied out of the table a few hundred
// after they are asked for: a system short of RAM drops pages it has read, and a page dropped before its use is read twice.
#pragma once

#include "basalt/models/qwen4exp/kernels/ngram.hpp"

#include <array>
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
    /// Has the drive bring rows into RAM without waiting for them; several threads call these three, each for some of a chunk's rows.
    using Ask = std::function<void(const uint32_t* rows, size_t n)>;
    /// Copies rows of the table to `to`, one behind the other.
    using Take = std::function<bool(const uint32_t* rows, size_t n, uint8_t* to, std::string& err)>;
    /// Decodes the copied rows of the tokens [from, to) of a chunk, PLE_N_HEADS each, to where the card takes them from.
    using Read = std::function<bool(const uint8_t* rows, int from, int to, std::string& err)>;
    /// The bytes the calling thread has had read from the drive so far, 0 when nobody counts.
    using Drive = std::function<uint64_t()>;
    /// What the prompt's chunks cost the drive.
    struct Tally {
        uint64_t rows = 0;     ///< fetched
        uint64_t asked = 0;    ///< bytes read because they were asked for
        uint64_t missed = 0;   ///< bytes read when a row was copied and not there
    };

    PromptRows() = default;
    ~PromptRows() { stop(); }
    PromptRows(const PromptRows&) = delete;
    PromptRows& operator=(const PromptRows&) = delete;
    void open(const kernels::PleConsts& c, size_t row_bytes, Ask ask, Take take, Read read, Drive drive);

    /// The tokens the next chunks are cut from, which stay where they are until the next call. None: no chunk follows, and
    /// what is being asked for ahead ends.
    void coming(std::span<const int32_t> tokens);
    /// How many of them no chunk has taken yet.
    int64_t left() const { return static_cast<int64_t>(coming_.size()); }
    /// Of the chunks since the last coming(), for the caller to read before the next one.
    Tally tally();

    /// The `n` tokens from `pos` on of the conversation `seq`: names their rows and asks for them, on this thread.
    void name(const std::vector<int32_t>& seq, int64_t pos, int n);
    /// The same for a token of each of several conversations: the two before it, -1 where there is none, and the token.
    void name(std::span<const std::array<int32_t, 3>> each);
    /// Reads the rows named last, on this thread.
    bool read(std::string& err) { return fetch(now_, true, false, err) && read_rows(err); }

    /// name() and read() beside the caller, for a prompt's chunk; land() follows.
    void begin(const std::vector<int32_t>& seq, int64_t pos, int n);
    /// Waits until they are done. False: `err` says why.
    bool land(std::string& err);
    /// After land(): has the first `n` of the coming tokens' rows fetched beside the caller.
    void ahead(int n);

private:
    struct Chunk {
        int64_t pos = -1;
        std::vector<int32_t> tokens;   ///< the two before the chunk, -1 where there is none, then the chunk's
        std::vector<uint32_t> rows;
        std::vector<uint8_t> bytes;    ///< the rows' own
        bool fetched = false;
        int n() const { return static_cast<int>(tokens.size()) - 2; }
        void set(int64_t at, int32_t before2, int32_t before1, const int32_t* t, int count);
    };
    void name_rows(Chunk& c) const;
    /// Copies the rows of `c`, over a few threads or on this one, until stop(); `ask`: asks for each a little before.
    bool fetch(Chunk& c, bool parts, bool ask, std::string& err);
    bool read_rows(std::string& err);
    void stop();

    kernels::PleConsts consts_{};
    size_t row_bytes_ = 0;
    Ask ask_;
    Take take_;
    Read read_;
    Drive drive_;
    std::span<const int32_t> coming_;
    Chunk now_, next_;
    std::thread reading_, asking_;    ///< begin()'s, which waits for the one of ahead()
    std::atomic<bool> stop_{false};
    Tally tally_;
    bool read_ok_ = true;
    std::string read_err_;
};

}  // namespace basalt::models::qwen4exp::oldgpu
