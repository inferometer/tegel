// src/models/qwen4exp/oldgpu_prompt_rows.cpp - see oldgpu_prompt_rows.hpp.
#include "models/qwen4exp/oldgpu_prompt_rows.hpp"

#include "basalt/core/progress.hpp"
#include "oldgpu/parts.hpp"

#include <algorithm>
#include <utility>

namespace basalt::models::qwen4exp::oldgpu {

using basalt::oldgpu::in_parts;
using basalt::oldgpu::on_thread;
using kernels::PLE_N_HEADS;

void PromptRows::open(const kernels::PleConsts& c, size_t row_bytes, Ask ask, Take take, Read read, Drive drive) {
    consts_ = c;
    row_bytes_ = row_bytes;
    ask_ = std::move(ask);
    take_ = std::move(take);
    read_ = std::move(read);
    drive_ = std::move(drive);
}

void PromptRows::Chunk::set(int64_t at, int32_t before2, int32_t before1, const int32_t* t, int count) {
    pos = at;
    tokens.resize(static_cast<size_t>(count) + 2);
    tokens[0] = before2;
    tokens[1] = before1;
    std::copy_n(t, count, tokens.begin() + 2);
    fetched = false;
}

void PromptRows::name_rows(Chunk& c) const {
    c.rows.resize(static_cast<size_t>(c.n()) * PLE_N_HEADS);
    for (size_t i = 0; i < static_cast<size_t>(c.n()); ++i)
        kernels::ngram_rows(&c.tokens[i + 2], &c.tokens[i], 1, consts_, &c.rows[i * PLE_N_HEADS]);
}

bool PromptRows::fetch(Chunk& c, bool parts, bool ask, std::string& err) {
    constexpr int kAtATime = 16, kBefore = 2 * kAtATime;   // tokens
    c.bytes.resize(c.rows.size() * row_bytes_);
    std::atomic<uint64_t> asked{0}, missed{0}, rows{0};
    const auto some = [&](int from, int to, std::string& e) {
        const auto ask_for = [&](int at) {
            if (!ask || at >= to) return;
            const uint64_t before = drive_();
            ask_(&c.rows[static_cast<size_t>(at) * PLE_N_HEADS], static_cast<size_t>(std::min(kAtATime, to - at)) * PLE_N_HEADS);
            asked += drive_() - before;
        };
        for (int at = from; at < from + kBefore; at += kAtATime) ask_for(at);
        for (int at = from; at < to; at += kAtATime) {
            if (stop_.load(std::memory_order_relaxed)) return false;
            ask_for(at + kBefore);
            const size_t first = static_cast<size_t>(at) * PLE_N_HEADS, n = static_cast<size_t>(std::min(kAtATime, to - at)) * PLE_N_HEADS;
            const uint64_t before = drive_();
            if (!take_(&c.rows[first], n, &c.bytes[first * row_bytes_], e)) return false;
            missed += drive_() - before;
            rows += n;
            core::progress_beat();   // these rows are here: a layer that waits for a slow drive is no stall
        }
        return true;
    };
    c.fetched = parts ? in_parts(c.n(), err, some) : some(0, c.n(), err);
    tally_.rows += rows;
    tally_.asked += asked;
    tally_.missed += missed;
    return c.fetched;
}

bool PromptRows::read_rows(std::string& err) {
    return in_parts(now_.n(), err, [&](int from, int to, std::string& e) { return read_(now_.bytes.data(), from, to, e); });
}

void PromptRows::stop() {
    stop_ = true;
    if (reading_.joinable()) reading_.join();
    if (asking_.joinable()) asking_.join();
    stop_ = false;
    next_.pos = -1;
}

void PromptRows::coming(std::span<const int32_t> tokens) {
    stop();
    coming_ = tokens;
    tally_ = {};
}

PromptRows::Tally PromptRows::tally() {
    stop();
    return tally_;
}

void PromptRows::name(const std::vector<int32_t>& seq, int64_t pos, int n) {
    const size_t p = static_cast<size_t>(pos);
    now_.set(pos, p >= 2 ? seq[p - 2] : -1, p >= 1 ? seq[p - 1] : -1, seq.data() + p, n);
    name_rows(now_);
    ask_(now_.rows.data(), now_.rows.size());
}

void PromptRows::name(std::span<const std::array<int32_t, 3>> each) {
    now_.set(-1, -1, -1, nullptr, 0);
    now_.tokens.resize(each.size() + 2);   // a part's length; the rows below go by each conversation's own tokens
    now_.rows.resize(each.size() * PLE_N_HEADS);
    for (size_t i = 0; i < each.size(); ++i) kernels::ngram_rows(&each[i][2], each[i].data(), 1, consts_, &now_.rows[i * PLE_N_HEADS]);
    ask_(now_.rows.data(), now_.rows.size());
}

void PromptRows::begin(const std::vector<int32_t>& seq, int64_t pos, int n) {
    const size_t p = static_cast<size_t>(pos);
    now_.set(pos, p >= 2 ? seq[p - 2] : -1, p >= 1 ? seq[p - 1] : -1, seq.data() + p, n);
    coming_ = coming_.subspan(std::min(static_cast<size_t>(n), coming_.size()));
    on_thread(reading_, [this] {
        if (asking_.joinable()) asking_.join();
        if (next_.pos == now_.pos && next_.tokens == now_.tokens) std::swap(now_, next_);
        else name_rows(now_);
        next_.pos = -1;
        read_ok_ = (now_.fetched || fetch(now_, true, true, read_err_)) && read_rows(read_err_);
    });
}

bool PromptRows::land(std::string& err) {
    if (reading_.joinable()) reading_.join();
    if (!read_ok_) err = read_err_;
    return read_ok_;
}

void PromptRows::ahead(int n) {
    if (n <= 0) return;
    const std::vector<int32_t>& t = now_.tokens;
    next_.set(now_.pos + now_.n(), t[t.size() - 2], t.back(), coming_.data(), n);
    on_thread(asking_, [this] {
        name_rows(next_);
        std::string again;   // a chunk that is not fetched here is fetched when it begins, which says why it cannot be
        (void) fetch(next_, false, true, again);
    });
}

}  // namespace basalt::models::qwen4exp::oldgpu
