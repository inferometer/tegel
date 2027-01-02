// tests/models/qwen4exp/oldgpu_prompt_rows_test.cpp - which n-gram rows a prompt's chunks ask for, and when.
#include "basalt/core/progress.hpp"
#include "models/qwen4exp/oldgpu_prompt_rows.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

using namespace basalt;
using models::qwen4exp::oldgpu::PromptRows;
using kernels::PLE_N_HEADS;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) { ++failures; std::printf("FAIL %s\n", what); }
}

/// A drive that notes what it is asked for, `wait` for every call, what is copied from it and the rows read last. A row's bytes are
/// its number. It gives a byte for a row: when it is asked for, or when it is copied if the system `drops` what was asked for.
struct Drive {
    std::chrono::microseconds wait{0};
    bool drops = false;
    static inline thread_local uint64_t bytes = 0;
    std::mutex mu;
    std::vector<uint32_t> asked, taken, read;
    size_t most_between = 0;   ///< asked for and not copied yet
    bool fails = false;

    PromptRows::Ask ask() {
        return [this](const uint32_t* rows, size_t n) {
            if (wait.count() > 0) std::this_thread::sleep_for(wait);
            const std::lock_guard<std::mutex> lock(mu);
            asked.insert(asked.end(), rows, rows + n);
            most_between = std::max(most_between, asked.size() - taken.size());
            if (!drops) bytes += n;
        };
    }
    PromptRows::Take take() {
        return [this](const uint32_t* rows, size_t n, uint8_t* to, std::string& err) {
            const std::lock_guard<std::mutex> lock(mu);
            taken.insert(taken.end(), rows, rows + n);
            std::memcpy(to, rows, n * sizeof(uint32_t));
            if (drops) bytes += n;
            if (fails) err = "no such row";
            return !fails;
        };
    }
    PromptRows::Read reads() {
        return [this](const uint8_t* rows, int from, int to, std::string&) {
            const std::lock_guard<std::mutex> lock(mu);
            const size_t at = static_cast<size_t>(from) * PLE_N_HEADS, end = static_cast<size_t>(to) * PLE_N_HEADS;
            read.resize(std::max(read.size(), end));
            std::memcpy(&read[at], rows + at * sizeof(uint32_t), (end - at) * sizeof(uint32_t));
            return true;
        };
    }
    void open(PromptRows& rows) { rows.open(kernels::ple_artifact_consts(), sizeof(uint32_t), ask(), take(), reads(), given); }
    static uint64_t given() { return bytes; }
    size_t count() {
        const std::lock_guard<std::mutex> lock(mu);
        return asked.size();
    }
};

static constexpr std::chrono::microseconds kSlow{2000};   // for 256 rows: what is asked for ahead can be stopped midway

static std::vector<int32_t> text(int n, uint32_t seed) {
    std::vector<int32_t> t(static_cast<size_t>(n));
    for (int32_t& x : t) x = static_cast<int32_t>((seed = seed * 1664525u + 1013904223u) >> 14);
    return t;
}

/// The rows of tokens [from, to) of `t`, by the definition.
static std::vector<uint32_t> rows_of(const std::vector<int32_t>& t, int from, int to) {
    std::vector<uint32_t> all;
    for (int p = from; p < to; ++p) {
        const int32_t prev[2] = {p >= 2 ? t[static_cast<size_t>(p - 2)] : -1, p >= 1 ? t[static_cast<size_t>(p - 1)] : -1};
        uint32_t r[PLE_N_HEADS];
        kernels::ngram_rows(&t[static_cast<size_t>(p)], prev, 1, kernels::ple_artifact_consts(), r);
        all.insert(all.end(), r, r + PLE_N_HEADS);
    }
    return all;
}

static bool same_rows(std::vector<uint32_t> a, std::vector<uint32_t> b) {
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    return a == b;
}

/// The conversation up to the end of a chunk, as the runtime has it when it runs one.
static std::vector<int32_t> until(const std::vector<int32_t>& t, int end) { return {t.begin(), t.begin() + end}; }

/// New text from position `from` on: every chunk's rows are asked for once, the next chunk's while this one runs and no more.
static void chunks(int from) {
    Drive d;
    d.wait = kSlow;
    PromptRows rows;
    d.open(rows);
    const std::vector<int32_t> t = text(1500, 7);
    const int end = static_cast<int>(t.size()), chunk = 400;
    rows.coming({t.data() + from, t.size() - static_cast<size_t>(from)});
    std::string err;
    for (int at = from; at < end;) {
        const int n = std::min(chunk, end - at);
        d.read.clear();
        rows.begin(until(t, at + n), at, n);
        check(rows.land(err) && d.read == rows_of(t, at, at + n), "a chunk reads its own rows, the first after the two tokens before it");
        check(same_rows(d.asked, rows_of(t, from, at + n)), "asked for: every row up to the chunk's end, once, and none behind it");
        check(rows.left() == end - at - n, "the tokens no chunk has taken");
        rows.ahead(std::min<int>(chunk, static_cast<int>(rows.left())));
        at += n;
        for (int ms = 0; ms < 5000 && d.count() < rows_of(t, from, std::min(at + chunk, end)).size(); ++ms) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        check(same_rows(d.asked, rows_of(t, from, std::min(at + chunk, end))), "the next chunk's rows are asked for before it begins, up to the text's end");
    }
    rows.coming({});
}

/// The stall guard sees every group of rows that landed, and nothing where none did.
static void heartbeat() {
    const auto beats = [](bool fails) {
        Drive d;
        d.fails = fails;
        PromptRows rows;
        d.open(rows);
        const std::vector<int32_t> t = text(400, 5);
        const uint64_t before = core::progress().beats.load();
        std::string err;
        rows.coming(t);
        rows.begin(t, 0, 400);
        check(rows.land(err) != fails, "a chunk lands unless its rows cannot be read");
        return core::progress().beats.load() - before;
    };
    check(beats(false) >= 400 / 16, "a heartbeat for each 16 tokens' rows");
    check(beats(true) == 0, "none for rows that did not land");
}

static void cancelled() {
    Drive d;
    d.wait = kSlow;
    PromptRows rows;
    d.open(rows);
    const std::vector<int32_t> t = text(8000, 11);
    std::string err;
    rows.coming(t);
    d.read.clear();
    rows.begin(until(t, 100), 0, 100);
    check(rows.land(err), "the first chunk lands");
    rows.ahead(7900);
    rows.coming({});
    const size_t then = d.count();
    check(then < rows_of(t, 0, 4000).size(), "a cancelled read ends what is asked for ahead");
    std::this_thread::sleep_for(5 * kSlow);
    check(d.count() == then && rows.left() == 0, "and asks for nothing more");

    std::vector<int32_t> other = until(t, 100);   // another text goes on from the same position
    const std::vector<int32_t> more = text(300, 13);
    other.insert(other.end(), more.begin(), more.end());
    rows.coming({other.data() + 100, 300});
    d.read.clear();
    rows.begin(other, 100, 300);
    check(rows.land(err) && d.read == rows_of(other, 100, 400), "the next text reads its own rows");
}

/// A system short of RAM drops pages it has read: a row is copied soon after it is asked for, and once.
static void soon_and_once(bool drops) {
    Drive d;
    d.drops = drops;
    PromptRows rows;
    d.open(rows);
    const std::vector<int32_t> t = text(3100, 17);
    std::string err;
    rows.coming(t);
    d.read.clear();
    rows.begin(until(t, 100), 0, 100);
    check(rows.land(err), "a chunk lands");
    rows.ahead(3000);
    d.read.clear();
    rows.begin(t, 100, 3000);
    check(rows.land(err) && d.read == rows_of(t, 100, 3100), "the chunk fetched ahead is read");
    const std::vector<uint32_t> all = rows_of(t, 0, 3100);
    check(same_rows(d.asked, all) && same_rows(d.taken, all), "every row is asked for once and copied once");
    check(d.most_between <= 3 * 256, "few rows are asked for and not copied yet");
    const PromptRows::Tally tally = rows.tally();
    check(tally.rows == all.size() && tally.asked == (drops ? 0 : all.size()) && tally.missed == (drops ? all.size() : 0), "what the drive gave, and when");
    rows.coming({});
    check(rows.tally().rows == 0, "each prompt counts its own");
}

static void others() {
    Drive d;
    PromptRows rows;
    d.open(rows);
    const std::vector<int32_t> t = text(600, 19);
    std::string err;
    d.read.clear();
    rows.name(until(t, 41), 40, 1);
    check(rows.read(err) && d.read == rows_of(t, 40, 41) && same_rows(d.asked, d.read), "a decoded token's rows");

    d.wait = kSlow;
    rows.coming(t);
    d.read.clear();
    rows.begin(until(t, 200), 0, 200);
    check(rows.land(err), "a chunk lands");
    rows.ahead(300);
    d.read.clear();
    rows.begin(until(t, 250), 200, 50);
    check(rows.land(err) && d.read == rows_of(t, 200, 250), "a chunk of another length than the one asked for ahead");

    d.fails = true;
    d.read.clear();
    rows.begin(until(t, 300), 250, 50);
    check(!rows.land(err) && err == "no such row", "a row that cannot be read fails the chunk");
    d.fails = false;
    d.wait = std::chrono::microseconds{0};
    rows.coming({t.data() + 250, 100});
    d.read.clear();
    rows.begin(until(t, 300), 250, 50);
    check(rows.land(err), "a chunk lands");
    d.fails = true;
    rows.ahead(50);
    d.read.clear();
    rows.begin(until(t, 350), 300, 50);
    err.clear();
    check(!rows.land(err) && err == "no such row", "so does one that could not be fetched ahead");
    d.fails = false;
    d.read.clear();
    rows.begin(until(t, 350), 300, 50);
    rows.coming({});   // a chunk that failed before it landed
    d.read.clear();
    rows.begin(until(t, 350), 300, 50);
    check(rows.land(err) && d.read == rows_of(t, 300, 350), "the chunk after a failed one lands");
}

int main() {
    chunks(0);
    chunks(1);
    chunks(37);
    heartbeat();
    cancelled();
    soon_and_once(false);
    soon_and_once(true);
    others();
    if (failures == 0) std::printf("oldgpu_prompt_rows_test: ok\n");
    return failures == 0 ? 0 : 1;
}
