// tests/models/qwen4exp/oldgpu_prompt_rows_test.cpp - which n-gram rows a prompt's chunks ask for, and when.
#include "models/qwen4exp/oldgpu_prompt_rows.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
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

/// A drive that notes what it is asked for, `wait` for every call, and the rows read last. It gives a byte for a row: when the row
/// is asked for, or when it is read if the system `drops` what was asked for.
struct Drive {
    std::chrono::microseconds wait{0};
    bool in_ram = false, drops = false;
    static inline thread_local uint64_t bytes = 0;
    std::mutex mu;
    std::vector<uint32_t> asked, read;
    bool fails = false;

    PromptRows::Ask ask() {
        return [this](const uint32_t* rows, size_t n) {
            if (wait.count() > 0) std::this_thread::sleep_for(wait);
            const std::lock_guard<std::mutex> lock(mu);
            asked.insert(asked.end(), rows, rows + n);
            if (!in_ram && !drops) bytes += n;
        };
    }
    PromptRows::Read reads() {
        return [this](const uint32_t* rows, int from, int to, std::string& err) {
            const std::lock_guard<std::mutex> lock(mu);
            const size_t at = static_cast<size_t>(from) * PLE_N_HEADS, end = static_cast<size_t>(to) * PLE_N_HEADS;
            read.resize(std::max(read.size(), end));
            std::copy(rows + at, rows + end, read.begin() + static_cast<std::ptrdiff_t>(at));
            if (!in_ram && drops) bytes += end - at;
            if (fails) err = "no such row";
            return !fails;
        };
    }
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
    rows.open(kernels::ple_artifact_consts(), d.ask(), d.reads(), Drive::given);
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

static void cancelled() {
    Drive d;
    d.wait = kSlow;
    PromptRows rows;
    rows.open(kernels::ple_artifact_consts(), d.ask(), d.reads(), Drive::given);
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

/// Nothing is asked for ahead when it brings nothing: rows in RAM, a system that does not keep them, a drive nobody counts.
static void not_ahead(const char* what, bool in_ram, bool drops, bool counted) {
    Drive d;
    d.in_ram = in_ram;
    d.drops = drops;
    PromptRows rows;
    rows.open(kernels::ple_artifact_consts(), d.ask(), d.reads(), counted ? PromptRows::Drive(Drive::given) : [] { return uint64_t{0}; });
    const std::vector<int32_t> t = text(3000, 17);
    std::string err;
    rows.coming(t);
    d.read.clear();
    rows.begin(until(t, 1500), 0, 1500);
    check(rows.land(err), what);
    const size_t then = d.count();
    rows.ahead(1500);
    const PromptRows::Tally tally = rows.tally();   // ends what is asked for ahead, so the count is final
    check(d.count() == then && then == 1500 * PLE_N_HEADS, what);
    check(tally.rows == then && tally.asked == 0 && tally.missed == (drops && counted ? then : 0), what);
    d.read.clear();
    rows.begin(t, 1500, 1500);
    check(rows.land(err) && d.read == rows_of(t, 1500, 3000), "the next chunk asks for its rows itself");
}

/// A system that begins to drop what was asked for ends it for the prompt; the next prompt tries again.
static void dropped() {
    Drive d;
    PromptRows rows;
    rows.open(kernels::ple_artifact_consts(), d.ask(), d.reads(), Drive::given);
    const std::vector<int32_t> t = text(400, 23);
    std::string err;
    const auto step = [&](int at) {   // whether the chunk after the one at `at` is asked for ahead
        d.read.clear();
        rows.begin(until(t, at + 100), at, 100);
        check(rows.land(err), "a chunk lands");
        const size_t then = d.count();
        rows.ahead(100);
        for (int ms = 0; ms < 200 && d.count() < then + 100 * PLE_N_HEADS; ++ms) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return d.count() > then;
    };
    rows.coming(t);
    check(step(0), "rows on the drive are asked for ahead");
    d.drops = true;
    check(!step(100), "not once they were not kept");
    d.drops = false;
    check(!step(200), "nor later in that prompt");
    rows.coming(t);
    check(step(0), "the next prompt tries again");
}

static void others() {
    Drive d;
    PromptRows rows;
    rows.open(kernels::ple_artifact_consts(), d.ask(), d.reads(), Drive::given);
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
    cancelled();
    not_ahead("rows in RAM", true, false, true);
    not_ahead("rows not kept", false, true, true);
    not_ahead("a drive nobody counts", false, false, false);
    dropped();
    others();
    if (failures == 0) std::printf("oldgpu_prompt_rows_test: ok\n");
    return failures == 0 ? 0 : 1;
}
