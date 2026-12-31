// tests/models/qwen4exp/oldgpu_unread_test.cpp - a Qwen4 prompt whose rows nobody asks logits of (Conversation::no_logits) leaves the
// state, the K/V and the logits of every later token that a read with all its rows leaves, bit for bit. Single reads of many lengths,
// a second turn, a read that is stopped inside a chunk and one after it, a scored read, two conversations in turn.
//
//   qwen4exp_unread_test early|whole [IDS.txt] [--reads 16384,32000] --model PACK --max-context 36864 [--gpu 0 --kv int8 --mtp FILE ...]
//
// early, whole: what the last layer must do in every read without logits; whole with the model's own draft layer and with K/V in RAM.
// (A program from before the change is always "whole".) IDS.txt: token ids of a text, else made-up ones. --reads: single reads of these
// lengths and nothing else. The other words are the program's own flags; it needs the model and an old card.
// The lines that begin with "bits" are the same for two programs with the same output; diff those of two builds. "places" tells how many
// of the written tokens' experts were on the card, which moves a little with the time an upload takes.
// The program starts as a server does; serve() below stands where the server's own is (oldgpu_session.cpp).
#include "models/qwen4exp/oldgpu_session.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "generate/run.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

using basalt::model::Conversation;

int g_fail = 0;
bool g_served = false, g_early = false, g_some = false;
std::vector<int> g_reads = {65, 80, 700, 4000, 8192, 8492, 9000, 16384, 32000};
void check(bool ok, const std::string& what) {
    if (!ok) std::printf("FAIL %s\n", what.c_str()), ++g_fail;
}

constexpr int kWritten = 128;
std::vector<int32_t> g_tokens;

uint64_t hash(const void* data, size_t bytes, uint64_t h = 1469598103934665603ull) {
    const uint8_t* at = static_cast<const uint8_t*>(data);
    for (; bytes >= 8; at += 8, bytes -= 8) {
        uint64_t w;
        std::memcpy(&w, at, 8);
        h = (h ^ w) * 1099511628211ull;
        h ^= h >> 29;
    }
    for (; bytes > 0; ++at, --bytes) h = (h ^ *at) * 1099511628211ull;
    return h;
}
uint64_t hash(const std::vector<float>& v) { return hash(v.data(), v.size() * sizeof(float)); }

std::vector<uint8_t> copy_of(basalt::core::RunningState& now, const std::string& name) {
    std::string err;
    std::vector<uint8_t> state(now.bytes());
    std::copy(now.head.begin(), now.head.end(), state.begin());
    check(basalt::core::running_copy_out(now, state.data(), err), name + ": the state: " + err);
    return state;
}
std::vector<uint8_t> state_of(Conversation& c, const std::string& name) {
    check(c.settle() && c.saving(), name + ": " + c.error());
    basalt::core::RunningState now;
    c.running_state(now);
    return copy_of(now, name);
}

/// The cells of every complete page and block below the position.
uint64_t cells_of(Conversation& c, const std::string& name) {
    uint64_t h = 0;
    for (const basalt::model::ConversationCells& layer : c.cells(std::max<int64_t>(0, c.position() / 4 - 1) * 4))
        for (const auto& part : layer.parts) {
            std::vector<uint8_t> host(part.bytes);
            if (part.bytes == 0) continue;
            check(c.copy_cells(layer.device, host.data(), part.at, part.bytes, true), name + ": the cells");
            h = hash(host.data(), host.size(), h);
        }
    return h;
}

/// What a conversation has shown: everything that a later token, a drafter or a saved state could read.
struct Seen {
    std::vector<uint64_t> of;
    std::vector<int32_t> ids;
    std::string unread;   ///< what logits() says of the read's last row: an error, or the row's hash
};

/// tokens[from, to) as a server reads them. `unread`: it says that nobody asks their logits. `aside`: the first chunk's end is a
/// checkpoint. False when `stop_at`, a layer counted from 1, ends the read.
bool read(Conversation& c, int from, int to, bool unread, bool aside, int stop_at, const std::string& name) {
    int asked = 0;
    c.reading(to - from, to - from > Conversation::kExactRows);
    c.coming({g_tokens.data() + from, static_cast<size_t>(to - from)});
    if (stop_at > 0) c.stop_when([&] { return ++asked >= stop_at; });
    bool ok = true;
    for (int at = from; ok && at < to;) {
        const int n = c.next_rows(to - at);
        if (aside && at == from && at + n < to && c.sets_aside()) c.aside(0);
        if (unread) c.no_logits();
        ok = c.feed(g_tokens.data() + at, n, true);
        at += n;
    }
    ok = c.settle() && ok;
    check(ok || (stop_at > 0 && c.error() == basalt::model::kReadStopped), name + ": the read: " + c.error());
    c.stop_when(nullptr);
    c.coming({});
    return ok;
}

/// `n` tokens after the read, greedy, the first of them the text's own.
void write(Conversation& c, int32_t token, int n, Seen& s, const std::string& name) {
    std::vector<float> l;
    for (int i = 0; i < n; ++i) {
        if (!c.feed(&token, 1, false) || !c.logits(0, l)) return check(false, name + ": token " + std::to_string(i) + ": " + c.error());
        s.of.push_back(hash(l));
        token = static_cast<int32_t>(std::max_element(l.begin(), l.end()) - l.begin());
        s.ids.push_back(token);
        if (i % 16 != 1 || !c.drafts()) continue;
        int32_t ids[8] = {};
        float chance[8] = {};
        int made = 0;
        check(c.draft(token, 3, [](int, int) { return true; }, ids, chance, made), name + ": a draft: " + c.error());
        s.of.push_back(hash(ids, sizeof ids[0] * static_cast<size_t>(made), hash(chance, sizeof chance[0] * static_cast<size_t>(made))));
    }
}

void show(const std::string& name, const Seen& s) {
    std::printf("bits %s: %016llx, ids %016llx, first logits %016llx\n", name.c_str(), static_cast<unsigned long long>(hash(s.of.data(), s.of.size() * 8)),
                static_cast<unsigned long long>(hash(s.ids.data(), s.ids.size() * 4)), static_cast<unsigned long long>(s.of.size() > 1 ? s.of[1] : 0));
    std::fflush(stdout);
}

Seen cold(Conversation& c, int n, bool unread, bool aside, const std::string& name) {
    Seen s;
    check(c.reset(), name + ": reset");
    const auto t0 = std::chrono::steady_clock::now();
    if (!read(c, 0, n, unread, aside, 0, name)) return s;
    const auto t1 = std::chrono::steady_clock::now();
    std::vector<float> l;
    s.unread = c.logits(c.next_rows(n) == n ? n - 1 : 0, l) ? std::to_string(hash(l)) : c.error();
    if (aside && c.sets_aside() && c.next_rows(n) < n) {
        basalt::core::RunningState kept;
        c.aside_state(kept);
        const std::vector<uint8_t> state = copy_of(kept, name + ", checkpoint");
        s.of.push_back(hash(state.data(), state.size()));
    }
    const std::vector<uint8_t> state = state_of(c, name);
    s.of.insert(s.of.begin(), hash(state.data(), state.size()));
    const auto before = c.expert_counts();
    const auto t2 = std::chrono::steady_clock::now();
    write(c, g_tokens[static_cast<size_t>(n)], kWritten, s, name);
    const auto t3 = std::chrono::steady_clock::now();
    const auto after = c.expert_counts();
    s.of.push_back(cells_of(c, name));
    const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    std::printf("places %s: %lld of %lld uses by the written tokens on the card\n", name.c_str(), static_cast<long long>(after.hits - before.hits),
                static_cast<long long>(after.lookups - before.lookups));
    std::printf("time %s: read %.0f ms, %d written with all their logits copied %.0f ms\n", name.c_str(), ms(t0, t1), kWritten, ms(t2, t3));
    return s;
}

/// The error where the last layer ends early; else the row's own logits.
void judge(const Seen& whole, const Seen& unread, const std::string& name) {
    check(!whole.of.empty() && whole.of == unread.of && whole.ids == unread.ids, name + ": the state, the K/V and every later row have the same bits");
    const bool told = unread.unread.find("read without them") != std::string::npos;
    check(told == g_early, name + (g_early ? ": the last layer ends at the keys and values" : ": the last layer runs whole"));
    check(told || unread.unread == whole.unread, name + ": logits() of the read's row is an error or right, it says: " + unread.unread);
    std::printf("rule %s: %s\n", name.c_str(), told ? "the last layer ended at the keys and values" : "the last layer ran whole");
}

/// Two turns: `first` tokens, 16 written, then `more` read on.
Seen turns(Conversation& c, int first, int more, bool unread, const std::string& name) {
    Seen s;
    check(c.reset(), name + ": reset");
    if (!read(c, 0, first, unread, false, 0, name)) return s;
    write(c, g_tokens[static_cast<size_t>(first)], 16, s, name);
    if (!read(c, first, first + more, unread, false, 0, name)) return s;
    write(c, g_tokens[static_cast<size_t>(first + more)], 16, s, name);
    s.of.push_back(cells_of(c, name));
    return s;
}

/// `kept` tokens, a read that is stopped at `stop_at` (0: no such read), the state before it again, and another read.
Seen stopped(Conversation& c, int kept, int n, int stop_at, const std::string& name) {
    Seen s;
    std::string err;
    check(c.reset(), name + ": reset");
    if (!read(c, 0, kept, true, false, 0, name)) return s;
    const std::vector<uint8_t> state = state_of(c, name);
    if (stop_at > 0) {
        check(!read(c, kept, kept + n, true, false, stop_at, name), name + ": the read is stopped");
        (void) c.settle();
    }
    basalt::core::RunningState now;
    c.running_state(now);
    check(now.bytes() == state.size() && basalt::core::running_copy_in(now, state.data(), err), name + ": the state comes back: " + err);
    c.restored(kept);
    c.restored_head(state.data());
    c.set_history(g_tokens.data(), kept);
    if (!read(c, kept, kept + n / 2, true, false, 0, name)) return s;
    write(c, g_tokens[static_cast<size_t>(kept + n / 2)], 16, s, name);
    s.of.push_back(cells_of(c, name));
    return s;
}

}  // namespace

namespace basalt::models::qwen4exp::oldgpu {

int serve(Options&, core::ModelFile&, const core::ModelGeometry&, model::Conversation& c, model::ConversationSlots& slots, int chats) {
    g_served = true;
    const int room = static_cast<int>(c.max_context()) - kWritten - 1;
    if (g_tokens.empty())
        for (size_t i = 0; i < 40000; ++i) g_tokens.push_back(static_cast<int32_t>(1000 + (i * 7919 + i * i * 31) % 40000));
    for (const int n : g_reads) {
        if (n > room || n >= static_cast<int>(g_tokens.size())) {
            check(!g_some, std::to_string(n) + " tokens: no room or too few ids");
            continue;
        }
        const std::string name = std::to_string(n) + " tokens";
        const bool aside = n == 9000 || n == 16384;
        // a drafter names the tokens it has seen, in earlier conversations too: both arms begin with all of this one's
        if (c.drafts()) (void) cold(c, n, false, false, name + " before");
        const Seen whole = cold(c, n, false, aside, name + " whole"), unread = cold(c, n, true, aside, name + " unread");
        judge(whole, unread, name);
        show(name, unread);
    }
    if (g_some) return 0;
    if (room > 5000) {
        const Seen whole = turns(c, 4000, 700, false, "two turns whole"), unread = turns(c, 4000, 700, true, "two turns unread");
        check(!whole.of.empty() && whole.of == unread.of && whole.ids == unread.ids, "two turns: the same bits");
        show("two turns", unread);
        const Seen going = stopped(c, 700, 4000, 0, "not stopped");
        for (const int at : {2, 20, 40}) {
            const Seen after = stopped(c, 700, 4000, at, "stopped at layer " + std::to_string(at));
            check(!going.of.empty() && after.of == going.of && after.ids == going.ids, "stopped at layer " + std::to_string(at) + ": the reads after it have the bits of a run without the stop");
        }
        show("after a stop", going);
    }
    if (room > 2100) {   // a scored read keeps its rows: the accuracy gate reads them
        Seen s;
        std::vector<float> l;
        check(c.reset(), "scored read: reset");
        if (read(c, 0, 1999, false, false, 0, "scored read"))
            for (int row = std::max(0, 1999 - c.feed_rows()); row < 1999 && c.next_rows(1999) == 1999; ++row) {
                if (!c.logits(row, l)) {
                    check(false, "scored read: row " + std::to_string(row) + ": " + c.error());
                    break;
                }
                s.of.push_back(hash(l));
            }
        show("scored read of " + std::to_string(s.of.size()) + " rows", s);
    }
    if (chats > 1 && room > 5000) {   // the second reads and writes between the first one's read and its reply
        const auto both = [&](bool unread, const std::string& name) {
            Seen s;
            for (const int k : {0, 1}) {
                check(slots.select(k) && c.reset(), name + ": conversation " + std::to_string(k));
                (void) read(c, 0, k == 0 ? 4000 : 700, unread, false, 0, name);
                if (k == 1) write(c, g_tokens[700], 16, s, name);
            }
            std::vector<float> l;
            check(slots.select(0) && !c.logits(0, l), name + ": the first one's rows are gone");
            write(c, g_tokens[4000], 16, s, name);
            s.of.push_back(cells_of(c, name));
            check(slots.select(1), name + ": back to the second");
            write(c, g_tokens[701], 16, s, name);
            s.of.push_back(cells_of(c, name));
            return s;
        };
        const Seen whole = both(false, "two conversations whole"), unread = both(true, "two conversations unread");
        check(whole.of == unread.of && whole.ids == unread.ids, "two conversations: the same bits");
        show("two conversations", unread);
    }
    return 0;
}

}  // namespace basalt::models::qwen4exp::oldgpu

/// The whole numbers in a text.
static std::vector<int32_t> numbers_in(const std::string& text) {
    std::vector<int32_t> out;
    for (size_t at = 0; at < text.size();) {
        if (std::isdigit(static_cast<unsigned char>(text[at])) == 0) {
            ++at;
            continue;
        }
        size_t used = 0;
        out.push_back(static_cast<int32_t>(std::stol(text.substr(at, 12), &used)));
        at += used;
    }
    return out;
}

int main(int argc, char** argv) {
    std::vector<std::string> words(argv, argv + argc);
    const std::string ends = argc > 1 ? argv[1] : "";
    if (ends != "early" && ends != "whole") {
        std::printf("usage: qwen4exp_unread_test early|whole [IDS.txt] [--reads N,N] --model PACK [the program's flags]\n");
        return 2;
    }
    g_early = ends == "early";
    words.erase(words.begin() + 1);
    if (words.size() > 1 && words[1][0] != '-') {
        std::ifstream in(words[1]);
        g_tokens = numbers_in({std::istreambuf_iterator<char>(in), {}});
        check(!g_tokens.empty(), "no ids in " + words[1]);
        words.erase(words.begin() + 1);
    }
    if (words.size() > 2 && words[1] == "--reads") {
        g_reads = numbers_in(words[2]);
        g_some = true;
        words.erase(words.begin() + 1, words.begin() + 3);
    }
    words.insert(words.begin() + 1, "--serve");
    std::vector<char*> args;
    for (std::string& w : words) args.push_back(w.data());
    const int code = basalt::program::generate::run(static_cast<int>(args.size()), args.data());
    check(g_served && code == 0, "the model is served");
    std::printf("qwen4exp_unread_test: %s\n", g_fail == 0 ? "ok" : "FAILED");
    return g_fail != 0;
}
