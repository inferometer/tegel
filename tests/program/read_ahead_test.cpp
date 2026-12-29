// tests/program/read_ahead_test.cpp - the start of the next prompt, read while no request is there: the next request answers with the
// bits it has without that, whether it begins as foreseen, sends the thinking back, belongs to another chat, or comes in the
// middle of the read; and what was on the card is there again, cell by cell.
#include "digest_server.hpp"

#include <utility>

using namespace digest;

namespace {

constexpr int kWritten = 120;   // thinking and answer

Tokens with(Tokens t, const Tokens& more) { return t.insert(t.end(), more.begin(), more.end()), t; }
/// A reply sent back without its thinking, `n` tokens, and the next message of `user` tokens.
Tokens dropped(int64_t n) {
    Tokens t;
    for (int64_t i = 0; i < n; ++i) t.push_back(9 + (int) (i * 3 % 17));
    return t;
}
Tokens message(int64_t user) {
    Tokens t{kTurn, kUser};
    for (int64_t i = 0; i < user; ++i) t.push_back(8 + (int) (i * 5 % 13));
    return with(t, {kTurn, kReply});
}

struct Case {
    Server s{0};
    Tokens first = chat(1, 1003, 1003, 300);
    Case() {
        s.opts.read_ahead = basalt::program::CommonOptions::ReadAhead::on;
        s.ask(first, kWritten);
    }
    Tokens live() const { return s.rt->live; }
    std::vector<uint64_t> cells() const { return {s.model.cell.begin(), s.model.cell.begin() + (std::ptrdiff_t) s.rt->live.size()}; }
    /// The server's word on how the next prompt begins, and the idle engine.
    void foresee(const Tokens& next) {
        s.rt->in_lines.push_back(Server::line("GEN 1 ahead=2", with(next, {5, 5})));
        check(s.rt->dispatch() == Flow::next, "the word on the next prompt is taken");
        s.rt->read_ahead();
    }
    bool held() const { return s.rt->ahead.held; }
};

bool same(Case& a, Case& b) {
    return a.live() == b.live() && a.cells() == b.cells() && a.s.model.at == b.s.model.at && a.s.model.row == b.s.model.row && a.s.rt->checks.size() == b.s.rt->checks.size() &&
           std::equal(a.s.rt->checks.begin(), a.s.rt->checks.end(), b.s.rt->checks.begin(), [](const auto& x, const auto& y) { return x.ids == y.ids; });
}

void turns(int64_t reply, int64_t user) {
    const std::string what = "a reply of " + std::to_string(reply) + ", a message of " + std::to_string(user) + ": ";
    const Tokens begin = with(with(chat(1, 1003, 1003, 300), dropped(reply)), {kTurn});
    const Tokens next = with(with(chat(1, 1003, 1003, 300), dropped(reply)), message(user)), after = with(with(next, dropped(90)), message(20));
    const Tokens other = chat(2, 900, 100, 50);
    Case plain, ahead;
    ahead.foresee(begin);
    const bool long_enough = (int64_t) begin.size() - (int64_t) ahead.s.rt->checks.back().ids.size() > 64;
    check(ahead.held() == long_enough, what + "read ahead only where the arithmetic is certain");
    check(ahead.s.ask(next) == plain.s.ask(next), what + "the next turn");
    check(ahead.s.read + (long_enough ? 64 : 0) <= plain.s.read, what + "which read less");
    check(same(ahead, plain), what + "and left the same behind");
    check(ahead.s.ask(after) == plain.s.ask(after), what + "the turn after it");

    Case kept, kept_plain;   // the client sends the thinking back
    const Tokens whole = with(kept.live(), message(user));
    kept.foresee(begin);
    check(kept.s.ask(whole) == kept_plain.s.ask(whole) && kept.s.read == kept_plain.s.read && same(kept, kept_plain), what + "the thinking comes back");

    Case left, left_plain;   // another chat, then this one again, both ways
    left.foresee(begin);
    check(left.s.ask(other) == left_plain.s.ask(other) && same(left, left_plain), what + "another chat");
    check(left.s.ask(whole) == left_plain.s.ask(whole) && left.s.read == left_plain.s.read && same(left, left_plain), what + "and back");

    Case put, still;
    put.foresee(begin);
    put.s.rt->in_lines.push_back("VRAM");
    (void) put.s.rt->dispatch();
    check(!put.held() && same(put, still), what + "a command finds the chat as it was");
}

/// A request that comes while `rows` of the read are done.
void in_the_middle(int rows) {
    const std::string what = "a request after " + std::to_string(rows) + " rows: ";
    const Tokens base = chat(1, 1003, 1003, 300), begin = with(base, dropped(110)), next = with(begin, message(30));
    Case cut, plain;
    int left = rows / 64;
    cut.s.model.while_reading = [&] {
        if (--left == 0) cut.s.rt->in_lines.push_back("VRAM");
    };
    cut.foresee(begin);
    cut.s.model.while_reading = nullptr;
    check(cut.s.rt->in_lines.size() == 1 && !cut.held(), what + "it stops");
    check(same(cut, plain), what + "everything is back");
    (void) cut.s.rt->dispatch();
    check(cut.s.ask(next) == plain.s.ask(next) && cut.s.read == plain.s.read, what + "the turn is as without");
}

/// Two requests come into the read, this chat's next turn and another chat's, in either order: one waits while the other is served.
void two_in_the_middle(bool this_chat_first) {
    const std::string what = this_chat_first ? "the next turn, another chat waits: " : "another chat, the next turn waits: ";
    const Tokens begin = with(chat(1, 1003, 1003, 300), dropped(110)), next = with(begin, message(30)), other = chat(2, 900, 100, 50);
    const std::vector<Tokens> asked = this_chat_first ? std::vector<Tokens>{next, other} : std::vector<Tokens>{other, next};
    Case cut, plain;
    bool come = false;
    cut.s.model.while_reading = [&] {
        if (std::exchange(come, true)) return;
        for (const Tokens& t : asked) cut.s.rt->in_lines.push_back(Server::line("GEN 3", t));
    };
    cut.foresee(begin);
    cut.s.model.while_reading = nullptr;
    check(cut.s.rt->in_lines.size() == 2 && !cut.held() && same(cut, plain), what + "it stops and everything is back");
    for (const Tokens& t : asked) {
        Digest& m = cut.s.model;
        m.answered = false, m.rows_read = 0;
        check(cut.s.rt->dispatch() == Flow::next && m.answered, what + "the request is answered");
        const int64_t read = m.rows_read;
        check(m.answer == plain.s.ask(t) && read == plain.s.read && same(cut, plain), what + "as without the read");
    }
    check(cut.s.rt->in_lines.empty(), what + "none is left");
}

/// The save of a long pause between the read and the next turn: it finds the chat as it was, and the read is made again.
void saved_in_a_pause() {
    const Tokens begin = with(with(chat(1, 1003, 1003, 300), dropped(110)), {kTurn}), next = with(with(chat(1, 1003, 1003, 300), dropped(110)), message(30));
    Case saved, ahead, plain;
    saved.foresee(begin), ahead.foresee(begin);
    (void) saved.s.rt->spill_to_disk(false, 1, true);
    check(!saved.held() && same(saved, plain), "a save in a pause finds the chat as it was");
    saved.s.rt->read_ahead();
    check(saved.held() && saved.live() == ahead.live(), "and what was read ahead is read again");
    const uint64_t answer = plain.s.ask(next);
    check(saved.s.ask(next) == answer && ahead.s.ask(next) == answer && saved.s.read == ahead.s.read && saved.s.read < plain.s.read && same(saved, plain),
          "the next turn reads as little as without the save");
    Case ended;
    ended.foresee(begin);
    (void) ended.s.rt->spill_to_disk(true, SIZE_MAX);
    check(!ended.held() && ended.s.rt->ahead.next.empty(), "the save at the end asks for nothing");
}

}  // namespace

int main() {
    for (const int64_t reply : {20, 62, 63, 64, 65, 80, 100, 118})
        for (const int64_t user : {1, 15, 40, 200}) turns(reply, user);
    in_the_middle(64);
    two_in_the_middle(true), two_in_the_middle(false);
    saved_in_a_pause();
    {
        Case off;
        off.s.opts.read_ahead = basalt::program::CommonOptions::ReadAhead::auto_mode;
        off.foresee(with(off.first, dropped(100)));
        check(!off.held(), "a model that was not measured to gain reads nothing ahead");
        Case slot;
        const bool alone = slot.s.rt->reads_ahead();
        slot.s.rt->bs.resize(1);
        check(alone && !slot.s.rt->reads_ahead(), "nor does one with a batch slot, asked to or not");
        Case none;
        const Tokens live = none.live();
        none.foresee(with(live, {kTurn}));
        check(!none.held() && none.live() == live, "a client that sends all back needs nothing");
        none.foresee(chat(2, 900, 100, 400));
        check(!none.held() && none.live() == live, "nor does another chat");
    }
    std::printf("read_ahead_test: %s\n", g_fail == 0 ? "ok" : "FAILED");
    return g_fail != 0;
}
