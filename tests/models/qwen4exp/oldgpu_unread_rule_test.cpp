// tests/models/qwen4exp/oldgpu_unread_rule_test.cpp - when a prompt chunk's rows leave the last layer at the keys and values.
#include "models/qwen4exp/oldgpu_unread.hpp"

#include <cstdio>

using basalt::models::qwen4exp::oldgpu::LastLayer;
using basalt::models::qwen4exp::oldgpu::Unread;

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) ++failures, std::printf("FAIL %s\n", what);
    };
    const LastLayer attention{.attention = true};
    // a feed as the runtime makes one
    const auto feed = [](Unread& u, bool long_prompt, const LastLayer& last) {
        const bool asked = u.take();
        u.begin(asked, long_prompt, last);
        return u.rows();
    };
    Unread u;
    check(!feed(u, true, attention), "a chunk without the call is whole");
    u.ask();
    check(!u.rows(), "the call says nothing of the last feed's rows");
    check(feed(u, true, attention), "the next one ends early");
    check(!feed(u, true, attention), "and that one alone");
    u.ask();
    check(u.take() && !u.rows(), "a feed that fails at once has taken the call");
    check(!feed(u, true, attention), "so the one after it is whole");
    u.ask();
    check(!feed(u, false, attention), "a decoded window or a prompt in single rows' bits is whole");
    check(!feed(u, true, attention), "and took the call too");

    Unread here, there;
    here.ask();
    check(feed(here, true, attention), "the first card of a split");
    there.from(here);
    check(there.rows(), "hands it to the second");
    check(!feed(here, true, attention) && there.rows(), "whose chunk keeps it while the first card starts the next");
    there.from(here);
    check(!there.rows(), "until it takes that one over");

    const auto refused = [&](LastLayer last) {
        Unread x;
        x.ask();
        return !feed(x, true, last);
    };
    check(refused({}), "a recurrent last layer runs whole");
    check(refused({.attention = true, .draft_layer = true}), "the model's draft layer reads what is behind it");
    check(refused({.attention = true, .in_ram = true}), "K/V in RAM brings the cells that the rows select");
    std::printf("qwen4exp_oldgpu_unread_rule_test: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures != 0;
}
