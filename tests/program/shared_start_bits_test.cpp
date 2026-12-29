// tests/program/shared_start_bits_test.cpp - a chat gets the same bits whatever other chats left behind: read from its first
// token, from a start that it shares with one of them, and with that start placed by --prompt-cache-root at:N.
#include "digest_server.hpp"

using namespace digest;

int main() {
    constexpr int64_t kSystemEnd = 1003;
    for (const int64_t user : {5, 40, 58, 59, 60, 61, 62, 63, 64, 300})
        for (const int64_t parts : {403, 990, 1003})
            for (const int64_t at : {0, 500, 1010, 1100}) {
                const std::string what = "a first turn of " + std::to_string(user) + ", system prompts alike to " + std::to_string(parts) + ", at:" + std::to_string(at);
                const Tokens a = chat(1, kSystemEnd, parts, user), a2 = chat(1, kSystemEnd, parts, user, 2), b = chat(2, kSystemEnd, parts, user),
                             b2 = chat(2, kSystemEnd, parts, user, 2), c = chat(3, kSystemEnd, parts, user);
                const auto alone = [&](std::initializer_list<const Tokens*> asked) {
                    Server s(0);
                    uint64_t last = 0;
                    for (const Tokens* t : asked) last = s.ask(*t);
                    return last;
                };
                Server s(at);
                check(s.ask(a) == alone({&a}), what + ": the first chat");
                check(s.ask(a2) == alone({&a, &a2}), what + ": its next turn");
                check(s.ask(b) == alone({&b}), what + ": a chat that parts from it");
                check(s.ask(c) == alone({&c}), what + ": the next one, from their start");
                const int64_t start = at > 0 && at < (int64_t) c.size() - 2 ? at : parts;
                // at:N also places a start behind the system prompt, which only chats with the same first turn share
                if (start <= parts) check(s.read < (int64_t) c.size() - start + kBlock, what + ": which it did not read again");
                check(s.ask(a2) == alone({&a, &a2}), what + ": back to the first");
                check(s.ask(b2) == alone({&b, &b2}), what + ": and to the second");
            }
    std::printf("shared_start_bits_test: %s\n", g_fail == 0 ? "ok" : "FAILED");
    return g_fail != 0;
}
