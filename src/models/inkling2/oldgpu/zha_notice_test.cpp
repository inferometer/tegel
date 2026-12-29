// src/models/inkling2/oldgpu/zha_notice_test.cpp - what a start with --kv zha says of --kv int8: that it starts too, and at what price.
#include "models/inkling2/oldgpu/zha_notice.hpp"

#include <cstdio>
#include <string>

int main() {
    using basalt::models::inkling2::oldgpu::zha_notice;
    int failures = 0;
    const auto expect = [&](const std::string& got, const std::string& want) {
        if (got != want) ++failures;
        std::printf("  %s %s\n", got == want ? "ok  " : "FAIL", got.c_str());
    };
    const std::string head = "--kv zha is for chats too long for the card: --kv int8 also starts with ";
    expect(zha_notice({131072, 4096, 4096, 636, 3072}), head + "131072 tokens on it and changes answers less; with a full context about 636 of 3072 experts stay on the card");
    expect(zha_notice({262144, 2560, 8192, 140, 3072}),
           head + "262144 tokens on it and changes answers less; with a full context about 140 of 3072 experts stay on the card, and prompts are read 2560 tokens at a time, not 8192");
    return std::printf(failures ? "%d FAILED\n" : "all passed\n", failures), failures > 0;
}
