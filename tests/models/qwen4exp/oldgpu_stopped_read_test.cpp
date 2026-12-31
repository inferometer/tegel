// tests/models/qwen4exp/oldgpu_stopped_read_test.cpp - a Qwen4 prompt chunk that ends in a checkpoint is stopped between two
// layers, the state before it comes back, and the next feed is a decode window of which one row is kept: the row after it has
// the logits of a run that was never stopped. And a prompt divided where block_rows() allows it has the undivided one's.
//
//   qwen4exp_stopped_read_test --model PACK [--gpu 0 ...]     (the program's own flags; needs the model and an old card)
//
// The program starts as a server does; serve() below stands where the server's own is (oldgpu_session.cpp).
#include "models/qwen4exp/oldgpu_session.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "generate/run.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
bool g_served = false;
void check(bool ok, const std::string& what) {
    if (!ok) std::printf("FAIL %s\n", what.c_str()), ++g_fail;
}

constexpr int kKept = 200;      // the tokens before the checkpoint that comes back
constexpr int kWindow = 4;

/// The logits of the row after a window of kWindow rows of which the first is kept. `stop_at`: the layer, counted from 1, at
/// whose start a read from kKept on is stopped (0: there is none).
std::vector<float> after(basalt::model::Conversation& c, const std::vector<int32_t>& tokens, int stop_at) {
    const std::string name = stop_at > 0 ? "stopped at layer " + std::to_string(stop_at) : "not stopped";
    std::string err;
    std::vector<float> logits;
    check(c.reset(), name + ": reset");
    c.reading(kKept, true);
    c.coming({tokens.data(), kKept});
    check(c.feed(tokens.data(), kKept, true) && c.settle(), name + ": the first read: " + c.error());
    c.coming({});
    basalt::core::RunningState now;
    c.running_state(now);
    std::vector<uint8_t> state(now.bytes());
    std::copy(now.head.begin(), now.head.end(), state.begin());
    check(basalt::core::running_copy_out(now, state.data(), err), name + ": the checkpoint: " + err);
    if (stop_at > 0) {
        const int n = std::min(c.feed_rows(), static_cast<int>(tokens.size()) - kKept);
        int asked = 0;
        c.reading(n, true);
        c.coming({tokens.data() + kKept, static_cast<size_t>(n)});
        c.stop_when([&] { return ++asked >= stop_at; });
        if (c.sets_aside()) c.aside(0);
        const bool ended = c.feed(tokens.data() + kKept, n, true) && c.settle();
        check(!ended && c.error() == basalt::model::kReadStopped && asked >= stop_at, name + ": the read ends there: " + c.error());
        (void) c.settle();
        c.stop_when(nullptr);
        c.coming({});
    }
    check(basalt::core::running_copy_in(now, state.data() , err), name + ": the state comes back: " + err);
    c.restored(kKept);
    c.set_history(tokens.data(), kKept);
    check(c.feed(tokens.data() + kKept, kWindow, false), name + ": the window: " + c.error());
    check(c.keep(kKept + 1), name + ": one row is kept: " + c.error());
    const int32_t next = tokens.back();   // not the token that the window had there
    check(c.feed(&next, 1, false) && c.logits(0, logits), name + ": the next row: " + c.error());
    return logits;
}

/// The logits of the last of `tokens`, read whole or in two parts of which the first has `cut` tokens.
std::vector<float> divided(basalt::model::Conversation& c, const std::vector<int32_t>& tokens, int cut) {
    const std::string name = cut > 0 ? "divided at " + std::to_string(cut) : "whole";
    const int all = static_cast<int>(tokens.size());
    std::vector<float> logits;
    check(all <= c.feed_rows() && c.reset(), name + ": reset");
    c.reading(all, true);
    if (cut > 0) check(c.feed(tokens.data(), cut, true), name + ": the first part: " + c.error());
    check(c.feed(tokens.data() + cut, all - cut, true) && c.settle() && c.logits(all - cut - 1, logits), name + ": " + c.error());
    return logits;
}

}  // namespace

namespace basalt::models::qwen4exp::oldgpu {

int serve(Options&, core::ModelFile&, const core::ModelGeometry&, model::Conversation& c, model::ConversationSlots&, int) {
    g_served = true;
    check(c.window_rows() >= kWindow, "the runtime decodes windows");
    std::vector<int32_t> tokens(1500);
    for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<int32_t>(1000 + (i * 7919 + i * i * 31) % 40000);
    const std::vector<float> want = after(c, tokens, 0);
    const auto same = [&](const std::vector<float>& got) { return got.size() == want.size() && !got.empty() && std::memcmp(got.data(), want.data(), got.size() * 4) == 0; };
    check(same(after(c, tokens, 0)), "two runs that are not stopped agree");
    for (const int at : {1, 2, 7, 20}) check(same(after(c, tokens, at)), "stopped at layer " + std::to_string(at) + ": the next row is that of a run without the stop");
    check(same(after(c, tokens, 0)), "and nothing is left behind");
    const std::vector<float> whole = divided(c, tokens, 0);
    const int block = c.block_rows();
    for (const int cut : {block * (700 / block), block * (700 / block + 1)}) {   // of two neighbours one is no multiple of twice the block
        const std::vector<float> got = divided(c, tokens, cut);
        check(got.size() == whole.size() && !got.empty() && std::memcmp(got.data(), whole.data(), got.size() * 4) == 0,
              "a prompt divided at " + std::to_string(cut) + " has the bits of the undivided one");
    }
    return 0;
}

}  // namespace basalt::models::qwen4exp::oldgpu

int main(int argc, char** argv) {
    std::vector<std::string> words(argv, argv + argc);
    words.insert(words.begin() + 1, {"--serve", "--max-context", "8192"});
    std::vector<char*> args;
    for (std::string& w : words) args.push_back(w.data());
    const int code = basalt::program::generate::run(static_cast<int>(args.size()), args.data());
    check(g_served && code == 0, "the model is served");
    std::printf("qwen4exp_stopped_read_test: %s\n", g_fail == 0 ? "ok" : "FAILED");
    return g_fail != 0;
}
