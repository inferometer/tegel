// tests/models/qwen4exp/oldgpu_copy_cut_test.cpp - a Qwen4 copy window (--copy-window) that is cut, and cut again at an earlier
// row, leaves the state of a window cut there at once: the row after it has the same logits. And where the kept rows are all
// read in the exact arithmetic, those of the same tokens read one by one.
//
//   qwen4exp_copy_cut_test --model PACK [--gpu 0 ...]     (the program's own flags; needs the model and an old card)
//
// The program starts as a server does; serve() below stands where the server's own is (oldgpu_session.cpp).
#include "models/qwen4exp/oldgpu_session.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "generate/run.hpp"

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

constexpr int kRead = 200;   // the prompt before the window

/// The logits of the row after `cuts.back()` tokens behind the prompt. They come from a copy window of `window` rows that is
/// cut to each of `cuts` in turn, or with no window from single rows.
std::vector<float> after(basalt::model::Conversation& c, const std::vector<int32_t>& tokens, const std::vector<uint8_t>& state, int window,
                         const std::vector<int>& cuts) {
    std::string name = window > 0 ? "a window of " + std::to_string(window) + " cut to" : "single rows to";
    for (const int cut : cuts) name += " " + std::to_string(cut);
    std::string err;
    std::vector<float> logits;
    basalt::core::RunningState at;   // where the state is now: a window may have changed its place
    c.running_state(at);
    check(at.bytes() == state.size() && basalt::core::running_copy_in(at, state.data(), err), name + ": the state before: " + err);
    c.restored(kRead);
    c.set_history(tokens.data(), kRead);
    const int32_t* rows = tokens.data() + kRead;
    if (window > 0) {
        check(c.feed(rows, window, false), name + ": the window: " + c.error());
        for (size_t i = 0; i < cuts.size(); ++i) {
            const bool kept = i == 0 ? c.keep_exact(kRead + cuts[i]) : c.keep(kRead + cuts[i]);
            check(kept, name + ": cut " + std::to_string(i + 1) + ": " + c.error());
        }
    } else {
        for (int i = 0; i < cuts.back(); ++i) check(c.feed(rows + i, 1, false), name + ": row " + std::to_string(i) + ": " + c.error());
    }
    check(c.position() == kRead + cuts.back(), name + ": the position");
    const int32_t next = tokens.back();   // not the token that the window had there
    check(c.feed(&next, 1, false) && c.logits(0, logits), name + ": the next row: " + c.error());
    return logits;
}

}  // namespace

namespace basalt::models::qwen4exp::oldgpu {

int serve(Options&, core::ModelFile&, const core::ModelGeometry&, model::Conversation& c, model::ConversationSlots&, int) {
    g_served = true;
    check(c.lookup_held() && c.lookup_rows() >= 200, "the runtime reads copy windows");
    std::vector<int32_t> tokens(1500);
    for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<int32_t>(1000 + (i * 7919 + i * i * 31) % 40000);
    std::string err;
    check(c.reset(), "reset");
    c.reading(kRead, true);
    c.coming({tokens.data(), kRead});
    check(c.feed(tokens.data(), kRead, true) && c.settle(), "the prompt: " + c.error());
    c.coming({});
    core::RunningState at;
    c.running_state(at);
    std::vector<uint8_t> state(at.bytes());
    std::copy(at.head.begin(), at.head.end(), state.begin());
    check(core::running_copy_out(at, state.data(), err), "the state before: " + err);
    const auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
        return a.size() == b.size() && !a.empty() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
    };
    const std::vector<float> once = after(c, tokens, state, 100, {20});
    check(same(once, after(c, tokens, state, 100, {20})), "two windows cut once agree");
    check(same(once, after(c, tokens, state, 0, {20})), "a window cut to 20 has the bits of 20 single rows");
    check(same(once, after(c, tokens, state, 100, {40, 20})), "cut to 40 and then to 20: the bits of a cut to 20");
    check(same(once, after(c, tokens, state, 100, {40, 30, 20})), "cut three times: the bits of a cut to 20");
    check(same(once, after(c, tokens, state, 200, {150, 20})), "cut behind whole blocks and then to 20: the bits of a cut to 20");
    const std::vector<float> far = after(c, tokens, state, 200, {150});
    check(same(far, after(c, tokens, state, 200, {180, 150})), "cut to 180 and then to 150: the bits of a cut to 150");
    check(same(once, after(c, tokens, state, 100, {20})), "and nothing is left behind");
    return 0;
}

}  // namespace basalt::models::qwen4exp::oldgpu

int main(int argc, char** argv) {
    std::vector<std::string> words(argv, argv + argc);
    words.insert(words.begin() + 1, {"--serve", "--max-context", "8192", "--copy-window", "256"});
    std::vector<char*> args;
    for (std::string& w : words) args.push_back(w.data());
    const int code = basalt::program::generate::run(static_cast<int>(args.size()), args.data());
    check(g_served && code == 0, "the model is served");
    std::printf("qwen4exp_copy_cut_test: %s\n", g_fail == 0 ? "ok" : "FAILED");
    return g_fail != 0;
}
