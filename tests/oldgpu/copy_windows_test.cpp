// Which models' copies the draft policy may widen, by the widths alone. A model that states no width for copies has one width:
// oldgpu_staged_test (Gemma 4) and conversation_session_test (a model without windows, as Inkling).
#include "models/mistral5/oldgpu/windows.hpp"
#include "models/museglimmer/oldgpu/windows.hpp"
#include "models/nemotronh/oldgpu/windows.hpp"
#include "models/qwen35/oldgpu/windows.hpp"
#include "models/qwen4exp/oldgpu_windows.hpp"

#include <cstdio>

using namespace basalt::models;
using basalt::oldgpu::DecodeWindows;

static int fails = 0;
static void check(bool ok, const char* what) {
    if (!ok) ++fails, std::printf("  [FAIL] %s\n", what);
}
static bool grows_to(const DecodeWindows& w, int drafted, int copies) { return w.grow() && w.drafted == drafted && w.copies == copies; }

int main() {
    for (int spec = 2; spec <= 8; ++spec) {
        check(grows_to(mistral5::oldgpu::windows(spec), spec, 16), "NemoChonk: copies grow to 16 rows");
        check(grows_to(nemotronh::oldgpu::windows(spec), spec, 16), "Nemotron: copies grow to 16 rows");
        check(grows_to(museglimmer::oldgpu::windows(spec, 512), spec, 32), "Muse: copies grow to 32 rows");
        check(grows_to(qwen35::oldgpu::windows(spec, true, 512), spec, 16), "the 27B where the few-row kernel runs: copies grow to 16 rows");
        const DecodeWindows chains = qwen35::oldgpu::windows(spec, false, 512);
        check(!chains.grow() && chains.copies == spec, "the 27B elsewhere, Qwen3.6: one width");
        for (const int rows : {0, 1, 4, 8, 9, 64, 256}) {
            const DecodeWindows w = qwen4exp::copy_windows(spec, rows);
            check(!w.grow() && w.copies >= w.drafted && w.held == (w.copies > w.drafted), "Qwen4 and Flash-Next: a window wider than a drafted one is read as a prompt");
        }
    }
    check(mistral5::oldgpu::windows(1).copies == 1 && nemotronh::oldgpu::windows(0).copies == 1 && museglimmer::oldgpu::windows(1, 512).copies == 1 &&
              qwen35::oldgpu::windows(1, true, 512).copies == 1 && !qwen4exp::copy_windows(1, 0).grow(), "without windows no copies are checked");
    check(mistral5::oldgpu::windows(20).drafted == 8 && nemotronh::oldgpu::windows(20).drafted == 8, "a drafted window has 8 rows at most");
    std::printf(fails ? "FAIL\n" : "PASS\n");
    return fails ? 1 : 0;
}
