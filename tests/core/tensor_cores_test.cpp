// tests/core/tensor_cores_test.cpp - which cards read prompts on tensor cores, and the one choice for a run of several (no GPU).
#include "basalt/core/tensor_cores.hpp"

#include <cstdio>
#include <vector>

using basalt::core::CardChip;
using basalt::core::has_tensor_cores;

int main() {
    int failed = 0;
    const auto expect = [&](bool ok, const char* what) {
        std::printf("%s  %s\n", ok ? "  ok  " : "FAILED", what);
        failed += !ok;
    };
    constexpr CardChip gtx1080{61, 20}, gtx1080ti{61, 28}, p100{60, 56}, v100{70, 80};
    constexpr CardChip gtx1650{75, 14}, gtx1660s{75, 22}, gtx1660ti{75, 24}, t400{75, 6};
    constexpr CardChip rtx2060{75, 30}, rtx2070s{75, 40}, rtx2080ti{75, 68}, t4{75, 40}, rtx3050{86, 16}, rtx3070{86, 46};
    for (const CardChip c : {gtx1080, gtx1080ti, p100, v100}) expect(!has_tensor_cores(c), "a card before sm_75 reads prompts without them");
    for (const CardChip c : {gtx1650, gtx1660s, gtx1660ti, t400}) expect(!has_tensor_cores(c), "a TU116 or TU117 has none");
    for (const CardChip c : {rtx2060, rtx2070s, rtx2080ti, t4}) expect(has_tensor_cores(c), "a larger Turing card has them");
    for (const CardChip c : {rtx3050, rtx3070}) expect(has_tensor_cores(c), "a newer card has them, whatever its size");
    expect(!has_tensor_cores({}), "a card the runtime cannot describe counts as one without");
    // under MPS a process may see fewer SMs than the card has
    for (const CardChip c : {CardChip{75, 15, "NVIDIA GeForce RTX 2060"}, {75, 24, "NVIDIA GeForce RTX 2070 SUPER"}, {75, 20, "Quadro RTX 4000"}, {75, 20, "Tesla T4"}})
        expect(has_tensor_cores(c), "an RTX or Tesla T card has them, however few SMs a limit leaves");
    for (const CardChip c : {CardChip{75, 22, "NVIDIA GeForce GTX 1660 SUPER"}, {75, 14, "NVIDIA GeForce GTX 1650"}, {75, 14, "NVIDIA GeForce MX450"},
                             {75, 6, "NVIDIA T400"}, {75, 14, "NVIDIA T1000"}, {75, 16, "Quadro T2000"}})
        expect(!has_tensor_cores(c), "the names of TU116 and TU117 cards do not pass for one of those");

    const auto run = [](std::vector<CardChip> cards) { return basalt::core::all_have_tensor_cores(cards); };
    expect(run({rtx2070s, rtx3070}) && run({rtx3070, rtx2070s}), "RTX 20 and RTX 30 together use them");
    expect(!run({rtx2070s, gtx1660s}) && !run({gtx1660s, rtx2070s}), "RTX 20 and GTX 16: neither does, in either order");
    expect(!run({rtx3070, gtx1080}) && !run({gtx1080, rtx3070}), "RTX 30 and GTX 10: neither does, in either order");
    expect(!run({gtx1660s, gtx1080}), "GTX 16 and GTX 10: neither does");
    std::printf("%s\n", failed == 0 ? "all passed" : "FAILED");
    return failed != 0;
}
