// tests/models/qwen4exp/oldgpu_help_rule_test.cpp - what the idle card of a split takes of a layer's experts.
#include "basalt/core/tensor_cores.hpp"
#include "models/qwen4exp/oldgpu_help_rule.hpp"

#include <array>
#include <cstdio>
#include <string_view>

using basalt::models::qwen4exp::Help;
using basalt::models::qwen4exp::HelpLink;
using basalt::models::qwen4exp::share_experts;
using basalt::models::qwen4exp::works_in_turns;

namespace {
int failed = 0;
void check(bool ok, const char* what) {
    if (!ok) ++failed, std::printf("FAILED: %s\n", what);
}
bool alone(const Help& h, size_t rest) { return h.parts == 0 && h.from == rest; }
}  // namespace

int main() {
    const HelpLink fast{0.0, 140.0}, slow{0.0, 300.0};
    const std::vector<int> many(200, 6), few(6, 6);
    // two free links share by their speed
    const Help h = share_experts(fast, slow, {}, 0, 8, many, 2.0, 500.0, 100.0);
    const double there = 300.0 * static_cast<double>(200 - h.from), here = 140.0 * static_cast<double>(h.from);
    check(h.from > 120 && h.from < 160 && there < here + 300.0, "200 experts over links of 140 and 300 us");
    // little to send: the owner is through before the helper's rows are back
    check(alone(share_experts(fast, slow, {}, 0, 8, few, 2.0, 500.0, 100.0), few.size()), "six experts stay with the owner");
    check(alone(share_experts(fast, slow, {}, 0, 8, {}, 2.0, 500.0, 100.0), 0), "nothing to send");
    // what has arrived there is used, what is late is not
    const std::vector<std::vector<int>> ahead(2, std::vector<int>(8, 6));
    check(share_experts({2000.0, 140.0}, slow, ahead, 0, 8, {}, 2.0, 500.0, 100.0).parts == 2, "two parts that lie there");
    check(share_experts(fast, {4800.0, 300.0}, ahead, 2, 8, {}, 2.0, 500.0, 100.0).parts == 0, "two parts that come too late");
    check(share_experts(fast, {2400.0, 300.0}, ahead, 1, 8, {}, 2.0, 500.0, 100.0).parts == 1, "one of them is late");
    // never worse than the owner alone, by its own prices
    for (int n = 0; n < 300; n += 7)
        for (int on_way = 0; on_way <= 2; ++on_way) {
            const std::vector<int> rest(static_cast<size_t>(n), 3 + n % 40);
            const HelpLink a{on_way * 2240.0, 140.0}, b{on_way * 2400.0, 300.0};
            const Help g = share_experts(a, b, ahead, on_way, 8, rest, 2.6, 500.0, 100.0);
            size_t own = rest.size() + 16 - static_cast<size_t>(g.parts) * 8 - (rest.size() - g.from);
            const double rows = g.parts * 48.0 + static_cast<double>(rest.size() - g.from) * (3 + n % 40);
            const double end = a.busy + static_cast<double>(own) * 140.0 + rows * 2.6;
            check(end <= a.busy + static_cast<double>(rest.size() + 16) * 140.0 + 1e-6, "the owner's link has no more to carry than alone");
        }
    // which pairs of cards help each other
    using basalt::core::CardChip;
    const CardChip rtx3070{86, 46, "NVIDIA GeForce RTX 3070"}, rtx2070s{75, 40, "NVIDIA GeForce RTX 2070 SUPER"}, gtx1660{75, 22, "NVIDIA GeForce GTX 1660"},
        gtx1080{61, 20, "NVIDIA GeForce GTX 1080"}, v100{70, 80, "Tesla V100"};
    const auto turns = [](CardChip a, CardChip b, bool formats = true, bool pinned = true, bool links = true) { return works_in_turns(basalt::core::all_have_tensor_cores(std::array{a, b}), formats, pinned, links); };
    check(turns(rtx3070, rtx2070s) == nullptr && turns(rtx2070s, rtx3070) == nullptr, "an RTX 30 and an RTX 20 help each other");
    for (const CardChip& c : {gtx1660, gtx1080, v100})
        for (const char* why : {turns(rtx3070, c), turns(c, rtx3070), turns(rtx2070s, c)})
            check(why != nullptr && std::string_view(why).find("tensor cores") != std::string_view::npos, "a GTX 1660, a GTX 1080 and a V100 beside an RTX card are refused with the reason");
    check(turns(rtx3070, rtx2070s, false) != nullptr && turns(rtx3070, rtx2070s, true, false) != nullptr, "other formats and experts in the file are refused");
    check(turns(rtx3070, rtx2070s, true, true, false) != nullptr, "a link without a measured speed is refused");
    std::printf(failed ? "oldgpu_help_rule_test: %d FAILED\n" : "oldgpu_help_rule_test: ok\n", failed);
    return failed != 0;
}
