// tests/oldgpu/row_inputs_test.cpp - the form of a dense model's written rows: rounded inputs only while no MLP lies in host
// memory, because the CPU has no rounded rows.
#include "oldgpu/row_inputs.hpp"

#include <cstdio>

using basalt::oldgpu::row_inputs;
using basalt::oldgpu::row_inputs_of;
using basalt::oldgpu::choose_row_inputs;
using basalt::oldgpu::own_row_inputs;
using basalt::oldgpu::RowCards;
using basalt::oldgpu::RowChoice;
using basalt::oldgpu::RowInputs;

#include <string_view>

static int failed = 0;
static void check(bool ok, const char* what) {
    if (!ok) std::printf("FAIL %s\n", what), ++failed;
}

int main() {
    for (const RowInputs asked : {RowInputs::Fp32, RowInputs::Int16, RowInputs::Int8}) {
        check(row_inputs(asked, true, 0) == asked, "every MLP on the card: the form asked for");
        for (const int hosted : {1, 2, 64}) check(row_inputs(asked, true, hosted) == RowInputs::Fp32, "an MLP in host memory: FP32 rows for every matrix");
        for (const int hosted : {0, 1}) check(row_inputs(asked, false, hosted) == RowInputs::Fp32, "a card without FP16 tensor cores: FP32 rows");
    }
    check(row_inputs_of("int16", RowInputs::Fp32) == RowInputs::Int16 && row_inputs_of("int8", RowInputs::Fp32) == RowInputs::Int8, "the flag's rounded forms");
    check(row_inputs_of("fp32", RowInputs::Int16) == RowInputs::Fp32, "fp32 is the way back from a model's own form");
    check(row_inputs_of("auto", RowInputs::Int16) == RowInputs::Int16 && row_inputs_of("", RowInputs::Fp32) == RowInputs::Fp32, "auto and no flag: the model's own form");
    // the own form by the run's cards: compute capability 86 an RTX 30, 75 an RTX 20 (or a GTX 16 without the cores), 61 a GTX 10
    constexpr RowCards rtx30{true, 86}, newer{true, 89}, pair{true, 75}, rtx20{true, 75}, gtx16{false, 75}, gtx10{false, 61}, with_gtx{false, 61}, unknown{true, 0};
    check(own_row_inputs(rtx30) == RowInputs::Int16 && own_row_inputs(newer) == RowInputs::Int16, "every card an RTX 30 or newer: int16 is the own form");
    for (const RowCards c : {pair, rtx20, gtx16, gtx10, with_gtx, unknown}) check(own_row_inputs(c) == RowInputs::Fp32, "an older card in the run, or one the runtime cannot name: FP32 is the own form");
    for (const std::string_view flag : {std::string_view("auto"), std::string_view("")}) {
        check(choose_row_inputs(flag, rtx30, 0).form == RowInputs::Int16, "auto on RTX 30 cards with every MLP on them: int16");
        for (const int hosted : {1, 2, 64}) check(choose_row_inputs(flag, rtx30, hosted).form == RowInputs::Fp32, "auto on RTX 30 cards with an MLP in host memory: FP32");
        for (const RowCards c : {pair, rtx20, gtx16, gtx10, with_gtx, unknown})
            for (const int hosted : {0, 1}) check(choose_row_inputs(flag, c, hosted).form == RowInputs::Fp32, "auto with an older card: FP32");
    }
    check(choose_row_inputs("int16", rtx20, 0).form == RowInputs::Int16 && choose_row_inputs("int8", pair, 0).form == RowInputs::Int8, "asked for on RTX 20 cards: taken");
    check(choose_row_inputs("int16", gtx10, 0).form == RowInputs::Fp32 && choose_row_inputs("int16", rtx30, 1).form == RowInputs::Fp32, "asked for without the cores or with a hosted MLP: FP32");
    check(choose_row_inputs("fp32", rtx30, 0).form == RowInputs::Fp32, "fp32 asked for on RTX 30 cards: FP32");
    for (const RowChoice c : {choose_row_inputs("auto", rtx30, 0), choose_row_inputs("auto", rtx30, 1), choose_row_inputs("auto", rtx20, 0), choose_row_inputs("int16", gtx10, 0),
                              choose_row_inputs("int8", rtx30, 0), choose_row_inputs("fp32", rtx30, 0)})
        check(c.why[0] != 0, "every choice says why");
    check(std::string_view(choose_row_inputs("auto", rtx30, 1).why).find("host memory") != std::string_view::npos, "a hosted MLP is named as the reason");
    check(std::string_view(choose_row_inputs("auto", rtx20, 0).why).find("RTX 30") != std::string_view::npos, "an older card is named as the reason");
    check(basalt::oldgpu::row_inputs_text(RowInputs::Int16, 12, 412, "asked for") == "int16 for 12 of 412 matrices, the rest FP32 (asked for)", "a start line counts what the form reaches");
    check(basalt::oldgpu::row_inputs_text(RowInputs::Int8, 412, 412, "asked for") == "int8 for all 412 matrices (asked for)" &&
              basalt::oldgpu::row_inputs_text(RowInputs::Fp32, 0, 412, "asked for") == "fp32 (asked for)", "and names no rest where there is none");
    std::printf(failed == 0 ? "ok\n" : "%d checks failed\n", failed);
    return failed == 0 ? 0 : 1;
}
