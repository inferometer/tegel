// tests/oldgpu/row_inputs_test.cpp - the form of a dense model's written rows: rounded inputs only while no MLP lies in host
// memory, because the CPU has no rounded rows.
#include "oldgpu/row_inputs.hpp"

#include <cstdio>

using basalt::oldgpu::row_inputs;
using basalt::oldgpu::asked_row_inputs;
using basalt::oldgpu::row_inputs_of;
using basalt::oldgpu::choose_row_inputs;
using basalt::oldgpu::own_row_inputs;
using basalt::oldgpu::RowCards;
using basalt::oldgpu::RowChoice;
using basalt::oldgpu::RowFile;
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
    // the file's kind: MiB of the matrices that rounded rows read, IQ1 to IQ3 and the other types. The two files with an accuracy run,
    // and public files of Qwen3.8-27B without one (unsloth/Qwen3.8-27B-GGUF, read from their headers on 2026-12-29)
    constexpr RowFile muse{6841, 3388}, q27_iq3_xxs{7047, 2961}, q27_iq3_s{6443, 4497}, q27_q3_k_xl{4756, 7238}, q27_iq4_xs{2007, 11139}, q27_q8_0{0, 26392}, none{};
    check(muse.measured() && q27_iq3_xxs.measured(), "the two files of the accuracy runs are of the measured kind");
    check(q27_iq3_s.measured(), "a file led by IQ1 to IQ3 is of the measured kind");
    for (const RowFile f : {q27_q3_k_xl, q27_iq4_xs, q27_q8_0, none}) check(!f.measured(), "a file led by higher types, or without such matrices, is not");
    // the own form by the run's cards: compute capability 86 an RTX 30, 75 an RTX 20 (or a GTX 16 without the cores), 61 a GTX 10
    constexpr RowCards rtx30{true, 86}, newer{true, 89}, pair{true, 75}, rtx20{true, 75}, gtx16{false, 75}, gtx10{false, 61}, with_gtx{false, 61}, unknown{true, 0};
    check(own_row_inputs(rtx30, muse) == RowInputs::Int16 && own_row_inputs(newer, muse) == RowInputs::Int16, "every card an RTX 30 or newer: int16 is the own form");
    for (const RowCards c : {pair, rtx20, gtx16, gtx10, with_gtx, unknown}) check(own_row_inputs(c, muse) == RowInputs::Fp32, "an older card in the run, or one the runtime cannot name: FP32 is the own form");
    for (const std::string_view flag : {std::string_view("auto"), std::string_view("")}) {
        check(choose_row_inputs(flag, rtx30, 0, muse).form == RowInputs::Int16, "auto on RTX 30 cards with every MLP on them: int16");
        for (const int hosted : {1, 2, 64}) check(choose_row_inputs(flag, rtx30, hosted, muse).form == RowInputs::Fp32, "auto on RTX 30 cards with an MLP in host memory: FP32");
        for (const RowCards c : {pair, rtx20, gtx16, gtx10, with_gtx, unknown})
            for (const int hosted : {0, 1}) check(choose_row_inputs(flag, c, hosted, muse).form == RowInputs::Fp32, "auto with an older card: FP32");
    }
    for (const RowFile f : {muse, q27_iq3_xxs, q27_iq3_s}) check(choose_row_inputs("auto", rtx30, 0, f).form == RowInputs::Int16, "auto on RTX 30 cards with a measured kind of file: int16");
    for (const RowFile f : {q27_q3_k_xl, q27_iq4_xs, q27_q8_0}) {
        const RowChoice c = choose_row_inputs("auto", rtx30, 0, f);
        check(c.form == RowInputs::Fp32 && own_row_inputs(rtx30, f) == RowInputs::Fp32, "auto on RTX 30 cards with a file that has no run: FP32");
        check(std::string_view(c.why).find("IQ1 to IQ3") != std::string_view::npos && std::string_view(c.why).find("--row-inputs int16") != std::string_view::npos, "the reason names the kind and the flag");
        check(choose_row_inputs("int16", rtx30, 0, f).form == RowInputs::Int16 && choose_row_inputs("int8", rtx30, 0, f).form == RowInputs::Int8, "asked for with such a file: taken");
        check(std::string_view(choose_row_inputs("auto", rtx20, 0, f).why).find("RTX 30") != std::string_view::npos, "on an older card the card is the reason");
    }
    check(choose_row_inputs("int16", rtx20, 0, muse).form == RowInputs::Int16 && choose_row_inputs("int8", pair, 0, muse).form == RowInputs::Int8, "asked for on RTX 20 cards: taken");
    check(choose_row_inputs("int16", gtx10, 0, muse).form == RowInputs::Fp32 && choose_row_inputs("int16", rtx30, 1, muse).form == RowInputs::Fp32, "asked for without the cores or with a hosted MLP: FP32");
    check(choose_row_inputs("fp32", rtx30, 0, muse).form == RowInputs::Fp32, "fp32 asked for on RTX 30 cards: FP32");
    for (const RowChoice c : {choose_row_inputs("auto", rtx30, 0, muse), choose_row_inputs("auto", rtx30, 1, muse), choose_row_inputs("auto", rtx20, 0, muse), choose_row_inputs("int16", gtx10, 0, muse),
                              choose_row_inputs("int8", rtx30, 0, muse), choose_row_inputs("fp32", rtx30, 0, muse)})
        check(c.why[0] != 0, "every choice says why");
    check(std::string_view(choose_row_inputs("auto", rtx30, 1, muse).why).find("host memory") != std::string_view::npos, "a hosted MLP is named as the reason");
    check(std::string_view(choose_row_inputs("auto", rtx20, 0, muse).why).find("RTX 30") != std::string_view::npos, "an older card is named as the reason");
    check(basalt::oldgpu::row_inputs_text(RowInputs::Int16, 12, 412, "IQ1 to IQ3", "asked for") == "int16 for 12 of 412 matrices, the rest FP32: its rows read IQ1 to IQ3 (asked for)", "a start line counts what the form reaches");
    check(basalt::oldgpu::row_inputs_text(RowInputs::Int8, 412, 412, "IQ1 to IQ3", "asked for") == "int8 for all 412 matrices (asked for)" &&
              basalt::oldgpu::row_inputs_text(RowInputs::Fp32, 0, 412, "", "asked for") == "fp32 (asked for)", "and names no rest where there is none");
    // the four runs of the 27B: its two GGUF files, the NVFP4 pack (no matrix with 16-bit rows) and an RTX 20 card
    constexpr RowFile nvfp4{};
    const auto is = [](const RowChoice& c, RowInputs form, std::string_view part) { return c.form == form && std::string_view(c.why).find(part) != std::string_view::npos; };
    check(is(choose_row_inputs("auto", rtx30, 0, q27_iq3_xxs), RowInputs::Int16, "led by IQ1 to IQ3"), "UD-IQ3_XXS on RTX 30: auto is int16");
    check(is(choose_row_inputs("auto", rtx20, 0, q27_iq3_xxs), RowInputs::Fp32, "RTX 30"), "UD-IQ3_XXS with an RTX 20 card: auto is FP32, for the card");
    check(is(choose_row_inputs("auto", rtx30, 0, q27_q3_k_xl), RowInputs::Fp32, "--row-inputs int16 turns them on"), "UD-Q3_K_XL on RTX 30: auto is FP32 and names the flag");
    check(is(choose_row_inputs("auto", rtx20, 0, q27_q3_k_xl), RowInputs::Fp32, "RTX 30"), "UD-Q3_K_XL with an RTX 20 card: FP32, for the card");
    check(is(choose_row_inputs("auto", rtx30, 0, nvfp4), RowInputs::Fp32, "no matrix of this file"), "NVFP4 on RTX 30: auto is FP32 and does not point to int16");
    check(std::string_view(choose_row_inputs("auto", rtx30, 0, nvfp4).why).find("turns them on") == std::string_view::npos, "NVFP4: the reason promises nothing of int16");
    check(is(choose_row_inputs("int16", rtx30, 0, nvfp4), RowInputs::Fp32, "no matrix of this file") && is(choose_row_inputs("int16", rtx20, 0, nvfp4), RowInputs::Fp32, "no matrix of this file"),
          "NVFP4 with int16 asked for: FP32, the form reaches nothing");
    check(asked_row_inputs("int16", rtx30, nvfp4) == RowInputs::Fp32 && asked_row_inputs("int16", rtx30, q27_q3_k_xl) == RowInputs::Int16, "what a stage is set up with follows the same rule");
    check(is(choose_row_inputs("int8", rtx30, 0, nvfp4), RowInputs::Int8, "asked for") && is(choose_row_inputs("int8", rtx20, 0, nvfp4), RowInputs::Int8, "asked for"),
          "NVFP4 with int8 asked for: taken, on RTX 20 too");
    check(is(choose_row_inputs("auto", rtx20, 0, nvfp4), RowInputs::Fp32, "RTX 30"), "NVFP4 with an RTX 20 card: auto is FP32, for the card");
    check(is(choose_row_inputs("int8", rtx30, 1, nvfp4), RowInputs::Fp32, "host memory"), "NVFP4 with an MLP in host memory: FP32 whatever is asked");
    std::printf(failed == 0 ? "ok\n" : "%d checks failed\n", failed);
    return failed == 0 ? 0 : 1;
}
