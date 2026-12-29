// src/oldgpu/row_inputs.hpp - what the written rows of a model whose MLPs may lie in host memory read (--row-inputs).
#pragma once

#include <string>
#include <string_view>

namespace basalt::oldgpu {

enum class RowInputs { Fp32, Int16, Int8 };

/// The form a flag value names; `own` for "auto" and for an empty one.
constexpr RowInputs row_inputs_of(std::string_view flag, RowInputs own) {
    return flag == "int16" ? RowInputs::Int16 : flag == "int8" ? RowInputs::Int8 : flag == "fp32" ? RowInputs::Fp32 : own;
}

/// What the cards of a run give rounded rows. `cores`: every card has FP16 tensor cores (core::devices_tensor_cores).
/// `least_cc`: the lowest compute capability among them, 10 * major + minor (core::devices_least_cc).
struct RowCards {
    bool cores = false;
    int least_cc = 0;
    /// The window of up to 16 rounded rows on the int8 tensor cores (q8_few_kernel), which RTX 30 cards and newer have.
    constexpr bool wide() const { return cores && least_cc >= 80; }
};

/// The own form (`auto`) of a model whose 16-bit rows passed its accuracy run: int16 where every card has the wide window,
/// the cards it was measured faster on; FP32 on older cards, where 16 bits are not timed for these models.
constexpr RowInputs own_row_inputs(RowCards cards) { return cards.wide() ? RowInputs::Int16 : RowInputs::Fp32; }

/// The form the run uses: the one asked for on cards with FP16 tensor cores (`cores`), and FP32 for every matrix as soon as
/// one MLP lies in host memory. The CPU's rows are FP32 (it has neither 8-bit nor 16-bit ones), and an MLP's arithmetic must
/// not hang on where it lies; so with rounded rows no matrix is the CPU's, and Dense rounds for all of them.
constexpr RowInputs row_inputs(RowInputs asked, bool cores, int hosted) { return cores && hosted == 0 ? asked : RowInputs::Fp32; }

/// The run's form for a flag value, with `auto` as own_row_inputs(), and why, for the start's line.
struct RowChoice {
    RowInputs form = RowInputs::Fp32;
    const char* why = "";
};
constexpr RowChoice choose_row_inputs(std::string_view flag, RowCards cards, int hosted) {
    const bool own = flag.empty() || flag == "auto";
    const RowInputs asked = row_inputs_of(flag, own_row_inputs(cards));
    if (asked == RowInputs::Fp32) return {asked, own ? "auto: 16-bit inputs are the default only where every card is an RTX 30" : "asked for"};
    if (row_inputs(asked, cards.cores, 0) == RowInputs::Fp32) return {RowInputs::Fp32, "a card of the run has no tensor cores"};
    if (row_inputs(asked, cards.cores, hosted) == RowInputs::Fp32) return {RowInputs::Fp32, "an MLP lies in host memory, and the CPU has FP32 rows only"};
    return {asked, own ? "auto: every card is an RTX 30 and every MLP lies on the cards" : "asked for"};
}
constexpr const char* name(RowInputs r) { return r == RowInputs::Int16 ? "int16" : r == RowInputs::Int8 ? "int8" : "fp32"; }
/// A card's start line: the form, how many of the card's `all` matrices it reaches (Dense::Room::rounded), and why.
inline std::string row_inputs_text(RowInputs form, int reached, int all, const char* why) {
    if (form == RowInputs::Fp32) return std::string("fp32 (") + why + ")";
    const std::string n = std::to_string(all);
    return std::string(name(form)) + (reached == all ? " for all " + n + " matrices" : " for " + std::to_string(reached) + " of " + n + " matrices, the rest FP32") + " (" + why + ")";
}

}  // namespace basalt::oldgpu
