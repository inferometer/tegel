// src/oldgpu/row_inputs.hpp - what the written rows of a model whose MLPs may lie in host memory read (--row-inputs).
#pragma once

#include <cstdint>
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

/// The bytes of a file's matrices that rounded rows read (the layers' and the output matrix), by the class of their type:
/// `low` the types IQ1 to IQ3, `more` the other types the rows have (IQ4, the K types, Q8_0). Dense's add_matrix() counts.
struct RowFile {
    uint64_t low = 0, more = 0;
    /// A file led by IQ1 to IQ3, the kind the accuracy of 16-bit inputs was measured with: 67 and 70 % of these bytes in the two
    /// files of the runs (docs/oldgpu/TECHNIQUES.md, 46). A default reaches as far as its run.
    constexpr bool measured() const { return low > more; }
    /// Whether 16-bit rows read any matrix of the file: an NVFP4 file has none.
    constexpr bool any() const { return low + more > 0; }
};

/// The own form (`auto`) of a model whose 16-bit rows passed its accuracy run: int16 where every card has the wide window,
/// the cards it was measured faster on, and the file is of the measured kind; FP32 on older cards, where 16 bits are not
/// timed for these models, and for other files, which have no run.
constexpr RowInputs own_row_inputs(RowCards cards, RowFile file) { return cards.wide() && file.measured() ? RowInputs::Int16 : RowInputs::Fp32; }

/// The form a flag asks of a file: `auto` as own_row_inputs(), and FP32 for int16 with a file that has no matrix for it, where
/// the form would be a name only.
constexpr RowInputs asked_row_inputs(std::string_view flag, RowCards cards, RowFile file) {
    const RowInputs asked = row_inputs_of(flag, own_row_inputs(cards, file));
    return asked == RowInputs::Int16 && !file.any() ? RowInputs::Fp32 : asked;
}

/// The form the run uses: the one asked for on cards with FP16 tensor cores (`cores`), and FP32 for every matrix as soon as
/// one MLP lies in host memory. The CPU's rows are FP32 (it has neither 8-bit nor 16-bit ones), and an MLP's arithmetic must
/// not hang on where it lies; so with rounded rows no matrix is the CPU's, and Dense rounds for all of them.
constexpr RowInputs row_inputs(RowInputs asked, bool cores, int hosted) { return cores && hosted == 0 ? asked : RowInputs::Fp32; }

/// The run's form for a flag value, with `auto` as own_row_inputs(), and why, for the start's line.
struct RowChoice {
    RowInputs form = RowInputs::Fp32;
    const char* why = "";
};
constexpr RowChoice choose_row_inputs(std::string_view flag, RowCards cards, int hosted, RowFile file) {
    const bool own = flag.empty() || flag == "auto";
    const RowInputs asked = asked_row_inputs(flag, cards, file);
    if (!file.any() && (own ? cards.wide() : row_inputs_of(flag, RowInputs::Fp32) == RowInputs::Int16)) return {asked, "no matrix of this file has rows in 16 bits"};
    if (asked == RowInputs::Fp32 && own && cards.wide()) return {asked, "auto: 16-bit inputs were measured on files led by IQ1 to IQ3 only; --row-inputs int16 turns them on"};
    if (asked == RowInputs::Fp32) return {asked, own ? "auto: 16-bit inputs are the default only where every card is an RTX 30" : "asked for"};
    if (row_inputs(asked, cards.cores, 0) == RowInputs::Fp32) return {RowInputs::Fp32, "a card of the run has no tensor cores"};
    if (row_inputs(asked, cards.cores, hosted) == RowInputs::Fp32) return {RowInputs::Fp32, "an MLP lies in host memory, and the CPU has FP32 rows only"};
    return {asked, own ? "auto: every card is an RTX 30, every MLP lies on the cards and the file is led by IQ1 to IQ3" : "asked for"};
}
constexpr const char* name(RowInputs r) { return r == RowInputs::Int16 ? "int16" : r == RowInputs::Int8 ? "int8" : "fp32"; }
/// A card's start line: the form, how many of the card's `all` matrices it reaches (Dense::Room::rounded), the types its rows read
/// (few_names) where it does not reach them all, and why.
inline std::string row_inputs_text(RowInputs form, int reached, int all, const std::string& types, const char* why) {
    if (form == RowInputs::Fp32) return std::string("fp32 (") + why + ")";
    const std::string n = std::to_string(all);
    if (reached == all) return std::string(name(form)) + " for all " + n + " matrices (" + why + ")";
    return std::string(name(form)) + " for " + std::to_string(reached) + " of " + n + " matrices, the rest FP32: its rows read " + types + " (" + why + ")";
}

}  // namespace basalt::oldgpu
