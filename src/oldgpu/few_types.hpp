// src/oldgpu/few_types.hpp - the quantized types whose few rows have rounded activations (q8_rows.hpp, q16_rows.hpp), as sets
// of a bit a type and in words.  Host code.
#pragma once

#include "basalt/backend/types.hpp"

#include <cstdint>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace basalt::oldgpu {

/// A bit a type, for Dense::Room::few_types.
constexpr uint64_t few_types(std::initializer_list<backend::QuantFormat> types) {
    uint64_t bits = 0;
    for (const backend::QuantFormat t : types) bits |= uint64_t{1} << static_cast<int>(t);
    return bits;
}
/// The types whose few rows meet 8-bit activations in any model: those Muse's gate admitted (docs/oldgpu/TECHNIQUES.md, 40).
/// With the others Muse's rows of long conversations missed the limits, so a model adds them only on its own gate's word.
inline constexpr uint64_t kFewLow = few_types({backend::QuantFormat::IQ1_S, backend::QuantFormat::IQ1_M, backend::QuantFormat::IQ2_XXS, backend::QuantFormat::IQ2_XS,
                                               backend::QuantFormat::IQ2_S, backend::QuantFormat::IQ3_XXS, backend::QuantFormat::IQ3_S});
/// The other types q8_rows.hpp has, but for Q8_0.
inline constexpr uint64_t kFewMore = few_types({backend::QuantFormat::IQ4_XS, backend::QuantFormat::IQ4_NL, backend::QuantFormat::Q2_K, backend::QuantFormat::Q3_K,
                                                backend::QuantFormat::Q4_K, backend::QuantFormat::Q5_K, backend::QuantFormat::Q6_K});

/// Every type with such rows, for Dense::Room::few_fine.
inline constexpr uint64_t kFewAll = kFewLow | kFewMore | few_types({backend::QuantFormat::Q8_0});
/// The types of `types` in words, for a start line: "IQ1 to IQ3, IQ4, Q2_K to Q6_K and Q8_0".
inline std::string few_names(uint64_t types) {
    using F = backend::QuantFormat;
    const std::pair<uint64_t, const char*> groups[] = {{kFewLow, "IQ1 to IQ3"}, {few_types({F::IQ4_XS, F::IQ4_NL}), "IQ4"},
                                                       {few_types({F::Q2_K, F::Q3_K, F::Q4_K, F::Q5_K, F::Q6_K}), "Q2_K to Q6_K"}};
    std::vector<std::string> names;
    for (const auto& [bits, words] : groups)
        if ((types & bits) == bits) names.emplace_back(words), types &= ~bits;
    for (int type = 0; type < 64; ++type)
        if (((types >> type) & 1) != 0) names.emplace_back(backend::quant_format_name(static_cast<F>(type)));
    std::string out;
    for (size_t i = 0; i < names.size(); ++i) out += (i == 0 ? "" : i + 1 == names.size() ? " and " : ", ") + names[i];
    return out;
}

}  // namespace basalt::oldgpu
