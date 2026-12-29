// tests/oldgpu/few_types_test.cpp - the words a start line has for the types of rounded rows: the three sets in use, and a
// type added to a set later.
#include "oldgpu/few_types.hpp"

#include <cstdio>

int main() {
    using basalt::backend::QuantFormat;
    using namespace basalt::oldgpu;
    int bad = 0;
    const auto check = [&](uint64_t types, const char* want, const char* what) {
        const std::string got = few_names(types);
        if (got != want) std::printf("FAIL %s: \"%s\", not \"%s\"\n", what, got.c_str(), want), ++bad;
    };
    check(kFewLow, "IQ1 to IQ3", "the 8-bit rows every model has (Muse's)");
    check(kFewLow | kFewMore | few_types({QuantFormat::NVFP4}), "IQ1 to IQ3, IQ4, Q2_K to Q6_K and NVFP4", "Qwen3.8-27B's 8-bit rows");
    check(kFewAll, "IQ1 to IQ3, IQ4, Q2_K to Q6_K and Q8_0", "the 16-bit rows");
    check(kFewAll | few_types({QuantFormat::MXFP4}), "IQ1 to IQ3, IQ4, Q2_K to Q6_K, Q8_0 and MXFP4", "a type added later");
    check(few_types({QuantFormat::IQ3_XXS, QuantFormat::Q4_K}), "Q4_K and IQ3_XXS", "a part of a group by its types, in the order of their numbers");
    check(0, "", "no type");
    std::printf(bad == 0 ? "ok\n" : "%d failed\n", bad);
    return bad == 0 ? 0 : 1;
}
