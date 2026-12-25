// tests/models/qwen35/linear_types_test.cpp - which tensor types and shapes a 27B matrix may have, and the refusals
// for the rest: a pack from before NVFP4_PLANES (NVFP4 in ggml blocks) is told to re-convert. Host only.
#include "models/qwen35/meta.hpp"

#include <cstdio>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }
}  // namespace

int main() {
    using namespace basalt::models::qwen35;
    const std::string w = "blk.0.ffn_gate";
    check(linear_type_error(w, kTypeQ8_0, 17408, 5120).empty(), "Q8_0 runs");
    check(has(linear_type_error(w, kTypeQ8_0, 17408, 5000), "whole 32-value blocks"),
          "Q8_0 rows not a multiple of 32 are refused");
    check(linear_type_error(w, kTypeNvfp4Planes, 17408, 5120).empty(), "NVFP4_PLANES of 128-row blocks runs");
    check(linear_type_error(w, kTypeF8, 6144, 5120).empty(), "F8_E4M3 with 256-value rows runs");
#if defined(BASALT_TEGEL_OLDGPU)
    check(linear_type_error(w, kTypeQ2_K, 17408, 5120).empty(), "old-GPU build accepts Q2_K dense");
    check(linear_type_error(w, kTypeQ3_K, 17408, 5120).empty(), "old-GPU build accepts Q3_K dense");
    check(linear_type_error(w, kTypeQ4_K, 17408, 5120).empty(), "old-GPU build accepts Q4_K dense");
    check(linear_type_error(w, kTypeQ5_K, 17408, 5120).empty(), "old-GPU build accepts Q5_K dense");
    check(linear_type_error(w, kTypeQ6_K, 17408, 5120).empty(), "old-GPU build accepts Q6_K dense");
    check(linear_type_error(w, kTypeIQ4_XS, 17408, 5120).empty(), "old-GPU build accepts IQ4_XS dense");
    check(linear_type_error(w, kTypeIQ2_S, 17408, 5120).empty(), "old-GPU build accepts IQ2_S dense");
    check(linear_type_error(w, kTypeIQ3_S, 17408, 5120).empty(), "old-GPU build accepts IQ3_S dense");
    check(linear_type_error(w, kTypeIQ1_S, 17408, 5120).empty(), "old-GPU build accepts IQ1_S dense");
    check(linear_type_error(w, kTypeIQ1_M, 17408, 5120).empty(), "old-GPU build accepts IQ1_M dense");
    check(has(linear_type_error(w, kTypeQ4_K, 17408, 1000), "whole 256-value blocks"),
          "old-GPU build refuses unaligned K-quant rows");
    check(linear_type_error(w, kTypeQ4_0, 17408, 5120).empty(), "old-GPU build accepts Q4_0 dense");
    check(has(linear_type_error(w, kTypeQ4_0, 17408, 5000), "whole 32-value blocks"),
          "old-GPU build refuses unaligned Q4_0 rows");
#endif

    const std::string old = linear_type_error(w, kTypeNvfp4, 17408, 5120);
    check(has(old, "blk.0.ffn_gate.weight") && has(old, "older than NVFP4_PLANES") && has(old, "re-convert"),
          "an old pack's ggml-block NVFP4 matrix is told to re-convert, by name");

    const std::string f32 = linear_type_error(w, kTypeF32, 17408, 5120);
    check(has(f32, "blk.0.ffn_gate.weight is F32") && has(f32, "Q8_0, NVFP4_PLANES and F8_E4M3"),
          "another type is named, with the types the kernels read");
    check(has(linear_type_error(w, kTypeNvfp4Planes, 100, 5120), "rows in 128s"), "planes of 100 rows are refused");
    check(has(linear_type_error(w, kTypeNvfp4Planes, 128, 96), "64-value groups"), "planes of 96 values are refused");
    check(has(linear_type_error(w, kTypeF8, 6144, 5000), "multiples of 256"), "F8 rows of 5000 values are refused");

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
