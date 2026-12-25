// tests/backend/backend_cpu_expert_rows_test.cpp - the AVX2 rows of the K, classic, FP4/FP8 and IQ1 formats give the bits
// of the scalar decoder in the 32-lane order, for any number of rows and tokens, and that decoder the values of the
// independent one in include/basalt/artifact/dequant.hpp.
#include "basalt/artifact/dequant.hpp"
#include "backend/common/cpu_expert_kernels.hpp"
#include "backend/common/cpu_expert_quant.hpp"
#include "expert_blocks.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::backend;
namespace detail = basalt::backend::common::cpu_detail;

namespace {

struct Type {
    QuantFormat fmt;
    void (*dequantize)(const uint8_t*, float*);   ///< null: no independent decoder
};
constexpr Type kTypes[] = {
    {QuantFormat::Q4_K, basalt::dequantize_q4_K}, {QuantFormat::Q5_K, basalt::dequantize_q5_K},
    {QuantFormat::Q6_K, basalt::dequantize_q6_K}, {QuantFormat::Q4_0, basalt::dequantize_q4_0},
    {QuantFormat::Q8_0, basalt::dequantize_q8_0}, {QuantFormat::Q5_0, basalt::dequantize_q5_0},
    {QuantFormat::Q5_1, basalt::dequantize_q5_1}, {QuantFormat::Q4_1, nullptr},
    {QuantFormat::Q3_K, basalt::dequantize_q3_K}, {QuantFormat::Q2_K, nullptr},
    {QuantFormat::NVFP4, basalt::dequantize_nvfp4}, {QuantFormat::MXFP8, basalt::dequantize_mxfp8},
    {QuantFormat::IQ1_S, nullptr}, {QuantFormat::IQ1_M, nullptr},
};

int failures = 0;
void fail(QuantFormat fmt, const char* what) {
    std::printf("FAIL: %s %s\n", quant_format_name(fmt), what);
    ++failures;
}

bool avx2() {
#if defined(__GNUC__) && defined(__x86_64__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
    return false;
#endif
}

void check_type(const Type& type, std::mt19937& rng) {
    const QuantFormat fmt = type.fmt;
    int elems = 0, bytes = 0;
    if (!detail::format_geometry(fmt, elems, bytes)) return fail(fmt, "has no geometry");
    const int rows = 33, tokens = 5;
    for (const int cols : {elems, 3 * elems, 2560}) {
        const int64_t rb = detail::format_row_bytes(fmt, cols);
        std::vector<uint8_t> w(static_cast<size_t>(rows * rb));
        for (uint8_t& b : w) b = static_cast<uint8_t>(rng());
        const size_t blocks = w.size() / static_cast<size_t>(bytes);
        for (size_t b = 0; b < blocks; ++b)
            expert_blocks::set_scales(fmt, w.data() + b * static_cast<size_t>(bytes), b + b / 7);
        if (type.dequantize != nullptr) {
            std::vector<float> want(static_cast<size_t>(elems));
            bool same = true;
            for (size_t b = 0; b < blocks && same; ++b) {
                const uint8_t* blk = w.data() + b * static_cast<size_t>(bytes);
                type.dequantize(blk, want.data());
                for (int i = 0; i < elems; ++i) {
                    const float v = want[static_cast<size_t>(i)];
                    same = same && std::fabs(detail::decode_elem(fmt, blk, i) - v) <= 1e-5f * std::fabs(v) + 1e-6f;
                }
            }
            if (!same) fail(fmt, "scalar decoder differs from the independent one");
        }
        std::vector<float> x(static_cast<size_t>(tokens * cols));
        for (float& v : x) v = (static_cast<float>(rng() % 20001) - 10000.0f) / 3000.0f;
        std::vector<float> want(static_cast<size_t>(tokens * rows)), got(want.size());
        for (int t = 0; t < tokens; ++t)
            for (int r = 0; r < rows; ++r)
                want[static_cast<size_t>(t * rows + r)] = detail::dot_row(fmt, w.data() + r * rb, cols, x.data() + t * cols);
        for (const float v : want)
            if (!std::isfinite(v)) return fail(fmt, "reference is not finite");
        for (const int n : {1, 2, rows})
            for (int nt = 1; nt <= tokens; ++nt) {
                const float* act[tokens];
                float* out[tokens];
                for (int t = 0; t < nt; ++t) {
                    act[t] = x.data() + t * cols;
                    out[t] = got.data() + t * rows;
                }
                if (!common::cpu_expert_rows_avx2(fmt, w.data(), rb, cols, act, nt, out, n))
                    return fail(fmt, "has no AVX2 rows");
                for (int t = 0; t < nt; ++t)
                    if (std::memcmp(out[t], want.data() + t * rows, static_cast<size_t>(n) * sizeof(float)) != 0)
                        return fail(fmt, "AVX2 rows differ from the scalar ones");
            }
    }
}

}  // namespace

int main() {
    if (!avx2()) {
        std::printf("SKIP backend_cpu_expert_rows_test: no AVX2\n");
        return 0;
    }
    std::mt19937 rng(7);
    for (const Type& type : kTypes) check_type(type, rng);
    std::printf("%s backend_cpu_expert_rows_test: %zu formats, %d failure(s)\n", failures == 0 ? "PASS" : "FAIL",
                std::size(kTypes), failures);
    return failures == 0 ? 0 : 1;
}
