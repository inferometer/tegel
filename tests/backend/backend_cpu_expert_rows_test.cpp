// tests/backend/backend_cpu_expert_rows_test.cpp - the AVX2 rows of every packed format give the bits of the scalar decoder in
// the 32-lane order, for any number of rows and tokens, and that decoder the values of the independent one in
// include/basalt/artifact/dequant.hpp.  No packed type falls back to the scalar rows for its width.  The engine applies the
// scales behind an NVFP4 expert.
#include "basalt/artifact/dequant.hpp"
#include "backend/common/cpu_expert_kernels.hpp"
#include "backend/common/cpu_expert_quant.hpp"
#include "backend/common/cpu_expert_run.hpp"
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
    {QuantFormat::IQ1_S, nullptr}, {QuantFormat::IQ1_M, nullptr}, {QuantFormat::MXFP4, basalt::dequantize_mxfp4},
    {QuantFormat::IQ4_NL, basalt::dequantize_iq4_nl}, {QuantFormat::IQ4_XS, basalt::dequantize_iq4_xs},
    {QuantFormat::Q2_0, basalt::dequantize_q2_0}, {QuantFormat::IQ2_XXS, nullptr}, {QuantFormat::IQ2_XS, nullptr},
    {QuantFormat::IQ2_S, nullptr}, {QuantFormat::IQ3_XXS, nullptr}, {QuantFormat::IQ3_S, nullptr},
};

constexpr int kWidest = 40960;   // columns tried; the rows have no limit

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
    constexpr int many = 33;   // rows in kUnpacked's order take the tokens in several passes
    for (const int cols : {elems, 3 * elems, 2560, 19968, kWidest}) {   // 19,968: Muse Glimmer's hidden width
        const int rows = cols > 2560 ? 3 : many, tokens = cols > 2560 ? 5 : many;
        const int64_t rb = detail::format_row_bytes(fmt, cols);
        if (!common::cpu_rows_fast(fmt, cols)) return fail(fmt, "is called slow");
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
            for (const int nt : {1, 2, 3, 4, 5, 13, tokens}) {
                if (nt > tokens) continue;
                const float* act[many];
                float* out[many];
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

/// Every packed type has AVX2 rows for every width, for a lone token and for a pair.
void check_widths() {
    const std::vector<uint8_t> w(static_cast<size_t>(kWidest) * 2);
    const std::vector<float> x(static_cast<size_t>(kWidest), 1.0f);
    const float* act[2] = {x.data(), x.data()};
    float y[2];
    float* out[2] = {y, y + 1};
    for (int id = 0; id < 256; ++id) {
        const QuantFormat fmt = static_cast<QuantFormat>(id);
        int elems = 0, bytes = 0;
        if (!detail::format_geometry(fmt, elems, bytes) || detail::format_is_element(fmt)) continue;
        if (fmt == QuantFormat::Q8_1 || fmt == QuantFormat::Q8_K) continue;   // no weights are stored in these
        for (int cols = elems; cols <= kWidest; cols += elems) {
            const auto taken = [&](int nt) {
                return common::cpu_expert_rows_avx2(fmt, w.data(), detail::format_row_bytes(fmt, cols), cols, act, nt, out, 1);
            };
            if (taken(1) && taken(2)) continue;
            std::printf("%d columns: ", cols);
            fail(fmt, "takes the scalar rows");
            break;
        }
    }
}

/// Every scale byte with every code of MXFP4: a block with that code alone, so the row's sum is the weight.
void check_mxfp4_scales() {
    constexpr int codes = 16, rows = 256 * codes, cols = 32, bytes = 17;
    std::vector<uint8_t> w(static_cast<size_t>(rows * bytes));
    for (int r = 0; r < rows; ++r) {
        uint8_t* blk = w.data() + r * bytes;
        blk[0] = static_cast<uint8_t>(r / codes);
        blk[1 + r % 16] = static_cast<uint8_t>(r / codes % 2 == 0 ? r % codes : (r % codes) << 4);
    }
    const std::vector<float> ones(static_cast<size_t>(cols), 1.0f);
    std::vector<float> got(static_cast<size_t>(rows));
    const float* act = ones.data();
    float* out = got.data();
    if (!common::cpu_expert_rows_avx2(QuantFormat::MXFP4, w.data(), bytes, cols, &act, 1, &out, rows))
        return fail(QuantFormat::MXFP4, "has no AVX2 rows");
    for (int r = 0; r < rows; ++r) {
        const float want = detail::dot_row(QuantFormat::MXFP4, w.data() + r * bytes, cols, act);
        if (std::memcmp(&want, &got[static_cast<size_t>(r)], sizeof want) != 0)
            return fail(QuantFormat::MXFP4, "a scale and code differ from the scalar decoder's");
    }
}

/// NVFP4 experts of one block [gate | up | down | scales], a stride apart and by address, against the scalar arithmetic.
void check_scale_tail(std::mt19937& rng) {
    constexpr QuantFormat fmt = QuantFormat::NVFP4;
    const int n_embd = 128, n_ff = 192, n_expert = 3, top_k = 2, rows = 3;
    const int64_t gb = detail::format_row_bytes(fmt, n_embd), db = detail::format_row_bytes(fmt, n_ff);
    const int64_t down = 2 * n_ff * gb, tail = down + n_embd * db, stride = tail + 48;
    const float scales[n_expert][4] = {{0.37f, 1.9f, 0.011f, 0.0f}, {3.1f, 0.7f, 0.2f, 0.0f}, {0.05f, 0.013f, 7.7f, 0.0f}};
    std::vector<uint8_t> w(static_cast<size_t>(n_expert * stride));
    for (uint8_t& b : w) b = static_cast<uint8_t>(rng() & 0xBF);   // the scale codes' largest exponents cleared
    std::vector<const uint8_t*> blobs;
    for (int e = 0; e < n_expert; ++e) {
        blobs.push_back(w.data() + e * stride);
        std::memcpy(w.data() + e * stride + tail, scales[e], sizeof scales[e]);
    }
    std::vector<float> x(static_cast<size_t>(rows * n_embd));
    for (float& v : x) v = (static_cast<float>(rng() % 20001) - 10000.0f) / 9000.0f;
    const int32_t ids[rows * top_k] = {2, 0, 1, -1, 0, 2};
    std::vector<float> want(static_cast<size_t>(rows * top_k * n_embd), 7.0f), h(static_cast<size_t>(n_ff));
    for (int s = 0; s < rows * top_k; ++s) {
        if (ids[s] < 0) continue;
        const uint8_t* blob = blobs[static_cast<size_t>(ids[s])];
        const float* scale = scales[ids[s]];
        const float* xr = x.data() + s / top_k * n_embd;
        for (int f = 0; f < n_ff; ++f) {
            const float g = detail::dot_row(fmt, blob + f * gb, n_embd, xr) * scale[0];
            const float u = detail::dot_row(fmt, blob + (n_ff + f) * gb, n_embd, xr) * scale[1];
            h[static_cast<size_t>(f)] = detail::silu(g) * u * scale[2];
        }
        for (int d = 0; d < n_embd; ++d)
            want[static_cast<size_t>(s * n_embd + d)] = detail::dot_row(fmt, blob + down + d * db, n_ff, h.data());
    }
    for (const float v : want)
        if (!std::isfinite(v)) return fail(fmt, "reference with scales is not finite");
    CpuExpertPlan p;
    p.n_embd = n_embd, p.n_ff = n_ff, p.n_expert = n_expert;
    p.gate_up_fmt = p.down_fmt = fmt;
    p.gate_up_weights = w.data(), p.down_weights = w.data() + down;
    p.gate_up_expert_stride = p.down_expert_stride = stride;
    p.scale_tail = true;
    std::vector<float> got(want.size());
    CpuExpertArgs a;
    a.plan = &p, a.x = x.data(), a.slot_out = got.data(), a.rows = rows, a.ids = ids, a.top_k = top_k;
    for (const bool by_address : {false, true}) {
        if (by_address) p.gate_up_weights = p.down_weights = nullptr, p.blobs = blobs.data();
        for (const int threads : {1, 0}) {
            a.n_threads = threads;
            got.assign(want.size(), 7.0f);
            if (!common::run_cpu_expert(a, "test").ok()) return fail(fmt, "expert with scales does not run");
            if (std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) != 0)
                return fail(fmt, "expert with scales differs from the scalar arithmetic");
        }
    }
    p.blobs = nullptr;
    p.gate_up_weights = w.data(), p.down_weights = w.data() + down;
    p.down_expert_stride = tail - down;
    if (common::run_cpu_expert(a, "test").ok()) fail(fmt, "runs with a stride that has no place for the scales");
}

}  // namespace

int main() {
    if (!avx2()) {
        std::printf("SKIP backend_cpu_expert_rows_test: no AVX2\n");
        return 0;
    }
    std::mt19937 rng(7);
    for (const Type& type : kTypes) check_type(type, rng);
    check_widths();
    check_mxfp4_scales();
    check_scale_tail(rng);
    std::printf("%s backend_cpu_expert_rows_test: %zu formats, %d failure(s)\n", failures == 0 ? "PASS" : "FAIL",
                std::size(kTypes), failures);
    return failures == 0 ? 0 : 1;
}
