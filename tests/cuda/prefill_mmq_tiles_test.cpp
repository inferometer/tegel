// prefill_mmq_tiles_test - every MMQ kernel a launch can pick (moe_mmq.hpp), against a double-precision reference.
// For each of the 22 formats:
//   - weights of 256 rows (the plain tiles) and of 200 (rows not a multiple of 128: the "fallback" tiles);
//   - every tile width: the rows the launch sizes its tile against run from 8 to 128 in steps of 8, and MMQ takes its
//     narrowest tile of at least that many;
//   - five experts for split reductions, one per SM for whole tiles, and skewed groups inside a longer row array;
//   - the weights addressed both ways: one buffer with the experts a stride apart, and a pointer an expert to matrices
//     that lie elsewhere, in another order.
// Each expert has its own random blocks with sane scales; the experts of a launch have no rows, one row, a few and a
// full tile.  Checked for every launch:
//   - against the reference (the weights dequantized by ggml's to_float, times the FP32 activations): MMQ rounds the
//     activations to int8 per 32 values, so relative RMS 2e-2, worst row 0.1, and no value further from the
//     reference than 0.2 of its row's RMS (a value of another row, column or expert is about 1.4 away);
//   - both weight layouts give the same bits, and the skewed groups keep them in a shorter batch at a new position;
//   - in an old-GPU build, with 16-bit activation codes (Product::xq_low) the reference is met a hundred times closer,
//     or 25 times where a tile rounds the weights' scales;
//   - every value of a row is written, and nothing beside the rows' w_rows values.
// A line a format: its launches, the largest and the mean relative RMS, the worst row and value, a hash of every
// output.  --list: a line a launch with its hash (two builds that print the same lines compute the same bits).
// --bench (in place of the checks): per format, one product of 16 experts with 1280 x 2560 weights (a gate/up pair's
// shape) at 256 rows an expert and at 100, addressed both ways: microseconds a launch, the best of five runs of 20.
// Then Q2_K, IQ2_XS and IQ2_S once more as --prompt-weights bytes reads them (core/prompt_weights.hpp): the same launches
// against the weights as llama.cpp's loaders round them (f863e4313, 18e1bd7e5, 9a618ae3f; their arithmetic again on the
// host, below), and a product with the identity as activations, which gives back every weight of 6,144 blocks of 32:
// each must be the reference's byte times its block's scale.
// Exit 77 without a CUDA device.
#include "basalt/core/prompt_weights.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include "basalt/ggml/ggml.h"
#include "../common/card_below.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace mmq = basalt::prefill::mmq;

constexpr int C = 768;     // values a weight row: three of the kernel's 256-value steps
constexpr int LD = 256;    // floats from an output row to the next; a row's values are its first w_rows
constexpr int FEW = 5;     // the experts of the stream-k launch
constexpr int GROUP = 32;  // one warp reads the expert boundaries

const ggml_type kFormats[] = {
    GGML_TYPE_Q2_0,  GGML_TYPE_Q8_0,    GGML_TYPE_Q4_0,   GGML_TYPE_Q4_1,  GGML_TYPE_Q5_0,   GGML_TYPE_Q5_1,  GGML_TYPE_Q2_K,    GGML_TYPE_Q3_K,  GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,  GGML_TYPE_Q6_K,    GGML_TYPE_IQ1_S,  GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_MXFP4,  GGML_TYPE_NVFP4,
};

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc(&p, std::max<size_t>(n, 16)), "cudaMalloc"); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <typename T> T* as() const { return (T*) p; }
};

template <typename F> void parallel(int n, F f) {
    const int nt = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&, t] { for (int i = t; i < n; i += nt) f(i); });
    for (auto& x : th) x.join();
}

// Random blocks with sane scales (any code bytes are a valid block in every format): the fp16 scale where the format
// keeps it, a minimum near the codes' mean times the scale (weights centred on zero, as a trained matrix's are),
// MXFP4's exponent byte and NVFP4's sub-block scales within a few binades.
void fill_matrix(uint8_t* m, ggml_type t, int64_t rows, int64_t cols, std::mt19937& rng) {
    const size_t bs = ggml_type_size(t), nb = (size_t) rows * (size_t) (cols / ggml_blck_size(t));
    for (size_t i = 0; i < nb * bs; i += 4) {
        const uint32_t v = (uint32_t) rng();
        std::memcpy(m + i, &v, std::min<size_t>(4, nb * bs - i));
    }
    std::uniform_real_distribution<float> u(1.0f, 4.0f);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = m + b * bs;
        const float s = u(rng);
        auto put = [&](size_t at, float v) {
            const ggml_fp16_t h = ggml_fp32_to_fp16(v);
            std::memcpy(p + at, &h, 2);
        };
        switch (t) {
            case GGML_TYPE_Q2_K: put(80, 0.0003f * s); put(82, 0.00045f * s); break;    // {scales, qs, d, dmin}
            case GGML_TYPE_Q3_K: put(108, 0.0001f * s); break;                          // {hmask, qs, scales, d}
            case GGML_TYPE_Q6_K: put(208, 0.00002f * s); break;                         // {ql, qh, int8 scales, d}
            case GGML_TYPE_Q4_K: put(0, 0.0002f * s); put(2, 0.0015f * s); break;       // {d, dmin, ...}
            case GGML_TYPE_Q5_K: put(0, 0.0001f * s); put(2, 0.00155f * s); break;
            case GGML_TYPE_Q4_1: put(0, 0.004f * s); put(2, -0.030f * s); break;
            case GGML_TYPE_Q5_1: put(0, 0.002f * s); put(2, -0.031f * s); break;        // {d, m, ...}: the minimum is added
            case GGML_TYPE_IQ1_M: {   // its fp16 sits in the top nibbles of the block's last four int16
                const ggml_fp16_t h = ggml_fp32_to_fp16(0.002f * s);
                for (int i = 0; i < 4; ++i) {
                    uint16_t v;
                    std::memcpy(&v, p + bs - 8 + 2 * (size_t) i, 2);
                    v = (uint16_t) ((v & 0x0FFF) | (((h >> (4 * i)) & 0xF) << 12));
                    std::memcpy(p + bs - 8 + 2 * (size_t) i, &v, 2);
                }
                break;
            }
            case GGML_TYPE_MXFP4: p[0] = (uint8_t) (118 + rng() % 6); break;            // E8M0: 2^(e - 127)
            case GGML_TYPE_NVFP4:                                                       // UE4M3: four exponents
                for (int i = 0; i < 4; ++i) p[i] = (uint8_t) (((5 + rng() % 4) << 3) | (rng() & 7));
                break;
            default: put(0, 0.002f * s); break;   // the block starts with its fp16 scale
        }
    }
}

float half(const uint8_t* p) {
    ggml_fp16_t h;
    std::memcpy(&h, p, 2);
    return ggml_fp16_to_fp32(h);
}

// A block of 256 weights of Q2_K, IQ2_XS or IQ2_S as llama.cpp's loaders round it for the Q8_0 tile: `w` holds the exact
// weights and takes, for each, its byte times the scale of its 32. The arithmetic of ggml-cuda/mmq-load-tiles.cuh at
// llama.cpp 237d044, in the same float operations.
void round_block(ggml_type t, const uint8_t* b, float* w) {
    if (t == GGML_TYPE_Q2_K) {   // {scales[16], qs[64], d, dmin}: 16 values are w(q) = d_s q - m_s, q of 0 .. 3
        const float d = half(b + 80), dmin = half(b + 82);
        for (int k = 0; k < 8; ++k) {
            float d_s[2], m_s[2], amax = 0.0f;
            for (int h = 0; h < 2; ++h) {
                const int sc = b[2 * k + h];
                d_s[h] = d * (float) (sc & 0x0F), m_s[h] = dmin * (float) (sc >> 4);
                amax = std::fmax(amax, std::fmax(std::fabs(m_s[h]), std::fabs(3.0f * d_s[h] - m_s[h])));
            }
            // the scale is a power of two, 2^(e - 6) for the exponent e of amax 128 / 127; id_256 = 256 / scale
            uint32_t bits;
            const float up = amax * (128.0f / 127.0f);
            std::memcpy(&bits, &up, 4);
            bits &= 0x7F800000u;
            const uint32_t scale_bits = bits - (6u << 23), id_bits = (268u << 23) - bits;
            float scale = 0.0f, id_256 = 0.0f;
            if (amax != 0.0f) std::memcpy(&scale, &scale_bits, 4), std::memcpy(&id_256, &id_bits, 4);
            for (int h = 0; h < 2; ++h) {
                const int q0 = (int) std::nearbyintf(-m_s[h] * id_256) + 128, dq = (int) std::nearbyintf(d_s[h] * id_256);
                for (int j = 0; j < 16; ++j) {
                    float& v = w[32 * k + 16 * h + j];
                    int q = 0;   // the code of this weight, from its exact value
                    for (int c = 1; c < 4; ++c)
                        if (std::fabs(d_s[h] * (float) c - m_s[h] - v) < std::fabs(d_s[h] * (float) q - m_s[h] - v)) q = c;
                    v = (float) (int8_t) (uint8_t) ((q0 + q * dq) >> 8) * scale;   // Q8.8: the byte above the fraction
                }
            }
        }
        return;
    }
    // IQ2_XS {d, qs[32] of 16 bits, scales[8]}, IQ2_S {d, qs[64], qh[8], scales[8]}: 16 values are d s / 8 times 8, 25 or 43
    // with a sign, s odd of 1 .. 31. The 32 share d max(s0, s1) / 16; the half of the larger s holds 16, 50, 86 and the
    // other one those times min / max, rounded.
    const float d = half(b);
    const uint8_t* scales = b + (t == GGML_TYPE_IQ2_XS ? 66 : 74);
    static const int kGrid[3] = {8, 25, 43}, kTwice[3] = {16, 50, 86};
    for (int k = 0; k < 8; ++k) {
        const int ls = scales[k], s[2] = {2 * (ls & 0x0F) + 1, 2 * (ls >> 4) + 1};
        const bool first_is_max = s[0] >= s[1];
        const int s_max = first_is_max ? s[0] : s[1], s_min = first_is_max ? s[1] : s[0];
        const float scale = d * (float) s_max * (1.0f / 16.0f), r = (float) s_min / (float) s_max;
        const int lesser[3] = {(int) std::nearbyintf(16.0f * r), (int) std::nearbyintf(50.0f * r), (int) std::nearbyintf(86.0f * r)};
        for (int h = 0; h < 2; ++h) {
            const bool is_max = (h == 0) == first_is_max;
            for (int j = 0; j < 16; ++j) {
                float& v = w[32 * k + 16 * h + j];
                const float size = std::fabs(v) / (d * (float) s[h] * 0.125f);   // 8, 25 or 43
                int g = 0;
                for (int c = 1; c < 3; ++c)
                    if (std::fabs(size - (float) kGrid[c]) < std::fabs(size - (float) kGrid[g])) g = c;
                const int byte = is_max ? kTwice[g] : lesser[g];
                v = (float) (std::signbit(v) ? -byte : byte) * scale;
            }
        }
    }
}

uint64_t fnv(uint64_t h, const void* p, size_t n) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// One format's experts with weights of `W` rows of `cols` values: the blocks, as floats (`floats`: for the reference),
// and on the device both ways.
struct Weights {
    ggml_type t;
    int W, n;
    size_t mb, slot;
    std::vector<float> f;   // [n][W][cols]
    Dev flat, apart, ptrs;
    /// `as_bytes`: the floats are the weights round_block gives (Q2_K, IQ2_XS, IQ2_S).
    Weights(ggml_type t, int W, int n, std::mt19937& rng, int cols = C, bool floats = true, bool as_bytes = false)
        : t(t), W(W), n(n), mb(mmq::matrix_bytes((int) t, W, cols)), slot((mb + 255) / 256 * 256 + 4096),
          f(floats ? (size_t) n * W * cols : 0), flat((size_t) n * mb), apart((size_t) n * slot), ptrs((size_t) n * sizeof(void*)) {
        std::vector<uint8_t> h((size_t) n * mb);
        // an expert's own seed: its blocks do not depend on how many a card's launches need
        const uint32_t seed = (uint32_t) rng();
        for (int e = 0; e < n; ++e) {
            std::mt19937 own(seed + (uint32_t) e);
            fill_matrix(h.data() + (size_t) e * mb, t, W, cols, own);
        }
        const auto* tr = ggml_get_type_traits(t);
        const size_t row = ggml_row_size(t, cols);
        if (floats)
            parallel(n * W, [&](int r) {
                tr->to_float(h.data() + (size_t) r * row, f.data() + (size_t) r * cols, cols);
                for (int k = 0; as_bytes && k < cols / 256; ++k)
                    round_block(t, h.data() + (size_t) r * row + (size_t) k * ggml_type_size(t), f.data() + (size_t) r * cols + (size_t) k * 256);
            });
        for (float v : f)
            if (!std::isfinite(v)) throw std::runtime_error(std::string("a weight of ") + ggml_type_name(t) + " is not finite");
        ck(cudaMemcpy(flat.p, h.data(), h.size(), cudaMemcpyHostToDevice), "weights");
        // apart: expert e in slot n - 1 - e, a slot longer than a matrix
        std::vector<const uint8_t*> p((size_t) n);
        ck(cudaMemset(apart.p, 0, (size_t) n * slot), "weights");
        for (int e = 0; e < n; ++e) {
            p[(size_t) e] = apart.as<uint8_t>() + (size_t) (n - 1 - e) * slot;
            ck(cudaMemcpy((void*) p[(size_t) e], h.data() + (size_t) e * mb, mb, cudaMemcpyHostToDevice), "weights");
        }
        ck(cudaMemcpy(ptrs.p, p.data(), p.size() * sizeof(void*), cudaMemcpyHostToDevice), "pointers");
    }
};

struct Stats {
    int launches = 0;
    double rms_max = 0.0, rms_sum = 0.0, row_max = 0.0, val_max = 0.0;
    uint64_t hash = 1469598103934665603ull;
    bool ok = true;
};

struct Rig {
    int sms, rows_max, skip = 0;
    int block_memory = 0;     // the most shared memory a block can have
    bool wide = false;        // launches take 16-bit activation codes
    std::vector<float> x;   // [rows_max][C]
    Dev x_dev, xq, xq_low, dst, bounds, ident;
    mmq::Context ctx;
    cudaStream_t s;
    Rig(int sms, cudaStream_t s)
        : sms(sms), rows_max(std::max(2 * 128 + 2, 128 + 3 * sms)), x((size_t) rows_max * C), x_dev(x.size() * 4),
          xq(mmq::q8_bytes(rows_max, C)), xq_low(mmq::q8_bytes(rows_max, C)), dst((size_t) rows_max * LD * 4), bounds((size_t) (std::max(sms, GROUP) + 1) * 4),
          ident((size_t) rows_max * 4), s(s) {
        std::mt19937 rng(4242);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& v : x) v = nd(rng);
        ck(cudaMemcpy(x_dev.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        mmq::iota(ident.as<int32_t>(), rows_max, s);
        int dev = 0;
        ck(cudaGetDevice(&dev), "device");
        ck(cudaDeviceGetAttribute(&block_memory, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev), "shared memory");
    }

    void quantize(ggml_type t, int start = 0) {
        skip = start;
        mmq::quantize(x_dev.as<float>() + (size_t) skip * C, nullptr, xq.p, (int) t, C, C, rows_max - skip, s, wide ? xq_low.p : nullptr);
    }

    // The batch starts at x[skip]. The group starts at row first of this batch.
    uint64_t launch(const Weights& w, const std::vector<int32_t>& cnt, int opt, const char* shape, bool list, Stats& st,
                    int first = 0) {
        const int n = (int) cnt.size(), W = w.W;
        std::vector<int32_t> b((size_t) n + 1, first);
        int32_t most = 0;
        for (int e = 0; e < n; ++e) {
            b[(size_t) e + 1] = b[(size_t) e] + cnt[(size_t) e];
            most = std::max(most, cnt[(size_t) e]);
        }
        const int rows = b[(size_t) n];
        if (rows + skip > rows_max) throw std::runtime_error("a launch of more rows than the rig holds");
        ck(cudaMemcpyAsync(bounds.p, b.data(), b.size() * 4, cudaMemcpyHostToDevice, s), "bounds");
        std::vector<float> out[2];
        for (int ptr = 0; ptr < (wide ? 1 : 2); ++ptr) {
            ck(cudaMemsetAsync(dst.p, 0xFF, (size_t) rows_max * LD * 4, s), "dst");   // every float a NaN nothing computes
            mmq::Product p;
            p.w = ptr ? nullptr : w.flat.p; p.type = (int) w.t; p.w_rows = W; p.w_cols = C; p.expert_bytes = w.mb;
            p.n = n; p.xq = xq.p; p.bounds = bounds.as<int32_t>(); p.ids = ident.as<int32_t>();
            p.total_rows = rows_max - skip; p.max_rows = most; p.dst = dst.as<float>(); p.ld_dst = LD;
            p.opt_rows = opt;
            if (ptr) p.w_ptrs = w.ptrs.as<const void*>();
            if (wide) p.xq_low = xq_low.p;
            ctx.run(p, s);
            out[ptr].resize((size_t) rows_max * LD);
            ck(cudaMemcpyAsync(out[ptr].data(), dst.p, out[ptr].size() * 4, cudaMemcpyDeviceToHost, s), "dst");
            ck(cudaStreamSynchronize(s), "launch");
        }
        const std::vector<float>& d = out[0];
        // the reference, and what was written
        std::vector<int32_t> expert((size_t) rows);
        for (int e = 0; e < n; ++e)
            for (int32_t r = b[(size_t) e]; r < b[(size_t) e + 1]; ++r) expert[(size_t) r] = e;
        std::vector<double> num((size_t) rows), den((size_t) rows), far((size_t) rows);
        std::vector<char> bad((size_t) rows_max, 0);
        parallel(rows_max, [&](int r) {
            const float* dr = d.data() + (size_t) r * LD;
            const int written = r >= first && r < rows ? W : 0;
            uint32_t nan;
            for (int i = written; i < LD; ++i) {
                std::memcpy(&nan, dr + i, 4);
                if (nan != 0xFFFFFFFFu) bad[(size_t) r] = 1;
            }
            if (r < first || r >= rows) return;
            const float* wf = w.f.data() + (size_t) expert[(size_t) r] * W * C;
            const float* xr = x.data() + (size_t) (r + skip) * C;
            double e2 = 0.0, r2 = 0.0, worst = 0.0;
            for (int i = 0; i < W; ++i) {
                const float* wr = wf + (size_t) i * C;
                double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
                for (int c = 0; c < C; c += 4) {
                    a0 += (double) wr[c] * xr[c];
                    a1 += (double) wr[c + 1] * xr[c + 1];
                    a2 += (double) wr[c + 2] * xr[c + 2];
                    a3 += (double) wr[c + 3] * xr[c + 3];
                }
                const double ref = (a0 + a1) + (a2 + a3), err = (double) dr[i] - ref;
                if (!std::isfinite(dr[i])) bad[(size_t) r] = 1;
                e2 += err * err;
                r2 += ref * ref;
                worst = std::max(worst, std::fabs(err));
            }
            num[(size_t) r] = e2;
            den[(size_t) r] = r2;
            far[(size_t) r] = r2 > 0.0 ? worst / std::sqrt(r2 / W) : 0.0;
        });
        double e2 = 0.0, r2 = 0.0, row = 0.0, val = 0.0;
        bool wrote = true;
        for (int r = 0; r < rows_max; ++r) wrote = wrote && !bad[(size_t) r];
        for (int r = first; r < rows; ++r) {
            e2 += num[(size_t) r];
            r2 += den[(size_t) r];
            if (den[(size_t) r] > 0.0) row = std::max(row, std::sqrt(num[(size_t) r] / den[(size_t) r]));
            val = std::max(val, far[(size_t) r]);
        }
        const double rms = r2 > 0.0 ? std::sqrt(e2 / r2) : 0.0;
        const bool same = wide || std::memcmp(out[0].data(), out[1].data(), out[0].size() * 4) == 0;
        uint64_t h = 1469598103934665603ull;
        for (int r = first; r < rows; ++r) h = fnv(h, d.data() + (size_t) r * LD, (size_t) W * 4);
        // Q4_K, Q5_K and IQ1_S tiles hold the weights' scales and minimums in FP16, which finer activations do not mend
        const bool half_scales = w.t == GGML_TYPE_Q4_K || w.t == GGML_TYPE_Q5_K || w.t == GGML_TYPE_IQ1_S;
        const double near = !wide ? 1.0 : half_scales ? 0.04 : 0.01;
        const bool ok = wrote && same && rows > first && rms <= 2e-2 * near && row <= 0.1 * near && val <= 0.2 * near;
        if (list || !ok)
            std::printf("%s %d rows, tile for %d, %s (%d experts, %d rows): relative RMS %.2e, worst row %.2e, worst value %.3f%s%s "
                        "hash %016llx%s\n", ggml_type_name(w.t), W, opt, shape, n, rows - first, rms, row, val,
                        wrote ? "" : ", WRITES beside the rows or leaves a value", same ? "" : ", the two addressings DIFFER,",
                        (unsigned long long) h, ok ? "" : "  FAIL");
        ++st.launches;
        st.rms_max = std::max(st.rms_max, rms);
        st.rms_sum += rms;
        st.row_max = std::max(st.row_max, row);
        st.val_max = std::max(st.val_max, val);
        st.hash = fnv(st.hash, &h, 8);
        st.ok = st.ok && ok;
        return h;
    }
};

/// `as_bytes`: with --prompt-weights bytes set, against the weights it rounds.
bool format(Rig& rig, ggml_type t, bool list, bool as_bytes = false) {
    Stats st, second;
    std::mt19937 rng(1000 + (unsigned) t);
    for (int W : {256, 200}) {
        if (!mmq::fits((int) t, W)) {
            // Q2_K's tile is over the 48 KiB of shared memory a block has before sm_70: callers take their other product
            const bool expected = t == GGML_TYPE_Q2_K && rig.block_memory <= 48 * 1024;
            std::printf("%s: MMQ has no tile for %d rows on this device%s\n", ggml_type_name(t), W, expected ? "" : "  FAIL");
            return expected;
        }
        const int many = std::max(rig.sms, FEW);
        const Weights w(t, W, std::max(many, GROUP), rng, C, true, as_bytes);
#if defined(BASALT_TEGEL_OLDGPU)
        // the 16-bit tiles first: some need less shared memory than the 8-bit ones, whose limit must not follow theirs
        if (t != GGML_TYPE_Q2_K) mmq::load((int) t, W, false, true);
#endif
        mmq::load((int) t, W, true);
        rig.quantize(t);
        for (int opt = 8; opt <= 128; opt += 8) {
            // stream-k: a full tile, no rows, one row, a row less than the tile, two rows
            rig.launch(w, {opt, 0, 1, opt - 1, 2}, opt, "five experts", list, st);
            // a tile a block: the tiles are two an expert (128 weight rows a tile), so an expert an SM fills two waves
            std::vector<int32_t> cnt((size_t) many);
            for (int e = 0; e < many; ++e) cnt[(size_t) e] = e == 0 ? opt : e == 1 ? 0 : 1 + e % 3;
            rig.launch(w, cnt, opt, "an expert an SM", list, st);
        }
        // Cover both ends of a group inside a longer batch, then remove its prefix and compare the same rows.
        for (int n : {16, GROUP}) {
            std::vector<int32_t> cnt((size_t) n);
            cnt[1] = 1;
            cnt[3] = 129;
            cnt[(size_t) n / 2] = 8;
            cnt.back() = 33;
            rig.quantize(t);
            const uint64_t full = rig.launch(w, cnt, 8, "skewed group", list, st, 17);
            rig.quantize(t, 17);
            const uint64_t part = rig.launch(w, cnt, 8, "without prefix", list, st);
            if (full != part) throw std::runtime_error(std::string(ggml_type_name(t)) + " group changed without prefix");
        }
#if defined(BASALT_TEGEL_OLDGPU)
        if (t == GGML_TYPE_Q2_K) continue;   // its activations have no 16-bit codes
        rig.wide = true;
        rig.quantize(t);
        for (int opt = 8; opt <= 128; opt += 8) rig.launch(w, {opt, 0, 1, opt - 1, 2}, opt, "with 16-bit codes", list, second);
        rig.wide = false;
#endif
    }
    const std::string name = std::string(ggml_type_name(t)) + (as_bytes ? " as bytes" : "");
    std::printf("%s: %d launches, relative RMS at most %.2e (mean %.2e), worst row %.2e, worst value %.3f of its row's RMS, "
                "hash %016llx  %s\n", name.c_str(), st.launches, st.rms_max, st.rms_sum / st.launches, st.row_max,
                st.val_max, (unsigned long long) st.hash, st.ok ? "ok" : "FAIL");
    if (second.launches > 0)
        std::printf("%s with 16-bit codes: %d launches, relative RMS at most %.2e, worst row %.2e, worst value %.5f  %s\n",
                    name.c_str(), second.launches, second.rms_max, second.row_max, second.val_max, second.ok ? "ok" : "FAIL");
    return st.ok && second.ok;
}

// --prompt-weights bytes, weight by weight: a product of 256 x 768 weights with the identity gives row c the weights of
// column c, each the byte of round_block times its block's scale (a byte's step is 1 of the scale; allowed 1e-3 of it for
// the float product with the activation's own scale of 1 / 127).
bool bytes_equal(ggml_type t, cudaStream_t s) {
    constexpr int W = 256;
    std::mt19937 rng(7000 + (unsigned) t);
    if (!mmq::fits((int) t, W)) {
        std::printf("%s as bytes: MMQ has no tile for %d rows on this device  FAIL\n", ggml_type_name(t), W);
        return false;
    }
    const Weights exact(t, W, 1, rng), w(t, W, 1, rng = std::mt19937(7000 + (unsigned) t), C, true, true);
    std::vector<float> x((size_t) C * C, 0.0f), out((size_t) C * LD);
    for (int c = 0; c < C; ++c) x[(size_t) c * C + c] = 1.0f;
    Dev x_dev(x.size() * 4), xq(mmq::q8_bytes(C, C)), dst(out.size() * 4), bounds(8), ident((size_t) C * 4);
    const int32_t b[2] = {0, C};
    ck(cudaMemcpy(x_dev.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(bounds.p, b, 8, cudaMemcpyHostToDevice), "bounds");
    mmq::iota(ident.as<int32_t>(), C, s);
    mmq::Context ctx;
    mmq::load((int) t, W);
    mmq::quantize(x_dev.as<float>(), nullptr, xq.p, (int) t, C, C, C, s);
    mmq::Product p;
    p.w = w.flat.p; p.type = (int) t; p.w_rows = W; p.w_cols = C; p.expert_bytes = w.mb;
    p.n = 1; p.xq = xq.p; p.bounds = bounds.as<int32_t>(); p.ids = ident.as<int32_t>();
    p.total_rows = C; p.max_rows = C; p.dst = dst.as<float>(); p.ld_dst = LD;
    ctx.run(p, s);
    ck(cudaMemcpyAsync(out.data(), dst.p, out.size() * 4, cudaMemcpyDeviceToHost, s), "dst");
    ck(cudaStreamSynchronize(s), "launch");
    long long other = 0, moved = 0;
    double worst = 0.0;
    for (int i = 0; i < W; ++i)
        for (int k = 0; k < C / 32; ++k) {
            const float* ref = w.f.data() + (size_t) i * C + (size_t) k * 32;
            float scale = 0.0f;   // the block's: its bytes are whole multiples, the largest of at least 64
            for (int j = 0; j < 32; ++j) scale = std::max(scale, std::fabs(ref[j]) / 127.0f);
            bool same = true, as_exact = true;
            for (int j = 0; j < 32; ++j) {
                const double off = std::fabs((double) out[(size_t) (k * 32 + j) * LD + i] - ref[j]);
                worst = std::max(worst, scale > 0.0f ? off / scale : off);
                same = same && off <= 1e-3 * scale;
                as_exact = as_exact && ref[j] == exact.f[(size_t) i * C + (size_t) k * 32 + j];
            }
            other += !same, moved += !as_exact;
        }
    const long long blocks = (long long) W * (C / 32);
    std::printf("%s as bytes, weight by weight: %lld blocks of 32, %lld that the rounding moves, %lld not llama.cpp's bytes "
                "(furthest %.1e of a byte's step)  %s\n", ggml_type_name(t), blocks, moved, other, worst, other == 0 && moved > 0 ? "ok" : "FAIL");
    return other == 0 && moved > 0;
}

// --bench: one product of 16 experts at a gate/up pair's shape, timed both ways to address the weights
void bench(cudaStream_t s) {
    constexpr int W = 1280, COLS = 2560, N = 16, ROWS = N * 256, RUNS = 5, REPS = 20;
    std::vector<float> x((size_t) ROWS * COLS);
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : x) v = nd(rng);
    Dev x_dev(x.size() * 4), xq(mmq::q8_bytes(ROWS, COLS)), dst((size_t) ROWS * W * 4), bounds((size_t) (N + 1) * 4), ident((size_t) ROWS * 4);
    ck(cudaMemcpy(x_dev.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    mmq::iota(ident.as<int32_t>(), ROWS, s);
    mmq::Context ctx;
    for (ggml_type t : kFormats) {
        if (!mmq::fits((int) t, W)) {   // Q2_K before sm_70, as in format()
            std::printf("%s: MMQ has no tile for %d rows on this device\n", ggml_type_name(t), W);
            continue;
        }
        const Weights w(t, W, N, rng, COLS, false);
        mmq::load((int) t, W, true);
        mmq::quantize(x_dev.as<float>(), nullptr, xq.p, (int) t, COLS, COLS, ROWS, s);
        std::printf("%s 1280 x 2560, 16 experts:", ggml_type_name(t));
        for (int per : {256, 100}) {
            std::vector<int32_t> b((size_t) N + 1);
            for (int e = 0; e <= N; ++e) b[(size_t) e] = e * per;
            ck(cudaMemcpyAsync(bounds.p, b.data(), b.size() * 4, cudaMemcpyHostToDevice, s), "bounds");
            for (int ptr = 0; ptr < 2; ++ptr) {
                mmq::Product p;
                p.w = ptr ? nullptr : w.flat.p; p.type = (int) t; p.w_rows = W; p.w_cols = COLS; p.expert_bytes = w.mb;
                p.n = N; p.xq = xq.p; p.bounds = bounds.as<int32_t>(); p.ids = ident.as<int32_t>();
                p.total_rows = ROWS; p.max_rows = per; p.dst = dst.as<float>(); p.ld_dst = W;
                if (ptr) p.w_ptrs = w.ptrs.as<const void*>();
                double best = 1e30;
                for (int run = 0; run <= RUNS; ++run) {   // the first run warms up
                    ck(cudaStreamSynchronize(s), "sync");
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < REPS; ++i) ctx.run(p, s);
                    ck(cudaStreamSynchronize(s), "launches");
                    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / REPS;
                    if (run > 0) best = std::min(best, us);
                }
                std::printf("%s %d rows %s %.1f us", ptr || per != 256 ? "," : "", per, ptr ? "by pointers" : "in one buffer", best);
            }
        }
        std::printf("\n");
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (basalt::test::card_below(mmq::kLeastCc / 10, mmq::kLeastCc % 10, "the prompt products")) return 77;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    bool list = false, do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--list") == 0) list = true;
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
    try {
        int dev = 0, sms = 0;
        ck(cudaGetDevice(&dev), "device");
        ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "SM count");
        cudaStream_t s;
        ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
        bool ok = true;
        if (do_bench) {
            bench(s);
            cudaStreamDestroy(s);
            return 0;
        }
        {
            Rig rig(sms, s);
            for (ggml_type t : kFormats) ok = format(rig, t, list) && ok;
            basalt::core::prompt_weights::bytes() = true;
            for (ggml_type t : {GGML_TYPE_Q2_K, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S}) ok = format(rig, t, list, true) && bytes_equal(t, s) && ok;
        }
        cudaStreamDestroy(s);
        std::printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "prefill_mmq_tiles_test: %s\n", ex.what());
        return 1;
    }
}
