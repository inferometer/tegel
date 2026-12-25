// tests/backend/backend_lowbit_decode_test.cpp - host parity for src/backend/common/lowbit_decode.hpp against the
// common codec's scalar reference block decoders (and the upstream ggml IQ bit vectors). Host only.
#include "backend/common/lowbit_decode.hpp"
#include "backend/common/codec/codec.hpp"

#include "../../tools/backend/codec_parity/iq_vectors.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using basalt::backend::QuantFormat;
namespace lowbit = basalt::backend::lowbit;
namespace codec = basalt::backend::codec;
namespace iqv = basalt::backend::codec::iq_parity_vectors;

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}
bool near(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
    if (std::isinf(a) || std::isinf(b)) return a == b;
    return std::fabs(a - b) <= 1e-5f * std::fmax(1.0f, std::fmax(std::fabs(a), std::fabs(b)));
}
}  // namespace

int main() {
    const QuantFormat fmts[] = {
        QuantFormat::Q4_0, QuantFormat::Q4_1, QuantFormat::Q5_0, QuantFormat::Q5_1, QuantFormat::Q8_0,
        QuantFormat::Q2_0, QuantFormat::Q2_K, QuantFormat::Q3_K, QuantFormat::Q4_K, QuantFormat::Q5_K,
        QuantFormat::Q6_K, QuantFormat::IQ4_NL, QuantFormat::IQ4_XS, QuantFormat::IQ2_XXS, QuantFormat::IQ2_XS,
        QuantFormat::IQ2_S, QuantFormat::IQ3_XXS, QuantFormat::IQ3_S, QuantFormat::IQ1_S, QuantFormat::IQ1_M,
        QuantFormat::MXFP4, QuantFormat::NVFP4, QuantFormat::MXFP8,
    };
    {
        int be = 0, bb = 0;
        check(!lowbit::geometry(QuantFormat::Q8_1, be, bb), "lowbit geometry rejects activation-only Q8_1");
        check(!lowbit::geometry(QuantFormat::Unknown, be, bb), "lowbit geometry rejects Unknown");
        check(!lowbit::geometry(QuantFormat::NVFP4_PLANES, be, bb), "lowbit geometry rejects planes");
    }
    uint32_t rng = 0x9e3779b9u;
    for (QuantFormat f : fmts) {
        int be = 0, bb = 0;
        check(lowbit::geometry(f, be, bb), "lowbit geometry known");
        int cbe = 0, cbb = 0;
        check(basalt::backend::quant_block_geometry(f, cbe, cbb) && cbe == be && cbb == bb, "lowbit geometry matches codec");
        for (int trial = 0; trial < 8; ++trial) {
            std::vector<uint8_t> blk(static_cast<size_t>(bb));
            for (uint8_t& b : blk) {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                b = static_cast<uint8_t>(rng >> 11);
            }
            std::vector<float> ref(static_cast<size_t>(be), 0.0f);
            check(codec::dequantize_block(f, blk.data(), ref.data()).ok(), "reference decode ok");
            bool ok = true;
            for (int i = 0; i < be; ++i)
                ok = ok && near(lowbit::decode_elem(f, blk.data(), i), ref[static_cast<size_t>(i)]);
            if (!ok) std::printf("  format %s trial %d mismatch\n", basalt::backend::quant_format_name(f), trial);
            check(ok, "lowbit per-element decode matches reference decoder");
        }
    }
    struct IqVec { QuantFormat f; const uint8_t* blk; const uint32_t* bits; };
    const IqVec vecs[] = {
        {QuantFormat::IQ2_XXS, iqv::kIQ2XXSBlock, iqv::kIQ2XXSExpectedBits},
        {QuantFormat::IQ2_XS, iqv::kIQ2XSBlock, iqv::kIQ2XSExpectedBits},
        {QuantFormat::IQ2_S, iqv::kIQ2SBlock, iqv::kIQ2SExpectedBits},
        {QuantFormat::IQ3_XXS, iqv::kIQ3XXSBlock, iqv::kIQ3XXSExpectedBits},
        {QuantFormat::IQ3_S, iqv::kIQ3SBlock, iqv::kIQ3SExpectedBits},
    };
    for (const IqVec& v : vecs) {
        bool exact = true;
        for (int i = 0; i < 256; ++i) {
            const float got = lowbit::decode_elem(v.f, v.blk, i);
            uint32_t b = 0;
            std::memcpy(&b, &got, 4);
            if (b != v.bits[i]) {
                exact = false;
                std::printf("  %s i=%d got=0x%08x want=0x%08x\n", basalt::backend::quant_format_name(v.f), i, b, v.bits[i]);
                break;
            }
        }
        check(exact, "IQ2/IQ3 lowbit vector matches upstream bits");
    }
    std::printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
