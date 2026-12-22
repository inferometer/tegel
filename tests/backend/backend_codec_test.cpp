// tests/backend/backend_codec_test.cpp - T3 common codec: format metadata, old-GPU policy matrix, scalar reference
// decoders/quantizers/repack, KV reference and CodecOps form resolution (host only).
#include "fake_backend.hpp"

#include "backend/common/codec/codec.hpp"

#include "basalt/artifact/dequant.hpp"

#include "../../tools/backend/codec_parity/vectors.hpp"
#include "../../tools/backend/codec_parity/iq_vectors.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt::backend;
namespace codec = basalt::backend::codec;
namespace pv = basalt::backend::codec::parity_vectors;
namespace iqv = basalt::backend::codec::iq_parity_vectors;

namespace {

int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++fails;
    }
}
bool contains(const std::string& s, const char* needle) { return s.find(needle) != std::string::npos; }
bool near(float a, float b, float tol = 1e-4f) {
    if (std::isnan(a) || std::isnan(b)) return false;
    return std::fabs(a - b) <= tol * std::fmax(1.0f, std::fmax(std::fabs(a), std::fabs(b)));
}

uint32_t g_rng = 0x12345678u;
uint32_t next_u32() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}
void fill_random(uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i) p[i] = static_cast<uint8_t>(next_u32() >> 7);
}

struct DeviceFixture {
    test::FakeBackend fb;
    std::unique_ptr<Device> device;
};

Result open_fixture(DeviceFixture& fx, const char* name, int major, int minor) {
    test::init_fake_backend(fx.fb, name, major, minor);
    codec::install_codec(fx.fb.ops);
    DeviceCaps caps = test::fake_caps(name, major, minor);
    if (major == 8) {
        caps.tensor_core_f16 = true;
        caps.tensor_core_i8 = true;
        caps.dp4a = true;
    } else if (major == 7 && minor == 5) {
        caps.tensor_core_f16 = true;
        caps.tensor_core_i8 = true;
        caps.dp4a = true;
    } else if (major == 7) {
        caps.dp4a = true;
    } else if (major == 6 && minor == 1) {
        caps.dp4a = true;
    }
    return test::make_fake_device(fx.fb, caps, fx.device);
}

DeviceCaps caps_for(int major, int minor) {
    DeviceCaps caps = test::fake_caps("test", major, minor);
    if (major == 8) {
        caps.tensor_core_f16 = true;
        caps.tensor_core_i8 = true;
        caps.dp4a = true;
    } else if (major == 7 && minor == 5) {
        caps.tensor_core_f16 = true;
        caps.tensor_core_i8 = true;
        caps.dp4a = true;
    } else if (major == 7) {
        caps.dp4a = true;
    } else if (major == 6 && minor == 1) {
        caps.dp4a = true;
    }
    return caps;
}

WeightView make_view(QuantFormat fmt, int64_t rows, int64_t cols, const void* data) {
    WeightView v;
    v.fmt = fmt;
    v.rows = rows;
    v.cols = cols;
    v.data = data;
    return v;
}

// -------------------------------------------------------------------------------------------------------------------

void test_metadata_and_profiles() {
    // format metadata stays in lockstep with the GGUF reader table
    for (QuantFormat fmt : codec::all_formats()) {
        check(quant_format_from_type(quant_format_type(fmt)) == fmt, "quant_format_from_type roundtrip");
        int elems = 0, bytes = 0;
        const bool have_codec_geom = quant_block_geometry(fmt, elems, bytes);
        int be = 0, bb = 0;
        const bool have_gguf_geom = basalt::block_geometry(quant_format_type(fmt), be, bb);
        if (fmt != QuantFormat::Q8P) {  // engine-only id 108 (gguf_reader does not know it)
            check(have_codec_geom == have_gguf_geom, "block geometry presence matches gguf reader");
            if (have_codec_geom && have_gguf_geom) {
                check(elems == be && bytes == bb, "block geometry values match gguf reader");
            }
        }
    }
    check(quant_format_from_type(0xFFFF) == QuantFormat::Unknown, "unknown pack type maps to Unknown");
    check(quant_format_from_type(213) == QuantFormat::Unknown, "out-of-range pack type maps to Unknown");
    check(std::strcmp(quant_format_name(QuantFormat::Q8_0), "Q8_0") == 0, "Q8_0 name");
    check(std::strcmp(quant_format_name(QuantFormat::NVFP4_PLANES), "NVFP4_PLANES") == 0, "NVFP4_PLANES name");

    // arch profiles from caps
    {
        codec::CodecProfile p60 = codec::profile_from_caps(caps_for(6, 0));
        codec::CodecProfile p61 = codec::profile_from_caps(caps_for(6, 1));
        codec::CodecProfile p70 = codec::profile_from_caps(caps_for(7, 0));
        codec::CodecProfile p72 = codec::profile_from_caps(caps_for(7, 2));
        codec::CodecProfile p75 = codec::profile_from_caps(caps_for(7, 5));
        codec::CodecProfile p80 = codec::profile_from_caps(caps_for(8, 0));
        codec::CodecProfile p86 = codec::profile_from_caps(caps_for(8, 6));
        check(p60.family == codec::ArchFamily::Pascal && !p60.dp4a, "sm60 Pascal no dp4a");
        check(p61.family == codec::ArchFamily::Pascal && p61.dp4a, "sm61 Pascal dp4a");
        check(p70.family == codec::ArchFamily::Volta && p70.dp4a, "sm70 Volta dp4a");
        check(p72.family == codec::ArchFamily::Volta, "sm72 Volta");
        check(p75.family == codec::ArchFamily::Turing && p75.dp4a, "sm75 Turing");
        check(p80.family == codec::ArchFamily::Ampere && !p80.tensor_fp8 && !p80.tensor_fp4, "sm80 Ampere");
        check(p86.family == codec::ArchFamily::Ampere && p86.dp4a, "sm86 Ampere");
        check(p86.repack_target == QuantFormat::Q8_0, "repack target Q8_0");
        check(std::strcmp(codec::arch_family_name(codec::ArchFamily::Turing), "turing") == 0, "family name");
        // Common WeightPlan backend tags must stay clear of T4/T6/T7 high-bit flag positions (16..19) so
        // release_weight/ensure_weight_device never misread a common host repack plan as a device upload.
        for (uint32_t tag : {codec::kWeightTagNative, codec::kWeightTagAlternative, codec::kWeightTagDecode,
                             codec::kWeightTagRepack}) {
            check(tag != 0 && (tag & 0xF0000u) == 0 && codec::is_common_weight_tag(tag),
                  "common WeightPlan tags avoid backend high flag bits 16..19");
        }
        check(!codec::is_common_weight_tag(codec::kWeightTagNone) && !codec::is_common_weight_tag(0x12345678u),
              "is_common_weight_tag only matches common tags");
    }

    // ---- support matrix: Ampere ----
    {
        codec::CodecProfile p = codec::profile_from_caps(caps_for(8, 6));
        using L = SupportLevel;
        check(codec::support_level(p, QuantFormat::F32, TensorRole::Norm) == L::Native, "ampere F32 Norm native");
        check(codec::support_level(p, QuantFormat::BF16, TensorRole::Dense) == L::Native, "ampere BF16 dense native");
        check(codec::support_level(p, QuantFormat::Q8_0, TensorRole::Norm) == L::None, "ampere Q8_0 Norm refused");
        check(codec::support_level(p, QuantFormat::Q8_0, TensorRole::Dense) == L::Native, "ampere Q8_0 dense native");
        check(codec::support_level(p, QuantFormat::Q4_K, TensorRole::ExpertGateUp) == L::Decode,
              "ampere Q4_K software decode");
        check(codec::support_level(p, QuantFormat::Q6_K, TensorRole::ExpertDown) == L::Decode,
              "ampere Q6_K software decode");
        check(codec::support_level(p, QuantFormat::IQ4_XS, TensorRole::ExpertGateUp) == L::Decode,
              "ampere IQ4_XS software decode");
        check(codec::support_level(p, QuantFormat::IQ4_NL, TensorRole::SideTable) == L::Decode,
              "ampere IQ4_NL software decode");
        check(codec::support_level(p, QuantFormat::Q2_0, TensorRole::ExpertGateUp) == L::Decode,
              "ampere Q2_0 software decode");
        check(codec::support_level(p, QuantFormat::I8, TensorRole::Dense) == L::Native, "ampere I8 dense native");
        check(codec::support_level(p, QuantFormat::I8, TensorRole::Head) == L::Native, "ampere I8 head native");
        check(codec::support_level(p, QuantFormat::I8, TensorRole::Norm) == L::None, "ampere I8 norm refused");
        check(codec::support_level(p, QuantFormat::F8_E4M3, TensorRole::Dense) == L::Decode,
              "ampere F8_E4M3 software decode");
        check(codec::support_level(p, QuantFormat::MXFP8, TensorRole::ExpertGateUp) == L::Decode,
              "ampere MXFP8 expert decode");
        check(codec::support_level(p, QuantFormat::MXFP4, TensorRole::ExpertGateUp) == L::Decode,
              "ampere MXFP4 expert decode");
        check(codec::support_level(p, QuantFormat::NVFP4, TensorRole::ExpertGateUp) == L::Decode,
              "ampere NVFP4 expert software decode");
        check(codec::support_level(p, QuantFormat::NVFP4, TensorRole::Dense) == L::Decode,
              "ampere NVFP4 dense software decode");
        check(codec::support_level(p, QuantFormat::NVFP4, TensorRole::Router) == L::Decode,
              "ampere NVFP4 router decode");
        check(codec::support_level(p, QuantFormat::NVFP4_PLANES, TensorRole::Dense) == L::None,
              "ampere NVFP4_PLANES dense refused");
        check(codec::support_level(p, QuantFormat::NVFP4_PLANES, TensorRole::Head) == L::None,
              "ampere NVFP4_PLANES head refused");
        check(codec::support_level(p, QuantFormat::NVFP4_PLANES, TensorRole::ExpertGateUp) == L::None,
              "ampere NVFP4_PLANES expert refused");
        check(codec::support_level(p, QuantFormat::F32, TensorRole::Vision) == L::None,
              "ampere vision role refused (CPU vision only)");
        check(codec::support_level(p, QuantFormat::STQ_P1_N24, TensorRole::ExpertGateUp) == L::None,
              "ampere STQ refused");
        check(codec::support_level(p, QuantFormat::EXL3_2, TensorRole::Dense) == L::None, "ampere EXL3 refused");
        check(codec::support_level(p, QuantFormat::IQ1_S, TensorRole::ExpertGateUp) == L::Repack,
              "ampere IQ1_S load-time Repack only");
        check(codec::support_level(p, QuantFormat::IQ2_XXS, TensorRole::ExpertGateUp) == L::Decode,
              "ampere IQ2_XXS software decode");
        check(codec::support_level(p, QuantFormat::IQ3_S, TensorRole::Dense) == L::Decode,
              "ampere IQ3_S software decode");
        check(codec::support_level(p, QuantFormat::IQ1_S, TensorRole::Norm) == L::None,
              "ampere IQ1_S Norm refused");
        check(codec::support_level(p, QuantFormat::Q8_1, TensorRole::Dense) == L::None, "Q8_1 not a weight format");
        check(codec::support_level(p, QuantFormat::Q8_K, TensorRole::Dense) == L::None, "Q8_K not a weight format");
        check(codec::support_level(p, QuantFormat::Q8P, TensorRole::Dense) == L::None, "Q8P engine-only refused");
        check(codec::support_level(p, QuantFormat::Unknown, TensorRole::Dense) == L::None, "Unknown refused");
    }
    // ---- Turing / Volta (aligned with codec_turing.cpp / codec_volta.cpp) ----
    {
        for (int minor : {0, 2}) {  // Volta sm70/sm72
            codec::CodecProfile p = codec::profile_from_caps(caps_for(7, minor));
            check(codec::support_level(p, QuantFormat::Q8_0, TensorRole::Dense) == SupportLevel::Native,
                  "volta Q8_0 native (dp4a)");
            check(codec::support_level(p, QuantFormat::I8, TensorRole::Dense) == SupportLevel::Native,
                  "volta I8 native (dp4a)");
            check(codec::support_level(p, QuantFormat::Q4_K, TensorRole::Dense) == SupportLevel::Decode,
                  "volta Q4_K software decode (no packed dp4a block decoder)");
            check(codec::support_level(p, QuantFormat::IQ4_XS, TensorRole::ExpertGateUp) == SupportLevel::Decode,
                  "volta IQ4_XS software decode");
            check(codec::support_level(p, QuantFormat::NVFP4, TensorRole::ExpertGateUp) == SupportLevel::Decode,
                  "volta NVFP4 decode");
            check(codec::support_level(p, QuantFormat::NVFP4_PLANES, TensorRole::Dense) == SupportLevel::Repack,
                  "volta NVFP4_PLANES repack (no whole-matrix decoder)");
            check(codec::support_level(p, QuantFormat::F8_E4M3, TensorRole::Dense) == SupportLevel::Decode,
                  "volta F8 decode");
            check(codec::support_level(p, QuantFormat::MXFP8, TensorRole::ExpertGateUp) == SupportLevel::Decode,
                  "volta MXFP8 decode");
            check(codec::support_level(p, QuantFormat::MXFP4, TensorRole::ExpertGateUp) == SupportLevel::Decode,
                  "volta MXFP4 decode");
            check(codec::support_level(p, QuantFormat::F32, TensorRole::Vision) == SupportLevel::None,
                  "volta vision none");
            check(codec::support_level(p, QuantFormat::STQ_P1_N32, TensorRole::ExpertGateUp) == SupportLevel::None,
                  "volta STQ refused");
        }
        codec::CodecProfile p = codec::profile_from_caps(caps_for(7, 5));
        check(codec::support_level(p, QuantFormat::Q8_0, TensorRole::Dense) == SupportLevel::Native,
              "turing Q8_0 native");
        check(codec::support_level(p, QuantFormat::I8, TensorRole::Dense) == SupportLevel::Native,
              "turing I8 native");
        check(codec::support_level(p, QuantFormat::Q4_K, TensorRole::Dense) == SupportLevel::Decode,
              "turing Q4_K software decode");
        check(codec::support_level(p, QuantFormat::Q6_K, TensorRole::ExpertDown) == SupportLevel::Decode,
              "turing Q6_K software decode");
        check(codec::support_level(p, QuantFormat::IQ4_NL, TensorRole::SideTable) == SupportLevel::Decode,
              "turing IQ4_NL software decode");
        check(codec::support_level(p, QuantFormat::NVFP4, TensorRole::ExpertGateUp) == SupportLevel::Decode,
              "turing NVFP4 decode");
        check(codec::support_level(p, QuantFormat::NVFP4_PLANES, TensorRole::Dense) == SupportLevel::None,
              "turing NVFP4_PLANES refused (no whole-matrix decoder)");
        check(codec::support_level(p, QuantFormat::F8_E4M3, TensorRole::Dense) == SupportLevel::Decode,
              "turing F8 decode");
        check(codec::support_level(p, QuantFormat::MXFP8, TensorRole::ExpertGateUp) == SupportLevel::Decode,
              "turing MXFP8 decode");
        check(codec::support_level(p, QuantFormat::MXFP4, TensorRole::ExpertGateUp) == SupportLevel::Decode,
              "turing MXFP4 decode");
        check(codec::support_level(p, QuantFormat::F32, TensorRole::Vision) == SupportLevel::None,
              "turing vision none");
        check(codec::support_level(p, QuantFormat::STQ_P1_N32, TensorRole::ExpertGateUp) == SupportLevel::None,
              "turing STQ refused");
    }
    // ---- Pascal sm61 vs sm60 ----
    {
        codec::CodecProfile p61 = codec::profile_from_caps(caps_for(6, 1));
        using L = SupportLevel;
        check(codec::support_level(p61, QuantFormat::Q8_0, TensorRole::Dense) == L::Native, "sm61 Q8_0 native");
        check(codec::support_level(p61, QuantFormat::Q4_K, TensorRole::Dense) == L::Decode,
              "sm61 Q4_K software decode");
        check(codec::support_level(p61, QuantFormat::IQ4_XS, TensorRole::ExpertGateUp) == L::Decode,
              "sm61 IQ4_XS software decode");
        check(codec::support_level(p61, QuantFormat::I8, TensorRole::Dense) == L::Native, "sm61 I8 native");
        check(codec::support_level(p61, QuantFormat::F8_E4M3, TensorRole::Dense) == L::Decode, "sm61 F8 decode");
        check(codec::support_level(p61, QuantFormat::MXFP4, TensorRole::ExpertGateUp) == L::Decode,
              "sm61 MXFP4 decode");
        check(codec::support_level(p61, QuantFormat::MXFP8, TensorRole::ExpertGateUp) == L::Repack,
              "sm61 MXFP8 repack");
        check(codec::support_level(p61, QuantFormat::NVFP4, TensorRole::ExpertGateUp) == L::Repack,
              "sm61 NVFP4 repack");
        check(codec::support_level(p61, QuantFormat::NVFP4_PLANES, TensorRole::Dense) == L::Repack,
              "sm61 NVFP4_PLANES repack");
        check(codec::support_level(p61, QuantFormat::F32, TensorRole::Vision) == L::None, "sm61 vision none");
        check(codec::support_level(p61, QuantFormat::STQ_P1_N24, TensorRole::ExpertGateUp) == L::None,
              "sm61 STQ refused");

        codec::CodecProfile p60 = codec::profile_from_caps(caps_for(6, 0));
        check(codec::support_level(p60, QuantFormat::Q8_0, TensorRole::Dense) == L::Decode, "sm60 Q8_0 decode");
        check(codec::support_level(p60, QuantFormat::Q4_K, TensorRole::ExpertGateUp) == L::Decode,
              "sm60 Q4_K decode");
        check(codec::support_level(p60, QuantFormat::IQ4_NL, TensorRole::SideTable) == L::Decode,
              "sm60 IQ4_NL decode");
        check(codec::support_level(p60, QuantFormat::I8, TensorRole::Dense) == L::Decode, "sm60 I8 decode");
        check(codec::support_level(p60, QuantFormat::NVFP4, TensorRole::ExpertGateUp) == L::Repack,
              "sm60 NVFP4 repack");
        check(codec::support_level(p60, QuantFormat::NVFP4_PLANES, TensorRole::Dense) == L::Repack,
              "sm60 NVFP4_PLANES repack");
        check(codec::support_level(p60, QuantFormat::MXFP8, TensorRole::Dense) == L::Repack,
              "sm60 MXFP8 repack");
        check(codec::support_level(p60, QuantFormat::F32, TensorRole::Vision) == L::None, "sm60 vision none");
    }
    // ---- unknown / future caps: capability-driven ----
    {
        DeviceCaps caps = test::fake_caps("future", 9, 0);
        codec::CodecProfile p = codec::profile_from_caps(caps);
        check(p.family == codec::ArchFamily::Unknown, "unknown cc -> Unknown profile");
        check(codec::support_level(p, QuantFormat::Q8_0, TensorRole::Dense) == SupportLevel::Decode,
              "unknown no-dp4a Q8_0 decode");
        check(codec::support_level(p, QuantFormat::NVFP4, TensorRole::ExpertGateUp) == SupportLevel::Decode,
              "unknown no-fp4 NVFP4 decode");
        caps.tensor_core_fp4 = true;
        caps.tensor_core_fp8 = true;
        caps.tensor_core_f16 = true;
        caps.dp4a = true;
        p = codec::profile_from_caps(caps);
        check(codec::support_level(p, QuantFormat::NVFP4, TensorRole::ExpertGateUp) == SupportLevel::Native,
              "fp4 caps NVFP4 native");
        check(codec::support_level(p, QuantFormat::NVFP4_PLANES, TensorRole::Dense) == SupportLevel::Native,
              "fp4 caps NVFP4_PLANES native");
        check(codec::support_level(p, QuantFormat::F8_E4M3, TensorRole::Dense) == SupportLevel::Native,
              "fp8 caps F8 native");
        check(codec::support_level(p, QuantFormat::MXFP8, TensorRole::Dense) == SupportLevel::Native,
              "fp8 caps MXFP8 native");
        check(codec::support_level(p, QuantFormat::MXFP4, TensorRole::Dense) == SupportLevel::Native,
              "fp4 caps MXFP4 native");
        check(codec::support_level(p, QuantFormat::F32, TensorRole::Vision) == SupportLevel::None,
              "unknown vision role refused (no GPU vision stage)");
    }
    // ---- matrix invariant: every Native/Decode/Repack non-Norm entry has a scalar reference decoder ----
    {
        const int archs[][2] = {{6, 0}, {6, 1}, {7, 0}, {7, 2}, {7, 5}, {8, 6}};
        for (const auto& arch : archs) {
            codec::CodecProfile p = codec::profile_from_caps(caps_for(arch[0], arch[1]));
            for (QuantFormat fmt : codec::all_formats()) {
                const SupportLevel l = codec::support_level(p, fmt, TensorRole::Dense);
                if (l != SupportLevel::None)
                    check(codec::scalar_decoder_available(fmt), "matrix-supported format has scalar decoder");
            }
        }
        for (QuantFormat iq : {QuantFormat::IQ1_S, QuantFormat::IQ1_M, QuantFormat::IQ2_XXS, QuantFormat::IQ2_XS,
                               QuantFormat::IQ2_S, QuantFormat::IQ3_XXS, QuantFormat::IQ3_S, QuantFormat::IQ4_NL,
                               QuantFormat::IQ4_XS}) {
            check(codec::scalar_decoder_available(iq) && codec::scalar_weight_decoder_available(iq),
                  "IQ format has scalar weight decoder");
        }
        check(codec::scalar_repack_fallback_format(QuantFormat::IQ1_S) &&
                  codec::scalar_repack_fallback_format(QuantFormat::IQ1_M) &&
                  !codec::scalar_repack_fallback_format(QuantFormat::IQ2_XXS) &&
                  !codec::scalar_repack_fallback_format(QuantFormat::IQ3_S) &&
                  !codec::scalar_repack_fallback_format(QuantFormat::IQ4_NL) &&
                  !codec::scalar_repack_fallback_format(QuantFormat::Q4_K),
              "scalar_repack_fallback_format covers IQ1 only");
        check(!codec::scalar_weight_decoder_available(QuantFormat::Q8_1) &&
                  !codec::scalar_weight_decoder_available(QuantFormat::Q8_K) &&
                  !codec::scalar_weight_decoder_available(QuantFormat::Q8P),
              "activation-only/engine-only formats are not weight decodable");
        check(!codec::scalar_decoder_available(QuantFormat::EXL3_2), "EXL3 has no scalar decoder");
        check(!codec::scalar_decoder_available(QuantFormat::STQ_P1_N32), "STQ has no scalar decoder");
        check(!codec::scalar_decoder_available(QuantFormat::TQ1_0), "TQ1_0 has no scalar decoder");
        check(codec::scalar_decoder_available(QuantFormat::Q4_1), "Q4_1 has scalar decoder");
        check(codec::scalar_decoder_available(QuantFormat::NVFP4_PLANES), "NVFP4_PLANES has scalar decoder");
    }
    // ---- KV support ----
    {
        codec::CodecProfile amp = codec::profile_from_caps(caps_for(8, 6));
        codec::CodecProfile tur = codec::profile_from_caps(caps_for(7, 5));
        codec::CodecProfile pas = codec::profile_from_caps(caps_for(6, 1));
        for (KvFormat kv : {KvFormat::F32, KvFormat::F16, KvFormat::INT8})
            check(codec::supports_kv(amp, kv) && codec::supports_kv(tur, kv) && codec::supports_kv(pas, kv),
                  "f32/fp16/int8 KV supported on all old cards");
        check(!codec::supports_kv(amp, KvFormat::K8V5), "k8v5 KV refused on ampere (not implemented)");
        check(!codec::supports_kv(tur, KvFormat::K8V5), "k8v5 KV refused on turing");
        check(!codec::supports_kv(pas, KvFormat::K8V5), "k8v5 KV refused on pascal");
        for (codec::CodecProfile p : {amp, tur, pas}) {
            check(!codec::supports_kv(p, KvFormat::FP8), "fp8 KV refused");
            check(!codec::supports_kv(p, KvFormat::NVFP4), "nvfp4 KV refused");
            check(!codec::supports_kv(p, KvFormat::K8V4), "k8v4 KV refused");
            check(!codec::supports_kv(p, KvFormat::Zha), "zha KV refused by generic old-GPU policy");
            check(!p.kv_formats.supports(KvFormat::Zha), "profile kv_formats default excludes zha");
        }
        // Explicit capability advertisement is the only way Zha becomes accepted by policy.
        codec::CodecProfile zha_profile = amp;
        zha_profile.kv_formats.advertise(KvFormat::Zha);
        check(codec::supports_kv(zha_profile, KvFormat::Zha) &&
                  zha_profile.kv_formats.supports(KvFormat::Zha) &&
                  !codec::supports_kv(amp, KvFormat::Zha),
              "Zha only accepted when explicitly advertised in CodecProfile::kv_formats");
        zha_profile.kv_formats = KvFormatCaps::none();
        check(!codec::supports_kv(zha_profile, KvFormat::F16) &&
                  !codec::supports_kv(zha_profile, KvFormat::Zha),
              "empty KvFormatCaps refuses all KV formats including legacy ones");
    }
    // ---- matrix diagnostics string ----
    {
        codec::CodecProfile p = codec::profile_from_caps(caps_for(8, 6));
        const std::string s = codec::matrix_string(p);
        check(contains(s, "codec profile ampere"), "matrix_string names profile");
        check(contains(s, "role") || contains(s, "dense: native=["), "matrix_string lists roles");
        check(contains(s, "NVFP4"), "matrix_string includes NVFP4");
    }
}

// -------------------------------------------------------------------------------------------------------------------

void test_elements() {
    // fp16 / bf16
    check(codec::fp16_to_f32(0x3c00) == 1.0f, "fp16 1.0");
    check(codec::fp16_to_f32(0xbc00) == -1.0f, "fp16 -1.0");
    check(codec::fp16_to_f32(0x0001) == std::ldexp(1.0f, -24), "fp16 smallest subnormal");
    check(codec::fp16_to_f32(0x7bff) == 65504.0f, "fp16 max finite");
    check(std::isinf(codec::fp16_to_f32(0x7c00)), "fp16 inf");
    check(codec::f32_to_fp16(1.0f) == 0x3c00, "f32->fp16 1.0");
    check(codec::f32_to_fp16(-2.0f) == 0xc000, "f32->fp16 -2.0");
    check(codec::f32_to_fp16(65504.0f) == 0x7bff, "f32->fp16 65504");
    check(codec::f32_to_fp16(65536.0f) == 0x7c00, "f32->fp16 overflow -> inf");
    check(codec::f32_to_fp16(std::ldexp(1.0f, -24)) == 0x0001, "f32->fp16 smallest subnormal");
    check(codec::f32_to_fp16(1.0f + 1.0f / 2048.0f) == 0x3c00, "f32->fp16 tie to even down");
    check(codec::f32_to_fp16(1.0f + 3.0f / 2048.0f) == 0x3c02, "f32->fp16 tie to even up");
    check(codec::bf16_to_f32(0x3f80) == 1.0f, "bf16 1.0");
    check(codec::bf16_to_f32(0xbf80) == -1.0f, "bf16 -1.0");
    check(codec::f32_to_bf16(1.0f) == 0x3f80, "f32->bf16 1.0");
    check(codec::f32_to_bf16(1.0f + 1.0f / 256.0f) == 0x3f80, "f32->bf16 tie to even down");
    check(codec::f32_to_bf16(1.0f + 3.0f / 256.0f) == 0x3f82, "f32->bf16 tie to even up");
    check(codec::f32_to_bf16(3.0f) == 0x4040, "f32->bf16 3.0");

    // E2M1
    const float e2m1_mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (int c = 0; c < 16; ++c) {
        const float want = (c & 8) ? -e2m1_mag[c & 7] : e2m1_mag[c & 7];
        check(codec::e2m1_to_f32(static_cast<uint8_t>(c)) == want, "e2m1 code table");
        if (c != 8)  // -0.0 vs +0.0: code 8 roundtrips via signbit, keep explicit
            check(codec::f32_to_e2m1_rn(want) == static_cast<uint8_t>(c), "e2m1 encode roundtrip");
    }
    check(codec::f32_to_e2m1_rn(0.25f) == 0, "e2m1 tie 0.25 -> 0 (even)");
    check(codec::f32_to_e2m1_rn(0.26f) == 1, "e2m1 0.26 -> 0.5");
    check(codec::f32_to_e2m1_rn(0.75f) == 2, "e2m1 tie 0.75 -> 1.0 (even)");
    check(codec::f32_to_e2m1_rn(1.25f) == 2, "e2m1 tie 1.25 -> 1.0 (even)");
    check(codec::f32_to_e2m1_rn(1.75f) == 4, "e2m1 tie 1.75 -> 2.0 (even)");
    check(codec::f32_to_e2m1_rn(2.5f) == 4, "e2m1 tie 2.5 -> 2.0 (even)");
    check(codec::f32_to_e2m1_rn(3.5f) == 6, "e2m1 tie 3.5 -> 4.0 (even)");
    check(codec::f32_to_e2m1_rn(5.0f) == 6, "e2m1 tie 5.0 -> 4.0 (even)");
    check(codec::f32_to_e2m1_rn(5.1f) == 7, "e2m1 >5 -> 6");
    check(codec::f32_to_e2m1_rn(-1.5f) == 11, "e2m1 negative 1.5");
    check(codec::f32_to_e2m1_rn(-0.0f) == 8, "e2m1 negative zero preserves sign");

    // UE4M3 (NVFP4 block scales)
    check(codec::ue4m3_to_f32(0x00) == 0.0f, "ue4m3 zero");
    check(codec::ue4m3_to_f32(0x01) == std::ldexp(1.0f, -9), "ue4m3 smallest subnormal");
    check(codec::ue4m3_to_f32(0x08) == std::ldexp(1.0f, -6), "ue4m3 e=1");
    check(codec::ue4m3_to_f32(0x38) == 1.0f, "ue4m3 1.0");
    check(codec::ue4m3_to_f32(0x39) == 1.125f, "ue4m3 1.125");
    check(codec::ue4m3_to_f32(0x7e) == 448.0f, "ue4m3 max finite 448");
    check(codec::ue4m3_to_f32(0x7f) == 0.0f, "ue4m3 NaN -> 0");
    check(codec::ue4m3_to_f32(0x80) == 0.0f, "ue4m3 bit7 masked");
    check(codec::ue4m3_to_f32(0xff) == 0.0f, "ue4m3 0xff -> 0");
    check(codec::f32_to_ue4m3_rn(0.0f) == 0, "ue4m3 encode 0");
    check(codec::f32_to_ue4m3_rn(1.0f) == 0x38, "ue4m3 encode 1.0");
    check(codec::f32_to_ue4m3_rn(448.0f) == 0x7e, "ue4m3 encode 448");
    check(codec::f32_to_ue4m3_rn(1000.0f) == 0x7e, "ue4m3 encode saturate");
    check(codec::f32_to_ue4m3_rn(1.0625f) == 0x38, "ue4m3 encode tie to even down");
    check(codec::f32_to_ue4m3_rn(1.1875f) == 0x3a, "ue4m3 encode tie to even up");
    for (int c = 0; c < 127; ++c)
        check(codec::f32_to_ue4m3_rn(codec::ue4m3_to_f32(static_cast<uint8_t>(c))) == c,
              "ue4m3 encode roundtrip");

    // E4M3FN
    check(codec::e4m3_to_f32(0x00) == 0.0f, "e4m3 zero");
    check(codec::e4m3_to_f32(0x01) == std::ldexp(1.0f, -9), "e4m3 smallest subnormal");
    check(codec::e4m3_to_f32(0x08) == std::ldexp(1.0f, -6), "e4m3 e=1");
    check(codec::e4m3_to_f32(0x38) == 1.0f, "e4m3 1.0");
    check(codec::e4m3_to_f32(0xb8) == -1.0f, "e4m3 -1.0");
    check(codec::e4m3_to_f32(0x7e) == 448.0f, "e4m3 max 448");
    check(codec::e4m3_to_f32(0xfe) == -448.0f, "e4m3 -448");
    check(codec::e4m3_to_f32(0x7f) == 0.0f && codec::e4m3_to_f32(0xff) == 0.0f, "e4m3 NaN -> 0");
    for (int c : {0, 1, 8, 56, 57, 126, 128, 184, 254}) {
        const float v = codec::e4m3_to_f32(static_cast<uint8_t>(c));
        check(codec::f32_to_e4m3_rn(v) == static_cast<uint8_t>(c), "e4m3 encode roundtrip");
    }
    for (int c = 0; c < 256; ++c) {
        if (c == 0x7f || c == 0xff) continue;
        const float v = codec::e4m3_to_f32(static_cast<uint8_t>(c));
        check(codec::f32_to_e4m3_rn(v) == static_cast<uint8_t>(c), "e4m3 encode roundtrip all finite");
    }
    check(codec::f32_to_e4m3_rn(1000.0f) == 0x7e, "e4m3 saturate positive");
    check(codec::f32_to_e4m3_rn(-1000.0f) == 0xfe, "e4m3 saturate negative");

    // UE8M0
    check(codec::ue8m0_to_f32(0) == std::ldexp(1.0f, -127), "ue8m0 x=0 -> 2^-127");
    check(codec::ue8m0_to_f32(1) == std::ldexp(1.0f, -126), "ue8m0 x=1");
    check(codec::ue8m0_to_f32(127) == 1.0f, "ue8m0 127 -> 1");
    check(codec::ue8m0_to_f32(128) == 2.0f, "ue8m0 128 -> 2");
    check(codec::ue8m0_to_f32(254) == std::ldexp(1.0f, 127), "ue8m0 254 -> 2^127");
    check(codec::ue8m0_to_f32(255) == 0.0f, "ue8m0 NaN -> 0");
    check(codec::f32_to_ue8m0_ceil(1.0f) == 127, "ue8m0 ceil 1.0");
    check(codec::f32_to_ue8m0_ceil(1.1f) == 128, "ue8m0 ceil 1.1");
    check(codec::f32_to_ue8m0_ceil(448.0f) == 136, "ue8m0 ceil 448");
    check(codec::f32_to_ue8m0_ceil(0.0f) == 0, "ue8m0 ceil 0");
    check(codec::f32_to_ue8m0_ceil(-1.0f) == 0, "ue8m0 ceil negative");

    // NVFP4 reference block quantizer: values on the E2M1 grid with sub-block scale exactly 1.0 (UE4M3 0x38)
    {
        float x[64];
        uint8_t pattern[16];
        for (int j = 0; j < 16; ++j) pattern[j] = static_cast<uint8_t>((j * 5 + 1) & 15);
        pattern[0] = 7;  // +6 -> amax = 6 -> UE4M3 scale 1.0
        for (int s = 0; s < 4; ++s)
            for (int j = 0; j < 16; ++j) x[16 * s + j] = codec::e2m1_to_f32(pattern[j]);
        uint8_t blk[36];
        codec::quantize_nvfp4_block_ref(x, blk);
        float y[64];
        check(codec::dequantize_block(QuantFormat::NVFP4, blk, y).ok(), "nvfp4 block decode");
        bool exact = true;
        for (int s = 0; s < 4; ++s) check(blk[s] == 0x38, "nvfp4 ref quantizer picks UE4M3 scale 1.0");
        for (int i = 0; i < 64; ++i) exact = exact && y[i] == x[i];
        check(exact, "nvfp4 ref quantizer roundtrips E2M1 grid exact");
    }
}

// -------------------------------------------------------------------------------------------------------------------

void test_block_parity() {
    constexpr int kN = 4;
    uint8_t block[512];
    float got[256], ref[256];

    struct Case {
        const char* name;
        QuantFormat fmt;
        int bytes;
        int elems;
        void (*upstream)(const uint8_t*, float*);
        int scale_off1, scale_val1;  // fp16 scale patch (off -1: none)
        int scale_off2, scale_val2;
    };
    const Case cases[] = {
        {"Q4_0", QuantFormat::Q4_0, 18, 32, &basalt::dequantize_q4_0, 0, 0x3800, -1, 0},
        {"Q5_0", QuantFormat::Q5_0, 22, 32, &basalt::dequantize_q5_0, 0, 0x3400, -1, 0},
        {"Q5_1", QuantFormat::Q5_1, 24, 32, &basalt::dequantize_q5_1, 0, 0x3800, 2, 0x3000},
        {"Q8_0", QuantFormat::Q8_0, 34, 32, &basalt::dequantize_q8_0, 0, 0x3800, -1, 0},
        {"Q2_0", QuantFormat::Q2_0, 18, 64, &basalt::dequantize_q2_0, 0, 0x3800, -1, 0},
        {"IQ4_NL", QuantFormat::IQ4_NL, 18, 32, &basalt::dequantize_iq4_nl, 0, 0x3800, -1, 0},
        {"Q3_K", QuantFormat::Q3_K, 110, 256, &basalt::dequantize_q3_K, 108, 0x3800, -1, 0},
        {"Q4_K", QuantFormat::Q4_K, 144, 256, &basalt::dequantize_q4_K, 0, 0x3800, 2, 0x3000},
        {"Q5_K", QuantFormat::Q5_K, 176, 256, &basalt::dequantize_q5_K, 0, 0x3800, 2, 0x3000},
        {"Q6_K", QuantFormat::Q6_K, 210, 256, &basalt::dequantize_q6_K, 208, 0x3800, -1, 0},
        {"IQ4_XS", QuantFormat::IQ4_XS, 136, 256, &basalt::dequantize_iq4_xs, 0, 0x3800, -1, 0},
        {"NVFP4", QuantFormat::NVFP4, 36, 64, &basalt::dequantize_nvfp4, -1, 0, -1, 0},
        {"MXFP4", QuantFormat::MXFP4, 17, 32, &basalt::dequantize_mxfp4, -1, 0, -1, 0},
        {"MXFP8", QuantFormat::MXFP8, 132, 128, &basalt::dequantize_mxfp8, -1, 0, -1, 0},
    };
    for (const Case& c : cases) {
        bool ok = true;
        for (int t = 0; t < kN && ok; ++t) {
            fill_random(block, static_cast<size_t>(c.bytes));
            if (c.scale_off1 >= 0) {
                block[c.scale_off1] = static_cast<uint8_t>(c.scale_val1 & 0xFF);
                block[c.scale_off1 + 1] = static_cast<uint8_t>(c.scale_val1 >> 8);
            }
            if (c.scale_off2 >= 0) {
                block[c.scale_off2] = static_cast<uint8_t>(c.scale_val2 & 0xFF);
                block[c.scale_off2 + 1] = static_cast<uint8_t>(c.scale_val2 >> 8);
            }
            Result r = codec::dequantize_block(c.fmt, block, got);
            if (!r.ok()) ok = false;
            c.upstream(block, ref);
            for (int i = 0; i < c.elems && ok; ++i) {
                if (std::isnan(ref[i])) ok = std::isnan(got[i]);
                else ok = got[i] == ref[i];
            }
        }
        check(ok, ("block parity vs upstream: " + std::string(c.name)).c_str());
    }

    // element block decoders paired with upstream dequantize_f32/f16/bf16
    {
        uint8_t raw[4];
        float out[4];
        raw[0] = 0x00;
        raw[1] = 0x00;
        raw[2] = 0x80;
        raw[3] = 0x3f;  // 1.0f
        check(codec::dequantize_block(QuantFormat::F32, raw, out).ok() && out[0] == 1.0f, "F32 element block");
        basalt::dequantize_f32(raw, ref, 1);
        check(out[0] == ref[0], "F32 parity");
        raw[0] = 0x00;
        raw[1] = 0x3c;  // fp16 1.0
        check(codec::dequantize_block(QuantFormat::F16, raw, out).ok() && out[0] == 1.0f, "F16 element block");
        basalt::dequantize_f16(raw, ref, 1);
        check(out[0] == ref[0], "F16 parity");
        raw[0] = 0x80;
        raw[1] = 0x3f;  // bf16 1.0
        check(codec::dequantize_block(QuantFormat::BF16, raw, out).ok() && out[0] == 1.0f, "BF16 element block");
        basalt::dequantize_bf16(raw, ref, 1);
        check(out[0] == ref[0], "BF16 parity");
        raw[0] = 0xff;  // int8 -1
        check(codec::dequantize_block(QuantFormat::I8, raw, out).ok() && out[0] == -1.0f, "I8 element block");
        raw[0] = 0xb8;  // e4m3 -1.0
        check(codec::dequantize_block(QuantFormat::F8_E4M3, raw, out).ok() && out[0] == -1.0f, "E4M3 element block");
        raw[0] = 0x38;  // e4m3 1.0
        check(codec::dequantize_block(QuantFormat::F8_E4M3, raw, out).ok() && out[0] == 1.0f, "E4M3 +1.0");
    }

    // Python-generated independent vectors (formats not in dequant.hpp)
    {
        float out[256];
        check(codec::dequantize_block(QuantFormat::Q4_1, pv::kQ4_1Block, out).ok(), "Q4_1 decode");
        bool ok = true;
        for (int i = 0; i < 32; ++i) ok = ok && out[i] == pv::kQ4_1Expected[i];
        check(ok, "Q4_1 matches Python reference vector");

        check(codec::dequantize_block(QuantFormat::Q8_1, pv::kQ8_1Block, out).ok(), "Q8_1 decode");
        ok = true;
        for (int i = 0; i < 32; ++i) ok = ok && out[i] == pv::kQ8_1Expected[i];
        check(ok, "Q8_1 matches Python reference vector");

        check(codec::dequantize_block(QuantFormat::Q2_K, pv::kQ2KBlock, out).ok(), "Q2_K decode");
        ok = true;
        for (int i = 0; i < 256; ++i) ok = ok && out[i] == pv::kQ2KExpected[i];
        check(ok, "Q2_K matches Python reference vector");

        check(codec::dequantize_block(QuantFormat::Q8_K, pv::kQ8KBlock, out).ok(), "Q8_K decode");
        ok = true;
        for (int i = 0; i < 256; ++i) ok = ok && out[i] == pv::kQ8KExpected[i];
        check(ok, "Q8_K matches Python reference vector");
    }

    // dequantize_block refuses formats without scalar decoder
    {
        float out[4];
        for (QuantFormat fmt : {QuantFormat::Unknown, QuantFormat::EXL3_2, QuantFormat::STQ_P1_N24,
                                QuantFormat::Q8P, QuantFormat::TQ1_0, QuantFormat::TQ2_0}) {
            Result r = codec::dequantize_block(fmt, block, out);
            check(r.status == Status::Refused, "dequantize_block refuses unsupported format");
        }
        check(codec::dequantize_block(QuantFormat::Q8_0, nullptr, out).status == Status::Error,
              "dequantize_block null block error");
    }
}

// -------------------------------------------------------------------------------------------------------------------

void test_weight_views() {
    // Q6_K matrix with row padding
    {
        constexpr int64_t rows = 2, cols = 256;
        uint8_t data[2 * (210 + 16)];
        std::memset(data, 0, sizeof(data));
        fill_random(data, 210);
        fill_random(data + 210 + 16, 210);
        for (int r = 0; r < 2; ++r) {
            uint8_t* b = data + r * (210 + 16);
            b[208] = 0x00;
            b[209] = 0x38;  // d = 1.0
        }
        WeightView v = make_view(QuantFormat::Q6_K, rows, cols, data);
        v.row_bytes = 210 + 16;
        v.bytes = static_cast<int64_t>(sizeof(data));
        int64_t rb = 0;
        check(codec::weight_row_bytes(v, rb).ok() && rb == 226, "row_bytes uses explicit stride");
        float got[2 * 256];
        check(codec::dequantize_weight_rows(v, got).ok(), "dequantize Q6_K padded matrix");
        bool ok = true;
        for (int r = 0; r < 2; ++r) {
            float ref[256];
            codec::dequantize_block(QuantFormat::Q6_K, data + r * 226, ref);
            for (int c = 0; c < 256; ++c) ok = ok && got[r * 256 + c] == ref[c];
        }
        check(ok, "Q6_K row stride respected");

        // row subset
        float row1[256];
        check(codec::dequantize_weight_rows(v, row1, 1, 1).ok(), "dequantize single row subset");
        ok = true;
        for (int c = 0; c < 256; ++c) ok = ok && row1[c] == got[256 + c];
        check(ok, "row subset matches full decode");

        // too-small row_bytes is an error
        v.row_bytes = 100;
        check(codec::dequantize_weight_rows(v, got).status == Status::Error, "small row_bytes error");
    }

    // I8 with fp32 row scales, BF16 row scales, and tensor_scale fallback
    {
        const int8_t codes[10] = {-127, 0, 1, 2, 3, -1, 127, -64, 32, 10};
        const float scales_f32[2] = {0.5f, 2.0f};
        WeightView v = make_view(QuantFormat::I8, 2, 5, codes);
        v.scales = scales_f32;
        float out[10];
        check(codec::dequantize_weight_rows(v, out).ok(), "dequantize I8 row scales");
        check(out[0] == -63.5f && out[1] == 0.0f && out[2] == 0.5f && out[5] == -2.0f && out[7] == -128.0f &&
                  out[9] == 20.0f,
              "I8 values with fp32 scales");

        const uint16_t scales_bf16[2] = {0x3f00, 0x4000};  // 0.5, 2.0
        v.scales = scales_bf16;
        v.flags = codec::kWeightFlagScaleBF16;
        check(codec::dequantize_weight_rows(v, out).ok(), "dequantize I8 bf16 scales");
        check(out[0] == -63.5f && out[7] == -128.0f, "I8 values with bf16 scales");

        v.scales = nullptr;
        v.flags = 0;
        const float ts = 0.25f;
        v.tensor_scale = &ts;
        check(codec::dequantize_weight_rows(v, out, 1, 1).ok(), "dequantize I8 tensor scale row 1");
        check(out[0] == -1 * 0.25f && out[1] == 127 * 0.25f && out[2] == -64 * 0.25f && out[4] == 10 * 0.25f,
              "I8 tensor scale values");
    }

    // F8_E4M3 with row scales / tensor scale
    {
        const uint8_t codes[8] = {0x38, 0xb8, 0x7e, 0x00, 0x38, 0x38, 0x38, 0x38};
        const float scales[2] = {0.5f, 2.0f};
        WeightView v = make_view(QuantFormat::F8_E4M3, 2, 4, codes);
        v.scales = scales;
        float out[8];
        check(codec::dequantize_weight_rows(v, out).ok(), "dequantize F8 row scales");
        check(out[0] == 0.5f && out[1] == -0.5f && out[2] == 224.0f && out[3] == 0.0f && out[4] == 2.0f &&
                  out[5] == 2.0f,
              "F8_E4M3 values with row scales");
        v.scales = nullptr;
        const uint16_t scales_bf16[2] = {0x3f00, 0x4000};
        v.scales = scales_bf16;
        v.flags = codec::kWeightFlagScaleBF16;
        check(codec::dequantize_weight_rows(v, out).ok() && out[0] == 0.5f && out[4] == 2.0f,
              "F8 bf16 row scales");
        v.scales = nullptr;
        v.flags = 0;
        const float ts = 0.25f;
        v.tensor_scale = &ts;
        check(codec::dequantize_weight_rows(v, out).ok() && out[0] == 0.25f && out[1] == -0.25f && out[2] == 112.0f,
              "F8 tensor scale");

        // Row scales take precedence over a global tensor scale when both are present.
        v.scales = scales;
        check(codec::dequantize_weight_rows(v, out).ok() && out[0] == 0.5f && out[1] == -0.5f && out[4] == 2.0f,
              "F8 row scales take precedence over tensor_scale");
        v.scales = nullptr;

        // F8 global tensor scale is preserved through load-time repack (F32 exact, Q8_0 approximate).
        {
            uint8_t f8_codes[32];
            for (int i = 0; i < 32; ++i) f8_codes[i] = 0x38;  // all 1.0 in E4M3
            WeightView gv = make_view(QuantFormat::F8_E4M3, 1, 32, f8_codes);
            gv.tensor_scale = &ts;
            void* allocated = nullptr;
            uint64_t bytes = 0;
            WeightPlan f32_plan;
            Result rr = codec::repack_to_host(gv, QuantFormat::F32, nullptr, 0, &allocated, &bytes, &f32_plan);
            check(rr.ok() && f32_plan.device_fmt == QuantFormat::F32 && allocated != nullptr &&
                      bytes == 32 * 4 && f32_plan.repacked == allocated,
                  "F8 global scale repack to F32 allocates");
            bool exact = true;
            const float* f32 = static_cast<const float*>(allocated);
            for (int i = 0; i < 32; ++i) exact = exact && f32[i] == 0.25f;
            check(exact, "F8 global tensor_scale applied by scalar repack to F32");
            codec::free_repacked(allocated);

            WeightPlan q8_plan;
            allocated = nullptr;
            bytes = 0;
            rr = codec::repack_to_host(gv, QuantFormat::Q8_0, nullptr, 0, &allocated, &bytes, &q8_plan);
            float qgot[32];
            WeightView qv = make_view(q8_plan.device_fmt, q8_plan.rows, q8_plan.cols, q8_plan.data);
            qv.row_bytes = q8_plan.row_bytes;
            check(rr.ok() && codec::dequantize_weight_rows(qv, qgot).ok(), "F8 global scale repack to Q8_0 decodes");
            bool ok = true;
            for (int i = 0; i < 32; ++i) ok = ok && std::fabs(qgot[i] - 0.25f) <= 2e-3f;
            check(ok, "F8 global tensor_scale preserved in Q8_0 repack");
            codec::free_repacked(allocated);
        }
    }

    // NVFP4 blocks with external tensor_scale
    {
        uint8_t blk[36];
        for (int s = 0; s < 4; ++s) blk[s] = 0x38;  // scale 1.0
        for (int j = 0; j < 32; ++j) blk[4 + j] = static_cast<uint8_t>((j * 17 + 5) & 0xFF);
        const float ts = 0.5f;
        WeightView v = make_view(QuantFormat::NVFP4, 1, 64, blk);
        v.tensor_scale = &ts;
        float got[64], blockvals[64];
        check(codec::dequantize_block(QuantFormat::NVFP4, blk, blockvals).ok(), "nvfp4 block decode");
        check(codec::dequantize_weight_rows(v, got).ok(), "nvfp4 weight decode");
        bool ok = true;
        for (int i = 0; i < 64; ++i) ok = ok && got[i] == blockvals[i] * 0.5f;
        check(ok, "nvfp4 tensor_scale applied");

        WeightView bad = make_view(QuantFormat::NVFP4, 1, 60, blk);
        check(codec::dequantize_weight_rows(bad, got).status == Status::Error,
              "NVFP4 cols not multiple of 64 error");
    }

    // NVFP4_PLANES layout (whole-matrix planes, tiled scales)
    {
        constexpr int64_t rows = pv::kNvfp4PlanesRows, cols = pv::kNvfp4PlanesCols;
        std::vector<uint8_t> planes(static_cast<size_t>(rows * cols / 64 * 36));
        uint8_t* codes = planes.data();
        uint8_t* scales = codes + rows * cols / 2;
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t b = 0; b < cols / 2; ++b)
                codes[r * (cols / 2) + b] = static_cast<uint8_t>((r * 13 + b * 7 + 5) & 0xFF);
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t g = 0; g < cols / 16; ++g) {
                const int64_t idx = ((r / 128) * (cols / 64) + g / 4) * 512 + (r % 32) * 16 +
                                    ((r % 128) / 32) * 4 + (g % 4);
                scales[idx] = static_cast<uint8_t>((r * 29 + g * 17 + 3) % 127);
            }
        }
        const float ts = pv::kNvfp4PlanesTensorScale;
        WeightView v = make_view(QuantFormat::NVFP4_PLANES, rows, cols, planes.data());
        v.tensor_scale = &ts;
        v.bytes = static_cast<int64_t>(planes.size());
        std::vector<float> out(static_cast<size_t>(rows * cols));
        check(codec::dequantize_weight_rows(v, out.data()).ok(), "dequantize NVFP4_PLANES matrix");
        bool ok = true;
        for (int s = 0; s < 9; ++s) {
            const int64_t r = pv::kNvfp4PlanesSampleRows[s], k = pv::kNvfp4PlanesSampleCols[s];
            ok = ok && out[static_cast<size_t>(r * cols + k)] == pv::kNvfp4PlanesExpected[s];
        }
        check(ok, "NVFP4_PLANES samples match Python reference vector");
        // wrong geometry refused
        WeightView bad = make_view(QuantFormat::NVFP4_PLANES, 64, 64, planes.data());
        check(codec::dequantize_weight_rows(bad, out.data()).status == Status::Error,
              "NVFP4_PLANES rows not multiple of 128 error");
        // subset row
        std::vector<float> one(static_cast<size_t>(cols));
        check(codec::dequantize_weight_rows(v, one.data(), 64, 1).ok() &&
                  one[0] == out[static_cast<size_t>(64 * cols)],
              "NVFP4_PLANES row subset");
    }

    // error cases: unsupported formats, null data, geometry, range
    {
        float out[64];
        for (QuantFormat fmt : {QuantFormat::EXL3_2, QuantFormat::STQ_P1_N24, QuantFormat::Q8P,
                                QuantFormat::TQ1_0, QuantFormat::TQ2_0, QuantFormat::Unknown}) {
            float sentinel = 1234.0f;
            out[0] = sentinel;
            WeightView v = make_view(fmt, 1, 64, out);
            Result r = codec::dequantize_weight_rows(v, out);
            check(r.status == Status::Refused && out[0] == sentinel, "unsupported format refused without writing");
        }
        WeightView nul = make_view(QuantFormat::Q8_0, 1, 32, nullptr);
        check(codec::dequantize_weight_rows(nul, out).status == Status::Error, "null weight data error");
        uint8_t buf[512];
        std::memset(buf, 0, sizeof(buf));
        WeightView geom = make_view(QuantFormat::Q4_K, 1, 200, buf);
        check(codec::dequantize_weight_rows(geom, out).status == Status::Error, "cols not block multiple error");
        WeightView rv = make_view(QuantFormat::Q8_0, 1, 32, buf);
        check(codec::dequantize_weight_rows(rv, out, 1, 1).status == Status::Error, "row_begin out of range");
        check(codec::dequantize_weight_rows(rv, out, 0, 2).status == Status::Error, "row_count out of range");
        rv.bytes = 10;
        check(codec::dequantize_weight_rows(rv, out).status == Status::Error, "bytes too small error");
        rv.bytes = 0;
        rv.row_bytes = 0;
        int64_t rb = 0;
        check(codec::weight_row_bytes(rv, rb).ok() && rb == 34, "Q8_0 derived row bytes");
    }
}

// -------------------------------------------------------------------------------------------------------------------

/// Independent expected truth table copied from src/backend/arch/{ampere,turing,volta,pascal}/codec_*.cpp
/// supports_format(). Used by the exhaustive alignment test: any profile.cpp drift from the backend codecs fails here.
SupportLevel expected_old_backend_support(int major, int minor, QuantFormat fmt, TensorRole role) {
    if (fmt == QuantFormat::Unknown) return SupportLevel::None;
    const bool is_float = fmt == QuantFormat::F32 || fmt == QuantFormat::F16 || fmt == QuantFormat::BF16;
    if (role == TensorRole::Vision) return SupportLevel::None;
    if (role == TensorRole::Norm) return is_float ? SupportLevel::Native : SupportLevel::None;
    if (is_float) return SupportLevel::Native;

    const bool ampere = major == 8 && (minor == 0 || minor == 6);
    const bool turing = major == 7 && minor == 5;
    const bool volta = major == 7 && (minor == 0 || minor == 2);
    const bool pascal = major == 6 && (minor == 0 || minor == 1);
    if (!(ampere || turing || volta || pascal)) return SupportLevel::None;

    // IQ1/IQ2/IQ3 are scalar-only: every old-card profile reports truthful load-time Repack (never Native/Decode).
    if (codec::scalar_repack_fallback_format(fmt)) return SupportLevel::Repack;

    // Pascal Repack tier is checked before the format list (NVFP4_PLANES is special-cased there too).
    if (pascal && (fmt == QuantFormat::NVFP4 || fmt == QuantFormat::NVFP4_PLANES || fmt == QuantFormat::MXFP8))
        return SupportLevel::Repack;
    if (volta && fmt == QuantFormat::NVFP4_PLANES) return SupportLevel::Repack;
    if ((ampere || turing) && fmt == QuantFormat::NVFP4_PLANES) return SupportLevel::None;

    bool supported = false;
    switch (fmt) {
        case QuantFormat::Q8_0:
        case QuantFormat::Q4_0:
        case QuantFormat::Q4_1:
        case QuantFormat::Q5_0:
        case QuantFormat::Q5_1:
        case QuantFormat::Q2_0:
        case QuantFormat::Q2_K:
        case QuantFormat::Q3_K:
        case QuantFormat::Q4_K:
        case QuantFormat::Q5_K:
        case QuantFormat::Q6_K:
        case QuantFormat::IQ4_NL:
        case QuantFormat::IQ4_XS:
        case QuantFormat::IQ2_XXS:
        case QuantFormat::IQ2_XS:
        case QuantFormat::IQ2_S:
        case QuantFormat::IQ3_XXS:
        case QuantFormat::IQ3_S:
        case QuantFormat::NVFP4:
        case QuantFormat::MXFP4:
        case QuantFormat::MXFP8:
        case QuantFormat::I8:
        case QuantFormat::F8_E4M3:
            supported = true;
            break;
        default:
            break;
    }
    if (!supported) return SupportLevel::None;
    if (fmt == QuantFormat::Q8_0 || fmt == QuantFormat::I8) {
        const bool dp4a = !(major == 6 && minor == 0);  // sm_60 has no dp4a; Volta/Turing/Ampere/sm_61 do
        return dp4a ? SupportLevel::Native : SupportLevel::Decode;
    }
    return SupportLevel::Decode;
}

void test_truthful_backend_alignment() {
    const int archs[][2] = {{6, 0}, {6, 1}, {7, 0}, {7, 2}, {7, 5}, {8, 0}, {8, 6}};
    const TensorRole roles[] = {TensorRole::Dense,    TensorRole::ExpertGateUp, TensorRole::ExpertDown,
                                TensorRole::Router,   TensorRole::Head,         TensorRole::Embedding,
                                TensorRole::Norm,     TensorRole::SideTable,    TensorRole::Vision};
    const KvFormat kvs[] = {KvFormat::F32,   KvFormat::F16,   KvFormat::INT8, KvFormat::FP8,
                            KvFormat::NVFP4, KvFormat::K8V4,  KvFormat::K8V5, KvFormat::Zha};

    int mismatches = 0;
    for (const auto& arch : archs) {
        const int major = arch[0], minor = arch[1];
        const codec::CodecProfile profile = codec::profile_from_caps(caps_for(major, minor));
        for (QuantFormat fmt : codec::all_formats()) {
            for (TensorRole role : roles) {
                const SupportLevel expected = expected_old_backend_support(major, minor, fmt, role);
                const SupportLevel got = codec::support_level(profile, fmt, role);
                if (got != expected) {
                    ++mismatches;
                    if (mismatches <= 16) {
                        std::printf("  MISMATCH sm%d%d %s/%d: profile=%s backend=%s\n", major, minor,
                                    quant_format_name(fmt), static_cast<int>(role), support_level_name(got),
                                    support_level_name(expected));
                    }
                }
                // Separate decode/repack capability invariants (C7 extension).
                const codec::FormCapabilities caps = codec::form_capabilities(profile, fmt, role);
                const bool exp_decode = got == SupportLevel::Native || got == SupportLevel::Decode;
                const bool exp_repack =
                    role != TensorRole::Norm && role != TensorRole::Vision &&
                    codec::scalar_weight_decoder_available(fmt) &&
                    (got != SupportLevel::None || codec::scalar_repack_fallback_format(fmt));
                if (caps.level != got || caps.native != (got == SupportLevel::Native) ||
                    caps.decode != exp_decode || caps.repack != exp_repack ||
                    (caps.repack ? caps.repack_target != QuantFormat::Q8_0 : caps.repack_target != QuantFormat::Unknown)) {
                    ++mismatches;
                    if (mismatches <= 16) {
                        std::printf("  CAP MISMATCH sm%d%d %s/%d level=%s decode=%d repack=%d target=%s\n", major,
                                    minor, quant_format_name(fmt), static_cast<int>(role), support_level_name(got),
                                    exp_decode ? 1 : 0, exp_repack ? 1 : 0,
                                    quant_format_name(caps.repack_target));
                    }
                }
            }
        }
        for (KvFormat kv : kvs) {
            const bool expected = kv == KvFormat::F32 || kv == KvFormat::F16 || kv == KvFormat::INT8;
            if (codec::supports_kv(profile, kv) != expected) {
                ++mismatches;
                if (mismatches <= 16)
                    std::printf("  KV MISMATCH sm%d%d %s\n", major, minor, kv_format_name(kv));
            }
        }
        // can_repack_to target/role checks
        if (!codec::can_repack_to(profile, QuantFormat::Q4_K, TensorRole::Dense, QuantFormat::Q8_0) ||
            !codec::can_repack_to(profile, QuantFormat::Q4_K, TensorRole::Dense, QuantFormat::F16) ||
            !codec::can_repack_to(profile, QuantFormat::Q4_K, TensorRole::Dense, QuantFormat::BF16) ||
            !codec::can_repack_to(profile, QuantFormat::Q4_K, TensorRole::Dense, QuantFormat::F32)) {
            ++mismatches;
            check(false, "can_repack_to accepts Q8_0/F16/BF16/F32 targets for Q4_K");
        }
        check(!codec::can_repack_to(profile, QuantFormat::Q4_K, TensorRole::Dense, QuantFormat::Q4_K) &&
                  !codec::can_repack_to(profile, QuantFormat::Q4_K, TensorRole::Norm, QuantFormat::Q8_0) &&
                  !codec::can_repack_to(profile, QuantFormat::Q4_K, TensorRole::Vision, QuantFormat::Q8_0) &&
                  !codec::can_repack_to(profile, QuantFormat::STQ_P1_N24, TensorRole::Dense, QuantFormat::Q8_0) &&
                  !codec::can_repack_to(profile, QuantFormat::EXL3_2, TensorRole::Dense, QuantFormat::Q8_0),
              "can_repack_to refuses bad target/role/undecodable formats");
        for (QuantFormat iq : {QuantFormat::IQ1_S, QuantFormat::IQ1_M, QuantFormat::IQ2_XXS, QuantFormat::IQ2_XS,
                               QuantFormat::IQ2_S, QuantFormat::IQ3_XXS, QuantFormat::IQ3_S}) {
            if (!codec::can_repack_to(profile, iq, TensorRole::Dense, QuantFormat::Q8_0) ||
                !codec::can_repack_to(profile, iq, TensorRole::ExpertGateUp, QuantFormat::F16) ||
                codec::can_repack_to(profile, iq, TensorRole::Norm, QuantFormat::Q8_0) ||
                codec::can_repack_to(profile, iq, TensorRole::Vision, QuantFormat::Q8_0)) {
                ++mismatches;
                if (mismatches <= 16)
                    std::printf("  IQ REPACK CAP MISMATCH sm%d%d %s\n", major, minor, quant_format_name(iq));
            }
        }
    }
    check(mismatches == 0, "exhaustive T3 policy/capabilities match T4/T6/T7 truthful backend codecs");

    // Literal spot checks for the exact T4/T6/T7 facts reported (also guard against accidental table edits).
    {
        codec::CodecProfile p86 = codec::profile_from_caps(caps_for(8, 6));
        check(codec::support_level(p86, QuantFormat::Q4_K, TensorRole::Dense) == SupportLevel::Decode &&
                  codec::support_level(p86, QuantFormat::NVFP4, TensorRole::ExpertGateUp) == SupportLevel::Decode &&
                  codec::support_level(p86, QuantFormat::NVFP4_PLANES, TensorRole::Dense) == SupportLevel::None &&
                  codec::support_level(p86, QuantFormat::Q8_0, TensorRole::Dense) == SupportLevel::Native &&
                  codec::support_level(p86, QuantFormat::I8, TensorRole::Dense) == SupportLevel::Native &&
                  codec::support_level(p86, QuantFormat::F32, TensorRole::Vision) == SupportLevel::None,
              "Ampere matches T4b canonical codec");
        codec::CodecProfile p75 = codec::profile_from_caps(caps_for(7, 5));
        check(codec::support_level(p75, QuantFormat::Q4_K, TensorRole::Dense) == SupportLevel::Decode &&
                  codec::support_level(p75, QuantFormat::NVFP4_PLANES, TensorRole::Dense) == SupportLevel::None &&
                  codec::support_level(p75, QuantFormat::F32, TensorRole::Vision) == SupportLevel::None &&
                  codec::support_level(p75, QuantFormat::Q8_0, TensorRole::Dense) == SupportLevel::Native &&
                  codec::support_level(p75, QuantFormat::I8, TensorRole::Dense) == SupportLevel::Native &&
                  codec::support_level(p75, QuantFormat::NVFP4, TensorRole::ExpertGateUp) == SupportLevel::Decode,
              "Turing matches T6 truthful codec");
        codec::CodecProfile p70 = codec::profile_from_caps(caps_for(7, 0));
        check(codec::support_level(p70, QuantFormat::Q4_K, TensorRole::Dense) == SupportLevel::Decode &&
                  codec::support_level(p70, QuantFormat::NVFP4_PLANES, TensorRole::Dense) == SupportLevel::Repack &&
                  codec::support_level(p70, QuantFormat::NVFP4, TensorRole::ExpertGateUp) == SupportLevel::Decode &&
                  codec::support_level(p70, QuantFormat::MXFP8, TensorRole::ExpertGateUp) == SupportLevel::Decode &&
                  codec::support_level(p70, QuantFormat::Q8_0, TensorRole::Dense) == SupportLevel::Native &&
                  codec::support_level(p70, QuantFormat::I8, TensorRole::Dense) == SupportLevel::Native &&
                  codec::support_level(p70, QuantFormat::Q4_K, TensorRole::Vision) == SupportLevel::None,
              "Volta matches T7 truthful codec");
        codec::CodecProfile p61 = codec::profile_from_caps(caps_for(6, 1));
        check(codec::support_level(p61, QuantFormat::Q4_K, TensorRole::Dense) == SupportLevel::Decode &&
                  codec::support_level(p61, QuantFormat::IQ4_XS, TensorRole::ExpertGateUp) == SupportLevel::Decode &&
                  codec::support_level(p61, QuantFormat::NVFP4, TensorRole::ExpertGateUp) == SupportLevel::Repack &&
                  codec::support_level(p61, QuantFormat::MXFP8, TensorRole::ExpertGateUp) == SupportLevel::Repack &&
                  codec::support_level(p61, QuantFormat::NVFP4_PLANES, TensorRole::Dense) == SupportLevel::Repack &&
                  codec::support_level(p61, QuantFormat::Q8_0, TensorRole::Dense) == SupportLevel::Native &&
                  codec::support_level(p61, QuantFormat::I8, TensorRole::Dense) == SupportLevel::Native &&
                  codec::support_level(p61, QuantFormat::F32, TensorRole::Vision) == SupportLevel::None,
              "Pascal sm61 matches T7 truthful codec");
        codec::CodecProfile p60 = codec::profile_from_caps(caps_for(6, 0));
        check(codec::support_level(p60, QuantFormat::Q8_0, TensorRole::Dense) == SupportLevel::Decode &&
                  codec::support_level(p60, QuantFormat::I8, TensorRole::Dense) == SupportLevel::Decode &&
                  codec::support_level(p60, QuantFormat::NVFP4, TensorRole::ExpertGateUp) == SupportLevel::Repack &&
                  codec::support_level(p60, QuantFormat::NVFP4_PLANES, TensorRole::Dense) == SupportLevel::Repack,
              "Pascal sm60 matches T7 truthful codec");
    }
}

// -------------------------------------------------------------------------------------------------------------------

void test_iq_codecs() {
    struct IqCase {
        const char* name;
        QuantFormat fmt;
        int bytes;
        int elems;
        const uint8_t* block;
        const uint32_t* bits;
    };
    const IqCase cases[] = {
        {"IQ1_S", QuantFormat::IQ1_S, 50, 256, iqv::kIQ1SBlock, iqv::kIQ1SExpectedBits},
        {"IQ1_M", QuantFormat::IQ1_M, 56, 256, iqv::kIQ1MBlock, iqv::kIQ1MExpectedBits},
        {"IQ2_XXS", QuantFormat::IQ2_XXS, 66, 256, iqv::kIQ2XXSBlock, iqv::kIQ2XXSExpectedBits},
        {"IQ2_XS", QuantFormat::IQ2_XS, 74, 256, iqv::kIQ2XSBlock, iqv::kIQ2XSExpectedBits},
        {"IQ2_S", QuantFormat::IQ2_S, 82, 256, iqv::kIQ2SBlock, iqv::kIQ2SExpectedBits},
        {"IQ3_XXS", QuantFormat::IQ3_XXS, 98, 256, iqv::kIQ3XXSBlock, iqv::kIQ3XXSExpectedBits},
        {"IQ3_S", QuantFormat::IQ3_S, 110, 256, iqv::kIQ3SBlock, iqv::kIQ3SExpectedBits},
    };

    auto bits_match = [](const float* got, const uint32_t* want, int n) -> bool {
        for (int i = 0; i < n; ++i) {
            uint32_t b = 0;
            std::memcpy(&b, &got[i], 4);
            if (b != want[i]) return false;
        }
        return true;
    };

    DeviceFixture fx;
    check(open_fixture(fx, "fake-ampere", 8, 6).ok(), "open fixture for IQ codec tests");
    if (fx.device == nullptr) return;

    // ---- exact scalar decoders against upstream ggml reference vectors ----
    for (const IqCase& c : cases) {
        int elems = 0, bytes = 0;
        check(quant_block_geometry(c.fmt, elems, bytes) && elems == c.elems && bytes == c.bytes,
              "IQ block geometry matches ggml layout");
        check(codec::scalar_decoder_available(c.fmt) && codec::scalar_weight_decoder_available(c.fmt) &&
                  codec::scalar_repack_fallback_format(c.fmt) ==
                      (c.fmt == QuantFormat::IQ1_S || c.fmt == QuantFormat::IQ1_M),
              "IQ format capability flags");

        float got[256] = {};
        Result r = codec::dequantize_block(c.fmt, c.block, got);
        bool exact = r.ok() && bits_match(got, c.bits, c.elems);
        if (!exact) {
            for (int i = 0; i < c.elems; ++i) {
                uint32_t b = 0;
                std::memcpy(&b, &got[i], 4);
                if (b != c.bits[i]) {
                    std::printf("  IQ MISMATCH %s i=%d got=0x%08x want=0x%08x\n", c.name, i, b, c.bits[i]);
                    break;
                }
            }
        }
        check(exact, "IQ block matches upstream ggml reference vector bits");
        bool nonzero = false;
        for (int i = 0; i < c.elems; ++i) nonzero = nonzero || got[i] != 0.0f;
        check(nonzero, "IQ block decodes non-zero values");

        // dequantize_weight_rows on a 2-row matrix (2 blocks) must match the same vectors row by row.
        std::vector<uint8_t> mat(static_cast<size_t>(2 * c.bytes));
        std::memcpy(mat.data(), c.block, static_cast<size_t>(c.bytes));
        std::memcpy(mat.data() + c.bytes, c.block, static_cast<size_t>(c.bytes));
        WeightView mv = make_view(c.fmt, 2, 256, mat.data());
        float got_rows[512] = {};
        check(codec::dequantize_weight_rows(mv, got_rows).ok() && bits_match(got_rows, c.bits, 256) &&
                  bits_match(got_rows + 256, c.bits, 256),
              "IQ dequantize_weight_rows matrix parity");

        // CodecOps::dequantize_rows callback path (self-contained block format).
        float cb_out[256] = {};
        DequantizeArgs da;
        da.src = c.block;
        da.src_fmt = c.fmt;
        da.out = cb_out;
        da.rows = 1;
        da.cols = 256;
        check(fx.device->ops().codec.dequantize_rows(*fx.device, da).ok() &&
                  bits_match(cb_out, c.bits, c.elems),
              "IQ CodecOps::dequantize_rows matches reference");
    }

    // ---- truthful policy: SupportLevel is load-time Repack (device backends never decode IQ1/IQ2/IQ3 fields
    // themselves), and the C7 FormCapabilities/repack extension exposes the same Repack to Q8_0 on every profile ----
    const int archs[][2] = {{6, 0}, {6, 1}, {7, 0}, {7, 2}, {7, 5}, {8, 0}, {8, 6}};
    for (const auto& arch : archs) {
        const codec::CodecProfile profile = codec::profile_from_caps(caps_for(arch[0], arch[1]));
        for (const IqCase& c : cases) {
            const bool repack_only = c.fmt == QuantFormat::IQ1_S || c.fmt == QuantFormat::IQ1_M;
            const SupportLevel want = repack_only ? SupportLevel::Repack : SupportLevel::Decode;
            for (TensorRole role : {TensorRole::Dense, TensorRole::ExpertGateUp, TensorRole::ExpertDown,
                                    TensorRole::Router, TensorRole::Head, TensorRole::Embedding,
                                    TensorRole::SideTable}) {
                check(codec::support_level(profile, c.fmt, role) == want,
                      repack_only ? "IQ1 SupportLevel truthfully Repack (load-time scalar fallback)"
                                  : "IQ2/IQ3 SupportLevel truthfully Decode (scalar device decoder)");
                const codec::FormCapabilities fc = codec::form_capabilities(profile, c.fmt, role);
                check(fc.level == want && !fc.native && fc.decode == !repack_only && fc.repack &&
                          fc.repack_target == QuantFormat::Q8_0,
                      "IQ FormCapabilities truthful level + repack Q8_0");
                check(codec::can_repack_to(profile, c.fmt, role, QuantFormat::Q8_0) &&
                          codec::can_repack_to(profile, c.fmt, role, QuantFormat::F16) &&
                          codec::can_repack_to(profile, c.fmt, role, QuantFormat::BF16) &&
                          codec::can_repack_to(profile, c.fmt, role, QuantFormat::F32) &&
                          !codec::can_repack_to(profile, c.fmt, role, QuantFormat::Q4_K),
                      "IQ can_repack_to accepts Q8_0/F16/BF16/F32 and rejects other targets");
            }
            for (TensorRole role : {TensorRole::Norm, TensorRole::Vision}) {
                check(codec::support_level(profile, c.fmt, role) == SupportLevel::None,
                      "IQ Norm/Vision None");
                check(!codec::can_repack_to(profile, c.fmt, role, QuantFormat::Q8_0) &&
                          !codec::form_capabilities(profile, c.fmt, role).repack,
                      "IQ Norm/Vision not repackable");
            }
        }
    }

    // ---- IQ -> Q8_0/F16/F32 repack resolution through FormRequestEx on the common codec ----
    for (size_t ci = 0; ci < 2; ++ci) {
        const IqCase& c = cases[ci];   // IQ1_S/IQ1_M: Repack-only load path
        WeightView src = make_view(c.fmt, 1, 256, c.block);
        float ref[256];
        check(codec::dequantize_weight_rows(src, ref).ok(), "IQ source decode for repack");
        float max_abs = 0.0f;
        for (int i = 0; i < c.elems; ++i) max_abs = std::fmax(max_abs, std::fabs(ref[i]));

        // T0 single-level resolver refuses by default (allow_repack=false) and resolves Repack when allowed.
        FormRequest req;
        req.source = src;
        req.role = TensorRole::ExpertGateUp;
        FormChoice t0;
        Result rt0 = resolve_weight(*fx.device, req, t0);
        check(rt0.status == Status::Refused && t0.action == FormAction::Refuse &&
                  contains(t0.reason, "repack") && contains(t0.reason, "allow_repack=false"),
              "T0 resolve_weight refuses IQ without allow_repack");
        req.policy.allow_repack = true;
        rt0 = resolve_weight(*fx.device, req, t0);
        check(rt0.ok() && t0.action == FormAction::Repack && t0.plan.device_fmt == QuantFormat::Q8_0 &&
                  t0.plan.repacked != nullptr && t0.plan.row_bytes == 272 &&
                  t0.plan.backend_tag == codec::kWeightTagRepack && (t0.plan.flags & codec::kWeightFlagRepacked),
              "T0 resolve_weight repacks IQ to Q8_0 with allow_repack");
        release_weight(*fx.device, t0.plan);
        check(t0.plan.repacked == nullptr && t0.plan.data == nullptr, "T0 IQ repack plan released");

        // FormRequestEx repacks to the profile default target Q8_0.
        codec::FormRequestEx ex;
        ex.request = req;
        FormChoice choice;
        Result r = codec::resolve_weight_ex(*fx.device, ex, choice);
        check(r.ok() && choice.action == FormAction::Repack && choice.plan.device_fmt == QuantFormat::Q8_0 &&
                  choice.plan.repacked != nullptr && choice.plan.row_bytes == 272 &&
                  choice.plan.repacked_bytes == 272 && choice.plan.backend_tag == codec::kWeightTagRepack &&
                  (choice.plan.flags & codec::kWeightFlagRepacked),
              "IQ FormRequestEx repacks to Q8_0 load-time plan");
        float got[256];
        WeightView rv = make_view(choice.plan.device_fmt, choice.plan.rows, choice.plan.cols, choice.plan.data);
        rv.row_bytes = choice.plan.row_bytes;
        check(codec::dequantize_weight_rows(rv, got).ok(), "IQ repacked Q8_0 decodes");
        bool ok = true;
        for (int i = 0; i < c.elems; ++i) ok = ok && std::fabs(got[i] - ref[i]) <= 0.02f * max_abs + 2e-3f;
        check(ok, "IQ->Q8_0 repacked values within Q8_0 quantization error");
        codec::release_weight_ex(*fx.device, choice.plan);
        check(choice.plan.repacked == nullptr && choice.plan.data == nullptr, "IQ repack plan released");

        // allow_repack=false refuses with capability/policy detail.
        codec::FormRequestEx off = ex;
        off.request.policy.allow_repack = false;
        off.request.policy.allow_decode = false;
        r = codec::resolve_weight_ex(*fx.device, off, choice);
        check(r.status == Status::Refused && choice.action == FormAction::Refuse &&
                  contains(choice.reason, "repack=true") && contains(choice.reason, "allow_repack=false"),
              "IQ repack refusal reports repack capability/policy");
    }

    // Explicit F16 / F32 target overrides on one IQ format, and direct repack_to_host / repack_weight paths.
    {
        const IqCase& c = cases[6];  // IQ3_S
        WeightView src = make_view(c.fmt, 1, 256, c.block);
        float ref[256];
        check(codec::dequantize_weight_rows(src, ref).ok(), "IQ3_S source decode");
        float max_abs = 0.0f;
        for (int i = 0; i < c.elems; ++i) max_abs = std::fmax(max_abs, std::fabs(ref[i]));

        codec::FormRequestEx ex;
        ex.request.source = src;
        ex.request.role = TensorRole::ExpertGateUp;
        ex.request.policy.allow_decode = false;   // IQ3_S is Decode by default; force the explicit Repack target
        ex.request.policy.allow_repack = true;
        ex.repack_target = QuantFormat::F16;
        FormChoice choice;
        Result r = codec::resolve_weight_ex(*fx.device, ex, choice);
        check(r.ok() && choice.action == FormAction::Repack && choice.plan.device_fmt == QuantFormat::F16 &&
                  choice.plan.repacked != nullptr && choice.plan.row_bytes == 512,
              "IQ3_S explicit F16 repack target");
        float got[256];
        WeightView rv = make_view(choice.plan.device_fmt, choice.plan.rows, choice.plan.cols, choice.plan.data);
        rv.row_bytes = choice.plan.row_bytes;
        check(codec::dequantize_weight_rows(rv, got).ok(), "IQ3_S F16 plan decodes");
        bool ok = true;
        for (int i = 0; i < c.elems; ++i) ok = ok && std::fabs(got[i] - ref[i]) <= 0.01f * max_abs + 2e-3f;
        check(ok, "IQ3_S F16 repack values near source");
        codec::release_weight_ex(*fx.device, choice.plan);

        ex.repack_target = QuantFormat::F32;
        r = codec::resolve_weight_ex(*fx.device, ex, choice);
        check(r.ok() && choice.action == FormAction::Repack && choice.plan.device_fmt == QuantFormat::F32 &&
                  choice.plan.row_bytes == 1024,
              "IQ3_S explicit F32 repack target");
        WeightView rv32 = make_view(choice.plan.device_fmt, choice.plan.rows, choice.plan.cols, choice.plan.data);
        rv32.row_bytes = choice.plan.row_bytes;
        check(codec::dequantize_weight_rows(rv32, got).ok(), "IQ3_S F32 plan decodes");
        ok = true;
        for (int i = 0; i < c.elems; ++i) ok = ok && got[i] == ref[i];
        check(ok, "IQ3_S F32 repack exact");
        codec::release_weight_ex(*fx.device, choice.plan);

        // repack_weight callback with preallocated Q8_0 destination (CodecOps direct path).
        uint8_t dst[272] = {};
        RepackArgs ra;
        ra.source = src;
        ra.dst_fmt = QuantFormat::Q8_0;
        ra.dst = dst;
        ra.dst_bytes = sizeof(dst);
        WeightPlan plan;
        ra.out = &plan;
        r = fx.device->ops().codec.repack_weight(*fx.device, ra);
        WeightView dv = make_view(plan.device_fmt, plan.rows, plan.cols, plan.data);
        dv.row_bytes = plan.row_bytes;
        check(r.ok() && plan.device_fmt == QuantFormat::Q8_0 && plan.repacked == nullptr &&
                  codec::dequantize_weight_rows(dv, got).ok(),
              "IQ3_S repack_weight callback into caller Q8_0 buffer");
        ok = true;
        for (int i = 0; i < c.elems; ++i) ok = ok && std::fabs(got[i] - ref[i]) <= 0.02f * max_abs + 2e-3f;
        check(ok, "IQ3_S repack_weight callback values within Q8_0 error");
    }
}

// -------------------------------------------------------------------------------------------------------------------

void test_form_resolution() {
    constexpr int64_t rows = 2, cols = 64;
    uint8_t q8_data[2 * 68];
    std::memset(q8_data, 0, sizeof(q8_data));
    fill_random(q8_data, sizeof(q8_data));
    uint8_t f8_data[rows * 8];
    std::memset(f8_data, 0x38, sizeof(f8_data));
    uint8_t nvfp4_data[36];
    for (int s = 0; s < 4; ++s) nvfp4_data[s] = 0x38;
    for (int j = 0; j < 32; ++j) nvfp4_data[4 + j] = static_cast<uint8_t>((j * 37 + 11) & 0xFF);
    const float nv_ts = 0.5f;

    // ---- Ampere: native / decode / alternative / refusals ----
    {
        DeviceFixture fx;
        check(open_fixture(fx, "fake-ampere", 8, 6).ok(), "open ampere fixture");
        check(device_support_level(*fx.device, QuantFormat::NVFP4, TensorRole::ExpertGateUp) == SupportLevel::Decode,
              "device_support_level routes common codec (NVFP4 software decode)");
        check(device_supports_kv(*fx.device, KvFormat::INT8) && !device_supports_kv(*fx.device, KvFormat::NVFP4),
              "device_supports_kv routes common codec");
        check(!fx.device->ops().codec.info.capturable && fx.device->ops().codec.info.available &&
                  fx.device->ops().codec.info.deterministic,
              "common codec OpInfo metadata");

        // native Q8_0 dense
        {
            FormRequest req;
            req.source = make_view(QuantFormat::Q8_0, rows, cols, q8_data);
            req.role = TensorRole::Dense;
            FormChoice c;
            Result r = resolve_weight(*fx.device, req, c);
            check(r.ok() && c.action == FormAction::Native, "ampere Q8_0 dense resolves Native");
            check(c.plan.device_fmt == QuantFormat::Q8_0 && c.plan.row_bytes == 68 && c.plan.rows == rows &&
                      c.plan.cols == cols && c.plan.backend_tag == codec::kWeightTagNative,
                  "ampere Q8_0 plan fields");
        }
        // software-decoded NVFP4 expert (no FP4 tensor cores on sm80/sm86)
        {
            FormRequest req;
            req.source = make_view(QuantFormat::NVFP4, 1, 64, nvfp4_data);
            req.source.tensor_scale = &nv_ts;
            req.role = TensorRole::ExpertGateUp;
            FormChoice c;
            Result r = resolve_weight(*fx.device, req, c);
            check(r.ok() && c.action == FormAction::Decode && c.plan.row_bytes == 36 &&
                      c.plan.backend_tag == codec::kWeightTagDecode,
                  "ampere NVFP4 expert resolves Decode");
            req.policy.allow_decode = false;
            r = resolve_weight(*fx.device, req, c);
            check(r.status == Status::Refused && c.action == FormAction::Refuse,
                  "ampere NVFP4 expert decode disallowed refuses");
            req.policy.allow_decode = true;
        }
        // F8_E4M3 dense: software decode
        {
            FormRequest req;
            req.source = make_view(QuantFormat::F8_E4M3, rows, 8, f8_data);
            req.role = TensorRole::Dense;
            FormChoice c;
            Result r = resolve_weight(*fx.device, req, c);
            check(r.ok() && c.action == FormAction::Decode && c.plan.backend_tag == codec::kWeightTagDecode &&
                      c.plan.device_fmt == QuantFormat::F8_E4M3 && c.plan.row_bytes == 8,
                  "ampere F8_E4M3 resolves Decode");
            req.policy.allow_decode = false;
            r = resolve_weight(*fx.device, req, c);
            check(r.status == Status::Refused && c.action == FormAction::Refuse, "F8 decode disallowed refuses");
            check(contains(c.reason, "F8_E4M3") && contains(c.reason, "dense") && contains(c.reason, "allow_decode=false"),
                  "F8 refusal names format/role/policy");
        }
        // alternative native (source unsupported STQ, alt Q8_0)
        {
            FormRequest req;
            uint8_t dummy[8] = {};
            req.source = make_view(QuantFormat::STQ_P1_N24, rows, cols, dummy);
            WeightView alt = make_view(QuantFormat::Q8_0, rows, cols, q8_data);
            req.alternative = &alt;
            req.role = TensorRole::ExpertGateUp;
            FormChoice c;
            Result r = resolve_weight(*fx.device, req, c);
            check(r.ok() && c.action == FormAction::Alternative && c.plan.source_fmt == QuantFormat::Q8_0 &&
                      c.plan.data == q8_data && c.plan.backend_tag == codec::kWeightTagAlternative,
                  "alternative Native resolved");
            req.policy.allow_alternative = false;
            r = resolve_weight(*fx.device, req, c);
            check(r.status == Status::Refused && contains(c.reason, "STQ_P1_N24") && contains(c.reason, "expert-gate-up"),
                  "alternative disabled refuses primary format");
        }
        // STQ unsupported with no alternative
        {
            uint8_t dummy[8] = {};
            FormRequest req;
            req.source = make_view(QuantFormat::STQ_P1_N24, rows, cols, dummy);
            req.role = TensorRole::ExpertDown;
            FormChoice c;
            Result r = resolve_weight(*fx.device, req, c);
            check(r.status == Status::Refused && c.action == FormAction::Refuse && contains(c.reason, "STQ_P1_N24") &&
                      contains(c.reason, "expert-down"),
                  "STQ refused clearly");
        }
        // Norm: F32 native, Q8_0 refused
        {
            float norm[4] = {1, 1, 1, 1};
            FormRequest req;
            req.source = make_view(QuantFormat::F32, 1, 4, norm);
            req.role = TensorRole::Norm;
            FormChoice c;
            check(resolve_weight(*fx.device, req, c).ok() && c.action == FormAction::Native, "F32 norm native");
            req.source = make_view(QuantFormat::Q8_0, 1, 32, q8_data);
            Result r = resolve_weight(*fx.device, req, c);
            check(r.status == Status::Refused && contains(c.reason, "Q8_0") && contains(c.reason, "norm"),
                  "quantized norm refused");
        }
        // null data -> error
        {
            FormRequest req;
            req.source = make_view(QuantFormat::Q8_0, 1, 32, nullptr);
            FormChoice c;
            Result r = resolve_weight(*fx.device, req, c);
            check(r.status == Status::Error && c.action == FormAction::Refuse, "null weight data resolve error");
        }
        // repack_weight callback (device callable): Q8_0 -> F16 and preallocated F32; unsupported target refused
        {
            float ref[128];
            WeightView src = make_view(QuantFormat::Q8_0, rows, cols, q8_data);
            check(codec::dequantize_weight_rows(src, ref).ok(), "repack source decode");
            RepackArgs args;
            args.source = src;
            args.dst_fmt = QuantFormat::F16;
            WeightPlan plan;
            args.out = &plan;
            Result r = fx.device->ops().codec.repack_weight(*fx.device, args);
            check(r.ok() && plan.device_fmt == QuantFormat::F16 && plan.repacked != nullptr &&
                      plan.repacked_bytes == static_cast<uint64_t>(rows * cols * 2) &&
                      plan.backend_tag == codec::kWeightTagRepack && (plan.flags & codec::kWeightFlagRepacked),
                  "repack_weight allocates F16");
            float got[128];
            WeightView pv2 = make_view(plan.device_fmt, plan.rows, plan.cols, plan.data);
            pv2.row_bytes = plan.row_bytes;
            check(codec::dequantize_weight_rows(pv2, got).ok(), "repacked F16 decodes via view");
            bool ok = true;
            for (int i = 0; i < rows * cols; ++i) ok = ok && near(got[i], ref[i], 2e-3f);
            check(ok, "repacked F16 values near source");
            release_weight(*fx.device, plan);
            check(plan.repacked == nullptr && plan.repacked_bytes == 0, "release frees repacked plan");

            // preallocated F32 destination: no repacked ownership
            std::vector<uint8_t> dst(static_cast<size_t>(rows * cols * 4));
            RepackArgs a2;
            a2.source = src;
            a2.dst_fmt = QuantFormat::F32;
            a2.dst = dst.data();
            a2.dst_bytes = dst.size();
            WeightPlan p2;
            a2.out = &p2;
            r = fx.device->ops().codec.repack_weight(*fx.device, a2);
            check(r.ok() && p2.data == dst.data() && p2.repacked == nullptr && p2.device_fmt == QuantFormat::F32,
                  "repack_weight into caller dst");
            bool exact = true;
            const float* f32 = reinterpret_cast<const float*>(dst.data());
            for (int i = 0; i < rows * cols; ++i) exact = exact && f32[i] == ref[i];
            check(exact, "repacked F32 matches source decode exactly");

            // insufficient dst bytes
            RepackArgs a3 = a2;
            a3.dst_bytes = 8;
            check(fx.device->ops().codec.repack_weight(*fx.device, a3).status == Status::Error,
                  "repack_weight dst too small error");

            // unsupported dst format
            RepackArgs a4;
            a4.source = src;
            a4.dst_fmt = QuantFormat::Q4_K;
            WeightPlan p4;
            a4.out = &p4;
            check(fx.device->ops().codec.repack_weight(*fx.device, a4).status == Status::Refused,
                  "repack_weight unsupported target refused");
        }
        // stage support: codec available eagerly, not capturable
        {
            std::string err;
            check(check_stage_support(fx.device->ops(), StageId::Codec, CapturePolicy{RunMode::Eager, true}, err).ok(),
                  "codec stage check eager ok");
            check(check_stage_support(fx.device->ops(), StageId::Codec, CapturePolicy{RunMode::Captured, true}, err)
                          .status == Status::Refused,
                  "codec stage marked not capturable");
            check(has_stage(available_stages(fx.device->ops()), StageId::Codec) &&
                      !has_stage(capturable_stages(fx.device->ops()), StageId::Codec),
                  "available vs capturable stage masks");
        }
    }

    // ---- Turing: NVFP4 decode policy; decode disallowed refuses ----
    {
        DeviceFixture fx;
        check(open_fixture(fx, "fake-turing", 7, 5).ok(), "open turing fixture");
        FormRequest req;
        req.source = make_view(QuantFormat::NVFP4, 1, 64, nvfp4_data);
        req.role = TensorRole::ExpertGateUp;
        FormChoice c;
        Result r = resolve_weight(*fx.device, req, c);
        check(r.ok() && c.action == FormAction::Decode && c.plan.backend_tag == codec::kWeightTagDecode,
              "turing NVFP4 resolves Decode");
        req.policy.allow_decode = false;
        r = resolve_weight(*fx.device, req, c);
        check(r.status == Status::Refused && contains(c.reason, "source support decode") &&
                  contains(c.reason, "allow_decode=false"),
              "turing NVFP4 decode disabled refuses (decode level not repack)");
        req.policy.allow_decode = false;
        req.policy.allow_repack = true;
        r = resolve_weight(*fx.device, req, c);
        check(r.status == Status::Refused, "decode-level format is not auto-repacked by T0 resolver");

        // Turing also refuses NVFP4_PLANES (None): no whole-matrix plane decoder in codec_turing.cpp.
        std::vector<uint8_t> planes(static_cast<size_t>(128 * 64 / 64 * 36), 0);
        FormRequest rq;
        rq.source = make_view(QuantFormat::NVFP4_PLANES, 128, 64, planes.data());
        rq.role = TensorRole::Dense;
        rq.policy.allow_repack = true;
        FormChoice cc;
        Result rr = resolve_weight(*fx.device, rq, cc);
        check(rr.status == Status::Refused && contains(cc.reason, "NVFP4_PLANES") && contains(cc.reason, "turing"),
              "turing NVFP4_PLANES refused (None)");
        check(device_support_level(*fx.device, QuantFormat::Q4_K, TensorRole::Dense) == SupportLevel::Decode,
              "turing Q4_K software decode via device codec");
    }

    // ---- Volta: NVFP4_PLANES Repack tier (matches codec_volta.cpp) ----
    {
        DeviceFixture fx;
        check(open_fixture(fx, "fake-volta", 7, 0).ok(), "open volta fixture");
        check(device_support_level(*fx.device, QuantFormat::Q4_K, TensorRole::Dense) == SupportLevel::Decode,
              "volta Q4_K software decode via device codec");
        check(device_support_level(*fx.device, QuantFormat::NVFP4_PLANES, TensorRole::Dense) ==
                  SupportLevel::Repack,
              "volta NVFP4_PLANES Repack via device codec");
        constexpr int64_t prows = 128, pcols = 64;
        std::vector<uint8_t> planes(static_cast<size_t>(prows * pcols / 64 * 36), 0);
        uint8_t* scales = planes.data() + prows * pcols / 2;
        for (int64_t r = 0; r < prows; ++r)
            for (int64_t g = 0; g < pcols / 16; ++g) {
                const int64_t idx = ((r / 128) * (pcols / 64) + g / 4) * 512 + (r % 32) * 16 +
                                    ((r % 128) / 32) * 4 + (g % 4);
                scales[idx] = 0x38;
            }
        FormRequest req;
        req.source = make_view(QuantFormat::NVFP4_PLANES, prows, pcols, planes.data());
        req.role = TensorRole::Dense;
        FormChoice c;
        Result r = resolve_weight(*fx.device, req, c);
        check(r.status == Status::Refused && contains(c.reason, "NVFP4_PLANES") &&
                  contains(c.reason, "repack") && contains(c.reason, "allow_repack=false"),
              "volta NVFP4_PLANES default policy refuses");
        req.policy.allow_repack = true;
        r = resolve_weight(*fx.device, req, c);
        check(r.ok() && c.action == FormAction::Repack && c.plan.device_fmt == QuantFormat::Q8_0 &&
                  c.plan.repacked != nullptr &&
                  c.plan.repacked_bytes == static_cast<uint64_t>(prows * (pcols / 32) * 34),
              "volta NVFP4_PLANES allow_repack resolves Repack to Q8_0");
        release_weight(*fx.device, c.plan);
        check(c.plan.repacked == nullptr && c.plan.data == nullptr, "volta repack released");
    }

    // ---- C7 extension: separate decode/repack capabilities + explicit repack target ----
    {
        DeviceFixture fx;
        check(open_fixture(fx, "fake-ampere", 8, 6).ok(), "open ampere fixture for C7 extension");
        std::vector<uint8_t> q4k(144);
        fill_random(q4k.data(), q4k.size());
        q4k[0] = 0x00;
        q4k[1] = 0x38;  // d = 0.5
        q4k[2] = 0x00;
        q4k[3] = 0x30;  // dmin = 0.125
        WeightView q4k_view = make_view(QuantFormat::Q4_K, 1, 256, q4k.data());
        float ref[256];
        check(codec::dequantize_weight_rows(q4k_view, ref).ok(), "C7 Q4_K source decode");
        float max_abs = 0.0f;
        for (float v : ref) max_abs = std::fmax(max_abs, std::fabs(v));

        FormRequest req;
        req.source = q4k_view;
        req.role = TensorRole::ExpertGateUp;
        req.policy.allow_decode = false;
        req.policy.allow_repack = true;

        // T0 single-level resolver keeps its documented behavior: Decode-level format with allow_decode=false
        // refuses even when allow_repack=true (C7 gap).
        FormChoice t0_choice;
        Result t0 = resolve_weight(*fx.device, req, t0_choice);
        check(t0.status == Status::Refused && t0_choice.action == FormAction::Refuse &&
                  contains(t0_choice.reason, "allow_decode=false"),
              "T0 resolver still refuses Decode-level format with allow_decode=false (unchanged API)");

        // Extended resolver repacks the same source to the profile target (Q8_0).
        codec::FormRequestEx ex;
        ex.request = req;
        FormChoice c;
        Result r = codec::resolve_weight_ex(*fx.device, ex, c);
        check(r.ok() && c.action == FormAction::Repack && c.plan.device_fmt == QuantFormat::Q8_0 &&
                  c.plan.repacked != nullptr && c.plan.row_bytes == 272 &&
                  c.plan.backend_tag == codec::kWeightTagRepack && (c.plan.flags & codec::kWeightFlagRepacked),
              "C7 resolve_weight_ex repacks Decode-level Q4_K with allow_decode=false");
        float got[256];
        WeightView rv = make_view(c.plan.device_fmt, c.plan.rows, c.plan.cols, c.plan.data);
        rv.row_bytes = c.plan.row_bytes;
        check(codec::dequantize_weight_rows(rv, got).ok(), "C7 repacked Q8_0 decodes");
        bool ok = true;
        for (int i = 0; i < 256; ++i) ok = ok && std::fabs(got[i] - ref[i]) <= 0.01f * max_abs + 2e-3f;
        check(ok, "C7 repacked Q8_0 values near source");
        codec::release_weight_ex(*fx.device, c.plan);
        check(c.plan.repacked == nullptr && c.plan.device_fmt == QuantFormat::Q8_0, "C7 release_weight_ex frees host plan");

        // Explicit repack target override F16.
        ex.repack_target = QuantFormat::F16;
        r = codec::resolve_weight_ex(*fx.device, ex, c);
        check(r.ok() && c.action == FormAction::Repack && c.plan.device_fmt == QuantFormat::F16 &&
                  c.plan.repacked != nullptr && c.plan.row_bytes == 512 && c.plan.repacked_bytes == 512,
              "C7 resolve_weight_ex explicit F16 target");
        WeightView rvf = make_view(c.plan.device_fmt, c.plan.rows, c.plan.cols, c.plan.data);
        rvf.row_bytes = c.plan.row_bytes;
        check(codec::dequantize_weight_rows(rvf, got).ok(), "C7 repacked F16 decodes");
        ok = true;
        for (int i = 0; i < 256; ++i) ok = ok && std::fabs(got[i] - ref[i]) <= 0.01f * max_abs + 2e-3f;
        check(ok, "C7 F16 target values near source");
        codec::release_weight_ex(*fx.device, c.plan);

        // Explicit repack target override F32 is exact.
        ex.repack_target = QuantFormat::F32;
        r = codec::resolve_weight_ex(*fx.device, ex, c);
        check(r.ok() && c.action == FormAction::Repack && c.plan.device_fmt == QuantFormat::F32 &&
                  c.plan.repacked != nullptr && c.plan.row_bytes == 1024 && c.plan.repacked_bytes == 1024,
              "C7 resolve_weight_ex explicit F32 target");
        WeightView rv32 = make_view(c.plan.device_fmt, c.plan.rows, c.plan.cols, c.plan.data);
        rv32.row_bytes = c.plan.row_bytes;
        check(codec::dequantize_weight_rows(rv32, got).ok(), "C7 repacked F32 decodes");
        ok = true;
        for (int i = 0; i < 256; ++i) ok = ok && got[i] == ref[i];
        check(ok, "C7 F32 target exact");
        codec::release_weight_ex(*fx.device, c.plan);

        // Unsupported target refused with a clear message.
        ex.repack_target = QuantFormat::Q4_K;
        r = codec::resolve_weight_ex(*fx.device, ex, c);
        check(r.status == Status::Refused && c.action == FormAction::Refuse &&
                  contains(c.reason, "Q4_K") && contains(c.reason, "unsupported repack target"),
              "C7 unsupported repack target refused clearly");

        // Both fallbacks disabled -> refusal reports separate capabilities and policy.
        codec::FormRequestEx off;
        off.request.source = q4k_view;
        off.request.role = TensorRole::ExpertGateUp;
        off.request.policy.allow_decode = false;
        off.request.policy.allow_repack = false;
        r = codec::resolve_weight_ex(*fx.device, off, c);
        check(r.status == Status::Refused && c.action == FormAction::Refuse && contains(c.reason, "decode=true") &&
                  contains(c.reason, "repack=true") && contains(c.reason, "allow_decode=false") &&
                  contains(c.reason, "allow_repack=false"),
              "C7 refusal exposes separate decode/repack capability");

        // allow_decode=true still takes the unchanged T0 Decode path.
        codec::FormRequestEx dec = off;
        dec.request.policy.allow_decode = true;
        r = codec::resolve_weight_ex(*fx.device, dec, c);
        check(r.ok() && c.action == FormAction::Decode && c.plan.backend_tag == codec::kWeightTagDecode,
              "C7 resolve_weight_ex preserves Decode path");
        codec::release_weight_ex(*fx.device, c.plan);
        check(c.plan.backend_tag == codec::kWeightTagDecode, "release_weight_ex delegates non-repack plan to T0");

        // Norm/Vision never repackable; NVFP4_PLANES None on Ampere is not repackable either.
        req.role = TensorRole::Norm;
        check(!codec::can_repack_to(codec::profile_from_caps(fx.device->caps()), QuantFormat::Q4_K,
                                    TensorRole::Norm, QuantFormat::Q8_0),
              "C7 Norm not repackable");
        FormRequest nreq;
        nreq.source = q4k_view;
        nreq.role = TensorRole::Norm;
        nreq.policy.allow_repack = true;
        codec::FormRequestEx nex;
        nex.request = nreq;
        r = codec::resolve_weight_ex(*fx.device, nex, c);
        check(r.status == Status::Refused && c.action == FormAction::Refuse, "C7 Norm Q4_K refused");
        codec::FormRequestEx pex;
        pex.request.source = make_view(QuantFormat::NVFP4_PLANES, 128, 64, q4k.data());
        pex.request.role = TensorRole::Dense;
        pex.request.policy.allow_repack = true;
        pex.request.policy.allow_decode = true;
        r = codec::resolve_weight_ex(*fx.device, pex, c);
        check(r.status == Status::Refused && c.action == FormAction::Refuse,
              "C7 Ampere NVFP4_PLANES (None) is not implicitly repacked");
    }

    // ---- Pascal sm61: NVFP4 Repack path + release; refusal until allow_repack ----
    {
        DeviceFixture fx;
        check(open_fixture(fx, "fake-pascal", 6, 1).ok(), "open pascal sm61 fixture");
        WeightView src = make_view(QuantFormat::NVFP4, 1, 64, nvfp4_data);
        src.tensor_scale = &nv_ts;
        float ref[64];
        check(codec::dequantize_weight_rows(src, ref).ok(), "pascal source NVFP4 decode");
        float max_abs = 0.0f;
        for (int i = 0; i < 64; ++i) max_abs = std::fmax(max_abs, std::fabs(ref[i]));

        FormRequest req;
        req.source = src;
        req.role = TensorRole::ExpertGateUp;
        FormChoice c;
        Result r = resolve_weight(*fx.device, req, c);
        check(r.status == Status::Refused && c.action == FormAction::Refuse, "pascal NVFP4 default policy refuses");
        check(contains(c.reason, "NVFP4") && contains(c.reason, "expert-gate-up") && contains(c.reason, "repack") &&
                  contains(c.reason, "allow_repack=false"),
              "pascal refusal explains repack requirement");

        req.policy.allow_repack = true;
        r = resolve_weight(*fx.device, req, c);
        check(r.ok() && c.action == FormAction::Repack, "pascal NVFP4 with allow_repack resolves Repack");
        check(c.plan.device_fmt == QuantFormat::Q8_0 && c.plan.repacked != nullptr &&
                  c.plan.repacked_bytes == static_cast<uint64_t>(68) && c.plan.row_bytes == 68 &&
                  c.plan.backend_tag == codec::kWeightTagRepack && c.plan.data == c.plan.repacked &&
                  (c.plan.flags & codec::kWeightFlagRepacked),
              "repack plan fields");
        float got[64];
        WeightView rv = make_view(c.plan.device_fmt, c.plan.rows, c.plan.cols, c.plan.data);
        rv.row_bytes = c.plan.row_bytes;
        check(codec::dequantize_weight_rows(rv, got).ok(), "repacked Q8_0 decodes");
        bool ok = true;
        for (int i = 0; i < 64; ++i) ok = ok && std::fabs(got[i] - ref[i]) <= 0.01f * max_abs + 2e-3f;
        check(ok, "repacked Q8_0 values within Q8_0 quantization error");
        release_weight(*fx.device, c.plan);
        check(c.plan.repacked == nullptr && c.plan.data == nullptr && c.plan.repacked_bytes == 0,
              "release_weight clears repacked plan");

        // alternative Repack path (source unsupported EXL3, alt NVFP4)
        {
            uint8_t dummy[8] = {};
            FormRequest rq;
            rq.source = make_view(QuantFormat::EXL3_2, 1, 64, dummy);
            WeightView alt = make_view(QuantFormat::NVFP4, 1, 64, nvfp4_data);
            alt.tensor_scale = &nv_ts;
            rq.alternative = &alt;
            rq.role = TensorRole::ExpertGateUp;
            rq.policy.allow_repack = true;
            FormChoice cc;
            Result rr = resolve_weight(*fx.device, rq, cc);
            check(rr.ok() && cc.action == FormAction::Repack && cc.plan.source_fmt == QuantFormat::NVFP4 &&
                      cc.plan.device_fmt == QuantFormat::Q8_0 && cc.plan.repacked != nullptr,
                  "alternative Repack resolved");
            release_weight(*fx.device, cc.plan);
        }
        // NVFP4_PLANES repack with actual planes buffer
        {
            constexpr int64_t prows = 128, pcols = 64;
            std::vector<uint8_t> planes(static_cast<size_t>(prows * pcols / 64 * 36), 0);
            uint8_t* codes = planes.data();
            uint8_t* scales = codes + prows * pcols / 2;
            for (int64_t r = 0; r < prows; ++r)
                for (int64_t b = 0; b < pcols / 2; ++b) codes[r * (pcols / 2) + b] = static_cast<uint8_t>((r + b) & 0xFF);
            for (int64_t r = 0; r < prows; ++r)
                for (int64_t g = 0; g < pcols / 16; ++g) {
                    const int64_t idx = ((r / 128) * (pcols / 64) + g / 4) * 512 + (r % 32) * 16 +
                                        ((r % 128) / 32) * 4 + (g % 4);
                    scales[idx] = 0x38;
                }
            const float ts = 0.25f;
            FormRequest rq;
            rq.source = make_view(QuantFormat::NVFP4_PLANES, prows, pcols, planes.data());
            rq.source.tensor_scale = &ts;
            rq.source.bytes = static_cast<int64_t>(planes.size());
            rq.role = TensorRole::Dense;
            rq.policy.allow_repack = true;
            FormChoice cc;
            Result rr = resolve_weight(*fx.device, rq, cc);
            check(rr.ok() && cc.action == FormAction::Repack && cc.plan.rows == prows && cc.plan.cols == pcols &&
                      cc.plan.device_fmt == QuantFormat::Q8_0 &&
                      cc.plan.repacked_bytes == static_cast<uint64_t>(prows * (pcols / 32) * 34),
                  "NVFP4_PLANES repack plan");
            float one[64];
            WeightView rv2 = make_view(cc.plan.device_fmt, cc.plan.rows, cc.plan.cols, cc.plan.data);
            rv2.row_bytes = cc.plan.row_bytes;
            check(codec::dequantize_weight_rows(rv2, one, 64, 1).ok(), "NVFP4_PLANES repacked row 64 decodes");
            release_weight(*fx.device, cc.plan);
        }
        // sm60 vs sm61: Q8_0 support flips Decode vs Native at resolve time
        {
            DeviceFixture f60;
            check(open_fixture(f60, "fake-sm60", 6, 0).ok(), "open sm60 fixture");
            FormRequest rq;
            rq.source = make_view(QuantFormat::Q8_0, rows, cols, q8_data);
            rq.role = TensorRole::Dense;
            FormChoice cc;
            Result rr = resolve_weight(*f60.device, rq, cc);
            check(rr.ok() && cc.action == FormAction::Decode && cc.plan.backend_tag == codec::kWeightTagDecode,
                  "sm60 Q8_0 resolves Decode");
            check(device_support_level(*f60.device, QuantFormat::Q8_0, TensorRole::Dense) == SupportLevel::Decode,
                  "sm60 device_support_level Q8_0 Decode");
        }
    }
}

// -------------------------------------------------------------------------------------------------------------------

void test_quantize_and_dequantize_ops() {
    DeviceFixture fx;
    check(open_fixture(fx, "fake-ampere", 8, 6).ok(), "open fixture for quantize ops");
    const CodecOps& ops = fx.device->ops().codec;

    // Q8_0 quantizer parity against Python reference vector
    {
        uint8_t out[68];
        codec::quantize_q8_0_row(pv::kQ8QuantInput, out, 64);
        bool ok = true;
        for (int i = 0; i < 68; ++i) ok = ok && out[i] == pv::kQ8QuantBytes[i];
        check(ok, "Q8_0 quantizer matches Python reference bytes");
        // through CodecOps::quantize_act
        uint8_t out2[68];
        QuantizeArgs args;
        args.x = pv::kQ8QuantInput;
        args.out = out2;
        args.rows = 1;
        args.cols = 64;
        args.dst_fmt = QuantFormat::Q8_0;
        check(ops.quantize_act(*fx.device, args).ok(), "quantize_act Q8_0");
        ok = true;
        for (int i = 0; i < 68; ++i) ok = ok && out2[i] == pv::kQ8QuantBytes[i];
        check(ok, "quantize_act Q8_0 matches reference");
    }

    // Q8_0 roundtrip via dequantize_rows
    {
        float x[64];
        for (int i = 0; i < 64; ++i) x[i] = std::sin(static_cast<float>(i) * 0.31f) * 4.0f;
        uint8_t q[68];
        QuantizeArgs args;
        args.x = x;
        args.out = q;
        args.rows = 1;
        args.cols = 64;
        args.dst_fmt = QuantFormat::Q8_0;
        check(ops.quantize_act(*fx.device, args).ok(), "quantize_act Q8_0 row");
        float y[64];
        DequantizeArgs dargs;
        dargs.src = q;
        dargs.src_fmt = QuantFormat::Q8_0;
        dargs.out = y;
        dargs.rows = 1;
        dargs.cols = 64;
        check(ops.dequantize_rows(*fx.device, dargs).ok(), "dequantize_rows Q8_0");
        bool ok = true;
        for (int i = 0; i < 64; ++i) ok = ok && std::fabs(y[i] - x[i]) <= 0.02f;
        check(ok, "Q8_0 roundtrip error small");
    }

    // Q8_1 and Q8_K quantizers
    {
        float x[256];
        for (int i = 0; i < 256; ++i) x[i] = std::cos(static_cast<float>(i) * 0.17f) * 2.5f;
        uint8_t q1[8 * 36];
        QuantizeArgs a1;
        a1.x = x;
        a1.out = q1;
        a1.rows = 1;
        a1.cols = 256;
        a1.dst_fmt = QuantFormat::Q8_1;
        check(ops.quantize_act(*fx.device, a1).ok(), "quantize_act Q8_1");
        float y1[256];
        DequantizeArgs d1;
        d1.src = q1;
        d1.src_fmt = QuantFormat::Q8_1;
        d1.out = y1;
        d1.rows = 1;
        d1.cols = 256;
        check(ops.dequantize_rows(*fx.device, d1).ok(), "dequantize_rows Q8_1");
        bool ok = true;
        for (int i = 0; i < 256; ++i) ok = ok && std::fabs(y1[i] - x[i]) <= 0.08f;
        check(ok, "Q8_1 roundtrip error small");

        uint8_t qk[292];
        QuantizeArgs ak;
        ak.x = x;
        ak.out = qk;
        ak.rows = 1;
        ak.cols = 256;
        ak.dst_fmt = QuantFormat::Q8_K;
        check(ops.quantize_act(*fx.device, ak).ok(), "quantize_act Q8_K");
        float yk[256];
        DequantizeArgs dk;
        dk.src = qk;
        dk.src_fmt = QuantFormat::Q8_K;
        dk.out = yk;
        dk.rows = 1;
        dk.cols = 256;
        check(ops.dequantize_rows(*fx.device, dk).ok(), "dequantize_rows Q8_K");
        float dscale;
        std::memcpy(&dscale, qk, 4);
        ok = true;
        for (int i = 0; i < 256; ++i) ok = ok && std::fabs(yk[i] - x[i]) <= std::fabs(dscale) * 0.6f + 1e-4f;
        check(ok, "Q8_K roundtrip error small");
        // bsums are sums of the quantized groups
        bool bsums_ok = true;
        for (int g = 0; g < 16; ++g) {
            int sum = 0;
            for (int i = 0; i < 16; ++i) sum += static_cast<int8_t>(qk[4 + g * 16 + i]);
            int16_t stored;
            std::memcpy(&stored, qk + 260 + g * 2, 2);
            bsums_ok = bsums_ok && stored == sum;
        }
        check(bsums_ok, "Q8_K bsums match qs group sums");
    }

    // I8 activation quantize + WeightView decode; I8 dequantize_rows refused without scales
    {
        float x[16] = {1.0f, -1.0f, 0.5f, 0.25f, -0.75f, 0.0f, 2.0f, -2.0f,
                       3.0f, -3.0f, 1.5f, -1.5f, 0.1f, -0.1f, 4.0f, -4.0f};
        int8_t q[16];
        float scales[2];
        QuantizeArgs a;
        a.x = x;
        a.out = q;
        a.rows = 2;
        a.cols = 8;
        a.dst_fmt = QuantFormat::I8;
        a.row_scales = scales;
        check(ops.quantize_act(*fx.device, a).ok(), "quantize_act I8");
        check(scales[0] == 2.0f / 127.0f && scales[1] == 4.0f / 127.0f, "I8 row scales");
        WeightView v = make_view(QuantFormat::I8, 2, 8, q);
        v.scales = scales;
        float y[16];
        check(codec::dequantize_weight_rows(v, y).ok(), "I8 weight decode from activation quant");
        float max_scale = 4.0f / 127.0f;
        bool ok = true;
        for (int i = 0; i < 16; ++i) ok = ok && std::fabs(y[i] - x[i]) <= max_scale * 0.5f + 1e-5f;
        check(ok, "I8 roundtrip error small");
        DequantizeArgs d;
        d.src = q;
        d.src_fmt = QuantFormat::I8;
        d.out = y;
        d.rows = 2;
        d.cols = 8;
        Result r = ops.dequantize_rows(*fx.device, d);
        check(r.status == Status::Refused && contains(r.message, "scales"), "dequantize_rows I8 refused (no scales)");
        a.row_scales = nullptr;
        check(ops.quantize_act(*fx.device, a).status == Status::Error, "quantize_act I8 needs row_scales");
    }

    // F32/F16/BF16 conversion and refusals
    {
        float x[4] = {1.0f, -2.5f, 0.125f, 3.5f};
        uint8_t buf[16];
        DequantizeArgs d;
        d.src = buf;
        d.out = nullptr;
        d.rows = 1;
        d.cols = 4;
        for (QuantFormat fmt : {QuantFormat::F32, QuantFormat::F16, QuantFormat::BF16}) {
            QuantizeArgs a;
            a.x = x;
            a.out = buf;
            a.rows = 1;
            a.cols = 4;
            a.dst_fmt = fmt;
            check(ops.quantize_act(*fx.device, a).ok(), "quantize_act float dtype");
            float y[4];
            d.src = buf;
            d.src_fmt = fmt;
            d.out = y;
            check(ops.dequantize_rows(*fx.device, d).ok(), "dequantize_rows float dtype");
            bool ok = true;
            for (int i = 0; i < 4; ++i) ok = ok && y[i] == x[i];
            check(ok, fmt == QuantFormat::F32 ? "F32 conversion exact" : "float conversion roundtrip");
        }
        QuantizeArgs bad;
        bad.x = x;
        bad.out = buf;
        bad.rows = 1;
        bad.cols = 4;
        bad.dst_fmt = QuantFormat::Q4_K;
        check(ops.quantize_act(*fx.device, bad).status == Status::Refused, "quantize_act unsupported refused");
        QuantizeArgs odd;
        odd.x = x;
        odd.out = buf;
        odd.rows = 1;
        odd.cols = 3;
        odd.dst_fmt = QuantFormat::Q8_0;
        check(ops.quantize_act(*fx.device, odd).status == Status::Error, "quantize_act Q8_0 cols not multiple error");
        d.src_fmt = QuantFormat::Q8_0;
        d.src = buf;
        d.out = nullptr;
        check(ops.dequantize_rows(*fx.device, d).status == Status::Error, "dequantize_rows null out error");
        d.out = x;
        d.src_fmt = QuantFormat::F8_E4M3;
        d.src = buf;
        check(ops.dequantize_rows(*fx.device, d).status == Status::Refused, "dequantize_rows F8 refused without scales");
        d.src_fmt = QuantFormat::STQ_P1_N24;
        check(ops.dequantize_rows(*fx.device, d).status == Status::Refused, "dequantize_rows STQ refused");
    }

    // parity of dequantize_rows for Q4_K/Q6_K/NVFP4 block paths
    {
        uint8_t blocks[2 * 144];
        fill_random(blocks, sizeof(blocks));
        blocks[0] = 0x00;
        blocks[1] = 0x38;
        blocks[2] = 0x00;
        blocks[3] = 0x30;
        blocks[144 + 0] = 0x00;
        blocks[144 + 1] = 0x34;
        blocks[144 + 2] = 0x00;
        blocks[144 + 3] = 0x30;
        float got[2 * 256];
        DequantizeArgs d;
        d.src = blocks;
        d.src_fmt = QuantFormat::Q4_K;
        d.out = got;
        d.rows = 2;
        d.cols = 256;
        check(ops.dequantize_rows(*fx.device, d).ok(), "dequantize_rows Q4_K matrix");
        float ref[256];
        basalt::dequantize_q4_K(blocks + 144, ref);
        bool ok = true;
        for (int i = 0; i < 256; ++i) ok = ok && near(got[256 + i], ref[i], 1e-6f);
        check(ok, "dequantize_rows Q4_K row parity");
    }
}

// -------------------------------------------------------------------------------------------------------------------

void test_kv_reference() {
    // F32 exact roundtrip
    {
        constexpr int64_t cells = 2, n_kv = 2, head_dim = 8;
        const int64_t n = cells * n_kv * head_dim;
        std::vector<float> ks(static_cast<size_t>(n)), vs(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            ks[static_cast<size_t>(i)] = static_cast<float>(i) * 0.25f - 2.0f;
            vs[static_cast<size_t>(i)] = -static_cast<float>(i) * 0.125f + 1.0f;
        }
        std::vector<float> kb(static_cast<size_t>(n)), vb(static_cast<size_t>(n));
        KvCacheView kv;
        kv.format = KvFormat::F32;
        kv.k = kb.data();
        kv.v = vb.data();
        kv.n_kv = static_cast<int>(n_kv);
        kv.head_dim = static_cast<int>(head_dim);
        kv.capacity = 4;
        check(codec::kv_encode_pair_host(kv, ks.data(), vs.data(), cells).ok(), "KV f32 encode");
        for (int64_t i = 0; i < n; ++i) {
            check(kb[static_cast<size_t>(i)] == ks[static_cast<size_t>(i)] &&
                      vb[static_cast<size_t>(i)] == vs[static_cast<size_t>(i)],
                  "KV f32 stored layout");
        }
        std::vector<float> kd(static_cast<size_t>(n)), vd(static_cast<size_t>(n));
        check(codec::kv_decode_pair_host(kv, kd.data(), vd.data(), cells).ok(), "KV f32 decode");
        bool ok = true;
        for (int64_t i = 0; i < n; ++i)
            ok = ok && kd[static_cast<size_t>(i)] == ks[static_cast<size_t>(i)] &&
                 vd[static_cast<size_t>(i)] == vs[static_cast<size_t>(i)];
        check(ok, "KV f32 exact roundtrip");

        // cell0 offset and capacity bounds
        kv.cell0 = 2;
        const int64_t cell_elems = n_kv * head_dim;
        std::vector<float> kb2(static_cast<size_t>(4 * cell_elems)), vb2(static_cast<size_t>(4 * cell_elems));
        kv.k = kb2.data();
        kv.v = vb2.data();
        check(codec::kv_encode_pair_host(kv, ks.data(), vs.data(), cells).ok(), "KV f32 cell0 encode");
        check(kb2[static_cast<size_t>(2 * cell_elems)] == ks[0] &&
                  kb2[static_cast<size_t>(3 * cell_elems + cell_elems - 1)] == ks[static_cast<size_t>(n - 1)],
              "KV f32 cell0 offsets");
        kv.cell0 = 3;
        check(codec::kv_encode_pair_host(kv, ks.data(), vs.data(), cells).status == Status::Refused,
              "KV capacity overflow refused");
        kv.cell0 = 0;
        kv.capacity = 0;
        kv.cell_stride = 16;
        check(codec::kv_encode_pair_host(kv, ks.data(), vs.data(), cells).status == Status::NotImplemented,
              "KV cell_stride non-zero not implemented");
        kv.cell_stride = 0;
        kv.far.from = 1;
        check(codec::kv_encode_pair_host(kv, ks.data(), vs.data(), cells).status == Status::NotImplemented,
              "KV far split not implemented");
    }

    // F16 rounding
    {
        constexpr int64_t cells = 1;
        std::vector<float> ks = {1.0f, -2.5f, 0.1f, 65504.0f};
        std::vector<float> vs = {0.5f, 3.0f, -0.25f, 0.0f};
        uint16_t kb[4], vb[4];
        KvCacheView kv;
        kv.format = KvFormat::F16;
        kv.k = kb;
        kv.v = vb;
        kv.n_kv = 1;
        kv.head_dim = 4;
        check(codec::kv_encode_pair_host(kv, ks.data(), vs.data(), cells).ok(), "KV f16 encode");
        bool stored_ok = true;
        for (int i = 0; i < 4; ++i) {
            stored_ok = stored_ok && kb[i] == codec::f32_to_fp16(ks[static_cast<size_t>(i)]) &&
                         vb[i] == codec::f32_to_fp16(vs[static_cast<size_t>(i)]);
        }
        check(stored_ok, "KV f16 stored bits");
        std::vector<float> kd(4), vd(4);
        check(codec::kv_decode_pair_host(kv, kd.data(), vd.data(), cells).ok(), "KV f16 decode");
        bool ok = true;
        for (int i = 0; i < 4; ++i) {
            ok = ok && kd[static_cast<size_t>(i)] == codec::fp16_to_f32(codec::f32_to_fp16(ks[static_cast<size_t>(i)])) &&
                 vd[static_cast<size_t>(i)] == codec::fp16_to_f32(codec::f32_to_fp16(vs[static_cast<size_t>(i)]));
        }
        check(ok, "KV f16 roundtrip");
    }

    // INT8 per-64 scales
    {
        constexpr int64_t cells = 2, n_kv = 1, head_dim = 64;
        const int64_t n = cells * n_kv * head_dim;
        std::vector<float> ks(static_cast<size_t>(n)), vs(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            ks[static_cast<size_t>(i)] = std::sin(static_cast<float>(i) * 0.13f) * 5.0f;
            vs[static_cast<size_t>(i)] = std::cos(static_cast<float>(i) * 0.07f) * 2.0f;
        }
        std::vector<int8_t> kc(static_cast<size_t>(n)), vc(static_cast<size_t>(n));
        std::vector<uint16_t> ksc(static_cast<size_t>(cells * n_kv)), vsc(static_cast<size_t>(cells * n_kv));
        KvCacheView kv;
        kv.format = KvFormat::INT8;
        kv.k = kc.data();
        kv.v = vc.data();
        kv.k_scales = ksc.data();
        kv.v_scales = vsc.data();
        kv.n_kv = static_cast<int>(n_kv);
        kv.head_dim = static_cast<int>(head_dim);
        check(codec::kv_encode_pair_host(kv, ks.data(), vs.data(), cells).ok(), "KV int8 encode");
        bool scale_ok = true;
        for (int64_t i = 0; i < cells; ++i) {
            float amax_k = 0.0f, amax_v = 0.0f;
            for (int64_t j = 0; j < head_dim; ++j) {
                amax_k = std::fmax(amax_k, std::fabs(ks[static_cast<size_t>(i * head_dim + j)]));
                amax_v = std::fmax(amax_v, std::fabs(vs[static_cast<size_t>(i * head_dim + j)]));
            }
            scale_ok = scale_ok && ksc[static_cast<size_t>(i)] == codec::f32_to_fp16(amax_k / 127.0f) &&
                       vsc[static_cast<size_t>(i)] == codec::f32_to_fp16(amax_v / 127.0f);
        }
        check(scale_ok, "KV int8 scales at per-cell offsets");
        std::vector<float> kd(static_cast<size_t>(n)), vd(static_cast<size_t>(n));
        check(codec::kv_decode_pair_host(kv, kd.data(), vd.data(), cells).ok(), "KV int8 decode");
        bool ok = true;
        for (int64_t i = 0; i < cells; ++i) {
            const float sk = codec::fp16_to_f32(ksc[static_cast<size_t>(i)]);
            const float sv = codec::fp16_to_f32(vsc[static_cast<size_t>(i)]);
            for (int64_t j = 0; j < head_dim; ++j) {
                ok = ok && std::fabs(kd[static_cast<size_t>(i * head_dim + j)] - ks[static_cast<size_t>(i * head_dim + j)]) <=
                                 sk * 0.5f + 1e-5f;
                ok = ok && std::fabs(vd[static_cast<size_t>(i * head_dim + j)] - vs[static_cast<size_t>(i * head_dim + j)]) <=
                                 sv * 0.5f + 1e-5f;
            }
        }
        check(ok, "KV int8 roundtrip error <= scale/2");

        // unsupported: head_dim not a multiple of 64
        kv.head_dim = 32;
        check(codec::kv_encode_pair_host(kv, ks.data(), vs.data(), cells).status == Status::Refused,
              "KV int8 head_dim not multiple of 64 refused");
        kv.head_dim = 64;
        kv.k_scales = nullptr;
        check(codec::kv_decode_pair_host(kv, kd.data(), vd.data(), cells).status == Status::Error,
              "KV int8 decode missing scales error");

        // CodecOps callbacks use K then V in one buffer
        DeviceFixture fx;
        check(open_fixture(fx, "fake-ampere", 8, 6).ok(), "open fixture for KV callbacks");
        std::vector<float> src(static_cast<size_t>(2 * n));
        for (int64_t i = 0; i < n; ++i) {
            src[static_cast<size_t>(i)] = ks[static_cast<size_t>(i)];
            src[static_cast<size_t>(n + i)] = vs[static_cast<size_t>(i)];
        }
        std::vector<uint8_t> kbuf(static_cast<size_t>(n)), vbuf(static_cast<size_t>(n));
        std::vector<uint16_t> ksb(static_cast<size_t>(cells * n_kv)), vsb(static_cast<size_t>(cells * n_kv));
        KvCacheView kv2;
        kv2.format = KvFormat::INT8;
        kv2.k = kbuf.data();
        kv2.v = vbuf.data();
        kv2.k_scales = ksb.data();
        kv2.v_scales = vsb.data();
        kv2.n_kv = static_cast<int>(n_kv);
        kv2.head_dim = static_cast<int>(head_dim);
        check(fx.device->ops().codec.kv_encode(*fx.device, kv2, src.data(), cells, Stream{}).ok(),
              "CodecOps kv_encode K-then-V buffer");
        std::vector<float> dst(static_cast<size_t>(2 * n));
        check(fx.device->ops().codec.kv_decode(*fx.device, kv2, dst.data(), cells, Stream{}).ok(),
              "CodecOps kv_decode K-then-V buffer");
        bool halves_ok = true;
        for (int64_t i = 0; i < n; ++i) {
            halves_ok = halves_ok && std::fabs(dst[static_cast<size_t>(i)] - ks[static_cast<size_t>(i)]) <= 0.15f;
            halves_ok = halves_ok && std::fabs(dst[static_cast<size_t>(n + i)] - vs[static_cast<size_t>(i)]) <= 0.15f;
        }
        check(halves_ok, "CodecOps KV roundtrip halves");
        check(fx.device->ops().codec.kv_encode(*fx.device, kv2, src.data(), 0, Stream{}).ok(),
              "CodecOps kv_encode zero cells ok");
    }

    // unsupported KV formats refused with clear message
    {
        DeviceFixture fx;
        check(open_fixture(fx, "fake-ampere", 8, 6).ok(), "open fixture for unsupported KV");
        float dummy[4] = {};
        KvCacheView kv;
        kv.format = KvFormat::NVFP4;
        kv.k = dummy;
        kv.v = dummy;
        kv.n_kv = 1;
        kv.head_dim = 4;
        Result r = fx.device->ops().codec.kv_encode(*fx.device, kv, dummy, 1, Stream{});
        check(r.status == Status::Refused && contains(r.message, "nvfp4"), "KV nvfp4 scalar callback refused");
        kv.format = KvFormat::K8V5;
        r = fx.device->ops().codec.kv_encode(*fx.device, kv, dummy, 1, Stream{});
        check(r.status == Status::Refused && contains(r.message, "k8v5"), "KV k8v5 scalar callback refused");
        kv.format = KvFormat::Zha;
        r = fx.device->ops().codec.kv_encode(*fx.device, kv, dummy, 1, Stream{});
        check(r.status == Status::Refused && contains(r.message, "zha"), "KV zha scalar callback refused");
    }
}

}  // namespace

int run_backend_codec_test() {
    fails = 0;
    test_metadata_and_profiles();
    test_truthful_backend_alignment();
    test_elements();
    test_block_parity();
    test_weight_views();
    test_iq_codecs();
    test_form_resolution();
    test_quantize_and_dequantize_ops();
    test_kv_reference();
    return fails ? 1 : 0;
}

int main() { return run_backend_codec_test(); }
