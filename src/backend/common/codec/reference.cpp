// src/backend/common/codec/reference.cpp - scalar reference decoders, quantizers and load-time repack.
//
// The block decoders are transcribed from ggml (llama.cpp commit 3cf03257f219, as read through
// src/kernels/cpu/ggml/ggml_quants.c and include/basalt/artifact/dequant.hpp) so the common codec is an independent
// parity oracle for the arch backend kernels: same byte layouts, same arithmetic order where practical.
#include "backend/common/codec/codec.hpp"

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

// ggml block layouts, codebooks and sign/grid tables (llama.cpp 3cf03257f219, MIT) for the IQ formats. Defined in
// this translation unit only (static const tables in C++ mode); the scalar decoders below transcribe
// src/kernels/cpu/ggml/ggml_quants.c and read through byte-safe helpers.
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace basalt::backend::codec {

namespace {

constexpr int kQ4_0 = 32;
constexpr int kQ5_0 = 32;
constexpr int kQ8_0 = 32;
constexpr int kQK_K = 256;

inline uint16_t rd16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}
inline uint32_t rd32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline float rdfloat(const uint8_t* p) {
    float v;
    std::memcpy(&v, p, 4);
    return v;
}
inline void wr16(uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2); }
inline void wrfloat(uint8_t* p, float v) { std::memcpy(p, &v, 4); }

// IQ4_NL codebook (ggml-common.h kvalues_iq4nl, llama.cpp 3cf03257).
constexpr int8_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                               1,    13,   25,  38,  53,  69,  89,  113};

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = static_cast<uint8_t>(q[j] & 63);
        m = static_cast<uint8_t>(q[j + 4] & 63);
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

Result dec_f32(const uint8_t* block, float* out) { out[0] = rdfloat(block); return {}; }
Result dec_f16(const uint8_t* block, float* out) { out[0] = fp16_to_f32(rd16(block)); return {}; }
Result dec_bf16(const uint8_t* block, float* out) { out[0] = bf16_to_f32(rd16(block)); return {}; }
Result dec_i8(const uint8_t* block, float* out) {
    out[0] = static_cast<float>(static_cast<int8_t>(block[0]));
    return {};
}
Result dec_f8(const uint8_t* block, float* out) { out[0] = e4m3_to_f32(block[0]); return {}; }

Result dec_q4_0(const uint8_t* block, float* out) {
    const float d = fp16_to_f32(rd16(block));
    const uint8_t* qs = block + 2;
    for (int j = 0; j < 16; ++j) {
        out[j] = static_cast<float>(static_cast<int>(qs[j] & 0x0F) - 8) * d;
        out[j + 16] = static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * d;
    }
    return {};
}

Result dec_q4_1(const uint8_t* block, float* out) {
    const float d = fp16_to_f32(rd16(block));
    const float m = fp16_to_f32(rd16(block + 2));
    const uint8_t* qs = block + 4;
    for (int j = 0; j < 16; ++j) {
        out[j] = static_cast<float>(qs[j] & 0x0F) * d + m;
        out[j + 16] = static_cast<float>(qs[j] >> 4) * d + m;
    }
    return {};
}

Result dec_q5_0(const uint8_t* block, float* out) {
    const float d = fp16_to_f32(rd16(block));
    const uint32_t qh = rd32(block + 2);
    const uint8_t* qs = block + 6;
    for (int j = 0; j < 16; ++j) {
        const int x0 = static_cast<int>(qs[j] & 0x0F) | static_cast<int>(((qh >> j) & 1u) << 4);
        const int x1 = static_cast<int>(qs[j] >> 4) | static_cast<int>(((qh >> (j + 16)) & 1u) << 4);
        out[j] = static_cast<float>(x0 - 16) * d;
        out[j + 16] = static_cast<float>(x1 - 16) * d;
    }
    return {};
}

Result dec_q5_1(const uint8_t* block, float* out) {
    const float d = fp16_to_f32(rd16(block));
    const float m = fp16_to_f32(rd16(block + 2));
    const uint32_t qh = rd32(block + 4);
    const uint8_t* qs = block + 8;
    for (int j = 0; j < 16; ++j) {
        const int x0 = static_cast<int>(qs[j] & 0x0F) | static_cast<int>(((qh >> j) & 1u) << 4);
        const int x1 = static_cast<int>(qs[j] >> 4) | static_cast<int>(((qh >> (j + 16)) & 1u) << 4);
        out[j] = static_cast<float>(x0) * d + m;
        out[j + 16] = static_cast<float>(x1) * d + m;
    }
    return {};
}

Result dec_q8_0(const uint8_t* block, float* out) {
    const float d = fp16_to_f32(rd16(block));
    for (int j = 0; j < 32; ++j) out[j] = static_cast<float>(static_cast<int8_t>(block[2 + j])) * d;
    return {};
}

Result dec_q8_1(const uint8_t* block, float* out) {
    const float d = fp16_to_f32(rd16(block));
    for (int j = 0; j < 32; ++j) out[j] = static_cast<float>(static_cast<int8_t>(block[4 + j])) * d;
    return {};
}

Result dec_q2_K(const uint8_t* block, float* out) {
    const uint8_t* scales = block;       // 16 bytes
    const uint8_t* q = block + 16;       // 64 bytes
    const float d = fp16_to_f32(rd16(block + 80));
    const float mn = fp16_to_f32(rd16(block + 82));
    float* y = out;
    int is = 0;
    for (int n = 0; n < kQK_K; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc = scales[is++];
            float dl = d * static_cast<float>(sc & 0x0F);
            float ml = mn * static_cast<float>(sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>((q[l] >> shift) & 3) - ml;
            sc = scales[is++];
            dl = d * static_cast<float>(sc & 0x0F);
            ml = mn * static_cast<float>(sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>((q[l + 16] >> shift) & 3) - ml;
            shift += 2;
        }
        q += 32;
    }
    return {};
}

Result dec_q3_K(const uint8_t* block, float* out) {
    const uint8_t* hm = block;       // 32 bytes
    const uint8_t* q = block + 32;   // 64 bytes
    const float d_all = fp16_to_f32(rd16(block + 108));
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    uint32_t aux[4] = {0, 0, 0, 0};
    std::memcpy(aux, block + 96, 12);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
    float* y = out;
    int is = 0;
    uint8_t m = 1;
    for (int n = 0; n < kQK_K; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            float dl = d_all * static_cast<float>(scales[is++] - 32);
            for (int l = 0; l < 16; ++l)
                *y++ = dl * static_cast<float>(static_cast<int>((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
            dl = d_all * static_cast<float>(scales[is++] - 32);
            for (int l = 0; l < 16; ++l)
                *y++ = dl * static_cast<float>(static_cast<int>((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
            shift += 2;
            m = static_cast<uint8_t>(m << 1);
        }
        q += 32;
    }
    return {};
}

Result dec_q4_K(const uint8_t* block, float* out) {
    const float d = fp16_to_f32(rd16(block));
    const float mn = fp16_to_f32(rd16(block + 2));
    const uint8_t* scales = block + 4;
    const uint8_t* q = block + 16;
    float* y = out;
    int is = 0;
    for (int j = 0; j < kQK_K; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * static_cast<float>(sc), m1 = mn * static_cast<float>(m);
        get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * static_cast<float>(sc), m2 = mn * static_cast<float>(m);
        for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>(q[l] & 0x0F) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>(q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
    return {};
}

Result dec_q5_K(const uint8_t* block, float* out) {
    const float d = fp16_to_f32(rd16(block));
    const float mn = fp16_to_f32(rd16(block + 2));
    const uint8_t* scales = block + 4;
    const uint8_t* qh = block + 16;  // 32 bytes
    const uint8_t* ql = block + 48;  // 128 bytes
    float* y = out;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < kQK_K; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * static_cast<float>(sc), m1 = mn * static_cast<float>(m);
        get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * static_cast<float>(sc), m2 = mn * static_cast<float>(m);
        for (int l = 0; l < 32; ++l)
            *y++ = d1 * static_cast<float>((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l)
            *y++ = d2 * static_cast<float>((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        ql += 32;
        is += 2;
        u1 = static_cast<uint8_t>(u1 << 2);
        u2 = static_cast<uint8_t>(u2 << 2);
    }
    return {};
}

Result dec_q6_K(const uint8_t* block, float* out) {
    const uint8_t* ql = block;                  // 128 bytes
    const uint8_t* qh = block + 128;            // 64 bytes
    const int8_t* sc = reinterpret_cast<const int8_t*>(block + 192);  // 16 bytes
    const float d = fp16_to_f32(rd16(block + 208));
    float* y = out;
    for (int n = 0; n < kQK_K; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = static_cast<int>((ql[l + 0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = static_cast<int>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
    return {};
}

Result dec_q8_K(const uint8_t* block, float* out) {
    const float d = rdfloat(block);
    const int8_t* qs = reinterpret_cast<const int8_t*>(block + 4);
    for (int j = 0; j < kQK_K; ++j) out[j] = static_cast<float>(qs[j]) * d;
    return {};
}

Result dec_iq4_nl(const uint8_t* block, float* out) {
    const float d = fp16_to_f32(rd16(block));
    const uint8_t* qs = block + 2;
    for (int j = 0; j < 16; ++j) {
        out[j] = d * static_cast<float>(kIq4Nl[qs[j] & 0x0F]);
        out[j + 16] = d * static_cast<float>(kIq4Nl[qs[j] >> 4]);
    }
    return {};
}

Result dec_iq4_xs(const uint8_t* block, float* out) {
    const float d = fp16_to_f32(rd16(block));
    const uint16_t scales_h = rd16(block + 2);
    const uint8_t* scales_l = block + 4;
    const uint8_t* qs = block + 8;
    float* y = out;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        for (int j = 0; j < 16; ++j) {
            y[j + 0] = dl * static_cast<float>(kIq4Nl[qs[j] & 0x0F]);
            y[j + 16] = dl * static_cast<float>(kIq4Nl[qs[j] >> 4]);
        }
        y += 32;
        qs += 16;
    }
    return {};
}

Result dec_q2_0(const uint8_t* block, float* out) {
    const float d = fp16_to_f32(rd16(block));
    const uint8_t* qs = block + 2;
    for (int j = 0; j < 64; ++j) {
        const int code = (qs[j / 4] >> ((j % 4) * 2)) & 0x03;
        out[j] = static_cast<float>(code - 1) * d;
    }
    return {};
}

Result dec_mxfp4(const uint8_t* block, float* out) {
    // Mirrors ggml's dequantize_row_mxfp4 exactly: E2M1 values are doubled (kvalues_fp4) and the UE8M0 byte is
    // halved as 2^(e-128) with ggml's bit construction (including its finite 0xFF handling: 2^127).
    static constexpr int8_t kFp4Doubled[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const uint8_t e = block[0];
    const uint32_t bits = e < 2 ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1) << 23);
    float d;
    std::memcpy(&d, &bits, 4);
    const uint8_t* qs = block + 1;
    for (int j = 0; j < 16; ++j) {
        out[j] = static_cast<float>(kFp4Doubled[qs[j] & 0x0F]) * d;
        out[j + 16] = static_cast<float>(kFp4Doubled[qs[j] >> 4]) * d;
    }
    return {};
}

Result dec_nvfp4(const uint8_t* block, float* out) {
    const uint8_t* d = block;
    const uint8_t* qs = block + 4;
    for (int s = 0; s < 4; ++s) {
        const float sc = ue4m3_to_f32(d[s]);
        for (int j = 0; j < 8; ++j) {
            out[16 * s + j] = e2m1_to_f32(qs[8 * s + j] & 0x0F) * sc;
            out[16 * s + j + 8] = e2m1_to_f32(qs[8 * s + j] >> 4) * sc;
        }
    }
    return {};
}

Result dec_mxfp8(const uint8_t* block, float* out) {
    const uint8_t* d = block;
    const uint8_t* qs = block + 4;
    for (int s = 0; s < 4; ++s) {
        const float sc = ue8m0_to_f32(d[s]);
        for (int j = 0; j < 32; ++j) out[32 * s + j] = e4m3_to_f32(qs[32 * s + j]) * sc;
    }
    return {};
}

// ---- IQ1/IQ2/IQ3 formats (decoders transcribed from dequantize_row_iq* in src/kernels/cpu/ggml/ggml_quants.c) ----

inline float grid_u8(uint64_t grid, int j) {
    return static_cast<float>(static_cast<uint8_t>((grid >> (8 * j)) & 0xFFu));
}
inline float grid_u8_32(uint32_t grid, int j) {
    return static_cast<float>(static_cast<uint8_t>((grid >> (8 * j)) & 0xFFu));
}
inline float grid_i8(uint64_t grid, int j) {
    return static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>((grid >> (8 * j)) & 0xFFu)));
}
inline float sign_f(uint8_t signs, int j) { return (signs & kmask_iq2xs[j]) ? -1.0f : 1.0f; }

Result dec_iq2_xxs(const uint8_t* block, float* out) {
    // block_iq2_xxs { fp16 d; uint16_t qs[32] } = 66 bytes; 8 x 32 values (4 sub-groups of 8 per ib32).
    const float d = fp16_to_f32(rd16(block));
    const uint8_t* qs = block + 2;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint8_t* p = qs + 8 * ib32;
        const uint32_t aux0 = rd32(p);
        const uint32_t aux1 = rd32(p + 4);
        const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t idx = static_cast<uint8_t>((aux0 >> (8 * l)) & 0xFFu);
            const uint64_t grid = iq2xxs_grid[idx];
            const uint8_t signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
            for (int j = 0; j < 8; ++j) {
                out[ib32 * 32 + l * 8 + j] = db * grid_u8(grid, j) * sign_f(signs, j);
            }
        }
    }
    return {};
}

Result dec_iq2_xs(const uint8_t* block, float* out) {
    // block_iq2_xs { fp16 d; uint16_t qs[32]; uint8_t scales[8] } = 74 bytes.
    const float d = fp16_to_f32(rd16(block));
    const uint8_t* qs = block + 2;
    const uint8_t* scales = block + 66;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db0 = d * (0.5f + static_cast<float>(scales[ib32] & 0x0F)) * 0.25f;
        const float db1 = d * (0.5f + static_cast<float>(scales[ib32] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint16_t q = rd16(qs + 8 * ib32 + 2 * l);
            const uint64_t grid = iq2xs_grid[q & 511u];
            const uint8_t signs = ksigns_iq2xs[q >> 9];
            const float dl = l < 2 ? db0 : db1;
            for (int j = 0; j < 8; ++j) {
                out[ib32 * 32 + l * 8 + j] = dl * grid_u8(grid, j) * sign_f(signs, j);
            }
        }
    }
    return {};
}

Result dec_iq2_s(const uint8_t* block, float* out) {
    // block_iq2_s { fp16 d; uint8_t qs[64] (32 codes + 32 signs); uint8_t qh[8]; uint8_t scales[8] } = 82 bytes.
    const float d = fp16_to_f32(rd16(block));
    const uint8_t* qs = block + 2;
    const uint8_t* qh = block + 66;
    const uint8_t* scales = block + 74;
    const uint8_t* signs_base = qs + 32;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db0 = d * (0.5f + static_cast<float>(scales[ib32] & 0x0F)) * 0.25f;
        const float db1 = d * (0.5f + static_cast<float>(scales[ib32] >> 4)) * 0.25f;
        const uint8_t* q = qs + 4 * ib32;
        const uint8_t* sg = signs_base + 4 * ib32;
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = static_cast<uint32_t>(q[l]) |
                                 (static_cast<uint32_t>(qh[ib32] << (8 - 2 * l)) & 0x300u);
            const uint64_t grid = iq2s_grid[idx];
            const float dl = l < 2 ? db0 : db1;
            for (int j = 0; j < 8; ++j) {
                out[ib32 * 32 + l * 8 + j] = dl * grid_u8(grid, j) * sign_f(sg[l], j);
            }
        }
    }
    return {};
}

Result dec_iq3_xxs(const uint8_t* block, float* out) {
    // block_iq3_xxs { fp16 d; uint8_t qs[96] (64 codes + 32 scales/signs) } = 98 bytes.
    const float d = fp16_to_f32(rd16(block));
    const uint8_t* qs = block + 2;
    const uint8_t* scales_and_signs = qs + 64;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t aux = rd32(scales_and_signs + 4 * ib32);
        const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint8_t* q = qs + 8 * ib32;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const uint32_t g1 = iq3xxs_grid[q[2 * l + 0]];
            const uint32_t g2 = iq3xxs_grid[q[2 * l + 1]];
            for (int j = 0; j < 4; ++j) {
                out[ib32 * 32 + l * 8 + j + 0] = db * grid_u8_32(g1, j) * sign_f(signs, j + 0);
                out[ib32 * 32 + l * 8 + j + 4] = db * grid_u8_32(g2, j) * sign_f(signs, j + 4);
            }
        }
    }
    return {};
}

Result dec_iq3_s(const uint8_t* block, float* out) {
    // block_iq3_s { fp16 d; uint8_t qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4] } = 110 bytes.
    const float d = fp16_to_f32(rd16(block));
    const uint8_t* qs = block + 2;
    const uint8_t* qh = block + 66;
    const uint8_t* signs = block + 74;
    const uint8_t* scales = block + 106;
    for (int ib32 = 0; ib32 < 8; ib32 += 2) {
        const int sc_idx = ib32 / 2;
        const float db1 = d * static_cast<float>(1 + 2 * (scales[sc_idx] & 0x0F));
        const float db2 = d * static_cast<float>(1 + 2 * (scales[sc_idx] >> 4));
        for (int half = 0; half < 2; ++half) {
            const float db = half == 0 ? db1 : db2;
            const uint8_t* q = qs + 16 * sc_idx + 8 * half;
            const uint8_t* sg = signs + 8 * sc_idx + 4 * half;
            const uint8_t qhv = qh[2 * sc_idx + half];
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx1 = static_cast<uint32_t>(q[2 * l + 0]) |
                                      (static_cast<uint32_t>(qhv << (8 - 2 * l)) & 256u);
                const uint32_t idx2 = static_cast<uint32_t>(q[2 * l + 1]) |
                                      (static_cast<uint32_t>(qhv << (7 - 2 * l)) & 256u);
                const uint32_t g1 = iq3s_grid[idx1];
                const uint32_t g2 = iq3s_grid[idx2];
                for (int j = 0; j < 4; ++j) {
                    out[sc_idx * 64 + half * 32 + l * 8 + j + 0] =
                        db * grid_u8_32(g1, j) * sign_f(sg[l], j + 0);
                    out[sc_idx * 64 + half * 32 + l * 8 + j + 4] =
                        db * grid_u8_32(g2, j) * sign_f(sg[l], j + 4);
                }
            }
        }
    }
    return {};
}

Result dec_iq1_s(const uint8_t* block, float* out) {
    // block_iq1_s { fp16 d; uint8_t qs[32]; uint16_t qh[8] } = 50 bytes.
    const float d = fp16_to_f32(rd16(block));
    const uint8_t* qs = block + 2;
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t qhv = rd16(block + 34 + 2 * ib);
        const float dl = d * static_cast<float>(2 * ((qhv >> 12) & 7) + 1);
        const float delta = (qhv & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = static_cast<uint32_t>(qs[4 * ib + l]) |
                                 (static_cast<uint32_t>((qhv >> (3 * l)) & 7) << 8);
            const uint64_t grid = iq1s_grid[idx];
            for (int j = 0; j < 8; ++j) {
                out[ib * 32 + l * 8 + j] = dl * (grid_i8(grid, j) + delta);
            }
        }
    }
    return {};
}

Result dec_iq1_m(const uint8_t* block, float* out) {
    // block_iq1_m { uint8_t qs[32]; uint8_t qh[16]; uint8_t scales[8] } = 56 bytes; the fp16 super-scale is packed
    // into the high nibbles of the four little-endian uint16 scale words.
    uint16_t sc[4];
    for (int k = 0; k < 4; ++k) sc[k] = rd16(block + 48 + 2 * k);
    const uint16_t scale_u16 = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                                    ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
    const float d = fp16_to_f32(scale_u16);
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t scv = sc[ib / 2];
        const float dl1 = d * static_cast<float>(2 * ((scv >> (6 * (ib % 2) + 0)) & 7) + 1);
        const float dl2 = d * static_cast<float>(2 * ((scv >> (6 * (ib % 2) + 3)) & 7) + 1);
        const uint8_t* qs = block + 4 * ib;
        const uint8_t* qh = block + 32 + 2 * ib;
        uint16_t idx[4];
        idx[0] = static_cast<uint16_t>(qs[0] | ((qh[0] << 8) & 0x700));
        idx[1] = static_cast<uint16_t>(qs[1] | ((qh[0] << 4) & 0x700));
        idx[2] = static_cast<uint16_t>(qs[2] | ((qh[1] << 8) & 0x700));
        idx[3] = static_cast<uint16_t>(qs[3] | ((qh[1] << 4) & 0x700));
        const float delta[4] = {(qh[0] & 0x08) ? -IQ1M_DELTA : IQ1M_DELTA,
                                (qh[0] & 0x80) ? -IQ1M_DELTA : IQ1M_DELTA,
                                (qh[1] & 0x08) ? -IQ1M_DELTA : IQ1M_DELTA,
                                (qh[1] & 0x80) ? -IQ1M_DELTA : IQ1M_DELTA};
        for (int l = 0; l < 4; ++l) {
            const float dl = l < 2 ? dl1 : dl2;
            const uint64_t grid = iq1s_grid[idx[l]];
            for (int j = 0; j < 8; ++j) {
                out[ib * 32 + l * 8 + j] = dl * (grid_i8(grid, j) + delta[l]);
            }
        }
    }
    return {};
}

// Reads one row scale for I8/F8_E4M3 from view.scales (or tensor_scale / 1.0 when scales is null).
float row_scale_for(const WeightView& view, int64_t row) {
    if (view.scales == nullptr) return view.tensor_scale != nullptr ? *view.tensor_scale : 1.0f;
    const uint8_t* base = static_cast<const uint8_t*>(view.scales);
    switch (weight_scale_dtype(view.flags)) {
        case kWeightFlagScaleBF16: return bf16_to_f32(rd16(base + row * 2));
        case kWeightFlagScaleF16: return fp16_to_f32(rd16(base + row * 2));
        case kWeightFlagScaleF32:
        default: return rdfloat(base + row * 4);
    }
}

Result repack_row_bytes(QuantFormat dst_fmt, int64_t cols, int64_t& out) {
    switch (dst_fmt) {
        case QuantFormat::Q8_0:
            if (cols % 32 != 0) return error("Q8_0 repack requires cols to be a multiple of 32");
            out = (cols / 32) * 34;
            return {};
        case QuantFormat::F16:
        case QuantFormat::BF16:
            out = cols * 2;
            return {};
        case QuantFormat::F32:
            out = cols * 4;
            return {};
        default:
            return refused(std::string("repack target ") + quant_format_name(dst_fmt) +
                           " is not supported by the common codec (supported: Q8_0, F16, BF16, F32)");
    }
}

inline int nearest_int(float fval) {
    const float val = fval + 12582912.0f;
    int32_t i;
    std::memcpy(&i, &val, sizeof(i));
    return (i & 0x007fffff) - 0x00400000;
}

}  // namespace

// ---- element encodings ----------------------------------------------------------------------------------------

float fp16_to_f32(uint16_t bits) { return basalt::kernels::f32_from_f16(bits); }
uint16_t f32_to_fp16(float v) { return basalt::kernels::f16_from_f32(v); }

float bf16_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_bf16(float v) {
    uint32_t x;
    std::memcpy(&x, &v, 4);
    const uint32_t abs = x & 0x7fffffffu;
    if (abs > 0x7f800000u) return static_cast<uint16_t>((x >> 16) | 0x0040u);  // quiet NaN
    if (abs == 0x7f800000u) return static_cast<uint16_t>(x >> 16);             // inf
    x += 0x7fffu + ((x >> 16) & 1u);
    return static_cast<uint16_t>(x >> 16);
}

namespace {
constexpr float kE2M1Mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
}

float e2m1_to_f32(uint8_t code) {
    const float v = kE2M1Mag[code & 7u];
    return (code & 8u) ? -v : v;
}

uint8_t f32_to_e2m1_rn(float v) {
    const float a = std::fabs(v);
    uint8_t m;
    if (a <= 0.25f) m = 0;
    else if (a < 0.75f) m = 1;
    else if (a <= 1.25f) m = 2;
    else if (a < 1.75f) m = 3;
    else if (a <= 2.5f) m = 4;
    else if (a < 3.5f) m = 5;
    else if (a <= 5.0f) m = 6;
    else m = 7;
    return static_cast<uint8_t>(m | (std::signbit(v) ? 8u : 0u));
}

float ue4m3_to_f32(uint8_t byte) {
    const uint8_t x = static_cast<uint8_t>(byte & 0x7fu);
    if (x == 0 || x == 0x7f) return 0.0f;
    const int e = (x >> 3) & 0xF, m = x & 7;
    if (e == 0) return std::ldexp(static_cast<float>(m), -9);
    return std::ldexp(1.0f + static_cast<float>(m) * 0.125f, e - 7);
}

uint8_t f32_to_ue4m3_rn(float v) {
    if (std::isnan(v) || !(v > 0.0f)) return 0;
    if (v >= 448.0f) return 126;
    int best = 0;
    float best_err = std::numeric_limits<float>::infinity();
    for (int c = 0; c < 127; ++c) {
        const float err = std::fabs(ue4m3_to_f32(static_cast<uint8_t>(c)) - v);
        if (err < best_err || (err == best_err && (c & 1) == 0 && (best & 1) != 0)) {
            best_err = err;
            best = c;
        }
    }
    return static_cast<uint8_t>(best);
}

float e4m3_to_f32(uint8_t byte) {
    const int e = (byte >> 3) & 0xF, m = byte & 7;
    if (e == 15 && m == 7) return 0.0f;  // NaN decodes as 0 (ggml convention)
    const float v = e == 0 ? std::ldexp(static_cast<float>(m), -9)
                           : std::ldexp(1.0f + static_cast<float>(m) * 0.125f, e - 7);
    return (byte & 0x80u) ? -v : v;
}

uint8_t f32_to_e4m3_rn(float v) {
    if (std::isnan(v)) return 0x7f;
    const bool neg = std::signbit(v);
    const float a = std::fabs(v);
    if (a >= 448.0f) return static_cast<uint8_t>((neg ? 0x80u : 0u) | 126u);
    int best = 0;
    float best_err = std::numeric_limits<float>::infinity();
    for (int c = 0; c < 127; ++c) {
        const float cv = e4m3_to_f32(static_cast<uint8_t>(c));
        const float err = std::fabs(cv - a);
        if (err < best_err || (err == best_err && (c & 1) == 0 && (best & 1) != 0)) {
            best_err = err;
            best = c;
        }
    }
    return static_cast<uint8_t>(best | (neg ? 0x80 : 0));
}

float ue8m0_to_f32(uint8_t byte) {
    if (byte == 0xFFu) return 0.0f;  // NaN decodes as 0 (ggml convention)
    const uint32_t bits = byte == 0 ? 0x00400000u : (static_cast<uint32_t>(byte) << 23);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint8_t f32_to_ue8m0_ceil(float v) {
    if (std::isnan(v) || !(v > 0.0f)) return 0;
    int e = static_cast<int>(std::ceil(std::log2(static_cast<double>(v))));
    if (e < -127) e = -127;
    if (e > 127) e = 127;
    return static_cast<uint8_t>(e + 127);
}

void quantize_nvfp4_block_ref(const float* x, uint8_t* block) {
    std::memset(block, 0, 36);
    for (int s = 0; s < 4; ++s) {
        const float* xb = x + 16 * s;
        float amax = 0.0f;
        for (int j = 0; j < 16; ++j) amax = std::fmax(amax, std::fabs(xb[j]));
        const float target = amax / 6.0f;
        int best_c = 0;
        float best_err = std::numeric_limits<float>::infinity();
        for (int c = 0; c < 127; ++c) {
            const float err = std::fabs(ue4m3_to_f32(static_cast<uint8_t>(c)) - target);
            if (err < best_err) {
                best_err = err;
                best_c = c;
            }
        }
        block[s] = static_cast<uint8_t>(best_c);
        const float d = ue4m3_to_f32(static_cast<uint8_t>(best_c));
        for (int j = 0; j < 16; ++j) {
            int best_q = 0;
            float q_err = std::numeric_limits<float>::infinity();
            for (int c = 0; c < 16; ++c) {
                const float err = std::fabs(e2m1_to_f32(static_cast<uint8_t>(c)) * d - xb[j]);
                if (err < q_err) {
                    q_err = err;
                    best_q = c;
                }
            }
            uint8_t& dst = block[4 + s * 8 + (j & 7)];
            dst = static_cast<uint8_t>(dst | (j < 8 ? best_q : (best_q << 4)));
        }
    }
}

// ---- block / row decoders -------------------------------------------------------------------------------------

Result dequantize_block(QuantFormat fmt, const uint8_t* block, float* out) {
    if (block == nullptr || out == nullptr) return error("dequantize_block: null pointer");
    switch (fmt) {
        case QuantFormat::F32: return dec_f32(block, out);
        case QuantFormat::F16: return dec_f16(block, out);
        case QuantFormat::BF16: return dec_bf16(block, out);
        case QuantFormat::I8: return dec_i8(block, out);
        case QuantFormat::F8_E4M3: return dec_f8(block, out);
        case QuantFormat::Q4_0: return dec_q4_0(block, out);
        case QuantFormat::Q4_1: return dec_q4_1(block, out);
        case QuantFormat::Q5_0: return dec_q5_0(block, out);
        case QuantFormat::Q5_1: return dec_q5_1(block, out);
        case QuantFormat::Q8_0: return dec_q8_0(block, out);
        case QuantFormat::Q8_1: return dec_q8_1(block, out);
        case QuantFormat::Q2_K: return dec_q2_K(block, out);
        case QuantFormat::Q3_K: return dec_q3_K(block, out);
        case QuantFormat::Q4_K: return dec_q4_K(block, out);
        case QuantFormat::Q5_K: return dec_q5_K(block, out);
        case QuantFormat::Q6_K: return dec_q6_K(block, out);
        case QuantFormat::Q8_K: return dec_q8_K(block, out);
        case QuantFormat::IQ4_NL: return dec_iq4_nl(block, out);
        case QuantFormat::IQ4_XS: return dec_iq4_xs(block, out);
        case QuantFormat::Q2_0: return dec_q2_0(block, out);
        case QuantFormat::MXFP4: return dec_mxfp4(block, out);
        case QuantFormat::NVFP4: return dec_nvfp4(block, out);
        case QuantFormat::MXFP8: return dec_mxfp8(block, out);
        case QuantFormat::IQ1_S: return dec_iq1_s(block, out);
        case QuantFormat::IQ1_M: return dec_iq1_m(block, out);
        case QuantFormat::IQ2_XXS: return dec_iq2_xxs(block, out);
        case QuantFormat::IQ2_XS: return dec_iq2_xs(block, out);
        case QuantFormat::IQ2_S: return dec_iq2_s(block, out);
        case QuantFormat::IQ3_XXS: return dec_iq3_xxs(block, out);
        case QuantFormat::IQ3_S: return dec_iq3_s(block, out);
        default:
            return refused(std::string("dequantize_block: no scalar block decoder for ") + quant_format_name(fmt));
    }
}

Result weight_row_bytes(const WeightView& view, int64_t& out_row_bytes) {
    out_row_bytes = 0;
    if (view.fmt == QuantFormat::Unknown) return refused("weight format is Unknown");
    if (view.rows <= 0 || view.cols <= 0)
        return error(std::string("invalid weight shape ") + std::to_string(view.rows) + "x" +
                     std::to_string(view.cols));
    int64_t base_row = 0;
    if (view.fmt == QuantFormat::NVFP4_PLANES) {
        if (view.rows % 128 != 0 || view.cols % 64 != 0)
            return error("NVFP4_PLANES requires rows % 128 == 0 and cols % 64 == 0");
        base_row = (view.cols / 64) * 36;
        out_row_bytes = base_row;
    } else if (int elems = 0, bytes = 0; quant_block_geometry(view.fmt, elems, bytes)) {
        if (view.cols % elems != 0)
            return error(std::string("cols ") + std::to_string(view.cols) + " is not a multiple of " +
                         std::to_string(elems) + " for " + quant_format_name(view.fmt));
        base_row = (view.cols / elems) * bytes;
        if (view.row_bytes < 0) return error("row_bytes is negative");
        if (view.row_bytes != 0 && view.row_bytes < base_row)
            return error(std::string("row_bytes ") + std::to_string(view.row_bytes) + " is smaller than the " +
                         std::to_string(base_row) + " bytes needed by one row");
        out_row_bytes = view.row_bytes != 0 ? view.row_bytes : base_row;
    } else {
        if (view.row_bytes <= 0)
            return refused(std::string("format ") + quant_format_name(view.fmt) +
                           " has no fixed block geometry; row_bytes must be set");
        base_row = view.row_bytes;
        out_row_bytes = view.row_bytes;
    }
    if (view.bytes != 0) {
        const uint64_t need = static_cast<uint64_t>(view.rows - 1) * static_cast<uint64_t>(out_row_bytes) +
                              static_cast<uint64_t>(base_row);
        if (static_cast<uint64_t>(view.bytes) < need)
            return error(std::string("view.bytes ") + std::to_string(view.bytes) + " is smaller than the " +
                         std::to_string(need) + " bytes the shape needs");
    }
    return {};
}

Result dequantize_weight_rows(const WeightView& view, float* out, int64_t row_begin, int64_t row_count) {
    if (view.data == nullptr) return error("dequantize_weight_rows: weight data pointer is null");
    if (!scalar_decoder_available(view.fmt))
        return refused(std::string("no scalar decoder for weight format ") + quant_format_name(view.fmt));
    if (view.rows <= 0 || view.cols <= 0) return error("dequantize_weight_rows: invalid shape");
    if (out == nullptr) return error("dequantize_weight_rows: output pointer is null");
    if (row_begin < 0 || row_begin >= view.rows) return error("dequantize_weight_rows: row_begin out of range");
    if (row_count < 0) row_count = view.rows - row_begin;
    if (row_count < 0 || row_begin + row_count > view.rows)
        return error("dequantize_weight_rows: row range out of bounds");
    if (row_count == 0) return {};

    const uint8_t* base = static_cast<const uint8_t*>(view.data);

    if (view.fmt == QuantFormat::NVFP4_PLANES) {
        if (view.rows % 128 != 0 || view.cols % 64 != 0)
            return error("NVFP4_PLANES requires rows % 128 == 0 and cols % 64 == 0");
        const uint64_t total = static_cast<uint64_t>(view.rows) * static_cast<uint64_t>(view.cols) / 64u * 36u;
        if (view.bytes != 0 && static_cast<uint64_t>(view.bytes) < total)
            return error("NVFP4_PLANES view.bytes is smaller than the plane buffer");
        const uint8_t* codes = base;
        const uint8_t* scales = base + static_cast<uint64_t>(view.rows) * static_cast<uint64_t>(view.cols) / 2u;
        const float ts = view.tensor_scale != nullptr ? *view.tensor_scale : 1.0f;
        const int64_t row_code_bytes = view.cols / 2;
        for (int64_t r = row_begin; r < row_begin + row_count; ++r) {
            float* dst = out + (r - row_begin) * view.cols;
            const uint8_t* rcodes = codes + r * row_code_bytes;
            for (int64_t k = 0; k < view.cols; ++k) {
                const uint8_t byte = rcodes[k >> 1];
                const uint8_t code = (k & 1) ? static_cast<uint8_t>(byte >> 4) : static_cast<uint8_t>(byte & 0x0F);
                const int64_t g = k / 16;
                const uint8_t sb = scales[basalt::kernels::nvfp4p::scale_index(r, g, view.cols)];
                dst[k] = e2m1_to_f32(code) * ue4m3_to_f32(sb) * ts;
            }
        }
        return {};
    }

    int64_t row_bytes = 0;
    Result r = weight_row_bytes(view, row_bytes);
    if (!r.ok()) return r;

    if (view.fmt == QuantFormat::I8 || view.fmt == QuantFormat::F8_E4M3) {
        for (int64_t rrow = row_begin; rrow < row_begin + row_count; ++rrow) {
            const float sc = row_scale_for(view, rrow);
            const uint8_t* src = base + static_cast<uint64_t>(rrow) * static_cast<uint64_t>(row_bytes);
            float* dst = out + (rrow - row_begin) * view.cols;
            if (view.fmt == QuantFormat::I8) {
                for (int64_t c = 0; c < view.cols; ++c)
                    dst[c] = static_cast<float>(static_cast<int8_t>(src[c])) * sc;
            } else {
                for (int64_t c = 0; c < view.cols; ++c) dst[c] = e4m3_to_f32(src[c]) * sc;
            }
        }
        return {};
    }

    int elems = 0, bytes = 0;
    if (!quant_block_geometry(view.fmt, elems, bytes))
        return refused(std::string("no fixed block geometry for ") + quant_format_name(view.fmt));
    const int64_t blocks = view.cols / elems;
    const float ts = (view.fmt == QuantFormat::NVFP4 && view.tensor_scale != nullptr) ? *view.tensor_scale : 1.0f;
    for (int64_t rrow = row_begin; rrow < row_begin + row_count; ++rrow) {
        const uint8_t* row = base + static_cast<uint64_t>(rrow) * static_cast<uint64_t>(row_bytes);
        float* dst = out + (rrow - row_begin) * view.cols;
        for (int64_t b = 0; b < blocks; ++b) {
            Result br = dequantize_block(view.fmt, row + b * bytes, dst + b * elems);
            if (!br.ok()) return br;
            if (view.fmt == QuantFormat::NVFP4 && ts != 1.0f) {
                for (int j = 0; j < elems; ++j) dst[b * elems + j] *= ts;
            }
        }
    }
    return {};
}

// ---- reference quantizers -------------------------------------------------------------------------------------

void quantize_q8_0_row(const float* x, uint8_t* out, int64_t cols) {
    for (int64_t blk = 0; blk < cols / 32; ++blk) {
        const float* xb = x + blk * 32;
        uint8_t* ob = out + blk * 34;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(xb[j]));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        wr16(ob, f32_to_fp16(d));
        for (int j = 0; j < 32; ++j) {
            long q = std::lroundf(xb[j] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            ob[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
        }
    }
}

void quantize_q8_1_row(const float* x, uint8_t* out, int64_t cols) {
    for (int64_t blk = 0; blk < cols / 32; ++blk) {
        const float* xb = x + blk * 32;
        uint8_t* ob = out + blk * 36;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(xb[j]));
        if (std::isnan(amax)) {
            wr16(ob, f32_to_fp16(amax));
            wr16(ob + 2, f32_to_fp16(amax));
            std::memset(ob + 4, 0, 32);
            continue;
        }
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        wr16(ob, f32_to_fp16(d));
        int sum = 0;
        for (int j = 0; j < 32; ++j) {
            long q = std::lroundf(xb[j] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            ob[4 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
            sum += static_cast<int>(q);
        }
        wr16(ob + 2, f32_to_fp16(static_cast<float>(sum) * d));
    }
}

void quantize_q8_K_row(const float* x, uint8_t* out, int64_t cols) {
    for (int64_t blk = 0; blk < cols / 256; ++blk) {
        const float* xb = x + blk * 256;
        uint8_t* ob = out + blk * 292;
        float max = 0.0f, amax = 0.0f;
        bool has_nan = false;
        for (int j = 0; j < 256; ++j) {
            const float ax = std::fabs(xb[j]);
            if (std::isnan(ax)) has_nan = true;
            else if (ax > amax) {
                amax = ax;
                max = xb[j];
            }
        }
        if (has_nan) {
            const float nan = std::numeric_limits<float>::quiet_NaN();
            wrfloat(ob, nan);
            std::memset(ob + 4, 0, 256 + 32);
            continue;
        }
        if (amax == 0.0f) {
            wrfloat(ob, 0.0f);
            std::memset(ob + 4, 0, 256 + 32);
            continue;
        }
        const float iscale = -127.0f / max;
        int8_t qs[256];
        int16_t bsums[16];
        for (int j = 0; j < 256; ++j) {
            int v = nearest_int(iscale * xb[j]);
            if (v > 127) v = 127;
            if (v < -128) v = -128;
            qs[j] = static_cast<int8_t>(v);
        }
        for (int g = 0; g < 16; ++g) {
            int sum = 0;
            for (int i = 0; i < 16; ++i) sum += qs[g * 16 + i];
            bsums[g] = static_cast<int16_t>(sum);
        }
        const float d = 1.0f / iscale;
        wrfloat(ob, d);
        std::memcpy(ob + 4, qs, 256);
        std::memcpy(ob + 260, bsums, 32);
    }
}

// ---- load-time repack -----------------------------------------------------------------------------------------

Result repacked_bytes(QuantFormat dst_fmt, int64_t rows, int64_t cols, uint64_t& out_bytes) {
    out_bytes = 0;
    if (rows <= 0 || cols <= 0) return error("repacked_bytes: invalid shape");
    int64_t per_row = 0;
    Result r = repack_row_bytes(dst_fmt, cols, per_row);
    if (!r.ok()) return r;
    out_bytes = static_cast<uint64_t>(rows) * static_cast<uint64_t>(per_row);
    return {};
}

Result repack_to_host(const WeightView& src, QuantFormat dst_fmt, void* dst, uint64_t dst_bytes, void** allocated,
                      uint64_t* out_bytes, WeightPlan* out_plan) {
    if (allocated != nullptr) *allocated = nullptr;
    if (out_bytes != nullptr) *out_bytes = 0;
    if (src.data == nullptr) return error("repack_to_host: source data pointer is null");
    if (src.rows <= 0 || src.cols <= 0) return error("repack_to_host: invalid source shape");
    if (!scalar_decoder_available(src.fmt))
        return refused(std::string("cannot repack ") + quant_format_name(src.fmt) +
                       ": the common codec has no scalar decoder for it");
    int64_t per_row = 0;
    Result rr = repack_row_bytes(dst_fmt, src.cols, per_row);
    if (!rr.ok()) return rr;
    const uint64_t need = static_cast<uint64_t>(src.rows) * static_cast<uint64_t>(per_row);

    uint8_t* buf = nullptr;
    bool owned = false;
    if (dst == nullptr) {
        if (out_plan == nullptr) return error("repack_to_host: out_plan is required when dst is null");
        buf = new (std::nothrow) uint8_t[static_cast<size_t>(need)];
        if (buf == nullptr) return error("repack_to_host: out of memory");
        owned = true;
    } else {
        if (dst_bytes < need) {
            return error(std::string("repack_to_host: dst_bytes ") + std::to_string(dst_bytes) + " < needed " +
                         std::to_string(need));
        }
        buf = static_cast<uint8_t*>(dst);
    }

    std::vector<float> row(static_cast<size_t>(src.cols));
    for (int64_t r = 0; r < src.rows; ++r) {
        Result dr = dequantize_weight_rows(src, row.data(), r, 1);
        if (!dr.ok()) {
            if (owned) delete[] buf;
            return dr;
        }
        uint8_t* dst_row = buf + static_cast<uint64_t>(r) * static_cast<uint64_t>(per_row);
        switch (dst_fmt) {
            case QuantFormat::Q8_0:
                quantize_q8_0_row(row.data(), dst_row, src.cols);
                break;
            case QuantFormat::F16:
                for (int64_t c = 0; c < src.cols; ++c)
                    wr16(dst_row + c * 2, f32_to_fp16(row[static_cast<size_t>(c)]));
                break;
            case QuantFormat::BF16:
                for (int64_t c = 0; c < src.cols; ++c)
                    wr16(dst_row + c * 2, f32_to_bf16(row[static_cast<size_t>(c)]));
                break;
            case QuantFormat::F32:
                std::memcpy(dst_row, row.data(), static_cast<size_t>(src.cols) * 4);
                break;
            default:
                if (owned) delete[] buf;
                return refused(std::string("repack target ") + quant_format_name(dst_fmt) + " unsupported");
        }
    }

    if (out_plan != nullptr) {
        *out_plan = WeightPlan{};
        out_plan->source_fmt = src.fmt;
        out_plan->device_fmt = dst_fmt;
        out_plan->data = buf;
        out_plan->rows = src.rows;
        out_plan->cols = src.cols;
        out_plan->row_bytes = per_row;
        out_plan->backend_tag = kWeightTagRepack;
        out_plan->repacked = owned ? buf : nullptr;
        out_plan->repacked_bytes = owned ? need : 0;
        out_plan->flags = kWeightFlagRepacked;
    }
    if (allocated != nullptr) *allocated = owned ? buf : nullptr;
    if (out_bytes != nullptr) *out_bytes = need;
    return {};
}

void free_repacked(void* p) { delete[] static_cast<uint8_t*>(p); }

}  // namespace basalt::backend::codec
