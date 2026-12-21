// src/backend/common/codec/kv_reference.cpp - scalar reference encode/decode of KV cache cells (f32/fp16/int8).
#include "backend/common/codec/codec.hpp"

#include <cmath>
#include <cstring>
#include <string>

namespace basalt::backend::codec {

namespace {

inline void wr16(uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2); }
inline uint16_t rd16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}
inline void wrfloat(uint8_t* p, float v) { std::memcpy(p, &v, 4); }
inline float rdfloat(const uint8_t* p) {
    float v;
    std::memcpy(&v, p, 4);
    return v;
}

Result validate_view(const KvCacheView& kv, int64_t cells, bool need_scales) {
    if (cells < 0) return error("kv_reference: cells is negative");
    if (kv.format != KvFormat::F32 && kv.format != KvFormat::F16 && kv.format != KvFormat::INT8)
        return refused(std::string("scalar KV reference supports f32/fp16/int8 only, not ") +
                       kv_format_name(kv.format));
    if (cells == 0) return {};
    if (kv.n_kv <= 0 || kv.head_dim <= 0) return error("kv_reference: invalid n_kv/head_dim");
    if (kv.k == nullptr || kv.v == nullptr) return error("kv_reference: null k/v buffer");
    if (kv.cell_stride != 0)
        return not_implemented("scalar KV reference requires cell_stride == 0 (packed cells)");
    if (kv.cell0 < 0) return error("kv_reference: negative cell0");
    if (kv.cell0_dev != nullptr) return not_implemented("scalar KV reference requires a host cell0");
    if (kv.capacity > 0 && kv.cell0 + cells > kv.capacity)
        return refused("scalar KV reference: cell range exceeds capacity (ring wrap unsupported)");
    if (kv.far.from != INT64_MAX)
        return not_implemented("scalar KV reference does not support a far KV split");
    if (kv.format == KvFormat::INT8) {
        if (kv.head_dim % 64 != 0)
            return refused("int8 KV requires head_dim to be a multiple of 64 (per-64-value scales)");
        if (need_scales && (kv.k_scales == nullptr || kv.v_scales == nullptr))
            return error("int8 KV requires k_scales/v_scales buffers");
    }
    return {};
}

int64_t half_cell_offset(const KvCacheView& kv, int64_t cell_index, int64_t head, int64_t elem_bytes) {
    const int64_t cell_abs = kv.cell0 + cell_index;
    return (cell_abs * kv.n_kv + head) * kv.head_dim * elem_bytes;
}

int64_t scale_offset(const KvCacheView& kv, int64_t cell_index, int64_t head) {
    const int64_t cell_abs = kv.cell0 + cell_index;
    const int64_t groups = kv.head_dim / 64;
    return (cell_abs * kv.n_kv + head) * groups * 2;  // fp16 scales, 2 bytes each
}

Result encode_half(const KvCacheView& kv, void* codes, void* scales, const float* src, int64_t cells) {
    if (cells == 0) return {};
    const int64_t row_elems = kv.n_kv * kv.head_dim;
    if (kv.format == KvFormat::F32) {
        uint8_t* dst = static_cast<uint8_t*>(codes);
        for (int64_t i = 0; i < cells; ++i) {
            for (int64_t h = 0; h < kv.n_kv; ++h) {
                const float* s = src + i * row_elems + h * kv.head_dim;
                uint8_t* d = dst + half_cell_offset(kv, i, h, 4);
                for (int64_t k = 0; k < kv.head_dim; ++k) wrfloat(d + k * 4, s[k]);
            }
        }
        return {};
    }
    if (kv.format == KvFormat::F16) {
        uint8_t* dst = static_cast<uint8_t*>(codes);
        for (int64_t i = 0; i < cells; ++i) {
            for (int64_t h = 0; h < kv.n_kv; ++h) {
                const float* s = src + i * row_elems + h * kv.head_dim;
                uint8_t* d = dst + half_cell_offset(kv, i, h, 2);
                for (int64_t k = 0; k < kv.head_dim; ++k) wr16(d + k * 2, f32_to_fp16(s[k]));
            }
        }
        return {};
    }
    // INT8: int8 codes + one fp16 scale per 64 values (amax / 127), matching gqa_attn KvInt8's layout.
    int8_t* dst = static_cast<int8_t*>(codes);
    uint8_t* sc = static_cast<uint8_t*>(scales);
    for (int64_t i = 0; i < cells; ++i) {
        for (int64_t h = 0; h < kv.n_kv; ++h) {
            const float* s = src + i * row_elems + h * kv.head_dim;
            int8_t* dc = dst + half_cell_offset(kv, i, h, 1);
            uint8_t* ds = sc + scale_offset(kv, i, h);
            for (int64_t g = 0; g < kv.head_dim / 64; ++g) {
                const float* sg = s + g * 64;
                float amax = 0.0f;
                for (int k = 0; k < 64; ++k) amax = std::fmax(amax, std::fabs(sg[k]));
                const uint16_t sb = f32_to_fp16(amax / 127.0f);
                wr16(ds + g * 2, sb);
                const float d = fp16_to_f32(sb);
                for (int k = 0; k < 64; ++k) {
                    long q = 0;
                    if (d > 0.0f) {
                        q = std::lroundf(sg[k] / d);
                        if (q > 127) q = 127;
                        if (q < -127) q = -127;
                    }
                    dc[g * 64 + k] = static_cast<int8_t>(q);
                }
            }
        }
    }
    return {};
}

Result decode_half(const KvCacheView& kv, const void* codes, const void* scales, float* dst, int64_t cells) {
    if (cells == 0) return {};
    const int64_t row_elems = kv.n_kv * kv.head_dim;
    if (kv.format == KvFormat::F32) {
        const uint8_t* src = static_cast<const uint8_t*>(codes);
        for (int64_t i = 0; i < cells; ++i) {
            for (int64_t h = 0; h < kv.n_kv; ++h) {
                const uint8_t* s = src + half_cell_offset(kv, i, h, 4);
                float* d = dst + i * row_elems + h * kv.head_dim;
                for (int64_t k = 0; k < kv.head_dim; ++k) d[k] = rdfloat(s + k * 4);
            }
        }
        return {};
    }
    if (kv.format == KvFormat::F16) {
        const uint8_t* src = static_cast<const uint8_t*>(codes);
        for (int64_t i = 0; i < cells; ++i) {
            for (int64_t h = 0; h < kv.n_kv; ++h) {
                const uint8_t* s = src + half_cell_offset(kv, i, h, 2);
                float* d = dst + i * row_elems + h * kv.head_dim;
                for (int64_t k = 0; k < kv.head_dim; ++k) d[k] = fp16_to_f32(rd16(s + k * 2));
            }
        }
        return {};
    }
    const int8_t* src = static_cast<const int8_t*>(codes);
    const uint8_t* sc = static_cast<const uint8_t*>(scales);
    for (int64_t i = 0; i < cells; ++i) {
        for (int64_t h = 0; h < kv.n_kv; ++h) {
            const int8_t* s = src + half_cell_offset(kv, i, h, 1);
            const uint8_t* ss = sc + scale_offset(kv, i, h);
            float* d = dst + i * row_elems + h * kv.head_dim;
            for (int64_t g = 0; g < kv.head_dim / 64; ++g) {
                const float scale = fp16_to_f32(rd16(ss + g * 2));
                for (int k = 0; k < 64; ++k) d[g * 64 + k] = static_cast<float>(s[g * 64 + k]) * scale;
            }
        }
    }
    return {};
}

}  // namespace

Result kv_encode_pair_host(const KvCacheView& kv, const float* k_src, const float* v_src, int64_t cells) {
    Result r = validate_view(kv, cells, false);
    if (!r.ok()) return r;
    if (cells == 0) return {};
    if (k_src == nullptr || v_src == nullptr) return error("kv_encode_pair_host: null source pointer");
    r = encode_half(kv, kv.k, kv.k_scales, k_src, cells);
    if (!r.ok()) return r;
    return encode_half(kv, kv.v, kv.v_scales, v_src, cells);
}

Result kv_decode_pair_host(const KvCacheView& kv, float* k_dst, float* v_dst, int64_t cells) {
    Result r = validate_view(kv, cells, true);
    if (!r.ok()) return r;
    if (cells == 0) return {};
    if (k_dst == nullptr || v_dst == nullptr) return error("kv_decode_pair_host: null destination pointer");
    r = decode_half(kv, kv.k, kv.k_scales, k_dst, cells);
    if (!r.ok()) return r;
    return decode_half(kv, kv.v, kv.v_scales, v_dst, cells);
}

}  // namespace basalt::backend::codec
