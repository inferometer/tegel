// src/backend/common/cpu_expert_rows_kq.cpp - AVX2 rows of the K types: Q4_K.
#if defined(__x86_64__) || defined(_M_X64)
#include "backend/common/cpu_expert_rows.hpp"

namespace basalt::backend::common {
namespace {

constexpr NibbleFloats kQ4Unsigned({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});

struct Q4_KDec {
    static constexpr int kElems = 256, kBytes = 144;
    struct Block {
        alignas(32) float scale[8], minv[8];
        Block(const NoTables&, const uint8_t* blk) {
            // Six bits each: the first four in place, the last four from a nibble and the top bits of the first.
            const uint32_t a = u32(blk + 4), b = u32(blk + 8), c = u32(blk + 12);
            const auto six = [](uint32_t first, uint32_t nibbles) {
                const uint32_t last = (nibbles & 0x0F0F0F0Fu) | ((first >> 2) & 0x30303030u);
                return (first & 0x3F3F3F3Fu) | (static_cast<uint64_t>(last) << 32);
            };
            _mm256_store_ps(scale, _mm256_mul_ps(_mm256_set1_ps(half_to_f32(u16(blk))), bytes_ps(six(a, c))));
            _mm256_store_ps(minv, _mm256_mul_ps(_mm256_set1_ps(half_to_f32(u16(blk + 2))), bytes_ps(six(b, c >> 4))));
        }
    };
    static inline void group(const NoTables&, const Block& k, const uint8_t* blk, int i, Group& g) {
        const __m256 scale = _mm256_broadcast_ss(&k.scale[i]), minv = _mm256_broadcast_ss(&k.minv[i]);
        const uint8_t* q = blk + 16 + static_cast<size_t>(i >> 1) * 32;
        __m256i raw = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q)),
                                                  _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7));
        if (i & 1) raw = _mm256_srli_epi16(raw, 4);
        nibble_floats(_mm256_and_si256(raw, _mm256_set1_epi8(0x0F)), kQ4Unsigned, g);
        four([&](int l) { g.v[l] = _mm256_fmsub_ps(scale, g.v[l], minv); });
    }
};

}  // namespace

bool cpu_expert_rows_kq(QuantFormat fmt, const RowJob& job) {
    switch (fmt) {
        case QuantFormat::Q4_K: return rows_impl<Q4_KDec>(NoTables{}, job);
        default: return false;
    }
}

}  // namespace basalt::backend::common
#endif
