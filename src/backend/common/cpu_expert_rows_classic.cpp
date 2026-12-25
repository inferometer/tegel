// src/backend/common/cpu_expert_rows_classic.cpp - AVX2 rows of the types with blocks of 32 weights: Q4_0 and Q8_0.
#if defined(__x86_64__) || defined(_M_X64)
#include "backend/common/cpu_expert_rows.hpp"

namespace basalt::backend::common {
namespace {

constexpr NibbleFloats kQ4Signed({-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7});

inline __m256 i8_ps(__m128i low8) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(low8)); }

inline void group_i8(__m128i a, __m128i b, __m256 scale, Group& g) {
    g.v[0] = _mm256_mul_ps(i8_ps(a), scale);
    g.v[1] = _mm256_mul_ps(i8_ps(_mm_srli_si128(a, 8)), scale);
    g.v[2] = _mm256_mul_ps(i8_ps(b), scale);
    g.v[3] = _mm256_mul_ps(i8_ps(_mm_srli_si128(b, 8)), scale);
}

struct Q4_0Dec {
    static constexpr int kElems = 32, kBytes = 18;
    using Block = BlockScale;
    static inline void group(const NoTables&, const Block& k, const uint8_t* blk, int, Group& g) {
        nibble_floats(nibble_codes(blk + 2), kQ4Signed, g);
        scale_group(k.d, g);
    }
};

struct Q8_0Dec {
    static constexpr int kElems = 32, kBytes = 34;
    using Block = BlockScale;
    static inline void group(const NoTables&, const Block& k, const uint8_t* blk, int, Group& g) {
        group_i8(load16(blk + 2), load16(blk + 18), k.d, g);
    }
};

}  // namespace

bool cpu_expert_rows_classic(QuantFormat fmt, const RowJob& job) {
    switch (fmt) {
        case QuantFormat::Q4_0: return rows_impl<Q4_0Dec>(NoTables{}, job);
        case QuantFormat::Q8_0: return rows_impl<Q8_0Dec>(NoTables{}, job);
        default: return false;
    }
}

}  // namespace basalt::backend::common
#endif
