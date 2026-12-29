// src/backend/common/cpu_expert_rows_int16.cpp - see cpu_int16_rows.hpp.  Built with the AVX2 flags; nothing here runs before
// int16_rows_take() has asked the processor.
#include "backend/common/cpu_int16_rows.hpp"

#include "backend/common/lowbit_decode.hpp"
#include "basalt/platform/compiler.hpp"

#include <algorithm>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include "backend/common/cpu_expert_rows.hpp"
#endif

namespace basalt::backend::common {

namespace {
constexpr int kGroup = 32, kSpan = 256;
}

int64_t int16_row_bytes(int cols) { return (static_cast<int64_t>(cols) * 2 + cols / kGroup * 12 + 63) / 64 * 64; }

Int16Row int16_row_at(void* p, int cols) {
    const auto codes = static_cast<int16_t*>(p);
    const auto d = reinterpret_cast<float*>(codes + cols);
    return {codes, d, reinterpret_cast<int32_t*>(d + cols / kGroup)};
}

#if defined(__x86_64__) || defined(_M_X64)

namespace {

constexpr int kMost = 32639;

/// A span's eight groups as signed bytes in element order, and by group whole factors of its halves, whole minima of its
/// halves, and the steps of both.
struct Span {
    __m256i w[8];
    alignas(32) int32_t f[2][8], least[2][8];
    __m256 unit, unit_min;
};

inline __m256 all(float v) { return _mm256_set1_ps(v); }
inline int32_t odd(uint32_t k) { return static_cast<int32_t>(2 * (k & 15u) + 1); }
inline __m256i shifted(const uint8_t* p, int by) { return _mm256_srl_epi16(load32(p), _mm_cvtsi32_si128(by)); }
inline __m256i masked(__m256i v, int mask) { return _mm256_and_si256(v, _mm256_set1_epi8(static_cast<char>(mask))); }

/// g with the sign of each byte whose bit of `signs` stands, byte j by bit j.
inline __m256i with_signs(__m256i g, uint32_t signs) {
    const __m256i of = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
    const __m256i minus = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(signs)), of), bit), bit);
    return _mm256_sub_epi8(_mm256_xor_si256(g, minus), minus);
}
/// Four times seven signs from the bottom of `v` on, each seven with its eighth.
inline uint32_t signs_of7(uint32_t v) {
    const auto eight = [&](int l) { return static_cast<uint32_t>(ksigns_iq2xs[(v >> (7 * l)) & 127u]) << (8 * l); };
    return eight(0) | eight(1) | eight(2) | eight(3);
}
template <typename At>
inline __m256i four_eights(At at) {
    return _mm256_setr_epi64x(static_cast<long long>(at(0)), static_cast<long long>(at(1)), static_cast<long long>(at(2)), static_cast<long long>(at(3)));
}
template <typename At>
inline __m256i eight_fours(At at) {
    const auto of = [&](int i) { return static_cast<int>(at(i)); };
    return _mm256_setr_epi32(of(0), of(1), of(2), of(3), of(4), of(5), of(6), of(7));
}
/// Eight times the codebook's -1, 0 and 1, and `more` (one more or one less).
inline __m256i iq1_values(__m256i grid, __m256i more) { return _mm256_add_epi8(_mm256_and_si256(_mm256_slli_epi16(grid, 3), _mm256_set1_epi8(-8)), more); }

/// read(b, s): the span at b. For blocks of 32 values read(b, g, s): group g from its block at b; returns its step.
template <QuantFormat F>
struct Reader;

template <>
struct Reader<QuantFormat::IQ1_S> {
    static constexpr int kElems = 256, kBytes = 50;
    static constexpr bool kHalves = false, kMin = false;
    static void read(const uint8_t* b, Span& s) {
        s.unit = all(half_to_f32(u16(b)) * 0.125f);
        for (int g = 0; g < 8; ++g) {
            const uint32_t h = u16(b + 34 + 2 * g);
            const __m256i grid = four_eights([&](int l) { return iq1s_grid[b[2 + 4 * g + l] | (((h >> (3 * l)) & 7u) << 8)]; });
            s.w[g] = iq1_values(grid, _mm256_set1_epi8((h & 0x8000u) != 0 ? -1 : 1)), s.f[0][g] = odd((h >> 12) & 7u);
        }
    }
};
template <>
struct Reader<QuantFormat::IQ1_M> {
    static constexpr int kElems = 256, kBytes = 56;
    static constexpr bool kHalves = true, kMin = false;
    static void read(const uint8_t* b, Span& s) {
        s.unit = all(half_to_f32(basalt::backend::lowbit::iq1m_scale(b + 48)) * 0.125f);
        for (int g = 0; g < 8; ++g) {
            const uint32_t h = u16(b + 32 + 2 * g), scales = static_cast<uint32_t>(u16(b + 48 + 2 * (g >> 1))) >> (6 * (g & 1));
            const __m256i grid = four_eights([&](int l) { return iq1s_grid[b[4 * g + l] | (((h >> (4 * l)) & 7u) << 8)]; });
            s.w[g] = iq1_values(grid, four_eights([&](int l) { return ((h >> (4 * l)) & 8u) != 0 ? ~uint64_t{0} : 0x0101010101010101ull; }));
            s.f[0][g] = odd(scales & 7u), s.f[1][g] = odd((scales >> 3) & 7u);
        }
    }
};
template <>
struct Reader<QuantFormat::IQ2_XXS> {
    static constexpr int kElems = 256, kBytes = 66;
    static constexpr bool kHalves = false, kMin = false;
    static void read(const uint8_t* b, Span& s) {
        s.unit = all(half_to_f32(u16(b)) * 0.125f);
        for (int g = 0; g < 8; ++g) {
            const uint8_t* q = b + 2 + 8 * g;
            const uint32_t aux = u32(q + 4);
            s.w[g] = with_signs(four_eights([&](int l) { return iq2xxs_grid[q[l]]; }), signs_of7(aux)), s.f[0][g] = odd(aux >> 28);
        }
    }
};
template <>
struct Reader<QuantFormat::IQ2_XS> {
    static constexpr int kElems = 256, kBytes = 74;
    static constexpr bool kHalves = true, kMin = false;
    static void read(const uint8_t* b, Span& s) {
        s.unit = all(half_to_f32(u16(b)) * 0.125f);
        for (int g = 0; g < 8; ++g) {
            const uint64_t q = u64(b + 2 + 8 * g);
            const auto one = [&](int l) { return static_cast<uint32_t>(q >> (16 * l)) & 0xFFFFu; };
            const uint32_t sevens = (one(0) >> 9) | ((one(1) >> 9) << 7) | ((one(2) >> 9) << 14) | ((one(3) >> 9) << 21), scales = b[66 + g];
            s.w[g] = with_signs(four_eights([&](int l) { return iq2xs_grid[one(l) & 511u]; }), signs_of7(sevens));
            s.f[0][g] = odd(scales), s.f[1][g] = odd(scales >> 4);
        }
    }
};
template <>
struct Reader<QuantFormat::IQ2_S> {
    static constexpr int kElems = 256, kBytes = 82;
    static constexpr bool kHalves = true, kMin = false;
    static void read(const uint8_t* b, Span& s) {
        s.unit = all(half_to_f32(u16(b)) * 0.125f);
        for (int g = 0; g < 8; ++g) {
            const uint8_t* q = b + 2 + 4 * g;
            const uint32_t high = b[66 + g], scales = b[74 + g];
            s.w[g] = with_signs(four_eights([&](int l) { return iq2s_grid[q[l] | ((high << (8 - 2 * l)) & 0x300u)]; }), u32(b + 34 + 4 * g));
            s.f[0][g] = odd(scales), s.f[1][g] = odd(scales >> 4);
        }
    }
};
template <>
struct Reader<QuantFormat::IQ3_XXS> {
    static constexpr int kElems = 256, kBytes = 98;
    static constexpr bool kHalves = false, kMin = false;
    static void read(const uint8_t* b, Span& s) {
        s.unit = all(half_to_f32(u16(b)) * 0.25f);
        for (int g = 0; g < 8; ++g) {
            const uint8_t* q = b + 2 + 8 * g;
            const uint32_t aux = u32(b + 66 + 4 * g);
            s.w[g] = with_signs(eight_fours([&](int i) { return iq3xxs_grid[q[i]]; }), signs_of7(aux)), s.f[0][g] = odd(aux >> 28);
        }
    }
};
template <>
struct Reader<QuantFormat::IQ3_S> {
    static constexpr int kElems = 256, kBytes = 110;
    static constexpr bool kHalves = false, kMin = false;
    static void read(const uint8_t* b, Span& s) {
        s.unit = all(half_to_f32(u16(b)));
        for (int g = 0; g < 8; ++g) {
            const uint8_t* q = b + 2 + 8 * g;
            const uint32_t high = b[66 + g];
            s.w[g] = with_signs(eight_fours([&](int i) { return iq3s_grid[q[i] | ((high << (8 - i)) & 256u)]; }), u32(b + 74 + 4 * g));
            s.f[0][g] = odd(static_cast<uint32_t>(b[106 + (g >> 1)]) >> (4 * (g & 1)));
        }
    }
};

alignas(16) constexpr int8_t kIq4Values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
inline __m256i iq4_values(const uint8_t* q) { return _mm256_shuffle_epi8(byte_table(reinterpret_cast<const uint8_t*>(kIq4Values)), split_nibbles(q)); }

template <>
struct Reader<QuantFormat::IQ4_XS> {
    static constexpr int kElems = 256, kBytes = 136;
    static constexpr bool kHalves = false, kMin = false;
    static void read(const uint8_t* b, Span& s) {
        s.unit = all(half_to_f32(u16(b)));
        const uint32_t high = u16(b + 2), low = u32(b + 4);
        for (int g = 0; g < 8; ++g) {
            s.w[g] = iq4_values(b + 8 + 16 * g);
            s.f[0][g] = static_cast<int32_t>(((low >> (4 * g)) & 15u) | (((high >> (2 * g)) & 3u) << 4)) - 32;
        }
    }
};
template <>
struct Reader<QuantFormat::IQ4_NL> {
    static constexpr int kElems = 32, kBytes = 18;
    static constexpr bool kHalves = false, kMin = false;
    static float read(const uint8_t* b, int g, Span& s) { return s.w[g] = iq4_values(b + 2), half_to_f32(u16(b)); }
};
template <>
struct Reader<QuantFormat::Q8_0> {
    static constexpr int kElems = 32, kBytes = 34;
    static constexpr bool kHalves = false, kMin = false;
    static float read(const uint8_t* b, int g, Span& s) { return s.w[g] = load32(b + 2), half_to_f32(u16(b)); }
};

template <bool Five>
struct ReaderK45 {
    static constexpr int kElems = 256, kBytes = Five ? 176 : 144;
    static constexpr bool kHalves = false, kMin = true;
    static void read(const uint8_t* b, Span& s) {
        s.unit = all(half_to_f32(u16(b))), s.unit_min = all(half_to_f32(u16(b + 2)));
        const uint8_t* six = b + 4;   // scales and minima of groups 0 to 3 with two bits of 4 to 7 above them, then nibbles
        for (int g = 0; g < 8; ++g) {
            const uint32_t scale = six[g & 3], least = six[4 + (g & 3)], low = six[8 + (g & 3)];
            s.f[0][g] = static_cast<int32_t>(g < 4 ? scale & 63u : (low & 15u) | ((scale >> 6) << 4));
            s.least[0][g] = s.least[1][g] = static_cast<int32_t>(g < 4 ? least & 63u : (low >> 4) | ((least >> 6) << 4));
            s.w[g] = masked(shifted(b + (Five ? 48 : 16) + 32 * (g >> 1), 4 * (g & 1)), 15);
            if constexpr (Five) s.w[g] = _mm256_or_si256(s.w[g], _mm256_slli_epi16(masked(shifted(b + 16, g), 1), 4));
        }
    }
};
template <>
struct Reader<QuantFormat::Q4_K> : ReaderK45<false> {};
template <>
struct Reader<QuantFormat::Q5_K> : ReaderK45<true> {};
template <>
struct Reader<QuantFormat::Q6_K> {
    static constexpr int kElems = 256, kBytes = 210;
    static constexpr bool kHalves = true, kMin = false;
    static void read(const uint8_t* b, Span& s) {
        s.unit = all(half_to_f32(u16(b + 208)));
        for (int g = 0; g < 8; ++g) {
            const __m256i low = masked(shifted(b + 64 * (g >> 2) + 32 * (g & 1), 4 * ((g >> 1) & 1)), 15);
            const __m256i high = _mm256_slli_epi16(masked(shifted(b + 128 + 32 * (g >> 2), 2 * (g & 3)), 3), 4);
            s.w[g] = _mm256_sub_epi8(_mm256_or_si256(low, high), _mm256_set1_epi8(32));
            s.f[0][g] = static_cast<int8_t>(b[192 + 2 * g]), s.f[1][g] = static_cast<int8_t>(b[193 + 2 * g]);
        }
    }
};
template <>
struct Reader<QuantFormat::Q3_K> {
    static constexpr int kElems = 256, kBytes = 110;
    static constexpr bool kHalves = true, kMin = false;
    static void read(const uint8_t* b, Span& s) {
        s.unit = all(half_to_f32(u16(b + 108)));
        for (int g = 0; g < 8; ++g) {
            const __m256i low = masked(shifted(b + 32 + 32 * (g >> 2), 2 * (g & 3)), 3), top = _mm256_slli_epi16(masked(shifted(b, g), 1), 2);
            s.w[g] = _mm256_sub_epi8(_mm256_or_si256(low, top), _mm256_set1_epi8(4));
            for (int h = 0; h < 2; ++h) {
                const int j = 2 * g + h;
                const uint32_t four = j < 8 ? b[96 + j] & 15u : static_cast<uint32_t>(b[88 + j]) >> 4;
                s.f[h][g] = static_cast<int32_t>(four | (((static_cast<uint32_t>(b[104 + (j & 3)]) >> (2 * (j >> 2))) & 3u) << 4)) - 32;
            }
        }
    }
};
template <>
struct Reader<QuantFormat::Q2_K> {
    static constexpr int kElems = 256, kBytes = 84;
    static constexpr bool kHalves = true, kMin = true;
    static void read(const uint8_t* b, Span& s) {
        s.unit = all(half_to_f32(u16(b + 80))), s.unit_min = all(half_to_f32(u16(b + 82)));
        for (int g = 0; g < 8; ++g) {
            s.w[g] = masked(shifted(b + 16 + 32 * (g >> 2), 2 * (g & 3)), 3);
            for (int h = 0; h < 2; ++h) s.f[h][g] = b[2 * g + h] & 15, s.least[h][g] = b[2 * g + h] >> 4;
        }
    }
};

/// The lanes' sums of eight vectors, in their order.
inline __m256i sums_of(const __m256i (&v)[8]) {
    const __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
    const __m256i b = _mm256_hadd_epi32(_mm256_hadd_epi32(v[4], v[5]), _mm256_hadd_epi32(v[6], v[7]));
    return _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
}
/// Half the chains, the eight of four spans each, added by neighbours five times.
inline float half_sum(const __m256* c) {
    const __m128 spans = halves_ps(_mm256_hadd_ps(_mm256_hadd_ps(c[0], c[1]), _mm256_hadd_ps(c[2], c[3]))), pairs = _mm_hadd_ps(spans, spans);
    return _mm_cvtss_f32(_mm_hadd_ps(pairs, pairs));
}
inline __m256 whole_floats(const int32_t (&v)[8]) { return _mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(v))); }

/// One row of weights with T tokens.
template <class R, int T>
void row_int16(const uint8_t* row, int cols, const Int16Row* x, float* const* out, int r) {
    __m256 chain[T][8];
    for (auto& of : chain)
        for (__m256& c : of) c = _mm256_setzero_ps();
    Span s;
    const int groups = cols / kGroup;
    for (int sp = 0; 8 * sp < groups; ++sp) {
        const int here = std::min(8, groups - 8 * sp);   // fewer than eight only for blocks of 32 values, at a row's end
        const uint8_t* b = row + static_cast<ptrdiff_t>(sp) * (kSpan / R::kElems) * R::kBytes;
        if constexpr (R::kElems == kSpan) {
            fetch_ahead<R>(b, sp);
            R::read(b, s);
        } else {
            alignas(32) float unit[8] = {};
            for (int g = 0; g < here; ++g) fetch_ahead<R>(b + g * R::kBytes, g), unit[g] = R::read(b + g * R::kBytes, g, s);
            for (int g = here; g < 8; ++g) s.w[g] = _mm256_setzero_si256();
            s.unit = _mm256_load_ps(unit);
        }
        for (int t = 0; t < T; ++t) {
            __m256i a[8], z[8];
            for (int g = 0; g < 8; ++g) {
                const auto* c = reinterpret_cast<const __m256i*>(x[t].codes + kSpan * sp + kGroup * std::min(g, here - 1));
                a[g] = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(s.w[g])), _mm256_loadu_si256(c));
                z[g] = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(s.w[g], 1)), _mm256_loadu_si256(c + 1));
                if constexpr (!R::kHalves) a[g] = _mm256_add_epi32(a[g], z[g]);
            }
            __m256 d = _mm256_setzero_ps();
            if (here == 8) d = _mm256_loadu_ps(x[t].d + 8 * sp);
            else std::memcpy(&d, x[t].d + 8 * sp, static_cast<size_t>(here) * sizeof(float));
            __m256 whole = _mm256_cvtepi32_ps(sums_of(a));
            if constexpr (R::kElems == kSpan) whole = _mm256_mul_ps(whole_floats(s.f[0]), whole);
            if constexpr (R::kHalves) whole = _mm256_fmadd_ps(whole_floats(s.f[1]), _mm256_cvtepi32_ps(sums_of(z)), whole);
            __m256& c = chain[t][sp & 7];
            c = _mm256_fmadd_ps(_mm256_mul_ps(s.unit, d), whole, c);
            if constexpr (R::kMin) {
                const auto* sums = reinterpret_cast<const __m256i*>(x[t].sums + 16 * sp);
                const __m256 u = _mm256_castsi256_ps(_mm256_loadu_si256(sums)), v = _mm256_castsi256_ps(_mm256_loadu_si256(sums + 1));
                const __m256i first = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(u, v, 0x88)), 0xD8);
                const __m256i last = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(u, v, 0xDD)), 0xD8);
                const __m256i lower = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(s.least[0])), first),
                                                       _mm256_mullo_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(s.least[1])), last));
                c = _mm256_fnmadd_ps(_mm256_mul_ps(s.unit_min, d), _mm256_cvtepi32_ps(lower), c);
            }
        }
    }
    for (int t = 0; t < T; ++t) {
        const __m256* c = chain[t];
        out[t][r] = half_sum(c) + half_sum(c + 4);
    }
}

template <QuantFormat F>
void rows_of_type(const uint8_t* w, int64_t row_bytes, int cols, const Int16Row* x, int nt, float* const* out, int rows) {
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = w + static_cast<int64_t>(r) * row_bytes;
        int t = 0;
        for (; t + 1 < nt; t += 2) row_int16<Reader<F>, 2>(row, cols, x + t, out + t, r);
        if (t < nt) row_int16<Reader<F>, 1>(row, cols, x + t, out + t, r);
    }
}

using RowsFn = void (*)(const uint8_t*, int64_t, int, const Int16Row*, int, float* const*, int);
RowsFn rows_fn(QuantFormat fmt) {
    using enum QuantFormat;
    switch (fmt) {
        case IQ1_S: return rows_of_type<IQ1_S>;
        case IQ1_M: return rows_of_type<IQ1_M>;
        case IQ2_XXS: return rows_of_type<IQ2_XXS>;
        case IQ2_XS: return rows_of_type<IQ2_XS>;
        case IQ2_S: return rows_of_type<IQ2_S>;
        case IQ3_XXS: return rows_of_type<IQ3_XXS>;
        case IQ3_S: return rows_of_type<IQ3_S>;
        case IQ4_XS: return rows_of_type<IQ4_XS>;
        case IQ4_NL: return rows_of_type<IQ4_NL>;
        case Q2_K: return rows_of_type<Q2_K>;
        case Q3_K: return rows_of_type<Q3_K>;
        case Q4_K: return rows_of_type<Q4_K>;
        case Q5_K: return rows_of_type<Q5_K>;
        case Q6_K: return rows_of_type<Q6_K>;
        case Q8_0: return rows_of_type<Q8_0>;
        default: return nullptr;
    }
}

}  // namespace

bool int16_rows_take(QuantFormat fmt, int cols) {
    const int whole = fmt == QuantFormat::IQ4_NL || fmt == QuantFormat::Q8_0 ? kGroup : kSpan;
    return cols > 0 && cols % whole == 0 && rows_fn(fmt) != nullptr && basalt::platform::cpu_has_avx2();
}

void int16_codes(const float* x, int cols, const Int16Row& to) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256i top = _mm256_set1_epi32(kMost), bottom = _mm256_set1_epi32(-kMost), one = _mm256_set1_epi16(1);
    for (int g = 0; g < cols / kGroup; ++g) {
        const float* v = x + kGroup * g;
        __m256 m = _mm256_setzero_ps();
        for (int i = 0; i < 4; ++i) m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(v + 8 * i)));
        const __m128 four = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1)), two = _mm_max_ps(four, _mm_movehl_ps(four, four));
        const float most = _mm_cvtss_f32(_mm_max_ss(two, _mm_movehdup_ps(two)));
        const __m256 by = _mm256_set1_ps(most > 0.0f ? static_cast<float>(kMost) / most : 0.0f);
        const auto code = [&](int i) { return _mm256_min_epi32(top, _mm256_max_epi32(bottom, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v + 8 * i), by)))); };
        for (int h = 0; h < 2; ++h) {
            const __m256i c = _mm256_permute4x64_epi64(_mm256_packs_epi32(code(2 * h), code(2 * h + 1)), 0xD8), pairs = _mm256_madd_epi16(c, one);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(to.codes + kGroup * g + 16 * h), c);
            const __m128i q = _mm_add_epi32(_mm256_castsi256_si128(pairs), _mm256_extracti128_si256(pairs, 1)), e = _mm_add_epi32(q, _mm_shuffle_epi32(q, 0x4E));
            to.sums[2 * g + h] = _mm_cvtsi128_si32(_mm_add_epi32(e, _mm_shuffle_epi32(e, 0xB1)));
        }
        to.d[g] = most / static_cast<float>(kMost);
    }
}

void int16_rows(QuantFormat fmt, const uint8_t* w, int64_t row_bytes, int cols, const Int16Row* x, int nt, float* const* out, int rows) {
    rows_fn(fmt)(w, row_bytes, cols, x, nt, out, rows);
}

#else

bool int16_rows_take(QuantFormat, int) { return false; }
void int16_codes(const float*, int, const Int16Row&) {}
void int16_rows(QuantFormat, const uint8_t*, int64_t, int, const Int16Row*, int, float* const*, int) {}

#endif

}  // namespace basalt::backend::common
