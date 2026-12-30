// src/oldgpu/mla_math.hpp - the codes of a cached latent row (mla.hpp), the same integer code on card and host: E4M3,
// BF16 rounding and the FP8 row's power-of-two scale. Bit operations only, so both sides give the same codes for the
// same floats.
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define MLA_HD __host__ __device__
#else
#define MLA_HD
#endif

namespace basalt::oldgpu::mla {

MLA_HD inline uint32_t bits_of(float v) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(v);
#else
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return u;
#endif
}
MLA_HD inline float float_of(uint32_t u) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float v;
    std::memcpy(&v, &u, 4);
    return v;
#endif
}

/// A float rounded to BF16 (nearest, ties to even), as its 16 bits; and back.
MLA_HD inline uint16_t bf16_of(float v) {
    const uint32_t u = bits_of(v);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
MLA_HD inline float bf16_value(uint16_t h) { return float_of(static_cast<uint32_t>(h) << 16); }

/// E4M3: sign, 4 exponent bits (bias 7), 3 mantissa bits; subnormals are multiples of 2^-9; 0x7e = 448 is the largest.
MLA_HD inline float e4m3_value(uint32_t code) {
    const uint32_t e = (code >> 3) & 15u, m = code & 7u;
    // (8 + m) * 2^(e - 10) for normals, m * 2^-9 for subnormals: both exact as floats
    const float v = e != 0 ? static_cast<float>(8u + m) * float_of((e + 117u) << 23) : static_cast<float>(m) * float_of(118u << 23);
    return (code & 0x80u) ? -v : v;
}
/// Round to nearest, ties to even, saturating at 448; a NaN gives 0.
MLA_HD inline uint8_t e4m3_code(float v) {
    const uint32_t u = bits_of(v), sign = (u >> 24) & 0x80u, a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return 0;
    if (a >= 0x43e00000u) return static_cast<uint8_t>(sign | 0x7eu);                     // 448 and above
    if (a < 0x3c800000u) {                                                              // below 2^-6: multiples of 2^-9
        const float steps = float_of(a) * 512.0f;                                       // exact, below 8
        uint32_t m = static_cast<uint32_t>(steps);
        const float rest = steps - static_cast<float>(m);
        if (rest > 0.5f || (rest == 0.5f && (m & 1u))) ++m;
        return static_cast<uint8_t>(sign | m);                                          // m = 8 is 0x08, the least normal
    }
    uint32_t e = (a >> 23) - 127u + 7u, frac = a & 0x7fffffu, m = frac >> 20;
    const uint32_t rest = frac & 0xfffffu;
    if (rest > 0x80000u || (rest == 0x80000u && (m & 1u))) ++m;
    if (m == 8u) m = 0, ++e;
    const uint32_t code = (e << 3) | m;
    return static_cast<uint8_t>(sign | (code > 0x7eu ? 0x7eu : code));
}

/// The least power of two that is at least max(largest / 448, 1e-4): the scale of 128 codes.
MLA_HD inline float fp8_scale(float largest) {
    float m = largest / 448.0f;
    m = m > 1e-4f ? m : 1e-4f;
    const uint32_t u = bits_of(m);
    return (u & 0x7fffffu) == 0 ? m : float_of(((u >> 23) + 1u) << 23);
}

}  // namespace basalt::oldgpu::mla
