// src/models/qwen4exp/backend_ext_pair.cuh - numbers of about 46 bits as a sum of two FP32 values, for cards whose FP64 units
// are a thirty-second or a sixty-fourth of their FP32 ones.
//
// A pair's low part is at most half a unit in the last place of its high part.  Sums and products are the textbook error-free
// steps (Dekker, Knuth).  They need FP32 as IEEE rounds it: no file that includes this may be built with fast math, and the
// products that a sum follows are __fmul_rn(), which the compiler does not join with it.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace basalt::models::qwen4exp::backend_ext::pair {

struct Pair {
    float h, l;
};

/// a + b exactly, where |a| >= |b| or a is 0.
__device__ __forceinline__ Pair ordered_sum(float a, float b) {
    const float s = __fadd_rn(a, b);
    return {s, __fsub_rn(b, __fsub_rn(s, a))};
}
/// a + b exactly.
__device__ __forceinline__ Pair exact_sum(float a, float b) {
    const float s = __fadd_rn(a, b), t = __fsub_rn(s, a);
    return {s, __fadd_rn(__fsub_rn(a, __fsub_rn(s, t)), __fsub_rn(b, t))};
}
__device__ __forceinline__ Pair exact_product(float a, float b) {
    const float p = __fmul_rn(a, b);
    return {p, fmaf(a, b, -p)};
}
/// The sum of two pairs of one sign: a relative error under 2^-46.
__device__ __forceinline__ Pair add(Pair a, Pair b) {
    const Pair s = exact_sum(a.h, b.h);
    return ordered_sum(s.h, s.l + (a.l + b.l));
}
__device__ __forceinline__ Pair times(Pair a, float b) {
    const Pair p = exact_product(a.h, b);
    return ordered_sum(p.h, fmaf(a.l, b, p.l));
}
/// a / b: a relative error under 2^-46.
__device__ __forceinline__ Pair quotient(float a, Pair b) {
    const float q = a / b.h;
    return ordered_sum(q, (fmaf(-q, b.h, a) - q * b.l) / b.h);
}
/// Whether every value within `relative` of the pair rounds to one float, and that float.
__device__ __forceinline__ bool settles(Pair a, float relative, float& to) {
    const float margin = fabsf(a.h) * relative;
    to = a.h + (a.l - margin);
    return to == a.h + (a.l + margin);
}

/// exp(a - b) for a <= b, zero below exp(-86).  Relative error under (1 + b - a) 2^-46 (kernel test).
__device__ __forceinline__ Pair exp_of_difference(float a, float b) {
    // 2^(j / 128)
    static const __device__ float kPower[128][2] = {
        {1.0f, 0.0f}, {0x1.0163dap+0f, 0x1.3f6666p-25f}, {0x1.02c9a4p+0f, -0x1.887fa0p-28f}, {0x1.04315ep+0f, 0x1.0dcff0p-25f},
        {0x1.059b0ep+0f, -0x1.9d4f52p-25f}, {0x1.0706b2p+0f, 0x1.3bbedcp-25f}, {0x1.087452p+0f, -0x1.e2990ep-26f}, {0x1.09e3ecp+0f, 0x1.58de70p-25f},
        {0x1.0b5586p+0f, 0x1.9f3122p-25f}, {0x1.0cc922p+0f, 0x1.6e48fep-25f}, {0x1.0e3ec4p+0f, -0x1.a585ccp-25f}, {0x1.0fb66ap+0f, 0x1.ffda64p-25f},
        {0x1.11301ep+0f, -0x1.fdb496p-25f}, {0x1.12abdcp+0f, 0x1.b0c730p-30f}, {0x1.1429aap+0f, 0x1.d525bcp-25f}, {0x1.15a98cp+0f, 0x1.14b1cap-25f},
        {0x1.172b84p+0f, -0x1.c15742p-27f}, {0x1.18af94p+0f, -0x1.dcdc86p-26f}, {0x1.1a35bep+0f, 0x1.6df96ep-25f}, {0x1.1bbe08p+0f, 0x1.011734p-26f},
        {0x1.1d4874p+0f, -0x1.d2e8cap-25f}, {0x1.1ed502p+0f, 0x1.7e6c8ep-27f}, {0x1.2063b8p+0f, 0x1.0c519ap-25f}, {0x1.21f49ap+0f, -0x1.d0446ep-25f},
        {0x1.2387a6p+0f, 0x1.ceac48p-25f}, {0x1.251ce4p+0f, 0x1.f654c8p-25f}, {0x1.26b456p+0f, 0x1.789f38p-26f}, {0x1.284dfep+0f, 0x1.f56380p-28f},
        {0x1.29e9e0p+0f, -0x1.5c0424p-25f}, {0x1.2b87fep+0f, -0x1.e4a4cep-25f}, {0x1.2d285ap+0f, 0x1.b900c2p-26f}, {0x1.2ecafap+0f, 0x1.27c5eap-25f},
        {0x1.306fe0p+0f, 0x1.4636e2p-25f}, {0x1.321710p+0f, -0x1.d993e8p-27f}, {0x1.33c08cp+0f, -0x1.b37d20p-25f}, {0x1.356c56p+0f, -0x1.b5803cp-30f},
        {0x1.371a74p+0f, -0x1.18aac6p-25f}, {0x1.38cae6p+0f, 0x1.a0bb0cp-25f}, {0x1.3a7db4p+0f, -0x1.634c02p-25f}, {0x1.3c32dcp+0f, 0x1.89d472p-27f},
        {0x1.3dea64p+0f, 0x1.824684p-25f}, {0x1.3fa450p+0f, 0x1.2b2006p-26f}, {0x1.4160a2p+0f, 0x1.f72e2ap-28f}, {0x1.431f5ep+0f, -0x1.abd5dap-26f},
        {0x1.44e086p+0f, 0x1.8624b4p-30f}, {0x1.46a41ep+0f, 0x1.a3a00ap-25f}, {0x1.486a2cp+0f, -0x1.47d866p-25f}, {0x1.4a32b0p+0f, -0x1.e50584p-25f},
        {0x1.4bfdaep+0f, -0x1.593abcp-25f}, {0x1.4dcb2ap+0f, -0x1.8088bcp-26f}, {0x1.4f9b28p+0f, -0x1.2c5a6cp-25f}, {0x1.516daap+0f, 0x1.67b320p-27f},
        {0x1.5342b6p+0f, -0x1.2c5610p-25f}, {0x1.551a4cp+0f, 0x1.4bb242p-25f}, {0x1.56f474p+0f, -0x1.295b04p-25f}, {0x1.58d12ep+0f, -0x1.6d0700p-25f},
        {0x1.5ab07ep+0f, -0x1.5bd5ecp-27f}, {0x1.5c9268p+0f, 0x1.4b28d6p-25f}, {0x1.5e76f2p+0f, -0x1.4a5bd6p-25f}, {0x1.605e1cp+0f, -0x1.a248fep-26f},
        {0x1.6247ecp+0f, -0x1.f8b550p-25f}, {0x1.643464p+0f, -0x1.66679cp-25f}, {0x1.662388p+0f, 0x1.2a9112p-27f}, {0x1.68155ep+0f, -0x1.766ad2p-25f},
        {0x1.6a09e6p+0f, 0x1.9fcef4p-26f}, {0x1.6c0128p+0f, -0x1.5e84a8p-25f}, {0x1.6dfb24p+0f, -0x1.cd72e8p-27f}, {0x1.6ff7e0p+0f, -0x1.ab9ae0p-26f},
        {0x1.71f75ep+0f, 0x1.1d8beep-25f}, {0x1.73f9a4p+0f, 0x1.14b02ep-25f}, {0x1.75feb6p+0f, -0x1.37b306p-25f}, {0x1.780694p+0f, 0x1.fbcba8p-25f},
        {0x1.7a1148p+0f, -0x1.829fd0p-25f}, {0x1.7c1ed0p+0f, 0x1.30c132p-28f}, {0x1.7e2f34p+0f, -0x1.261634p-25f}, {0x1.804276p+0f, -0x1.783cbep-25f},
        {0x1.82589ap+0f, -0x1.accc7cp-26f}, {0x1.8471a4p+0f, 0x1.88f1ecp-26f}, {0x1.868d9ap+0f, -0x1.2edb44p-26f}, {0x1.88ac7ep+0f, -0x1.9d665ap-26f},
        {0x1.8ace54p+0f, 0x1.15506ep-27f}, {0x1.8cf322p+0f, -0x1.29576ep-25f}, {0x1.8f1aeap+0f, -0x1.baa232p-26f}, {0x1.9145b0p+0f, 0x1.723ff8p-25f},
        {0x1.93737cp+0f, -0x1.e64744p-25f}, {0x1.95a44cp+0f, 0x1.790a42p-25f}, {0x1.97d82ap+0f, -0x1.0d8d84p-31f}, {0x1.9a0f18p+0f, -0x1.e6bf08p-25f},
        {0x1.9c4918p+0f, 0x1.51f848p-27f}, {0x1.9e8632p+0f, -0x1.873738p-26f}, {0x1.a0c668p+0f, -0x1.2886a6p-26f}, {0x1.a309bep+0f, 0x1.8945a6p-25f},
        {0x1.a5503cp+0f, -0x1.b83b54p-25f}, {0x1.a799e2p+0f, -0x1.99e994p-25f}, {0x1.a9e6b6p+0f, -0x1.50c048p-25f}, {0x1.ac36bcp+0f, -0x1.606432p-31f},
        {0x1.ae89fap+0f, -0x1.a94b14p-26f}, {0x1.b0e072p+0f, 0x1.31b6ccp-25f}, {0x1.b33a2cp+0f, -0x1.ec3a82p-26f}, {0x1.b59728p+0f, 0x1.bcab28p-25f},
        {0x1.b7f770p+0f, -0x1.a09438p-25f}, {0x1.ba5b04p+0f, -0x1.ebdf36p-25f}, {0x1.bcc1eap+0f, -0x1.f687c6p-25f}, {0x1.bf2c26p+0f, -0x1.0a387ep-26f},
        {0x1.c199bep+0f, -0x1.3d56b2p-27f}, {0x1.c40ab6p+0f, -0x1.7c2c98p-39f}, {0x1.c67f12p+0f, 0x1.cafa2ap-25f}, {0x1.c8f6dap+0f, -0x1.7f230ap-25f},
        {0x1.cb720ep+0f, -0x1.8837ccp-27f}, {0x1.cdf0b6p+0f, -0x1.544780p-25f}, {0x1.d072d4p+0f, 0x1.40f130p-25f}, {0x1.d2f870p+0f, 0x1.01b13ep-25f},
        {0x1.d5818ep+0f, -0x1.822dbcp-27f}, {0x1.d80e32p+0f, -0x1.26cf8ep-25f}, {0x1.da9e60p+0f, 0x1.ed9942p-27f}, {0x1.dd3220p+0f, -0x1.9fc974p-25f},
        {0x1.dfc974p+0f, -0x1.908c94p-25f}, {0x1.e26462p+0f, -0x1.614bdap-25f}, {0x1.e502eep+0f, 0x1.e2cffep-26f}, {0x1.e7a520p+0f, -0x1.0e2ce0p-26f},
        {0x1.ea4afap+0f, 0x1.52486cp-27f}, {0x1.ecf482p+0f, 0x1.b1ccfep-25f}, {0x1.efa1bep+0f, 0x1.cc2b44p-25f}, {0x1.f252b4p+0f, -0x1.1288aep-25f},
        {0x1.f50766p+0f, -0x1.246eb0p-26f}, {0x1.f7bfdap+0f, 0x1.b397c2p-25f}, {0x1.fa7c18p+0f, 0x1.9e90d8p-28f}, {0x1.fd3c22p+0f, 0x1.71ee3ep-25f}};
    const Pair x = exact_sum(a, -b);
    if (!(x.h > -86.0f)) return {0.0f, 0.0f};
    // x = k ln2 / 128 + r, ln2 / 128 in three parts
    constexpr float kStep[3] = {0x1.62e430p-8f, -0x1.05c610p-36f, -0x1.950d88p-61f};
    const float k = rintf(x.h * 0x1.715476p+7f);
    const Pair p = exact_product(k, kStep[0]), q = exact_product(k, kStep[1]);
    const Pair r = exact_sum(x.h - p.h, ((x.l - p.l) - q.h) - (q.l + k * kStep[2]));
    // e^r - 1 = r + r^2 / 2 + the rest, of which FP32 holds enough
    const Pair s = exact_product(r.h, r.h);
    const float rest = r.h * s.h * (0x1.555556p-3f + r.h * (0x1.555556p-5f + r.h * 0x1.111112p-7f));
    const Pair m = ordered_sum(r.h, __fmul_rn(0.5f, s.h));
    const float low = m.l + ((r.l + (0.5f * s.l + r.h * r.l)) + rest);
    const int i = static_cast<int>(k), j = i & 127;
    const float t = kPower[j][0], u = kPower[j][1];
    const Pair y = exact_product(t, m.h), z = ordered_sum(t, y.h);
    const Pair e = ordered_sum(z.h, z.l + (y.l + (u + (t * low + u * m.h))));
    const float scale = __int_as_float(((i >> 7) + 127) << 23);
    return {e.h * scale, e.l * scale};
}

}  // namespace basalt::models::qwen4exp::backend_ext::pair
