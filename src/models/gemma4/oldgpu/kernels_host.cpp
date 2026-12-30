// src/models/gemma4/oldgpu/kernels_host.cpp - the host twins of kernels.cu: the same arithmetic in the same order from
// row_math.hpp, so the glue, prepare() and attend() agree with the card bit for bit, and a plain reference of the attention
// in double precision. No CUDA here.
#include "models/gemma4/oldgpu/kernels.hpp"

#include "models/gemma4/oldgpu/row_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace basalt::models::gemma4::oldgpu {
namespace {

using basalt::backend::expert_math::exp_any;
using basalt::backend::expert_math::fma32;
using row::kHeadLanes;
using row::kLanes;

float squares(const float* x, int n) {
    float lane[kLanes];
    for (int t = 0; t < kLanes; ++t) lane[t] = row::lane_squares(x, n, t, kLanes);
    return row::lanes_total(lane, kLanes);
}

/// FP32 to FP16, to nearest, ties to even: the card's __float2half_rn.
uint16_t half_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    x &= 0x7fffffffu;
    if (x >= 0x7f800000u) return static_cast<uint16_t>(sign | 0x7c00u | (x > 0x7f800000u ? 0x200u : 0u));
    if (x >= 0x477ff000u) return static_cast<uint16_t>(sign | 0x7c00u);            // rounds past the largest half
    if (x < 0x33000001u) return static_cast<uint16_t>(sign);                       // at most half the smallest subnormal
    const int e = static_cast<int>(x >> 23) - 127;
    uint32_t m = (x & 0x7fffffu) | 0x800000u;
    const int shift = e < -14 ? 13 + (-14 - e) : 13;                                // bits dropped
    const uint32_t kept = m >> shift, rest = m & ((1u << shift) - 1u), half = 1u << (shift - 1);
    uint32_t h = e < -14 ? kept : (static_cast<uint32_t>(e + 15) << 10) + (kept & 0x3ffu);
    if (rest > half || (rest == half && (h & 1u))) ++h;                              // a carry runs into the exponent as it should
    return static_cast<uint16_t>(sign | h);
}

float value_of(uint16_t h) {
    const uint32_t e = (h >> 10) & 31u, m = h & 0x3ffu;
    const float v = e == 0 ? std::ldexp(static_cast<float>(m), -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(static_cast<float>(m | 0x400u), static_cast<int>(e) - 25);
    return (h & 0x8000u) ? -v : v;
}
float half_value(uint16_t h) {   // the attention's twins read each cell once a query
    static const std::vector<float> table = [] {
        std::vector<float> t(65536);
        for (uint32_t i = 0; i < 65536; ++i) t[i] = value_of(static_cast<uint16_t>(i));
        return t;
    }();
    return table[h];
}

}  // namespace

float* norm_rows_host(const float* x, const float* w, int rows, int n, float eps, float* out) {
    for (int r = 0; r < rows; ++r) {
        const float* in = x + static_cast<size_t>(r) * n;
        float* to = out + static_cast<size_t>(r) * n;
        const float inv = row::inv_rms(squares(in, n), n, eps);
        for (int i = 0; i < n; ++i) {
            const float t = in[i] * inv;
            to[i] = w != nullptr ? t * w[i] : t;
        }
    }
    return out;
}

void after_attention_host(const AfterAttention& a, int rows, int n) {
    for (int r = 0; r < rows; ++r) {
        const size_t at = static_cast<size_t>(r) * n;
        float* x = a.x + at;
        const float* y = a.y + at;
        const float iy = row::inv_rms(squares(y, n), n, a.eps);
        for (int i = 0; i < n; ++i) x[i] = fma32(y[i] * iy, a.w_post[i], x[i]);
        const float ix = row::inv_rms(squares(x, n), n, a.eps);
        for (int i = 0; i < n; ++i) {
            const float t = x[i] * ix;
            if (a.mlp_in != nullptr) a.mlp_in[at + i] = t * a.ffn_norm[i];
            if (a.router_in != nullptr) a.router_in[at + i] = t;
            if (a.expert_in != nullptr) a.expert_in[at + i] = t * a.pre_ffw2[i];
        }
    }
}

void gelu_mul_host(const float* gate, const float* up, int64_t count, float* out) {
    for (int64_t i = 0; i < count; ++i) out[i] = basalt::backend::expert_math::gelu_tanh(gate[i]) * up[i];
}

void softcap_values_host(float* x, int64_t count, float cap) {
    for (int64_t i = 0; i < count; ++i) x[i] = basalt::backend::expert_math::softcap(x[i], cap);
}

void router_logits_host(const float* w, const float* x, int rows, int n_expert, int n, float* out) {
    for (int r = 0; r < rows; ++r)
        for (int e = 0; e < n_expert; ++e) {
            float lane[kLanes];
            for (int t = 0; t < kLanes; ++t) lane[t] = row::lane_dot(w + static_cast<size_t>(e) * n, x + static_cast<size_t>(r) * n, n, t, kLanes);
            out[static_cast<size_t>(r) * n_expert + e] = row::lanes_total(lane, kLanes);
        }
}

void ffn_end_host(const FfnEnd& f, int rows, int n) {
    std::vector<float> m(static_cast<size_t>(n));
    for (int r = 0; r < rows; ++r) {
        const size_t at = static_cast<size_t>(r) * n;
        float* x = f.x + at;
        const float* mlp = f.mlp + at;
        if (f.routed != nullptr) {
            const float* routed = f.routed + at;
            const float i1 = row::inv_rms(squares(mlp, n), n, f.eps), i2 = row::inv_rms(squares(routed, n), n, f.eps);
            for (int i = 0; i < n; ++i) m[static_cast<size_t>(i)] = row::ffn_sum(mlp[i], i1, f.n1[i], routed[i], i2, f.n2[i]);
        } else {
            std::memcpy(m.data(), mlp, static_cast<size_t>(n) * 4);
        }
        const float i3 = row::inv_rms(squares(m.data(), n), n, f.eps);
        for (int i = 0; i < n; ++i) x[i] = fma32(m[static_cast<size_t>(i)] * i3, f.n_post[i], x[i]) * f.scalar[0];
        if (f.next == nullptr) continue;
        const float i4 = row::inv_rms(squares(x, n), n, f.eps);
        for (int i = 0; i < n; ++i) f.next[at + i] = (x[i] * i4) * f.next_w[i];
    }
}

void prepare_host(const Prepare& p, int rows) {
    const LayerShape& sh = p.sh;
    const int hd = sh.hd, h = hd / 2;
    const int items = p.q_only ? sh.n_head : sh.n_head + sh.n_kv + (sh.one ? 0 : sh.n_kv);
    for (int r = 0; r < rows; ++r)
        for (int item = p.cells_only ? sh.n_head : 0; item < items; ++item) {
            const int64_t pos = p.pos0 + r;
            const float* x;
            const float* w = nullptr;
            int head = item, kind = 0;
            if (item < sh.n_head) {
                x = p.q + (static_cast<size_t>(r) * sh.n_head + head) * hd, w = p.q_norm;
            } else if (item < sh.n_head + sh.n_kv) {
                kind = 1, head = item - sh.n_head;
                x = p.k + (static_cast<size_t>(r) * sh.n_kv + head) * hd, w = sh.one ? nullptr : p.k_norm;
            } else {
                kind = 2, head = item - sh.n_head - sh.n_kv;
                x = p.v + (static_cast<size_t>(r) * sh.n_kv + head) * hd;
            }
            float lane[kHeadLanes];
            for (int t = 0; t < kHeadLanes; ++t) {
                float s = 0.0f;
                for (int i = t; i < h; i += kHeadLanes) {
                    s = fma32(x[i], x[i], s);
                    s = fma32(x[i + h], x[i + h], s);
                }
                lane[t] = s;
            }
            const float inv = row::inv_rms(row::lanes_total(lane, kHeadLanes), hd, p.eps);
            const bool turns = kind == 0 || (kind == 1 && !sh.one);
            const int64_t at = kind == 0 && p.turn_at >= 0 ? p.turn_at : pos;
            const float* lo = turns ? p.rope.lo + static_cast<size_t>(at & 255) * h * 2 : nullptr;
            const float* hi = turns ? p.rope.hi + static_cast<size_t>(at >> 8) * h * 2 : nullptr;
            const size_t cell = static_cast<size_t>(pos % p.kv.cap);
            uint16_t* to16 = kind == 0 ? nullptr : static_cast<uint16_t*>(kind == 1 && !sh.one ? p.kv.k : p.kv.v) + (cell * sh.n_kv + head) * hd;
            float* to32 = kind == 0 ? p.q_out + (static_cast<size_t>(r) * sh.n_head + head) * hd : nullptr;
            for (int i = 0; i < h; ++i) {
                float a = x[i] * inv, b = x[i + h] * inv;
                if (w != nullptr) a *= w[i], b *= w[i + h];
                if (turns && i < sh.rot) {
                    float c, sn;
                    row::angle(hi[2 * i], hi[2 * i + 1], lo[2 * i], lo[2 * i + 1], c, sn);
                    row::turn(a, b, c, sn);
                }
                if (kind == 0) to32[i] = a, to32[i + h] = b;
                else to16[i] = half_bits(a), to16[i + h] = half_bits(b);
            }
        }
}

void attend_host(const Attend& a, int rows) {
    const LayerShape& sh = a.sh;
    const int hd = sh.hd, h = hd / 2, group = sh.n_head / sh.n_kv;
    const uint16_t* K = static_cast<const uint16_t*>(sh.one ? a.kv.v : a.kv.k);
    const uint16_t* V = static_cast<const uint16_t*>(a.kv.v);
    std::vector<float> key(static_cast<size_t>(hd)), A, part_a;
    for (int r = 0; r < rows; ++r) {
        const row::Parts parts = row::parts_of(a.pos0 + r, a.seen, sh.window);
        for (int head = 0; head < sh.n_head; ++head) {
            const float* q = a.q + (static_cast<size_t>(r) * sh.n_head + head) * hd;
            float* out = a.out + (static_cast<size_t>(r) * sh.n_head + head) * hd;
            const auto cell = [&](const uint16_t* c, int64_t kp) { return c + (static_cast<size_t>(kp % a.kv.cap) * sh.n_kv + head / group) * hd; };
            std::vector<float> part_m, part_l;
            part_a.clear();
            for (int c = 0; c < parts.n; ++c) {
                float M = -INFINITY, L = 0.0f;
                A.assign(static_cast<size_t>(hd), 0.0f);
                for (int ti = 0; ti < parts.per; ++ti) {
                    const int64_t base = ((parts.part0 + c) * parts.per + ti) * row::kTile;
                    if (base > parts.last || base + row::kTile - 1 < parts.first) continue;
                    float p[row::kTile], m = -INFINITY;
                    for (int j = 0; j < row::kTile; ++j) {
                        const int64_t kp = base + j;
                        p[j] = -INFINITY;
                        if (kp < parts.first || kp > parts.last) continue;
                        const uint16_t* from = cell(K, kp);
                        const float* lo = sh.one ? a.rope.lo + static_cast<size_t>(kp & 255) * h * 2 : nullptr;
                        const float* hi = sh.one ? a.rope.hi + static_cast<size_t>(kp >> 8) * h * 2 : nullptr;
                        float s = 0.0f;
                        for (int i = 0; i < h; ++i) {
                            float ka = half_value(from[i]), kb = half_value(from[i + h]);
                            if (sh.one) {
                                ka *= a.k_norm[i], kb *= a.k_norm[i + h];
                                if (i < sh.rot) {
                                    float cs, sn;
                                    row::angle(hi[2 * i], hi[2 * i + 1], lo[2 * i], lo[2 * i + 1], cs, sn);
                                    row::turn(ka, kb, cs, sn);
                                }
                            }
                            s = fma32(q[i], ka, s);
                            s = fma32(q[i + h], kb, s);
                        }
                        p[j] = s, m = std::max(m, s);
                    }
                    const float top = std::max(M, m), f = M == -INFINITY ? 0.0f : exp_any(M - top);
                    for (float& x : p) x = x == -INFINITY ? 0.0f : exp_any(x - top);
                    M = top, L = fma32(L, f, row::lanes_total(p, row::kTile));
                    for (float& x : A) x *= f;
                    for (int j = 0; j < row::kTile; ++j) {
                        if (base + j < parts.first || base + j > parts.last) continue;
                        const uint16_t* v = cell(V, base + j);
                        for (int d = 0; d < hd; ++d) A[static_cast<size_t>(d)] = fma32(p[j], half_value(v[d]), A[static_cast<size_t>(d)]);
                    }
                }
                part_m.push_back(M), part_l.push_back(L), part_a.insert(part_a.end(), A.begin(), A.end());
            }
            float M = -INFINITY, L = 0.0f;
            for (const float m : part_m) M = std::max(M, m);
            A.assign(static_cast<size_t>(hd), 0.0f);
            for (size_t c = 0; c < part_m.size(); ++c) {
                const float w = part_m[c] == -INFINITY ? 0.0f : exp_any(part_m[c] - M);
                L = fma32(part_l[c], w, L);
                for (size_t d = 0; d < A.size(); ++d) A[d] = fma32(part_a[c * A.size() + d], w, A[d]);
            }
            for (int d = 0; d < hd; ++d) out[d] = parts.n > 0 ? A[static_cast<size_t>(d)] / L : 0.0f;
        }
    }
}

void attend_reference(const Attend& a, int rows) {
    const LayerShape& sh = a.sh;
    const int hd = sh.hd, h = hd / 2, group = sh.n_head / sh.n_kv;
    const uint16_t* K = static_cast<const uint16_t*>(sh.one ? a.kv.v : a.kv.k);
    const uint16_t* V = static_cast<const uint16_t*>(a.kv.v);
    std::vector<double> key(static_cast<size_t>(hd)), score, sum(static_cast<size_t>(hd));
    for (int r = 0; r < rows; ++r) {
        const row::Parts parts = row::parts_of(a.pos0 + r, a.seen, sh.window);
        for (int head = 0; head < sh.n_head; ++head) {
            const int kvh = head / group;
            const float* q = a.q + (static_cast<size_t>(r) * sh.n_head + head) * hd;
            float* out = a.out + (static_cast<size_t>(r) * sh.n_head + head) * hd;
            score.clear();
            double top = -INFINITY;
            for (int64_t kp = parts.first; kp <= parts.last; ++kp) {
                const uint16_t* cell = K + (static_cast<size_t>(kp % a.kv.cap) * sh.n_kv + kvh) * hd;
                for (int i = 0; i < hd; ++i) key[static_cast<size_t>(i)] = half_value(cell[i]);
                if (sh.one) {
                    for (int i = 0; i < hd; ++i) key[static_cast<size_t>(i)] *= a.k_norm[i];
                    for (int i = 0; i < sh.rot; ++i) {
                        const float* lo = a.rope.lo + (static_cast<size_t>(kp & 255) * h + i) * 2;
                        const float* hi = a.rope.hi + (static_cast<size_t>(kp >> 8) * h + i) * 2;
                        const double c = static_cast<double>(hi[0]) * lo[0] - static_cast<double>(hi[1]) * lo[1];
                        const double s = static_cast<double>(hi[1]) * lo[0] + static_cast<double>(hi[0]) * lo[1];
                        const double x = key[static_cast<size_t>(i)], y = key[static_cast<size_t>(i + h)];
                        key[static_cast<size_t>(i)] = x * c - y * s, key[static_cast<size_t>(i + h)] = y * c + x * s;
                    }
                }
                double d = 0.0;
                for (int i = 0; i < hd; ++i) d += static_cast<double>(q[i]) * key[static_cast<size_t>(i)];
                score.push_back(d);
                top = std::max(top, d);
            }
            double total = 0.0;
            std::fill(sum.begin(), sum.end(), 0.0);
            for (int64_t kp = parts.first; kp <= parts.last; ++kp) {
                const double p = std::exp(score[static_cast<size_t>(kp - parts.first)] - top);
                total += p;
                const uint16_t* cell = V + (static_cast<size_t>(kp % a.kv.cap) * sh.n_kv + kvh) * hd;
                for (int i = 0; i < hd; ++i) sum[static_cast<size_t>(i)] += p * half_value(cell[i]);
            }
            for (int i = 0; i < hd; ++i) out[i] = total > 0.0 ? static_cast<float>(sum[static_cast<size_t>(i)] / total) : 0.0f;
        }
    }
}

}  // namespace basalt::models::gemma4::oldgpu
