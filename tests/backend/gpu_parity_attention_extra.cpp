// tests/backend/gpu_parity_attention_extra.cpp - attention extras: INT8 KV, RoPE/q/k norm, sliding window,
// gated output, multi-row decode and capture.
#include "gpu_parity_common.hpp"

using namespace basalt::backend;
using namespace gp;

namespace {

struct HostKv {
    KvFormat fmt = KvFormat::F16;
    int capacity = 0, n_kv = 0, head_dim = 0;
    std::vector<uint16_t> k16, v16;
    std::vector<int8_t> k8, v8;
    std::vector<uint16_t> ks, vs;

    void init(KvFormat f, int cap, int nkv, int hd) {
        fmt = f;
        capacity = cap;
        n_kv = nkv;
        head_dim = hd;
        const size_t cells = static_cast<size_t>(cap) * nkv * hd;
        if (f == KvFormat::F16) {
            k16.assign(cells, 0);
            v16.assign(cells, 0);
        } else {
            k8.assign(cells, 0);
            v8.assign(cells, 0);
            const size_t sc = static_cast<size_t>(cap) * nkv * (hd / 64);
            ks.assign(sc, 0);
            vs.assign(sc, 0);
        }
    }
    void store(bool is_key, int64_t pos, int kv_head, const float* row) {
        const int64_t slot = capacity > 0 ? pos % capacity : pos;
        const size_t base = (static_cast<size_t>(slot) * n_kv + kv_head) * head_dim;
        if (fmt == KvFormat::F16) {
            auto& bits = is_key ? k16 : v16;
            for (int d = 0; d < head_dim; ++d) bits[base + d] = codec::f32_to_fp16(row[d]);
            return;
        }
        auto& codes = is_key ? k8 : v8;
        auto& scales = is_key ? ks : vs;
        const int groups = head_dim / 64;
        for (int g = 0; g < groups; ++g) {
            float mx = 0.0f;
            for (int i = 0; i < 64; ++i) mx = std::fmax(mx, std::fabs(row[g * 64 + i]));
            const float sc = mx > 0.0f ? mx / 127.0f : 1.0f;
            scales[(static_cast<size_t>(slot) * n_kv + kv_head) * groups + g] = codec::f32_to_fp16(sc);
            for (int i = 0; i < 64; ++i) {
                float q = std::roundf(row[g * 64 + i] / sc);
                if (q > 127.0f) q = 127.0f;
                if (q < -127.0f) q = -127.0f;
                codes[base + g * 64 + i] = static_cast<int8_t>(q);
            }
        }
    }
    float load(bool is_key, int64_t pos, int kv_head, int d) const {
        const int64_t slot = capacity > 0 ? pos % capacity : pos;
        const size_t base = (static_cast<size_t>(slot) * n_kv + kv_head) * head_dim;
        if (fmt == KvFormat::F16) {
            const auto& bits = is_key ? k16 : v16;
            return codec::fp16_to_f32(bits[base + d]);
        }
        const auto& codes = is_key ? k8 : v8;
        const auto& scales = is_key ? ks : vs;
        const int groups = head_dim / 64;
        const uint16_t sb = scales[(static_cast<size_t>(slot) * n_kv + kv_head) * groups + (d / 64)];
        return static_cast<float>(codes[base + d]) * codec::fp16_to_f32(sb);
    }
};

void rope_cs_host(const RopeDesc& rope, int pair, int head_dim, float pos, float& c, float& s) {
    const int rot = rope.rot_dim > 0 ? rope.rot_dim : (rope.theta > 0.0f ? head_dim : 0);
    if (pair >= rot / 2 || rope.theta <= 0.0f) {
        c = 1.0f;
        s = 0.0f;
        return;
    }
    double freq = std::exp(-(2.0 * pair / rot) * std::log(static_cast<double>(rope.theta)));
    double pos_eff = pos;
    if ((rope.scaling == RopeDesc::Scaling::Linear || rope.scaling == RopeDesc::Scaling::Dynamic) &&
        rope.scale > 0.0f)
        pos_eff = pos / rope.scale;
    const double angle = pos_eff * freq;
    c = static_cast<float>(std::cos(angle));
    s = static_cast<float>(std::sin(angle));
}

void apply_rope_host(RopeDesc rope, int head_dim, float pos, std::vector<float>& v) {
    const int rot = rope.rot_dim > 0 ? rope.rot_dim : (rope.theta > 0.0f ? head_dim : 0);
    for (int pair = 0; pair < rot / 2; ++pair) {
        float c, s;
        rope_cs_host(rope, pair, head_dim, pos, c, s);
        const int j = pair + rot / 2;
        const float a = v[pair];
        const float b = v[j];
        v[pair] = a * c - b * s;
        v[j] = b * c + a * s;
    }
}

struct AttnRefSpec {
    int n_embd = 0, n_head = 0, n_kv = 0, head_dim = 0;
    float scale = 0.0f;
    int64_t sliding_window = 0;
    bool gated_output = false;
    RopeDesc rope;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    const float* out_gate_bias = nullptr;
    KvFormat kv_format = KvFormat::F16;
    int capacity = 0;
    Vf Wq, Wk, Wv, Wo;
};

void attn_ref_forward(const AttnRefSpec& s, const Vf& x, int rows, int64_t pos0, HostKv& cache, Vf& out) {
    const int q_rows = s.n_head * s.head_dim * (s.gated_output ? 2 : 1);
    const int kv_w = s.n_kv * s.head_dim;
    const float scale = s.scale > 0.0f ? s.scale : 1.0f / std::sqrt(static_cast<float>(s.head_dim));
    out.assign(static_cast<size_t>(rows) * s.n_embd, 0.0f);
    const int q_head_stride = s.gated_output ? 2 * s.head_dim : s.head_dim;
    const int rot = s.rope.rot_dim > 0 ? s.rope.rot_dim : (s.rope.theta > 0.0f ? s.head_dim : 0);
    for (int t = 0; t < rows; ++t) {
        const int64_t pos = pos0 + t;
        Vf xr(x.begin() + static_cast<ptrdiff_t>(t) * s.n_embd,
              x.begin() + static_cast<ptrdiff_t>(t + 1) * s.n_embd);
        Vf qall = matmul_ref(s.Wq, q_rows, s.n_embd, xr, 1);
        Vf kall = matmul_ref(s.Wk, kv_w, s.n_embd, xr, 1);
        Vf vall = matmul_ref(s.Wv, kv_w, s.n_embd, xr, 1);
        for (int h = 0; h < s.n_head; ++h) {
            std::vector<float> qh(qall.begin() + h * q_head_stride, qall.begin() + h * q_head_stride + s.head_dim);
            if (s.q_norm != nullptr) {
                double ss = 0.0;
                for (int i = 0; i < s.head_dim; ++i) ss += double(qh[i]) * qh[i];
                const float inv = static_cast<float>(1.0 / std::sqrt(ss / s.head_dim + 1e-6));
                for (int i = 0; i < s.head_dim; ++i) qh[i] *= inv * s.q_norm[i];
            }
            apply_rope_host(s.rope, s.head_dim, static_cast<float>(pos), qh);
            std::copy(qh.begin(), qh.end(), qall.begin() + h * q_head_stride);
        }
        for (int h = 0; h < s.n_kv; ++h) {
            std::vector<float> kh(kall.begin() + h * s.head_dim, kall.begin() + (h + 1) * s.head_dim);
            if (s.k_norm != nullptr) {
                double ss = 0.0;
                for (int i = 0; i < s.head_dim; ++i) ss += double(kh[i]) * kh[i];
                const float inv = static_cast<float>(1.0 / std::sqrt(ss / s.head_dim + 1e-6));
                for (int i = 0; i < s.head_dim; ++i) kh[i] *= inv * s.k_norm[i];
            }
            apply_rope_host(s.rope, s.head_dim, static_cast<float>(pos), kh);
            std::copy(kh.begin(), kh.end(), kall.begin() + h * s.head_dim);
        }
        (void)rot;
        for (int h = 0; h < s.n_kv; ++h)
            cache.store(true, pos, h, kall.data() + h * s.head_dim);
        for (int h = 0; h < s.n_kv; ++h)
            cache.store(false, pos, h, vall.data() + h * s.head_dim);
        std::vector<float> attn(static_cast<size_t>(s.n_head) * s.head_dim, 0.0f);
        const int group = s.n_head / s.n_kv;
        int64_t start = 0;
        if (s.sliding_window > 0 && pos - s.sliding_window + 1 > 0) start = pos - s.sliding_window + 1;
        for (int h = 0; h < s.n_head; ++h) {
            const int kvh = group > 0 ? h / group : h % s.n_kv;
            const float* qh = qall.data() + h * q_head_stride;
            std::vector<double> scores(static_cast<size_t>(pos - start + 1));
            double mx = -std::numeric_limits<double>::infinity();
            for (int64_t p = start; p <= pos; ++p) {
                double dot = 0.0;
                for (int d = 0; d < s.head_dim; ++d)
                    dot += static_cast<double>(qh[d]) * cache.load(true, p, kvh, d);
                scores[static_cast<size_t>(p - start)] = dot * scale;
                mx = std::fmax(mx, scores[static_cast<size_t>(p - start)]);
            }
            double sum = 0.0;
            for (auto& sc : scores) {
                sc = std::exp(sc - mx);
                sum += sc;
            }
            for (int d = 0; d < s.head_dim; ++d) {
                double acc = 0.0;
                for (int64_t p = start; p <= pos; ++p)
                    acc += scores[static_cast<size_t>(p - start)] / sum * cache.load(false, p, kvh, d);
                float v = static_cast<float>(acc);
                if (s.gated_output) {
                    float g = qall[static_cast<size_t>(h) * q_head_stride + s.head_dim + d];
                    if (s.out_gate_bias != nullptr) g += s.out_gate_bias[d];
                    v *= static_cast<float>(sigmoid_host(g));
                }
                attn[static_cast<size_t>(h) * s.head_dim + d] = v;
            }
        }
        Vf o = matmul_ref(s.Wo, s.n_embd, s.n_head * s.head_dim, attn, 1);
        for (int j = 0; j < s.n_embd; ++j) out[static_cast<size_t>(t) * s.n_embd + j] = o[j];
    }
}

}  // namespace

void test_attention_extra(Device& dev, cudaStream_t stream, DevBuf& scratch) {
    const std::string backend = dev.backend_name();
    (void)backend;

    // Common plan builder helpers inside this function.
    auto resolve_attn_weights = [&](const Vf& Wq, const Vf& Wk, const Vf& Wv, const Vf& Wo, int n_embd,
                                    int n_head, int n_kv, int head_dim, bool gated, WeightPlan& pq, WeightPlan& pk,
                                    WeightPlan& pv, WeightPlan& po) {
        const int q_rows = n_head * head_dim * (gated ? 2 : 1);
        resolve_f32(dev, Wq, q_rows, n_embd, pq, "attn_extra q F32");
        resolve_f32(dev, Wk, n_kv * head_dim, n_embd, pk, "attn_extra k F32");
        resolve_f32(dev, Wv, n_kv * head_dim, n_embd, pv, "attn_extra v F32");
        resolve_f32(dev, Wo, n_embd, n_head * head_dim, po, "attn_extra o F32");
    };

    // 1) RoPE (rot_dim=4, theta=10000, Linear scale=2) + q/k RMSNorm + F16 KV, prompt rows=2 + multi-row decode.
    {
        const int n_embd = 8, n_head = 2, n_kv = 1, head_dim = 4, capacity = 8;
        Vf Wq = pattern(static_cast<size_t>(n_head * head_dim) * n_embd, 101);
        Vf Wk = pattern(static_cast<size_t>(n_kv * head_dim) * n_embd, 102);
        Vf Wv = pattern(static_cast<size_t>(n_kv * head_dim) * n_embd, 103);
        Vf Wo = pattern(static_cast<size_t>(n_embd) * (n_head * head_dim), 104);
        Vf q_norm = pattern(head_dim, 105);
        Vf k_norm = pattern(head_dim, 106);
        Vf x0 = pattern(static_cast<size_t>(2) * n_embd, 107);
        Vf x1 = pattern(static_cast<size_t>(3) * n_embd, 108);
        WeightPlan pq, pk, pv, po;
        resolve_attn_weights(Wq, Wk, Wv, Wo, n_embd, n_head, n_kv, head_dim, false, pq, pk, pv, po);
        DevBuf dqnorm, dknorm, dx0, dx1, dout0, dout1, dk, dv;
        upload_vec(dqnorm, q_norm);
        upload_vec(dknorm, k_norm);
        upload_vec(dx0, x0);
        upload_vec(dx1, x1);
        dout0.alloc(x0.size() * 4);
        dout1.alloc(x1.size() * 4);
        const size_t kv_bytes = static_cast<size_t>(capacity) * n_kv * head_dim * 2;
        dk.alloc(kv_bytes);
        dv.alloc(kv_bytes);
        cu(cudaMemset(dk.p, 0, kv_bytes), "attn rope kv zero k");
        cu(cudaMemset(dv.p, 0, kv_bytes), "attn rope kv zero v");
        AttentionPlan p;
        p.shape.n_embd = n_embd;
        p.shape.n_head = n_head;
        p.shape.n_kv = n_kv;
        p.shape.head_dim = head_dim;
        p.shape.scale = 0.0f;
        p.shape.sliding_window = 0;
        p.shape.gated_output = false;
        p.shape.rope.rot_dim = 4;
        p.shape.rope.theta = 10000.0f;
        p.shape.rope.scaling = RopeDesc::Scaling::Linear;
        p.shape.rope.scale = 2.0f;
        p.q = pq;
        p.k = pk;
        p.v = pv;
        p.o = po;
        p.q_norm = static_cast<const float*>(dqnorm.p);
        p.k_norm = static_cast<const float*>(dknorm.p);
        p.ops = &dev.ops().attention;
        StagePlan sp;
        sp.attention = &p;
        AttnRefSpec ref;
        ref.n_embd = n_embd;
        ref.n_head = n_head;
        ref.n_kv = n_kv;
        ref.head_dim = head_dim;
        ref.sliding_window = 0;
        ref.gated_output = false;
        ref.rope = p.shape.rope;
        ref.q_norm = q_norm.data();
        ref.k_norm = k_norm.data();
        ref.kv_format = KvFormat::F16;
        ref.capacity = capacity;
        ref.Wq = Wq;
        ref.Wk = Wk;
        ref.Wv = Wv;
        ref.Wo = Wo;
        HostKv hkv;
        hkv.init(KvFormat::F16, capacity, n_kv, head_dim);
        if (prepare_plan(dev, sp, true, "attention extras rope")) {
            KvCacheView kv;
            kv.format = KvFormat::F16;
            kv.k = dk.p;
            kv.v = dv.p;
            kv.capacity = capacity;
            kv.n_kv = n_kv;
            kv.head_dim = head_dim;
            AttentionPromptArgs pa;
            pa.x = static_cast<const float*>(dx0.p);
            pa.out = static_cast<float*>(dout0.p);
            pa.rows = 2;
            pa.pos0 = 0;
            pa.kv = kv;
            pa.scratch = as_scratch(scratch);
            pa.stream = as_stream(stream);
            Result r = dev.ops().attention.prompt(dev, p, pa);
            expect(r.ok(), "attention extras rope prompt launch: " + r.message);
            cu(cudaStreamSynchronize(stream), "attn rope prompt sync");
            Vf got0(x0.size());
            download_vec(dout0, got0);
            Vf ref0;
            attn_ref_forward(ref, x0, 2, 0, hkv, ref0);
            compare_f32("attention RoPE+norm F16 KV prompt rows=2", got0, ref0, 2e-4);
            AttentionDecodeArgs da;
            da.x = static_cast<const float*>(dx1.p);
            da.out = static_cast<float*>(dout1.p);
            da.rows = 3;
            da.pos0 = 2;
            da.kv = kv;
            da.scratch = as_scratch(scratch);
            da.stream = as_stream(stream);
            r = dev.ops().attention.decode(dev, p, da);
            expect(r.ok(), "attention extras rope decode launch: " + r.message);
            cu(cudaStreamSynchronize(stream), "attn rope decode sync");
            Vf got1(x1.size());
            download_vec(dout1, got1);
            Vf ref1;
            attn_ref_forward(ref, x1, 3, 2, hkv, ref1);
            compare_f32("attention RoPE+norm F16 KV multi-row decode rows=3", got1, ref1, 2e-4);
            std::vector<uint16_t> dk_bits(capacity * n_kv * head_dim), dv_bits(dk_bits.size());
            download_vec(dk, dk_bits);
            download_vec(dv, dv_bits);
            int kmis = 0;
            for (size_t i = 0; i < hkv.k16.size(); ++i) {
                kmis += dk_bits[i] != hkv.k16[i];
                kmis += dv_bits[i] != hkv.v16[i];
            }
            std::printf("[attention extras] RoPE/qk-norm fp16 KV bits_mismatches=%d %s\n", kmis,
                        kmis == 0 ? "PASS" : "FAIL");
            if (kmis != 0) ++g_fail;
            ++g_checks;
        }
        release_plan(dev, pq);
        release_plan(dev, pk);
        release_plan(dev, pv);
        release_plan(dev, po);
    }

    // 2) INT8 KV cache attention parity (head_dim=64, per-64 fp16 scales) + codec INT8 KV encode/decode.
    {
        const int n_embd = 8, n_head = 1, n_kv = 1, head_dim = 64, capacity = 4;
        Vf Wq = pattern(static_cast<size_t>(n_head * head_dim) * n_embd, 111, 0.0625f);
        Vf Wk = pattern(static_cast<size_t>(n_kv * head_dim) * n_embd, 112, 0.0625f);
        Vf Wv = pattern(static_cast<size_t>(n_kv * head_dim) * n_embd, 113, 0.0625f);
        Vf Wo = pattern(static_cast<size_t>(n_embd) * (n_head * head_dim), 114, 0.0625f);
        Vf x0 = pattern(static_cast<size_t>(3) * n_embd, 115);
        Vf x1 = pattern(static_cast<size_t>(1) * n_embd, 116);
        WeightPlan pq, pk, pv, po;
        resolve_attn_weights(Wq, Wk, Wv, Wo, n_embd, n_head, n_kv, head_dim, false, pq, pk, pv, po);
        DevBuf dx0, dx1, dout0, dout1, dk, dv, dks, dvs;
        upload_vec(dx0, x0);
        upload_vec(dx1, x1);
        dout0.alloc(x0.size() * 4);
        dout1.alloc(x1.size() * 4);
        const size_t kv_bytes = static_cast<size_t>(capacity) * n_kv * head_dim;
        const size_t scale_bytes = static_cast<size_t>(capacity) * n_kv * (head_dim / 64) * 2;
        dk.alloc(kv_bytes);
        dv.alloc(kv_bytes);
        dks.alloc(scale_bytes);
        dvs.alloc(scale_bytes);
        cu(cudaMemset(dk.p, 0, kv_bytes), "attn int8 kv zero k");
        cu(cudaMemset(dv.p, 0, kv_bytes), "attn int8 kv zero v");
        cu(cudaMemset(dks.p, 0, scale_bytes), "attn int8 kv zero ks");
        cu(cudaMemset(dvs.p, 0, scale_bytes), "attn int8 kv zero vs");
        AttentionPlan p;
        p.shape.n_embd = n_embd;
        p.shape.n_head = n_head;
        p.shape.n_kv = n_kv;
        p.shape.head_dim = head_dim;
        p.shape.scale = 0.0f;
        p.q = pq;
        p.k = pk;
        p.v = pv;
        p.o = po;
        p.ops = &dev.ops().attention;
        StagePlan sp;
        sp.attention = &p;
        AttnRefSpec ref;
        ref.n_embd = n_embd;
        ref.n_head = n_head;
        ref.n_kv = n_kv;
        ref.head_dim = head_dim;
        ref.kv_format = KvFormat::INT8;
        ref.capacity = capacity;
        ref.Wq = Wq;
        ref.Wk = Wk;
        ref.Wv = Wv;
        ref.Wo = Wo;
        HostKv hkv;
        hkv.init(KvFormat::INT8, capacity, n_kv, head_dim);
        if (prepare_plan(dev, sp, true, "attention extras int8")) {
            KvCacheView kv;
            kv.format = KvFormat::INT8;
            kv.k = dk.p;
            kv.v = dv.p;
            kv.k_scales = dks.p;
            kv.v_scales = dvs.p;
            kv.capacity = capacity;
            kv.n_kv = n_kv;
            kv.head_dim = head_dim;
            AttentionPromptArgs pa;
            pa.x = static_cast<const float*>(dx0.p);
            pa.out = static_cast<float*>(dout0.p);
            pa.rows = 3;
            pa.pos0 = 0;
            pa.kv = kv;
            pa.scratch = as_scratch(scratch);
            pa.stream = as_stream(stream);
            Result r = dev.ops().attention.prompt(dev, p, pa);
            expect(r.ok(), "attention extras int8 prompt launch: " + r.message);
            cu(cudaStreamSynchronize(stream), "attn int8 prompt sync");
            Vf got0(x0.size());
            download_vec(dout0, got0);
            Vf ref0;
            attn_ref_forward(ref, x0, 3, 0, hkv, ref0);
            compare_f32("attention INT8 KV prompt rows=3", got0, ref0, 3e-2);
            AttentionDecodeArgs da;
            da.x = static_cast<const float*>(dx1.p);
            da.out = static_cast<float*>(dout1.p);
            da.rows = 1;
            da.pos0 = 3;
            da.kv = kv;
            da.scratch = as_scratch(scratch);
            da.stream = as_stream(stream);
            r = dev.ops().attention.decode(dev, p, da);
            expect(r.ok(), "attention extras int8 decode launch: " + r.message);
            cu(cudaStreamSynchronize(stream), "attn int8 decode sync");
            Vf got1(x1.size());
            download_vec(dout1, got1);
            Vf ref1;
            attn_ref_forward(ref, x1, 1, 3, hkv, ref1);
            compare_f32("attention INT8 KV decode pos=3", got1, ref1, 3e-2);
            std::vector<int8_t> dk8(kv_bytes), dv8(kv_bytes);
            std::vector<uint16_t> dks_h(scale_bytes / 2), dvs_h(scale_bytes / 2);
            download_vec(dk, dk8);
            download_vec(dv, dv8);
            download_vec(dks, dks_h);
            download_vec(dvs, dvs_h);
            int code_mis = 0, scale_mis = 0;
            for (size_t i = 0; i < dk8.size(); ++i) {
                code_mis += dk8[i] != hkv.k8[i];
                code_mis += dv8[i] != hkv.v8[i];
            }
            for (size_t i = 0; i < dks_h.size(); ++i) {
                scale_mis += dks_h[i] != hkv.ks[i];
                scale_mis += dvs_h[i] != hkv.vs[i];
            }
            const bool kvok = code_mis == 0 && scale_mis == 0;
            std::printf("[attention extras] INT8 KV codes_mismatches=%d scales_mismatches=%d %s\n", code_mis,
                        scale_mis, kvok ? "PASS" : "FAIL");
            if (!kvok) ++g_fail;
            ++g_checks;
        }
        release_plan(dev, pq);
        release_plan(dev, pk);
        release_plan(dev, pv);
        release_plan(dev, po);

        // Codec INT8 kv_encode/decode roundtrip (K then V concatenated source convention).
        const int cells = 2, width = n_kv * head_dim;
        Vf src(static_cast<size_t>(2) * cells * width);
        for (size_t i = 0; i < src.size(); ++i) src[i] = pattern(1, static_cast<int>(i) + 5, 0.125f)[0];
        DevBuf dsrc, ddst;
        upload_vec(dsrc, src);
        ddst.alloc(src.size() * 4);
        KvCacheView kv;
        kv.format = KvFormat::INT8;
        kv.k = dk.p;
        kv.v = dv.p;
        kv.k_scales = dks.p;
        kv.v_scales = dvs.p;
        kv.capacity = capacity;
        kv.n_kv = n_kv;
        kv.head_dim = head_dim;
        Result r = dev.ops().codec.kv_encode(dev, kv, static_cast<const float*>(dsrc.p), cells, as_stream(stream));
        expect(r.ok(), "codec kv_encode INT8 launch: " + r.message);
        r = dev.ops().codec.kv_decode(dev, kv, static_cast<float*>(ddst.p), cells, as_stream(stream));
        expect(r.ok(), "codec kv_decode INT8 launch: " + r.message);
        cu(cudaStreamSynchronize(stream), "codec int8 kv sync");
        Vf got(src.size());
        download_vec(ddst, got);
        Vf refv(src.size());
        HostKv tmp;
        tmp.init(KvFormat::INT8, capacity, n_kv, head_dim);
        for (int t = 0; t < cells; ++t) {
            const float* ksrc = src.data() + static_cast<size_t>(t) * width;
            const float* vsrc = src.data() + static_cast<size_t>(cells + t) * width;
            tmp.store(true, t, 0, ksrc);
            tmp.store(false, t, 0, vsrc);
            for (int d = 0; d < width; ++d) {
                refv[static_cast<size_t>(t) * width + d] = tmp.load(true, t, 0, d);
                refv[static_cast<size_t>(cells + t) * width + d] = tmp.load(false, t, 0, d);
            }
        }
        compare_f32("codec INT8 kv_encode/decode", got, refv, 0.0);
    }

    // 3) Sliding window=2 + gated output (q|gate) + out_gate_bias, prompt rows=2 + multi-row decode rows=3, capture.
    {
        const int n_embd = 8, n_head = 2, n_kv = 1, head_dim = 4, capacity = 8;
        Vf Wq = pattern(static_cast<size_t>(n_head * 2 * head_dim) * n_embd, 121);
        Vf Wk = pattern(static_cast<size_t>(n_kv * head_dim) * n_embd, 122);
        Vf Wv = pattern(static_cast<size_t>(n_kv * head_dim) * n_embd, 123);
        Vf Wo = pattern(static_cast<size_t>(n_embd) * (n_head * head_dim), 124);
        Vf gbias = pattern(head_dim, 125);
        Vf x0 = pattern(static_cast<size_t>(2) * n_embd, 126);
        Vf x1 = pattern(static_cast<size_t>(3) * n_embd, 127);
        WeightPlan pq, pk, pv, po;
        resolve_attn_weights(Wq, Wk, Wv, Wo, n_embd, n_head, n_kv, head_dim, true, pq, pk, pv, po);
        DevBuf dgb, dx0, dx1, dout0, dout1, dk, dv, dbk, dbv;
        upload_vec(dgb, gbias);
        upload_vec(dx0, x0);
        upload_vec(dx1, x1);
        dout0.alloc(x0.size() * 4);
        dout1.alloc(x1.size() * 4);
        const size_t kv_bytes = static_cast<size_t>(capacity) * n_kv * head_dim * 2;
        dk.alloc(kv_bytes);
        dv.alloc(kv_bytes);
        dbk.alloc(kv_bytes);
        dbv.alloc(kv_bytes);
        cu(cudaMemset(dk.p, 0, kv_bytes), "attn window kv zero k");
        cu(cudaMemset(dv.p, 0, kv_bytes), "attn window kv zero v");
        AttentionPlan p;
        p.shape.n_embd = n_embd;
        p.shape.n_head = n_head;
        p.shape.n_kv = n_kv;
        p.shape.head_dim = head_dim;
        p.shape.scale = 0.0f;
        p.shape.sliding_window = 2;
        p.shape.gated_output = true;
        p.q = pq;
        p.k = pk;
        p.v = pv;
        p.o = po;
        p.out_gate_bias = static_cast<const float*>(dgb.p);
        p.ops = &dev.ops().attention;
        StagePlan sp;
        sp.attention = &p;
        AttnRefSpec ref;
        ref.n_embd = n_embd;
        ref.n_head = n_head;
        ref.n_kv = n_kv;
        ref.head_dim = head_dim;
        ref.sliding_window = 2;
        ref.gated_output = true;
        ref.out_gate_bias = gbias.data();
        ref.kv_format = KvFormat::F16;
        ref.capacity = capacity;
        ref.Wq = Wq;
        ref.Wk = Wk;
        ref.Wv = Wv;
        ref.Wo = Wo;
        HostKv hkv;
        hkv.init(KvFormat::F16, capacity, n_kv, head_dim);
        if (prepare_plan(dev, sp, true, "attention extras window/gated")) {
            KvCacheView kv;
            kv.format = KvFormat::F16;
            kv.k = dk.p;
            kv.v = dv.p;
            kv.capacity = capacity;
            kv.n_kv = n_kv;
            kv.head_dim = head_dim;
            AttentionPromptArgs pa;
            pa.x = static_cast<const float*>(dx0.p);
            pa.out = static_cast<float*>(dout0.p);
            pa.rows = 2;
            pa.pos0 = 0;
            pa.kv = kv;
            pa.scratch = as_scratch(scratch);
            pa.stream = as_stream(stream);
            Result r = dev.ops().attention.prompt(dev, p, pa);
            expect(r.ok(), "attention extras window prompt launch: " + r.message);
            cu(cudaStreamSynchronize(stream), "attn window prompt sync");
            Vf got0(x0.size());
            download_vec(dout0, got0);
            Vf ref0;
            attn_ref_forward(ref, x0, 2, 0, hkv, ref0);
            compare_f32("attention sliding-window+gated prompt rows=2", got0, ref0, 2e-4);
            cu(cudaMemcpy(dbk.p, dk.p, kv_bytes, cudaMemcpyDeviceToDevice), "attn window backup k");
            cu(cudaMemcpy(dbv.p, dv.p, kv_bytes, cudaMemcpyDeviceToDevice), "attn window backup v");
            cu(cudaStreamSynchronize(stream), "attn window backup sync");
            AttentionDecodeArgs da;
            da.x = static_cast<const float*>(dx1.p);
            da.out = static_cast<float*>(dout1.p);
            da.rows = 3;
            da.pos0 = 2;
            da.kv = kv;
            da.scratch = as_scratch(scratch);
            da.stream = as_stream(stream);
            r = dev.ops().attention.decode(dev, p, da);
            expect(r.ok(), "attention extras window decode launch: " + r.message);
            cu(cudaStreamSynchronize(stream), "attn window decode sync");
            Vf got1(x1.size());
            download_vec(dout1, got1);
            Vf ref1;
            attn_ref_forward(ref, x1, 3, 2, hkv, ref1);
            compare_f32("attention sliding-window+gated multi-row decode rows=3", got1, ref1, 2e-4);
            // Captured multi-row decode from restored pre-decode KV.
            cu(cudaMemcpy(dk.p, dbk.p, kv_bytes, cudaMemcpyDeviceToDevice), "attn window restore k");
            cu(cudaMemcpy(dv.p, dbv.p, kv_bytes, cudaMemcpyDeviceToDevice), "attn window restore v");
            cu(cudaStreamSynchronize(stream), "attn window restore sync");
            DevBuf dcap;
            dcap.alloc(x1.size() * 4);
            AttentionDecodeArgs ca = da;
            ca.out = static_cast<float*>(dcap.p);
            const bool cap_ok = run_captured(
                stream,
                [&](Stream s) {
                    ca.stream = s;
                    return dev.ops().attention.decode(dev, p, ca);
                },
                "attention extras decode capture");
            if (cap_ok) {
                cu(cudaStreamSynchronize(stream), "attn window capture sync");
                Vf cgot(x1.size());
                download_vec(dcap, cgot);
                compare_f32("attention gated window decode captured_vs_eager", cgot, got1, 0.0);
            }
        }
        release_plan(dev, pq);
        release_plan(dev, pk);
        release_plan(dev, pv);
        release_plan(dev, po);
    }
}
