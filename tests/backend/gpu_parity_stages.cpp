// tests/backend/gpu_parity_stages.cpp - MoE, attention and Mamba-2 GPU parity cases for inferrum_gpu_parity_test.
#include "gpu_parity_common.hpp"
#include "arch/mamba_test_common.hpp"

using namespace basalt::backend;
using namespace gp;

namespace mtest = basalt::backend::arch::mamba_test;

// ---- MoE: gated SwiGLU with shared expert, ungated ReLU2 with shared expert, capture ------------------------

struct MoeRefInputs {
    int n_embd = 0, n_ff = 0, n_expert = 0, top_k = 0, rows = 0;
    Vf routerW, x;
    Vf shared_gate, shared_up, shared_down;
    Vf expert_gate_up;  // [n_expert][2*n_ff][n_embd] when gated
    Vf expert_up;       // [n_expert][n_ff][n_embd] when ungated
    Vf expert_down;     // [n_expert][n_embd][n_ff]
    bool gated = true;
    bool shared_gated = true;
    ActivationKind act = ActivationKind::SwiGLU;
};

void moe_host_ref(const MoeRefInputs& in, Vf& out, std::vector<int32_t>& ids, Vf& weights) {
    const Vf logits = matmul_ref(in.routerW, in.n_expert, in.n_embd, in.x, in.rows);
    ids.assign(static_cast<size_t>(in.rows) * in.top_k, -1);
    weights.assign(static_cast<size_t>(in.rows) * in.top_k, 0.0f);
    out.assign(static_cast<size_t>(in.rows) * in.n_embd, 0.0f);
    for (int r = 0; r < in.rows; ++r) {
        std::vector<double> prob(in.n_expert);
        double mx = logits[static_cast<size_t>(r) * in.n_expert];
        for (int e = 1; e < in.n_expert; ++e)
            mx = std::fmax(mx, logits[static_cast<size_t>(r) * in.n_expert + e]);
        double sum = 0.0;
        for (int e = 0; e < in.n_expert; ++e) {
            prob[e] = std::exp(logits[static_cast<size_t>(r) * in.n_expert + e] - mx);
            sum += prob[e];
        }
        for (int e = 0; e < in.n_expert; ++e) prob[e] /= sum;
        std::vector<int> used;
        double wsum = 0.0;
        for (int k = 0; k < in.top_k; ++k) {
            int best = -1;
            for (int e = 0; e < in.n_expert; ++e) {
                if (std::find(used.begin(), used.end(), e) != used.end()) continue;
                if (best < 0 || prob[e] > prob[best]) best = e;
            }
            used.push_back(best);
            ids[static_cast<size_t>(r) * in.top_k + k] = best;
            weights[static_cast<size_t>(r) * in.top_k + k] = static_cast<float>(prob[best]);
            wsum += prob[best];
        }
        if (wsum > 0.0)
            for (int k = 0; k < in.top_k; ++k)
                weights[static_cast<size_t>(r) * in.top_k + k] = static_cast<float>(
                    weights[static_cast<size_t>(r) * in.top_k + k] / wsum);
        const float* xr = in.x.data() + static_cast<size_t>(r) * in.n_embd;
        auto run_ffn = [&](const float* gate, const float* up, const float* down, bool gated, ActivationKind act) {
            Vf h(in.n_ff, 0.0f);
            for (int f = 0; f < in.n_ff; ++f) {
                double u = 0.0;
                for (int j = 0; j < in.n_embd; ++j)
                    u += static_cast<double>(up[static_cast<size_t>(f) * in.n_embd + j]) * xr[j];
                if (gated) {
                    double g = 0.0;
                    for (int j = 0; j < in.n_embd; ++j)
                        g += static_cast<double>(gate[static_cast<size_t>(f) * in.n_embd + j]) * xr[j];
                    h[f] = act == ActivationKind::ReLU2
                               ? static_cast<float>((g > 0.0 ? g : 0.0) * (g > 0.0 ? g : 0.0) * u)
                               : static_cast<float>(silu_d(g) * u);
                } else {
                    h[f] = static_cast<float>(act == ActivationKind::ReLU2
                                                  ? (u > 0.0 ? u * u : 0.0)
                                                  : (act == ActivationKind::SiLU ? silu_d(u) : u));
                }
            }
            Vf y(in.n_embd, 0.0f);
            for (int o = 0; o < in.n_embd; ++o) {
                double acc = 0.0;
                for (int f = 0; f < in.n_ff; ++f)
                    acc += static_cast<double>(down[static_cast<size_t>(o) * in.n_ff + f]) * h[f];
                y[o] = static_cast<float>(acc);
            }
            return y;
        };
        Vf sh = run_ffn(in.shared_gate.data(), in.shared_up.data(), in.shared_down.data(), in.shared_gated, in.act);
        for (int o = 0; o < in.n_embd; ++o) out[static_cast<size_t>(r) * in.n_embd + o] += sh[o];
        for (int k = 0; k < in.top_k; ++k) {
            const int e = ids[static_cast<size_t>(r) * in.top_k + k];
            const float w = weights[static_cast<size_t>(r) * in.top_k + k];
            const float* up;
            const float* gate = nullptr;
            if (in.gated) {
                const size_t stride = static_cast<size_t>(2 * in.n_ff) * in.n_embd;
                const float* blob = in.expert_gate_up.data() + static_cast<size_t>(e) * stride;
                gate = blob;
                up = blob + static_cast<size_t>(in.n_ff) * in.n_embd;
            } else {
                const size_t stride = static_cast<size_t>(in.n_ff) * in.n_embd;
                up = in.expert_up.data() + static_cast<size_t>(e) * stride;
            }
            const float* down =
                in.expert_down.data() + static_cast<size_t>(e) * in.n_embd * in.n_ff;
            Vf rv = run_ffn(gate, up, down, in.gated, in.act);
            for (int o = 0; o < in.n_embd; ++o)
                out[static_cast<size_t>(r) * in.n_embd + o] += w * rv[o];
        }
    }
}

void test_moe(Device& dev, cudaStream_t stream, DevBuf& scratch) {
    // 1) Gated SwiGLU experts + gated SwiGLU shared expert, F32 weights, F32 router.
    {
        MoeRefInputs in;
        in.n_embd = 8;
        in.n_ff = 8;
        in.n_expert = 4;
        in.top_k = 2;
        in.rows = 2;
        in.gated = true;
        in.shared_gated = true;
        in.act = ActivationKind::SwiGLU;
        in.routerW = pattern(static_cast<size_t>(in.n_expert) * in.n_embd, 41);
        in.x = pattern(static_cast<size_t>(in.rows) * in.n_embd, 42);
        in.shared_gate = pattern(static_cast<size_t>(in.n_ff) * in.n_embd, 43);
        in.shared_up = pattern(static_cast<size_t>(in.n_ff) * in.n_embd, 44);
        in.shared_down = pattern(static_cast<size_t>(in.n_embd) * in.n_ff, 45);
        in.expert_gate_up = pattern(static_cast<size_t>(in.n_expert) * 2 * in.n_ff * in.n_embd, 46);
        in.expert_down = pattern(static_cast<size_t>(in.n_expert) * in.n_embd * in.n_ff, 47);
        WeightPlan pr, psg, psu, psd;
        resolve_f32(dev, in.routerW, in.n_expert, in.n_embd, pr, "moe router F32", TensorRole::Router);
        resolve_f32(dev, in.shared_gate, in.n_ff, in.n_embd, psg, "moe shared gate F32");
        resolve_f32(dev, in.shared_up, in.n_ff, in.n_embd, psu, "moe shared up F32");
        resolve_f32(dev, in.shared_down, in.n_embd, in.n_ff, psd, "moe shared down F32");
        DevBuf dx, dout, dids, dw, dlogits, dstatus;
        upload_vec(dx, in.x);
        dout.alloc(in.x.size() * sizeof(float));
        dids.alloc(static_cast<size_t>(in.rows) * in.top_k * sizeof(int32_t));
        dw.alloc(static_cast<size_t>(in.rows) * in.top_k * sizeof(float));
        dlogits.alloc(static_cast<size_t>(in.rows) * in.n_expert * sizeof(float));
        dstatus.alloc(static_cast<size_t>(in.rows) * sizeof(uint32_t));
        MoePlan p;
        p.n_embd = in.n_embd;
        p.n_ff = in.n_ff;
        p.n_expert = in.n_expert;
        p.top_k = in.top_k;
        p.router.router = pr;
        p.router.n_embd = in.n_embd;
        p.router.n_expert = in.n_expert;
        p.router.top_k = in.top_k;
        p.router.score = RouterScore::Softmax;
        p.router.normalize = true;
        p.router.routed_scale = 1.0f;
        p.experts.gate_up.data = in.expert_gate_up.data();
        p.experts.gate_up.fmt = QuantFormat::F32;
        p.experts.gate_up.rows = 2 * in.n_ff;
        p.experts.gate_up.cols = in.n_embd;
        p.experts.gate_up.row_bytes = static_cast<int64_t>(in.n_embd) * 4;
        p.experts.down.data = in.expert_down.data();
        p.experts.down.fmt = QuantFormat::F32;
        p.experts.down.rows = in.n_embd;
        p.experts.down.cols = in.n_ff;
        p.experts.down.row_bytes = static_cast<int64_t>(in.n_ff) * 4;
        p.experts.n_expert = in.n_expert;
        p.experts.n_ff = in.n_ff;
        p.experts.n_embd = in.n_embd;
        p.experts.top_k = in.top_k;
        p.experts.gated = true;
        p.has_shared = true;
        p.shared.gate = psg;
        p.shared.up = psu;
        p.shared.down = psd;
        p.shared.gated = true;
        p.shared.act = ActivationKind::SwiGLU;
        p.gated = true;
        p.act = ActivationKind::SwiGLU;
        p.ops = &dev.ops().moe;
        StagePlan sp;
        sp.moe = &p;
        if (prepare_plan(dev, sp, true, "moe gated")) {
            RouterOut ro{static_cast<int32_t*>(dids.p), static_cast<float*>(dw.p),
                         static_cast<float*>(dlogits.p), static_cast<uint32_t*>(dstatus.p)};
            MoeDecodeArgs a;
            a.x = static_cast<const float*>(dx.p);
            a.out = static_cast<float*>(dout.p);
            a.rows = in.rows;
            a.router_out = &ro;
            a.scratch = as_scratch(scratch);
            a.stream = as_stream(stream);
            Result r = dev.ops().moe.decode(dev, p, a);
            expect(r.ok(), "moe gated launch: " + r.message);
            cu(cudaStreamSynchronize(stream), "moe gated sync");
            Vf got(in.x.size());
            std::vector<int32_t> ids(static_cast<size_t>(in.rows) * in.top_k);
            Vf weights(static_cast<size_t>(in.rows) * in.top_k);
            std::vector<uint32_t> status(in.rows);
            download_vec(dout, got);
            download_vec(dids, ids);
            download_vec(dw, weights);
            download_vec(dstatus, status);
            Vf ref;
            std::vector<int32_t> ref_ids;
            Vf ref_w;
            moe_host_ref(in, ref, ref_ids, ref_w);
            compare_f32("moe gated SwiGLU+shared F32", got, ref, 2e-4);
            compare_i32("moe gated router ids", ids, ref_ids);
            compare_f32("moe gated router weights", weights, ref_w, 1e-5);
            bool st_ok = true;
            for (uint32_t s : status) st_ok = st_ok && s == kRouterStatusOk;
            expect(st_ok, "moe gated router status Ok");
            // Captured vs eager.
            DevBuf cout, cids, cw, clogits, cstatus;
            cout.alloc(dout.bytes);
            cids.alloc(dids.bytes);
            cw.alloc(dw.bytes);
            clogits.alloc(dlogits.bytes);
            cstatus.alloc(dstatus.bytes);
            RouterOut cro{static_cast<int32_t*>(cids.p), static_cast<float*>(cw.p), static_cast<float*>(clogits.p),
                          static_cast<uint32_t*>(cstatus.p)};
            MoeDecodeArgs ca = a;
            ca.out = static_cast<float*>(cout.p);
            ca.router_out = &cro;
            const bool cap_ok = run_captured(
                stream,
                [&](Stream s) {
                    ca.stream = s;
                    return dev.ops().moe.decode(dev, p, ca);
                },
                "moe gated capture");
            if (cap_ok) {
                cu(cudaStreamSynchronize(stream), "moe capture sync");
                Vf cgot(in.x.size());
                std::vector<int32_t> cids_h(ids.size());
                Vf cw_h(weights.size());
                download_vec(cout, cgot);
                download_vec(cids, cids_h);
                download_vec(cw, cw_h);
                compare_f32("moe gated captured_vs_eager", cgot, got, 0.0);
                expect(cids_h == ids, "moe captured_vs_eager ids identical");
            }
        }
        release_plan(dev, pr);
        release_plan(dev, psg);
        release_plan(dev, psu);
        release_plan(dev, psd);
    }

    // 2) Ungated ReLU2 experts + ungated ReLU2 shared expert, F32 weights, internal router.
    {
        MoeRefInputs in;
        in.n_embd = 8;
        in.n_ff = 8;
        in.n_expert = 3;
        in.top_k = 2;
        in.rows = 2;
        in.gated = false;
        in.shared_gated = false;
        in.act = ActivationKind::ReLU2;
        in.routerW = pattern(static_cast<size_t>(in.n_expert) * in.n_embd, 51);
        in.x = pattern(static_cast<size_t>(in.rows) * in.n_embd, 52);
        in.shared_up = pattern(static_cast<size_t>(in.n_ff) * in.n_embd, 53);
        in.shared_down = pattern(static_cast<size_t>(in.n_embd) * in.n_ff, 54);
        in.expert_up = pattern(static_cast<size_t>(in.n_expert) * in.n_ff * in.n_embd, 55);
        in.expert_down = pattern(static_cast<size_t>(in.n_expert) * in.n_embd * in.n_ff, 56);
        WeightPlan pr, psu, psd;
        resolve_f32(dev, in.routerW, in.n_expert, in.n_embd, pr, "moe ungated router F32", TensorRole::Router);
        resolve_f32(dev, in.shared_up, in.n_ff, in.n_embd, psu, "moe ungated shared up F32");
        resolve_f32(dev, in.shared_down, in.n_embd, in.n_ff, psd, "moe ungated shared down F32");
        DevBuf dx, dout;
        upload_vec(dx, in.x);
        dout.alloc(in.x.size() * sizeof(float));
        MoePlan p;
        p.n_embd = in.n_embd;
        p.n_ff = in.n_ff;
        p.n_expert = in.n_expert;
        p.top_k = in.top_k;
        p.router.router = pr;
        p.router.n_embd = in.n_embd;
        p.router.n_expert = in.n_expert;
        p.router.top_k = in.top_k;
        p.router.score = RouterScore::Softmax;
        p.router.normalize = true;
        p.router.routed_scale = 1.0f;
        p.experts.up.data = in.expert_up.data();
        p.experts.up.fmt = QuantFormat::F32;
        p.experts.up.rows = in.n_ff;
        p.experts.up.cols = in.n_embd;
        p.experts.up.row_bytes = static_cast<int64_t>(in.n_embd) * 4;
        p.experts.down.data = in.expert_down.data();
        p.experts.down.fmt = QuantFormat::F32;
        p.experts.down.rows = in.n_embd;
        p.experts.down.cols = in.n_ff;
        p.experts.down.row_bytes = static_cast<int64_t>(in.n_ff) * 4;
        p.experts.n_expert = in.n_expert;
        p.experts.n_ff = in.n_ff;
        p.experts.n_embd = in.n_embd;
        p.experts.top_k = in.top_k;
        p.experts.gated = false;
        p.has_shared = true;
        p.shared.up = psu;
        p.shared.down = psd;
        p.shared.gated = false;
        p.shared.act = ActivationKind::ReLU2;
        p.gated = false;
        p.act = ActivationKind::ReLU2;
        p.ops = &dev.ops().moe;
        StagePlan sp;
        sp.moe = &p;
        if (prepare_plan(dev, sp, false, "moe ungated ReLU2")) {
            MoeDecodeArgs a;
            a.x = static_cast<const float*>(dx.p);
            a.out = static_cast<float*>(dout.p);
            a.rows = in.rows;
            a.scratch = as_scratch(scratch);
            a.stream = as_stream(stream);
            Result r = dev.ops().moe.decode(dev, p, a);
            expect(r.ok(), "moe ungated launch: " + r.message);
            cu(cudaStreamSynchronize(stream), "moe ungated sync");
            Vf got(in.x.size());
            download_vec(dout, got);
            Vf ref;
            std::vector<int32_t> ref_ids;
            Vf ref_w;
            moe_host_ref(in, ref, ref_ids, ref_w);
            compare_f32("moe ungated ReLU2+shared F32", got, ref, 2e-4);
        }
        release_plan(dev, pr);
        release_plan(dev, psu);
        release_plan(dev, psd);
    }
}

// ---- attention: F32 projections + fp16 KV cache, prompt rows=2 + single-row decode + capture ---------------

void attention_host_ref(const AttentionPlan& p, int n_embd, int n_head, int n_kv, int head_dim, float scale,
                        const Vf& x, int rows, int64_t pos0, const Vf& Wq, const Vf& Wk, const Vf& Wv, const Vf& Wo,
                        std::vector<uint16_t>& kbits, std::vector<uint16_t>& vbits, Vf& out) {
    (void)p;
    const int kv_w = n_kv * head_dim;
    for (int r = 0; r < rows; ++r) {
        const int64_t pos = pos0 + r;
        Vf xr(x.begin() + static_cast<ptrdiff_t>(r) * n_embd,
              x.begin() + static_cast<ptrdiff_t>(r + 1) * n_embd);
        Vf q = matmul_ref(Wq, n_head * head_dim, n_embd, xr, 1);
        Vf k = matmul_ref(Wk, kv_w, n_embd, xr, 1);
        Vf v = matmul_ref(Wv, kv_w, n_embd, xr, 1);
        for (int j = 0; j < kv_w; ++j) {
            kbits[static_cast<size_t>(pos) * kv_w + j] = codec::f32_to_fp16(k[j]);
            vbits[static_cast<size_t>(pos) * kv_w + j] = codec::f32_to_fp16(v[j]);
        }
        Vf attn(static_cast<size_t>(n_head) * head_dim, 0.0f);
        const int group = n_head / n_kv;
        for (int h = 0; h < n_head; ++h) {
            const int kh = group > 0 ? h / group : h % n_kv;
            std::vector<double> scores(static_cast<size_t>(pos) + 1);
            double mx = -std::numeric_limits<double>::infinity();
            for (int64_t pp = 0; pp <= pos; ++pp) {
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    const uint16_t kb = kbits[static_cast<size_t>(pp) * kv_w + kh * head_dim + d];
                    dot += static_cast<double>(q[h * head_dim + d]) * codec::fp16_to_f32(kb);
                }
                scores[pp] = dot * scale;
                mx = std::fmax(mx, scores[pp]);
            }
            double sum = 0.0;
            for (int64_t pp = 0; pp <= pos; ++pp) {
                scores[pp] = std::exp(scores[pp] - mx);
                sum += scores[pp];
            }
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int64_t pp = 0; pp <= pos; ++pp) {
                    const uint16_t vb = vbits[static_cast<size_t>(pp) * kv_w + kh * head_dim + d];
                    acc += scores[pp] / sum * codec::fp16_to_f32(vb);
                }
                attn[h * head_dim + d] = static_cast<float>(acc);
            }
        }
        Vf o = matmul_ref(Wo, n_embd, n_head * head_dim, attn, 1);
        for (int j = 0; j < n_embd; ++j) out[static_cast<size_t>(r) * n_embd + j] = o[j];
    }
}

void test_attention(Device& dev, cudaStream_t stream, DevBuf& scratch) {
    const int n_embd = 8, n_head = 2, n_kv = 1, head_dim = 4, capacity = 8;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    Vf Wq = pattern(static_cast<size_t>(n_head * head_dim) * n_embd, 61);
    Vf Wk = pattern(static_cast<size_t>(n_kv * head_dim) * n_embd, 62);
    Vf Wv = pattern(static_cast<size_t>(n_kv * head_dim) * n_embd, 63);
    Vf Wo = pattern(static_cast<size_t>(n_embd) * (n_head * head_dim), 64);
    Vf x_prompt = pattern(2 * n_embd, 65);
    Vf x_decode = pattern(n_embd, 66);
    WeightPlan pq, pk, pv, po;
    resolve_f32(dev, Wq, n_head * head_dim, n_embd, pq, "attention q F32");
    resolve_f32(dev, Wk, n_kv * head_dim, n_embd, pk, "attention k F32");
    resolve_f32(dev, Wv, n_kv * head_dim, n_embd, pv, "attention v F32");
    resolve_f32(dev, Wo, n_embd, n_head * head_dim, po, "attention o F32");
    const size_t kv_bytes = static_cast<size_t>(capacity) * n_kv * head_dim * 2;
    DevBuf dk, dv, dbk, dbv, dxp, doutp, dxd, doutd;
    dk.alloc(kv_bytes);
    dv.alloc(kv_bytes);
    dbk.alloc(kv_bytes);
    dbv.alloc(kv_bytes);
    cu(cudaMemset(dk.p, 0, kv_bytes), "attention kv k zero");
    cu(cudaMemset(dv.p, 0, kv_bytes), "attention kv v zero");
    upload_vec(dxp, x_prompt);
    doutp.alloc(x_prompt.size() * sizeof(float));
    upload_vec(dxd, x_decode);
    doutd.alloc(x_decode.size() * sizeof(float));
    AttentionPlan p;
    p.shape.n_embd = n_embd;
    p.shape.n_head = n_head;
    p.shape.n_kv = n_kv;
    p.shape.head_dim = head_dim;
    p.shape.scale = scale;
    p.shape.sliding_window = 0;
    p.shape.gated_output = false;
    p.shape.output_bf16 = false;
    p.q = pq;
    p.k = pk;
    p.v = pv;
    p.o = po;
    p.ops = &dev.ops().attention;
    StagePlan sp;
    sp.attention = &p;
    std::vector<uint16_t> kbits(static_cast<size_t>(capacity) * n_kv * head_dim, 0);
    std::vector<uint16_t> vbits(kbits.size(), 0);
    if (prepare_plan(dev, sp, true, "attention")) {
        KvCacheView kv;
        kv.format = KvFormat::F16;
        kv.k = dk.p;
        kv.v = dv.p;
        kv.capacity = capacity;
        kv.n_kv = n_kv;
        kv.head_dim = head_dim;
        AttentionPromptArgs pa;
        pa.x = static_cast<const float*>(dxp.p);
        pa.out = static_cast<float*>(doutp.p);
        pa.rows = 2;
        pa.pos0 = 0;
        pa.kv = kv;
        pa.scratch = as_scratch(scratch);
        pa.stream = as_stream(stream);
        Result r = dev.ops().attention.prompt(dev, p, pa);
        expect(r.ok(), "attention prompt launch: " + r.message);
        cu(cudaStreamSynchronize(stream), "attention prompt sync");
        Vf got_prompt(x_prompt.size());
        download_vec(doutp, got_prompt);
        Vf ref_prompt(x_prompt.size());
        attention_host_ref(p, n_embd, n_head, n_kv, head_dim, scale, x_prompt, 2, 0, Wq, Wk, Wv, Wo, kbits, vbits,
                           ref_prompt);
        compare_f32("attention prompt rows=2 F32 proj fp16 KV", got_prompt, ref_prompt, 2e-4);
        // Device KV cache must match the host fp16 cells for positions 0..1.
        std::vector<uint16_t> got_k(capacity * n_kv * head_dim), got_v(got_k.size());
        download_vec(dk, got_k);
        download_vec(dv, got_v);
        int kv_mismatch = 0;
        const int kv_w = n_kv * head_dim;
        for (int i = 0; i < 2 * kv_w; ++i) {
            if (got_k[static_cast<size_t>(i)] != kbits[static_cast<size_t>(i)]) ++kv_mismatch;
            if (got_v[static_cast<size_t>(i)] != vbits[static_cast<size_t>(i)]) ++kv_mismatch;
        }
        std::printf("[attention] fp16 KV cache cells bits_mismatches=%d %s\n", kv_mismatch,
                    kv_mismatch == 0 ? "PASS" : "FAIL");
        expect(kv_mismatch == 0, "attention fp16 KV cells match host fp16 bits");

        // Backup pre-decode KV cache, then single-row decode at pos0=2.
        cu(cudaMemcpy(dbk.p, dk.p, kv_bytes, cudaMemcpyDeviceToDevice), "attention kv backup k");
        cu(cudaMemcpy(dbv.p, dv.p, kv_bytes, cudaMemcpyDeviceToDevice), "attention kv backup v");
        cu(cudaStreamSynchronize(stream), "attention kv backup sync");
        AttentionDecodeArgs da;
        da.x = static_cast<const float*>(dxd.p);
        da.out = static_cast<float*>(doutd.p);
        da.rows = 1;
        da.pos0 = 2;
        da.kv = kv;
        da.scratch = as_scratch(scratch);
        da.stream = as_stream(stream);
        r = dev.ops().attention.decode(dev, p, da);
        expect(r.ok(), "attention decode launch: " + r.message);
        cu(cudaStreamSynchronize(stream), "attention decode sync");
        Vf got_dec(x_decode.size());
        download_vec(doutd, got_dec);
        Vf ref_dec(x_decode.size());
        attention_host_ref(p, n_embd, n_head, n_kv, head_dim, scale, x_decode, 1, 2, Wq, Wk, Wv, Wo, kbits, vbits,
                           ref_dec);
        compare_f32("attention decode single-row fp16 KV", got_dec, ref_dec, 2e-4);
        // Captured decode: restore pre-decode KV, capture the same single-row decode, compare vs eager.
        cu(cudaMemcpy(dk.p, dbk.p, kv_bytes, cudaMemcpyDeviceToDevice), "attention kv restore k");
        cu(cudaMemcpy(dv.p, dbv.p, kv_bytes, cudaMemcpyDeviceToDevice), "attention kv restore v");
        cu(cudaStreamSynchronize(stream), "attention restore sync");
        DevBuf dcap;
        dcap.alloc(x_decode.size() * sizeof(float));
        AttentionDecodeArgs ca = da;
        ca.out = static_cast<float*>(dcap.p);
        const bool cap_ok = run_captured(
            stream,
            [&](Stream s) {
                ca.stream = s;
                return dev.ops().attention.decode(dev, p, ca);
            },
            "attention decode capture");
        if (cap_ok) {
            cu(cudaStreamSynchronize(stream), "attention capture sync");
            Vf got_cap(x_decode.size());
            download_vec(dcap, got_cap);
            compare_f32("attention decode captured_vs_eager", got_cap, got_dec, 0.0);
        }
    }
    release_plan(dev, pq);
    release_plan(dev, pk);
    release_plan(dev, pv);
    release_plan(dev, po);
}

// ---- Mamba-2 mixer small geometry (Python float64 fixture), step/chunk split, capture -----------------------

void test_mamba(Device& dev, cudaStream_t stream, DevBuf& scratch) {
    Vf inproj(mtest::kFixtureInProj, mtest::kFixtureInProj + sizeof(mtest::kFixtureInProj) / sizeof(float));
    Vf convw(mtest::kFixtureConvW, mtest::kFixtureConvW + sizeof(mtest::kFixtureConvW) / sizeof(float));
    Vf outw(mtest::kFixtureOutW, mtest::kFixtureOutW + sizeof(mtest::kFixtureOutW) / sizeof(float));
    Vf convbias(mtest::kFixtureConvBias, mtest::kFixtureConvBias + mtest::kConvDim);
    Vf dtbias(mtest::kFixtureDtBias, mtest::kFixtureDtBias + mtest::kHeads);
    Vf ssma(mtest::kFixtureSsmA, mtest::kFixtureSsmA + mtest::kHeads);
    Vf ssmd(mtest::kFixtureSsmD, mtest::kFixtureSsmD + mtest::kHeads);
    Vf ssmnorm(mtest::kFixtureSsmNorm, mtest::kFixtureSsmNorm + mtest::kInner);
    Vf x(mtest::kFixtureX, mtest::kFixtureX + sizeof(mtest::kFixtureX) / sizeof(float));
    const size_t state_floats = static_cast<size_t>((mtest::kConvWidth - 1) * mtest::kConvDim +
                                                    mtest::kHeads * mtest::kHeadDim * mtest::kState);
    Vf state0(state_floats, 0.0f);
    std::memcpy(state0.data(), mtest::kFixtureHist0, sizeof(mtest::kFixtureHist0));
    std::memcpy(state0.data() + (mtest::kConvWidth - 1) * mtest::kConvDim, mtest::kFixtureState0,
                sizeof(mtest::kFixtureState0));
    WeightPlan pq, pc, po;
    resolve_f32(dev, inproj, mtest::kInProj, mtest::kEmbd, pq, "mamba in_proj F32");
    resolve_f32(dev, convw, mtest::kConvDim, mtest::kConvWidth, pc, "mamba conv F32");
    resolve_f32(dev, outw, mtest::kEmbd, mtest::kInner, po, "mamba out F32");
    DevBuf dconvb, ddt, dssa, dssd, dnorm, dstate, dx, dout;
    upload_vec(dconvb, convbias);
    upload_vec(ddt, dtbias);
    upload_vec(dssa, ssma);
    upload_vec(dssd, ssmd);
    upload_vec(dnorm, ssmnorm);
    upload_vec(dstate, state0);
    upload_vec(dx, x);
    dout.alloc(x.size() * sizeof(float));
    MixerPlan p;
    p.shape.kind = MixerKind::Mamba;
    p.shape.n_embd = mtest::kEmbd;
    p.shape.n_head = mtest::kHeads;
    p.shape.head_dim = mtest::kHeadDim;
    p.shape.inner_size = mtest::kInner;
    p.shape.group_count = mtest::kGroups;
    p.shape.state_size = mtest::kState;
    p.shape.conv_width = mtest::kConvWidth;
    p.shape.time_step_rank = mtest::kHeads;
    p.shape.gated = true;
    p.qkv = pq;
    p.conv = pc;
    p.out = po;
    p.dt_bias = static_cast<const float*>(ddt.p);
    p.ssm_a = static_cast<const float*>(dssa.p);
    p.ssm_d = static_cast<const float*>(dssd.p);
    p.conv_bias = static_cast<const float*>(dconvb.p);
    p.ssm_norm = static_cast<const float*>(dnorm.p);
    p.norm_eps = mtest::kEps;
    p.state = dstate.p;
    p.state_bytes = static_cast<int64_t>(state_floats * sizeof(float));
    p.ops = &dev.ops().mixer;
    StagePlan sp;
    sp.mixer = &p;
    if (prepare_plan(dev, sp, true, "mamba mixer")) {
        expect((p.flags & kMixerFlagNoDtClamp) != 0, "mamba prepare sets kMixerFlagNoDtClamp");
        expect(p.backend_tag == static_cast<uint32_t>(mtest::kConvDim), "mamba prepare sets conv_dim tag");
        MixerArgs a;
        a.x = static_cast<const float*>(dx.p);
        a.out = static_cast<float*>(dout.p);
        a.rows = mtest::kRows;
        a.pos0 = 0;
        a.scratch = as_scratch(scratch);
        a.stream = as_stream(stream);
        Result r = dev.ops().mixer.chunk(dev, p, a);
        expect(r.ok(), "mamba chunk launch: " + r.message);
        cu(cudaStreamSynchronize(stream), "mamba chunk sync");
        Vf got_out(x.size());
        Vf got_state(state_floats);
        download_vec(dout, got_out);
        download_vec(dstate, got_state);
        Vf ref_out(mtest::kFixtureExpectedOut,
                   mtest::kFixtureExpectedOut + sizeof(mtest::kFixtureExpectedOut) / sizeof(float));
        Vf ref_hist(mtest::kFixtureExpectedHist,
                    mtest::kFixtureExpectedHist + sizeof(mtest::kFixtureExpectedHist) / sizeof(float));
        Vf ref_state(mtest::kFixtureExpectedState,
                     mtest::kFixtureExpectedState + sizeof(mtest::kFixtureExpectedState) / sizeof(float));
        compare_f32("mamba Mamba-2 chunk out vs python-f64 fixture", got_out, ref_out, 1e-3);
        compare_f32("mamba conv history vs python-f64 fixture", Vf(got_state.begin(), got_state.begin() + ref_hist.size()),
                    ref_hist, 1e-3);
        compare_f32("mamba scan state vs python-f64 fixture", Vf(got_state.end() - ref_state.size(), got_state.end()),
                    ref_state, 1e-3);
        // Captured vs eager (reset state first).
        upload_vec(dstate, state0);
        DevBuf cstate, cout;
        upload_vec(cstate, state0);
        cout.alloc(x.size() * sizeof(float));
        MixerArgs ca = a;
        ca.out = static_cast<float*>(cout.p);
        ca.stream = as_stream(stream);
        // The op uses plan.state; temporarily point the plan at the capture state buffer.
        void* saved_state = p.state;
        p.state = cstate.p;
        const bool cap_ok = run_captured(
            stream,
            [&](Stream s) {
                MixerArgs xa = ca;
                xa.stream = s;
                return dev.ops().mixer.chunk(dev, p, xa);
            },
            "mamba chunk capture");
        p.state = saved_state;
        if (cap_ok) {
            cu(cudaStreamSynchronize(stream), "mamba capture sync");
            Vf cap_out(x.size()), cap_state(state_floats);
            download_vec(cout, cap_out);
            download_vec(cstate, cap_state);
            compare_f32("mamba captured_vs_eager out", cap_out, got_out, 0.0);
            compare_f32("mamba captured_vs_eager state", cap_state, got_state, 0.0);
        }
        // Step + chunk split: row 0 via step, rows 1..2 via chunk, same state.
        upload_vec(dstate, state0);
        DevBuf dsplit;
        dsplit.alloc(x.size() * sizeof(float));
        MixerArgs a0 = a;
        a0.out = static_cast<float*>(dsplit.p);
        a0.rows = 1;
        Result r0 = dev.ops().mixer.step(dev, p, a0);
        expect(r0.ok(), "mamba step launch: " + r0.message);
        MixerArgs a1 = a;
        a1.x = static_cast<const float*>(dx.p) + mtest::kEmbd;
        a1.out = static_cast<float*>(dsplit.p) + mtest::kEmbd;
        a1.rows = mtest::kRows - 1;
        a1.pos0 = 1;
        Result r1 = dev.ops().mixer.chunk(dev, p, a1);
        expect(r1.ok(), "mamba split chunk launch: " + r1.message);
        cu(cudaStreamSynchronize(stream), "mamba split sync");
        Vf split_out(x.size()), split_state(state_floats);
        download_vec(dsplit, split_out);
        download_vec(dstate, split_state);
        compare_f32("mamba step+chunk out vs fixture", split_out, ref_out, 1e-3);
        compare_f32("mamba step+chunk final state vs fixture", split_state, got_state, 1e-4);
    }
    release_plan(dev, pq);
    release_plan(dev, pc);
    release_plan(dev, po);
}
