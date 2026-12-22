// tests/backend/gpu_parity_moe_extra.cpp - MoE extras: split gated experts, SqrtSoftplus router, clamp/softcap,
// prompt precomputed routing, Q8_0/I8 unit-scaled experts, host-backed CPU fallback.
#include "gpu_parity_common.hpp"

using namespace basalt::backend;
using namespace gp;

namespace {

WeightView f32_view(Vf& host, int rows, int cols) {
    WeightView v;
    v.data = host.data();
    v.fmt = QuantFormat::F32;
    v.rows = rows;
    v.cols = cols;
    v.row_bytes = static_cast<int64_t>(cols) * 4;
    return v;
}

void fill_router_plan(MoePlan& p, const WeightPlan& pr, const MoeRefInputs& in, RouterScore score) {
    p.router.router = pr;
    p.router.n_embd = in.n_embd;
    p.router.n_expert = in.n_expert;
    p.router.top_k = in.top_k;
    p.router.score = score;
    p.router.normalize = in.router_normalize;
    p.router.routed_scale = in.router_routed_scale;
    p.router.softcap = in.router_softcap;
}

}  // namespace

void test_moe_extra(Device& dev, cudaStream_t stream, DevBuf& scratch) {
    // 1) Split gated experts + shared expert + SwiGLU clamp + gate/up softcaps + SqrtSoftplus router + routed_scale
    //    + precomputed-routing prompt path.
    {
        MoeRefInputs in;
        in.n_embd = 8;
        in.n_ff = 8;
        in.n_expert = 4;
        in.top_k = 2;
        in.rows = 2;
        in.gated = true;
        in.expert_split = true;
        in.has_shared = true;
        in.shared_gated = true;
        in.act = ActivationKind::SwiGLU;
        in.clamp = 1.0f;
        in.gate_softcap = 1.5f;
        in.up_softcap = 1.25f;
        in.shared_clamp = 0.75f;
        in.router_score = RouterScore::SqrtSoftplus;
        in.router_normalize = true;
        in.router_routed_scale = 1.3f;
        in.routerW = pattern(static_cast<size_t>(in.n_expert) * in.n_embd, 141);
        in.x = pattern(static_cast<size_t>(in.rows) * in.n_embd, 142);
        in.shared_gate = pattern(static_cast<size_t>(in.n_ff) * in.n_embd, 143);
        in.shared_up = pattern(static_cast<size_t>(in.n_ff) * in.n_embd, 144);
        in.shared_down = pattern(static_cast<size_t>(in.n_embd) * in.n_ff, 145);
        in.expert_gate = pattern(static_cast<size_t>(in.n_expert) * in.n_ff * in.n_embd, 146);
        in.expert_up = pattern(static_cast<size_t>(in.n_expert) * in.n_ff * in.n_embd, 147);
        in.expert_down = pattern(static_cast<size_t>(in.n_expert) * in.n_embd * in.n_ff, 148);
        WeightPlan pr, psg, psu, psd;
        resolve_f32(dev, in.routerW, in.n_expert, in.n_embd, pr, "moe extra router F32", TensorRole::Router);
        resolve_f32(dev, in.shared_gate, in.n_ff, in.n_embd, psg, "moe extra shared gate F32");
        resolve_f32(dev, in.shared_up, in.n_ff, in.n_embd, psu, "moe extra shared up F32");
        resolve_f32(dev, in.shared_down, in.n_embd, in.n_ff, psd, "moe extra shared down F32");
        DevBuf dx, dout, dpout, dids, dw, dlogits, dstatus;
        upload_vec(dx, in.x);
        dout.alloc(in.x.size() * 4);
        dpout.alloc(in.x.size() * 4);
        dids.alloc(static_cast<size_t>(in.rows) * in.top_k * sizeof(int32_t));
        dw.alloc(static_cast<size_t>(in.rows) * in.top_k * sizeof(float));
        dlogits.alloc(static_cast<size_t>(in.rows) * in.n_expert * sizeof(float));
        dstatus.alloc(static_cast<size_t>(in.rows) * sizeof(uint32_t));
        MoePlan p;
        p.n_embd = in.n_embd;
        p.n_ff = in.n_ff;
        p.n_expert = in.n_expert;
        p.top_k = in.top_k;
        fill_router_plan(p, pr, in, RouterScore::SqrtSoftplus);
        p.experts.gate = f32_view(in.expert_gate, in.n_ff, in.n_embd);
        p.experts.up = f32_view(in.expert_up, in.n_ff, in.n_embd);
        p.experts.down = f32_view(in.expert_down, in.n_embd, in.n_ff);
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
        p.shared.swiglu_clamp = in.shared_clamp;
        p.gated = true;
        p.act = ActivationKind::SwiGLU;
        p.swiglu_clamp = in.clamp;
        p.gate_softcap = in.gate_softcap;
        p.up_softcap = in.up_softcap;
        p.ops = &dev.ops().moe;
        StagePlan sp;
        sp.moe = &p;
        if (prepare_plan(dev, sp, false, "moe extra split gated")) {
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
            expect(r.ok(), "moe extra split decode launch: " + r.message);
            cu(cudaStreamSynchronize(stream), "moe extra split sync");
            Vf got(in.x.size());
            std::vector<int32_t> ids(static_cast<size_t>(in.rows) * in.top_k);
            Vf weights(static_cast<size_t>(in.rows) * in.top_k);
            std::vector<uint32_t> status(in.rows);
            download_vec(dout, got);
            download_vec(dids, ids);
            download_vec(dw, weights);
            download_vec(dstatus, status);
            Vf ref, ref_w;
            std::vector<int32_t> ref_ids;
            moe_host_ref(in, ref, ref_ids, ref_w);
            compare_f32("moe split gated + SqrtSoftplus + clamp/softcap", got, ref, 3e-4);
            compare_i32("moe SqrtSoftplus router ids", ids, ref_ids);
            compare_f32("moe SqrtSoftplus router weights*scale", weights, ref_w, 1e-5);
            bool st_ok = true;
            for (uint32_t s : status) st_ok = st_ok && s == kRouterStatusOk;
            expect(st_ok, "moe SqrtSoftplus router status Ok");
            // Prompt with precomputed routing (ids/weights from the decode call).
            RouterOut pre{static_cast<int32_t*>(dids.p), static_cast<float*>(dw.p), nullptr, nullptr};
            MoePromptArgs pa;
            pa.x = static_cast<const float*>(dx.p);
            pa.out = static_cast<float*>(dpout.p);
            pa.rows = in.rows;
            pa.router_out = &pre;
            pa.scratch = as_scratch(scratch);
            pa.stream = as_stream(stream);
            r = dev.ops().moe.prompt(dev, p, pa);
            expect(r.ok(), "moe prompt precomputed launch: " + r.message);
            cu(cudaStreamSynchronize(stream), "moe prompt sync");
            Vf pgot(in.x.size());
            download_vec(dpout, pgot);
            compare_f32("moe prompt precomputed routing vs decode", pgot, got, 0.0);
        }
        release_plan(dev, pr);
        release_plan(dev, psg);
        release_plan(dev, psu);
        release_plan(dev, psd);
    }

    // 2) Gated Q8_0 expert blobs (fused gate_up + down, dequantized by the device decode path).
    {
        const int n_embd = 32, n_ff = 32, n_expert = 2, top_k = 1, rows = 1;
        MoeRefInputs in;
        in.n_embd = n_embd;
        in.n_ff = n_ff;
        in.n_expert = n_expert;
        in.top_k = top_k;
        in.rows = rows;
        in.gated = true;
        in.expert_split = false;
        in.has_shared = false;
        in.act = ActivationKind::SwiGLU;
        in.routerW = pattern(static_cast<size_t>(n_expert) * n_embd, 150, 0.0625f);
        in.x = pattern(static_cast<size_t>(rows) * n_embd, 151, 0.25f);
        std::vector<uint8_t> gu_bytes, down_bytes;
        in.expert_gate_up.assign(static_cast<size_t>(n_expert) * 2 * n_ff * n_embd, 0.0f);
        in.expert_down.assign(static_cast<size_t>(n_expert) * n_embd * n_ff, 0.0f);
        for (int e = 0; e < n_expert; ++e) {
            Vf dec_gu, dec_d;
            auto gb = make_q8_matrix(2 * n_ff, n_embd, 152 + e, dec_gu);
            auto db = make_q8_matrix(n_embd, n_ff, 162 + e, dec_d);
            gu_bytes.insert(gu_bytes.end(), gb.begin(), gb.end());
            down_bytes.insert(down_bytes.end(), db.begin(), db.end());
            std::copy(dec_gu.begin(), dec_gu.end(),
                      in.expert_gate_up.begin() + static_cast<ptrdiff_t>(e) * 2 * n_ff * n_embd);
            std::copy(dec_d.begin(), dec_d.end(),
                      in.expert_down.begin() + static_cast<ptrdiff_t>(e) * n_embd * n_ff);
        }
        WeightPlan pr;
        resolve_f32(dev, in.routerW, n_expert, n_embd, pr, "moe extra Q8 router F32", TensorRole::Router);
        DevBuf dx, dout;
        upload_vec(dx, in.x);
        dout.alloc(in.x.size() * 4);
        MoePlan p;
        p.n_embd = n_embd;
        p.n_ff = n_ff;
        p.n_expert = n_expert;
        p.top_k = top_k;
        fill_router_plan(p, pr, in, RouterScore::Softmax);
        p.experts.gate_up.data = gu_bytes.data();
        p.experts.gate_up.fmt = QuantFormat::Q8_0;
        p.experts.gate_up.rows = 2 * n_ff;
        p.experts.gate_up.cols = n_embd;
        p.experts.gate_up.row_bytes = static_cast<int64_t>(n_embd / 32) * 34;
        p.experts.down.data = down_bytes.data();
        p.experts.down.fmt = QuantFormat::Q8_0;
        p.experts.down.rows = n_embd;
        p.experts.down.cols = n_ff;
        p.experts.down.row_bytes = static_cast<int64_t>(n_ff / 32) * 34;
        p.experts.n_expert = n_expert;
        p.experts.n_ff = n_ff;
        p.experts.n_embd = n_embd;
        p.experts.top_k = top_k;
        p.experts.gated = true;
        p.has_shared = false;
        p.gated = true;
        p.act = ActivationKind::SwiGLU;
        p.ops = &dev.ops().moe;
        StagePlan sp;
        sp.moe = &p;
        if (prepare_plan(dev, sp, false, "moe extra Q8 experts")) {
            MoeDecodeArgs a;
            a.x = static_cast<const float*>(dx.p);
            a.out = static_cast<float*>(dout.p);
            a.rows = rows;
            a.scratch = as_scratch(scratch);
            a.stream = as_stream(stream);
            Result r = dev.ops().moe.decode(dev, p, a);
            expect(r.ok(), "moe extra Q8 decode launch: " + r.message);
            cu(cudaStreamSynchronize(stream), "moe extra Q8 sync");
            Vf got(in.x.size());
            download_vec(dout, got);
            Vf ref, ref_w;
            std::vector<int32_t> ref_ids;
            moe_host_ref(in, ref, ref_ids, ref_w);
            compare_f32("moe gated Q8_0 experts (fused gate_up+down)", got, ref, 1e-3);
        }
        release_plan(dev, pr);
    }

    // 3) Ungated I8 ReLU2 experts with explicit unit row scales; also verify missing unit-scale flag is refused.
    {
        const int n_embd = 8, n_ff = 8, n_expert = 2, top_k = 1, rows = 1;
        MoeRefInputs in;
        in.n_embd = n_embd;
        in.n_ff = n_ff;
        in.n_expert = n_expert;
        in.top_k = top_k;
        in.rows = rows;
        in.gated = false;
        in.has_shared = false;
        in.act = ActivationKind::ReLU2;
        in.routerW = pattern(static_cast<size_t>(n_expert) * n_embd, 160, 0.125f);
        in.x = pattern(static_cast<size_t>(rows) * n_embd, 161, 0.25f);
        std::vector<int8_t> up_bytes(static_cast<size_t>(n_expert) * n_ff * n_embd);
        std::vector<int8_t> down_bytes(static_cast<size_t>(n_expert) * n_embd * n_ff);
        in.expert_up.resize(static_cast<size_t>(n_expert) * n_ff * n_embd);
        in.expert_down.resize(static_cast<size_t>(n_expert) * n_embd * n_ff);
        for (size_t i = 0; i < up_bytes.size(); ++i) {
            const int q = static_cast<int>(((i * 5 + 3) % 9)) - 4;
            up_bytes[i] = static_cast<int8_t>(q);
            in.expert_up[i] = static_cast<float>(q);
        }
        for (size_t i = 0; i < down_bytes.size(); ++i) {
            const int q = static_cast<int>(((i * 7 + 1) % 9)) - 4;
            down_bytes[i] = static_cast<int8_t>(q);
            in.expert_down[i] = static_cast<float>(q);
        }
        WeightPlan pr;
        resolve_f32(dev, in.routerW, n_expert, n_embd, pr, "moe extra I8 router F32", TensorRole::Router);
        DevBuf dx, dout;
        upload_vec(dx, in.x);
        dout.alloc(in.x.size() * 4);
        // Negative prepare: I8 experts without the explicit unit-scale flag must be refused.
        {
            MoePlan bad;
            bad.n_embd = n_embd;
            bad.n_ff = n_ff;
            bad.n_expert = n_expert;
            bad.top_k = top_k;
            bad.router = RouterPlan{};
            bad.router.router = pr;
            bad.router.n_embd = n_embd;
            bad.router.n_expert = n_expert;
            bad.router.top_k = top_k;
            bad.router.ops = &dev.ops().router;
            WeightView upv, downv;
            upv.data = up_bytes.data();
            upv.fmt = QuantFormat::I8;
            upv.rows = n_ff;
            upv.cols = n_embd;
            upv.row_bytes = n_embd;
            downv.data = down_bytes.data();
            downv.fmt = QuantFormat::I8;
            downv.rows = n_embd;
            downv.cols = n_ff;
            downv.row_bytes = n_ff;
            bad.experts.up = upv;
            bad.experts.down = downv;
            bad.experts.n_expert = n_expert;
            bad.experts.n_ff = n_ff;
            bad.experts.n_embd = n_embd;
            bad.experts.top_k = top_k;
            bad.experts.gated = false;
            bad.gated = false;
            bad.act = ActivationKind::ReLU2;
            bad.ops = &dev.ops().moe;
            StagePlan bsp;
            bsp.moe = &bad;
            Result br = prepare_stage_plan(dev, bsp, CapturePolicy{}, Stream{});
            const bool refused_ok = !br.ok() && br.message.find("UnitScale") != std::string::npos;
            std::printf("[moe] I8 experts missing unit-scale flag refused=%d %s\n", !br.ok() ? 1 : 0,
                        refused_ok ? "PASS" : "FAIL");
            if (!refused_ok) ++g_fail;
            ++g_checks;
        }
        MoePlan p;
        p.n_embd = n_embd;
        p.n_ff = n_ff;
        p.n_expert = n_expert;
        p.top_k = top_k;
        fill_router_plan(p, pr, in, RouterScore::Softmax);
        p.experts.up.data = up_bytes.data();
        p.experts.up.fmt = QuantFormat::I8;
        p.experts.up.rows = n_ff;
        p.experts.up.cols = n_embd;
        p.experts.up.row_bytes = n_embd;
        p.experts.up.flags = 1u << 20;  // kWeightFlagUnitScale
        p.experts.down.data = down_bytes.data();
        p.experts.down.fmt = QuantFormat::I8;
        p.experts.down.rows = n_embd;
        p.experts.down.cols = n_ff;
        p.experts.down.row_bytes = n_ff;
        p.experts.down.flags = 1u << 20;  // kWeightFlagUnitScale
        p.experts.n_expert = n_expert;
        p.experts.n_ff = n_ff;
        p.experts.n_embd = n_embd;
        p.experts.top_k = top_k;
        p.experts.gated = false;
        p.has_shared = false;
        p.gated = false;
        p.act = ActivationKind::ReLU2;
        p.ops = &dev.ops().moe;
        StagePlan sp;
        sp.moe = &p;
        if (prepare_plan(dev, sp, false, "moe extra I8 experts")) {
            MoeDecodeArgs a;
            a.x = static_cast<const float*>(dx.p);
            a.out = static_cast<float*>(dout.p);
            a.rows = rows;
            a.scratch = as_scratch(scratch);
            a.stream = as_stream(stream);
            Result r = dev.ops().moe.decode(dev, p, a);
            expect(r.ok(), "moe extra I8 decode launch: " + r.message);
            cu(cudaStreamSynchronize(stream), "moe extra I8 sync");
            Vf got(in.x.size());
            download_vec(dout, got);
            Vf ref, ref_w;
            std::vector<int32_t> ref_ids;
            moe_host_ref(in, ref, ref_ids, ref_w);
            compare_f32("moe ungated ReLU2 I8 unit-scale experts", got, ref, 2e-4);
        }
        release_plan(dev, pr);
    }

    // 4) Host-backed routed experts routed to the default CPU expert fallback on GPU.
    {
        MoeRefInputs in;
        in.n_embd = 8;
        in.n_ff = 8;
        in.n_expert = 3;
        in.top_k = 2;
        in.rows = 2;
        in.gated = true;
        in.expert_split = false;
        in.has_shared = false;
        in.act = ActivationKind::SwiGLU;
        in.routerW = pattern(static_cast<size_t>(in.n_expert) * in.n_embd, 171);
        in.x = pattern(static_cast<size_t>(in.rows) * in.n_embd, 172);
        in.expert_gate_up = pattern(static_cast<size_t>(in.n_expert) * 2 * in.n_ff * in.n_embd, 173);
        in.expert_down = pattern(static_cast<size_t>(in.n_expert) * in.n_embd * in.n_ff, 174);
        WeightPlan pr;
        resolve_f32(dev, in.routerW, in.n_expert, in.n_embd, pr, "moe extra CPUfallback router F32",
                    TensorRole::Router);
        DevBuf dx, dout;
        upload_vec(dx, in.x);
        dout.alloc(in.x.size() * 4);
        MoePlan p;
        p.n_embd = in.n_embd;
        p.n_ff = in.n_ff;
        p.n_expert = in.n_expert;
        p.top_k = in.top_k;
        fill_router_plan(p, pr, in, RouterScore::Softmax);
        p.experts.gate_up = f32_view(in.expert_gate_up, 2 * in.n_ff, in.n_embd);
        p.experts.down = f32_view(in.expert_down, in.n_embd, in.n_ff);
        p.experts.n_expert = in.n_expert;
        p.experts.n_ff = in.n_ff;
        p.experts.n_embd = in.n_embd;
        p.experts.top_k = in.top_k;
        p.experts.gated = true;
        p.experts.flags = kExpertLayerFlagHostBacked;
        p.has_shared = false;
        p.gated = true;
        p.act = ActivationKind::SwiGLU;
        p.ops = &dev.ops().moe;
        StagePlan sp;
        sp.moe = &p;
        if (prepare_plan(dev, sp, false, "moe extra host-backed")) {
            const bool skipped_upload = (p.backend_tag & 2u) == 0;  // kMoePlanUploaded bit 1
            expect(skipped_upload, "host-backed MoE prepare skipped GPU expert upload");
            MoeDecodeArgs a;
            a.x = static_cast<const float*>(dx.p);
            a.out = static_cast<float*>(dout.p);
            a.rows = in.rows;
            a.scratch = as_scratch(scratch);
            a.stream = as_stream(stream);
            Result r = dev.ops().moe.decode(dev, p, a);
            expect(r.ok(), "moe extra host-backed fallback launch: " + r.message);
            cu(cudaStreamSynchronize(stream), "moe extra host-backed sync");
            Vf got(in.x.size());
            download_vec(dout, got);
            Vf ref, ref_w;
            std::vector<int32_t> ref_ids;
            moe_host_ref(in, ref, ref_ids, ref_w);
            compare_f32("moe host-backed default CPU expert fallback", got, ref, 5e-4);
        }
        release_plan(dev, pr);
    }
}
