// tests/backend/gpu_parity_test.cu - real-GPU correctness parity test for the old-GPU CUDA backends
// (cuda-ampere sm_80/sm_86 and cuda-turing sm_75). Device/codec/ffn/router cases; MoE/attention/Mamba live in
// gpu_parity_stages.cpp. Run on the HOST with CUDA_VISIBLE_DEVICES=0 or =1 and LD_LIBRARY_PATH pointing at the CUDA
// toolkit. Missing devices skip cleanly (exit 0); a present but unopenable/unsupported device is a failure.
#include "gpu_parity_common.hpp"

using namespace basalt::backend;
using namespace gp;

// Implemented in the sibling gpu_parity_*.cpp files.
void test_moe(Device& dev, cudaStream_t stream, DevBuf& scratch);
void test_attention(Device& dev, cudaStream_t stream, DevBuf& scratch);
void test_mamba(Device& dev, cudaStream_t stream, DevBuf& scratch);
void test_head(Device& dev, cudaStream_t stream, DevBuf& scratch);
void test_sample(Device& dev, cudaStream_t stream, DevBuf& scratch);
void test_attention_extra(Device& dev, cudaStream_t stream, DevBuf& scratch);
void test_gdn(Device& dev, cudaStream_t stream, DevBuf& scratch);
void test_moe_extra(Device& dev, cudaStream_t stream, DevBuf& scratch);

namespace {

// ---- device open / capabilities -----------------------------------------------------------------------------

bool test_device(const std::unique_ptr<Device>& devp, int ordinal, cudaStream_t stream) {
    Device& dev = *devp;
    const DeviceCaps& caps = dev.caps();
    std::printf("device %d: %s | backend=%s | cc %d.%d | sms=%d | smem_optin=%d | l2=%d | mem=%llu MiB\n", ordinal,
                caps.name.c_str(), dev.backend_name(), caps.cc_major, caps.cc_minor, caps.sms,
                caps.max_smem_optin, caps.l2_bytes, static_cast<unsigned long long>(caps.mem_bytes >> 20));
    expect(caps.kind == BackendKind::Cuda, "device kind is Cuda");
    expect(caps.device_index == ordinal, "device_index matches ordinal");
    expect(caps.sms > 0 && caps.mem_bytes > 0, "caps have SM count and VRAM size");
    expect(cuda::profile_supports_cc(caps.cc_major, caps.cc_minor),
           "device cc is supported by the compiled old-GPU profile");
    const auto arch = cuda::cuda_arch_of(caps.cc_major, caps.cc_minor);
    const char* want_backend = nullptr;
    if (arch.has_value()) {
        switch (*arch) {
            case cuda::CudaArch::Sm60:
            case cuda::CudaArch::Sm61: want_backend = "cuda-pascal"; break;
            case cuda::CudaArch::Sm70:
            case cuda::CudaArch::Sm72: want_backend = "cuda-volta"; break;
            case cuda::CudaArch::Sm75: want_backend = "cuda-turing"; break;
            case cuda::CudaArch::Sm80:
            case cuda::CudaArch::Sm86: want_backend = "cuda-ampere"; break;
        }
    }
    expect(want_backend != nullptr && std::string(dev.backend_name()) == want_backend,
           "compiled backend selected for device cc");
    const OpTable& ops = dev.ops();
    expect(ops.api_version == kStageApiVersion, "op table API version");
    expect(ops.codec.info.available && ops.codec.supports_format != nullptr && ops.codec.resolve_weight != nullptr,
           "codec op available with callbacks");
    expect(ops.attention.info.available && ops.attention.info.capturable && ops.attention.decode != nullptr &&
               ops.attention.prompt != nullptr,
           "attention op available and capturable");
    expect(ops.router.info.available && ops.router.info.capturable && ops.router.topk != nullptr,
           "router op available and capturable");
    expect(ops.moe.info.available && ops.moe.info.capturable && ops.moe.decode != nullptr,
           "moe op available and capturable");
    expect(ops.ffn.info.available && ops.ffn.info.capturable && ops.ffn.decode != nullptr,
           "ffn op available and capturable");
    expect(ops.mixer.info.available && ops.mixer.info.capturable && ops.mixer.step != nullptr,
           "mixer op available and capturable");
    expect(ops.head.info.available && ops.head.info.capturable && ops.head.logits != nullptr,
           "head op available and capturable");
    expect(ops.sample.info.available && ops.sample.info.capturable && ops.sample.draw != nullptr,
           "sample op available and capturable");
    (void)stream;
    return true;
}

// ---- codec upload/resolve + device quantize/dequantize + KV roundtrip ---------------------------------------

void test_codec(Device& dev, cudaStream_t stream, DevBuf& scratch) {
    // Support levels and KV advertisement.
    expect(device_support_level(dev, QuantFormat::F32, TensorRole::Dense) == SupportLevel::Native,
           "F32 dense support is Native");
    expect(device_support_level(dev, QuantFormat::BF16, TensorRole::Dense) == SupportLevel::Native,
           "BF16 dense support is Native");
    expect(device_support_level(dev, QuantFormat::Q8_0, TensorRole::Dense) == SupportLevel::Native,
           "Q8_0 dense support is Native");
    expect(device_support_level(dev, QuantFormat::Q8_0, TensorRole::ExpertGateUp) == SupportLevel::Native,
           "Q8_0 expert support is Native");
    expect(device_support_level(dev, QuantFormat::Q8_0, TensorRole::Norm) == SupportLevel::None,
           "Q8_0 Norm support is None");
    expect(device_support_level(dev, QuantFormat::F32, TensorRole::Vision) == SupportLevel::None,
           "F32 Vision support is None");
    expect(device_supports_kv(dev, KvFormat::F16) && device_supports_kv(dev, KvFormat::F32) &&
               device_supports_kv(dev, KvFormat::INT8),
           "KV F32/F16/INT8 advertised");
    expect(!device_supports_kv(dev, KvFormat::Zha), "KV Zha refused");

    // Resolve upload for F32/BF16/Q8_0 and inspect the device-resident WeightPlan.
    {
        Vf hf = pattern(8 * 8, 1);
        std::vector<uint16_t> hb(8 * 8);
        for (size_t i = 0; i < hb.size(); ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &hf[i], 4);
            hb[i] = static_cast<uint16_t>(u >> 16);
        }
        Vf dq;
        auto qb = make_q8_matrix(32, 32, 2, dq);
        WeightPlan pf, pb, pq;
        const bool okf = resolve_f32(dev, hf, 8, 8, pf, "codec F32");
        const bool okb = resolve_bf16(dev, hb, 8, 8, pb, "codec BF16");
        const bool okq = resolve_q8(dev, qb, 32, 32, pq, "codec Q8_0");
        const bool ok = okf && okb && okq && pf.device_fmt == QuantFormat::F32 && pb.device_fmt == QuantFormat::BF16 &&
                        pq.device_fmt == QuantFormat::Q8_0 && pf.rows == 8 && pf.cols == 8 && pb.rows == 8 &&
                        pb.cols == 8 && pq.rows == 32 && pq.cols == 32 && pf.data != nullptr && pb.data != nullptr &&
                        pq.data != nullptr && pf.backend_tag != 0 && pb.backend_tag != 0 && pq.backend_tag != 0;
        expect(ok, "codec resolve/upload F32/BF16/Q8_0 yields device-resident plans");
        std::printf("[codec] resolve/upload F32/BF16/Q8_0 %s\n", ok ? "PASS" : "FAIL");
        release_plan(dev, pf);
        release_plan(dev, pb);
        release_plan(dev, pq);
    }

    // Activation Q8_0 quantize + dequantize rows on device.
    {
        const int rows = 2, cols = 32;
        Vf x = {0.75f,  -1.25f, 0.5f,  0.0f,   -0.25f, 1.5f,  0.125f, -0.875f, 0.33f, -0.66f,
                0.99f,  -0.1f,  -0.2f, 0.3f,   -0.4f,  0.5f,  -0.6f,  0.7f,    -0.8f, 0.9f,
                0.11f,  -0.22f, 0.44f, -0.55f, 0.66f,  -0.77f, 0.88f,  -0.99f, 0.15f, -0.35f,
                0.55f,  -0.45f, 1.1f,  0.2f,   -0.3f,  0.4f,  -0.5f,  0.6f,    -0.7f, 0.8f,
                -0.9f,  1.0f,   -1.1f, 0.25f,  -0.25f, 0.75f, -0.75f, 0.125f, -0.125f, 0.5f,
                -0.5f,  0.0f,   0.6f,  -0.4f,  0.3f,   -0.2f, 0.1f,   -0.05f, 0.7f,   -0.8f,
                0.9f,   -0.95f, 0.15f, 0.35f};
        x.resize(static_cast<size_t>(rows) * cols);
        DevBuf dx, dq, dout;
        upload_vec(dx, x);
        dq.alloc(static_cast<size_t>(rows) * cols + 64);
        dout.alloc(static_cast<size_t>(rows) * cols * 4);
        QuantizeArgs qa;
        qa.x = static_cast<const float*>(dx.p);
        qa.out = dq.p;
        qa.rows = rows;
        qa.cols = cols;
        qa.dst_fmt = QuantFormat::Q8_0;
        qa.stream = as_stream(stream);
        Result r = dev.ops().codec.quantize_act(dev, qa);
        expect(r.ok(), "codec quantize_act Q8_0 launch: " + r.message);
        DequantizeArgs da;
        da.src = dq.p;
        da.src_fmt = QuantFormat::Q8_0;
        da.out = static_cast<float*>(dout.p);
        da.rows = rows;
        da.cols = cols;
        da.stream = as_stream(stream);
        r = dev.ops().codec.dequantize_rows(dev, da);
        expect(r.ok(), "codec dequantize_rows Q8_0 launch: " + r.message);
        cu(cudaStreamSynchronize(stream), "codec quant/dequant sync");
        std::vector<uint8_t> got_q(static_cast<size_t>(rows) * (cols / 32) * 34);
        Vf got(static_cast<size_t>(rows) * cols);
        download_vec(dq, got_q);
        download_vec(dout, got);
        // Host reference: one 32-element Q8_0 block per row.
        Vf ref_vals(static_cast<size_t>(rows) * cols);
        int q_mismatch = 0;
        for (int row = 0; row < rows; ++row) {
            const float* xr = x.data() + static_cast<size_t>(row) * cols;
            float amax = 0.0f;
            for (int j = 0; j < cols; ++j) amax = std::fmax(amax, std::fabs(xr[j]));
            const float sc = amax > 0.0f ? amax / 127.0f : 0.0f;
            const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
            const uint16_t dbits = codec::f32_to_fp16(sc);
            const float ddec = codec::fp16_to_f32(dbits);
            const size_t base = static_cast<size_t>(row) * 34;
            if (got_q[base] != (dbits & 0xFF) || got_q[base + 1] != (dbits >> 8)) ++q_mismatch;
            for (int j = 0; j < cols; ++j) {
                float qf = std::round(xr[j] * inv);
                if (qf > 127.0f) qf = 127.0f;
                if (qf < -127.0f) qf = -127.0f;
                const int8_t q = static_cast<int8_t>(qf);
                if (static_cast<int8_t>(got_q[base + 2 + j]) != q) ++q_mismatch;
                ref_vals[static_cast<size_t>(row) * cols + j] = static_cast<float>(q) * ddec;
            }
        }
        const bool ok_q = q_mismatch == 0;
        std::printf("[codec] quantize_act Q8_0 bytes_mismatches=%d %s\n", q_mismatch, ok_q ? "PASS" : "FAIL");
        expect(ok_q, "codec quantize_act Q8_0 bytes match host reference");
        compare_f32("codec dequantize_rows Q8_0", got, ref_vals, 1e-6);
    }

    // KV encode/decode F16 roundtrip via CodecOps.
    {
        const int cells = 2, n_kv = 2, head_dim = 4, capacity = 4;
        const int width = n_kv * head_dim;
        Vf src(static_cast<size_t>(2) * cells * width);  // K cells then V cells
        for (size_t i = 0; i < src.size(); ++i) src[i] = pattern(1, static_cast<int>(i) + 3)[0];
        DevBuf kbuf, vbuf, dsrc, ddst;
        kbuf.alloc(static_cast<size_t>(capacity) * width * 2);
        vbuf.alloc(static_cast<size_t>(capacity) * width * 2);
        cu(cudaMemset(kbuf.p, 0, kbuf.bytes), "kv k zero");
        cu(cudaMemset(vbuf.p, 0, vbuf.bytes), "kv v zero");
        upload_vec(dsrc, src);
        ddst.alloc(src.size() * sizeof(float));
        KvCacheView kv;
        kv.format = KvFormat::F16;
        kv.k = kbuf.p;
        kv.v = vbuf.p;
        kv.capacity = capacity;
        kv.n_kv = n_kv;
        kv.head_dim = head_dim;
        Result r = dev.ops().codec.kv_encode(dev, kv, static_cast<const float*>(dsrc.p), cells, as_stream(stream));
        expect(r.ok(), "codec kv_encode F16 launch: " + r.message);
        r = dev.ops().codec.kv_decode(dev, kv, static_cast<float*>(ddst.p), cells, as_stream(stream));
        expect(r.ok(), "codec kv_decode F16 launch: " + r.message);
        cu(cudaStreamSynchronize(stream), "codec kv sync");
        Vf got(src.size());
        download_vec(ddst, got);
        Vf ref(src.size());
        for (size_t i = 0; i < src.size(); ++i)
            ref[i] = codec::fp16_to_f32(codec::f32_to_fp16(src[i]));
        compare_f32("codec kv_encode/decode F16", got, ref, 0.0);
    }
}

// ---- FFN: gated SwiGLU (F32 split, BF16 fused) + ungated ReLU2 (Q8_0, decode + prompt) ----------------------

void test_ffn(Device& dev, cudaStream_t stream, DevBuf& scratch) {
    const std::string backend = dev.backend_name();
    // Q8_0/I8 GEMM/GEMV paths quantize activations to int8 per 32-value block on every row for all old-GPU
    // backends (Turing/Pascal/Volta dp4a rows<8, Ampere dp4a rows<8 + sm86 MMA rows>=8; in_dim % 32 == 0).
    const bool quant_act_all_rows = backend == "cuda-turing" || backend == "cuda-pascal" || backend == "cuda-volta" ||
                                    backend == "cuda-ampere";
    // 1) Gated SwiGLU, F32 split gate/up + pre-norm + separate residual.
    {
        const int n_embd = 8, n_ff = 8, rows = 2;
        const float eps = 1e-5f;
        Vf gateW = pattern(static_cast<size_t>(n_ff) * n_embd, 11);
        Vf upW = pattern(static_cast<size_t>(n_ff) * n_embd, 12);
        Vf downW = pattern(static_cast<size_t>(n_embd) * n_ff, 13);
        Vf normW = pattern(n_embd, 14);
        Vf x = pattern(static_cast<size_t>(rows) * n_embd, 15);
        Vf res = pattern(static_cast<size_t>(rows) * n_embd, 16);
        WeightPlan pg, pu, pd;
        resolve_f32(dev, gateW, n_ff, n_embd, pg, "ffn gate F32");
        resolve_f32(dev, upW, n_ff, n_embd, pu, "ffn up F32");
        resolve_f32(dev, downW, n_embd, n_ff, pd, "ffn down F32");
        DevBuf dnorm, dx, dres, dout;
        upload_vec(dnorm, normW);
        upload_vec(dx, x);
        upload_vec(dres, res);
        dout.alloc(x.size() * sizeof(float));
        FfnPlan p;
        p.n_embd = n_embd;
        p.n_ff = n_ff;
        p.gate = pg;
        p.up = pu;
        p.down = pd;
        p.norm_w = static_cast<const float*>(dnorm.p);
        p.eps = eps;
        p.act = ActivationKind::SwiGLU;
        p.add_residual = true;
        p.ops = &dev.ops().ffn;
        StagePlan sp;
        sp.ffn = &p;
        if (prepare_plan(dev, sp, true, "ffn gated SwiGLU F32")) {
            FfnDecodeArgs a;
            a.x = static_cast<const float*>(dx.p);
            a.out = static_cast<float*>(dout.p);
            a.residual = static_cast<const float*>(dres.p);
            a.rows = rows;
            a.scratch = as_scratch(scratch);
            a.stream = as_stream(stream);
            Result r = dev.ops().ffn.decode(dev, p, a);
            expect(r.ok(), "ffn gated SwiGLU F32 launch: " + r.message);
            cu(cudaStreamSynchronize(stream), "ffn gated sync");
            Vf got(x.size());
            download_vec(dout, got);
            Vf in = rmsnorm_ref(x, rows, n_embd, normW.data(), eps);
            Vf g = matmul_ref(gateW, n_ff, n_embd, in, rows);
            Vf u = matmul_ref(upW, n_ff, n_embd, in, rows);
            Vf h(g.size());
            for (size_t i = 0; i < h.size(); ++i) h[i] = static_cast<float>(silu_d(g[i]) * u[i]);
            Vf ref = matmul_ref(downW, n_embd, n_ff, h, rows);
            for (size_t i = 0; i < ref.size(); ++i) ref[i] += res[i];
            compare_f32("ffn gated SwiGLU F32 norm+residual", got, ref, 1e-4);
            // Captured vs eager.
            DevBuf dcap;
            dcap.alloc(x.size() * sizeof(float));
            FfnDecodeArgs ca = a;
            ca.out = static_cast<float*>(dcap.p);
            const bool cap_ok = run_captured(
                stream,
                [&](Stream s) {
                    ca.stream = s;
                    return dev.ops().ffn.decode(dev, p, ca);
                },
                "ffn gated capture");
            if (cap_ok) {
                cu(cudaStreamSynchronize(stream), "ffn capture sync");
                Vf cap(x.size());
                download_vec(dcap, cap);
                compare_f32("ffn gated SwiGLU F32 captured_vs_eager", cap, got, 0.0);
            }
        }
        release_plan(dev, pg);
        release_plan(dev, pu);
        release_plan(dev, pd);
    }

    // 2) Gated SwiGLU, BF16 fused gate_up weight, residual defaults to x.
    {
        const int n_embd = 8, n_ff = 8, rows = 1;
        Vf gu_host = pattern(static_cast<size_t>(2 * n_ff) * n_embd, 21);
        Vf down_host = pattern(static_cast<size_t>(n_embd) * n_ff, 22);
        Vf x = pattern(static_cast<size_t>(rows) * n_embd, 23);
        std::vector<uint16_t> gu_bits(gu_host.size()), down_bits(down_host.size());
        for (size_t i = 0; i < gu_host.size(); ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &gu_host[i], 4);
            gu_bits[i] = static_cast<uint16_t>(u >> 16);
        }
        for (size_t i = 0; i < down_host.size(); ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &down_host[i], 4);
            down_bits[i] = static_cast<uint16_t>(u >> 16);
        }
        WeightPlan pgu, pdown;
        resolve_bf16(dev, gu_bits, 2 * n_ff, n_embd, pgu, "ffn gate_up BF16");
        resolve_bf16(dev, down_bits, n_embd, n_ff, pdown, "ffn down BF16");
        DevBuf dx, dout;
        upload_vec(dx, x);
        dout.alloc(x.size() * sizeof(float));
        FfnPlan p;
        p.n_embd = n_embd;
        p.n_ff = n_ff;
        p.gate_up = pgu;
        p.down = pdown;
        p.act = ActivationKind::SwiGLU;
        p.add_residual = true;
        p.ops = &dev.ops().ffn;
        StagePlan sp;
        sp.ffn = &p;
        if (prepare_plan(dev, sp, false, "ffn fused BF16")) {
            FfnDecodeArgs a;
            a.x = static_cast<const float*>(dx.p);
            a.out = static_cast<float*>(dout.p);
            a.rows = rows;
            a.scratch = as_scratch(scratch);
            a.stream = as_stream(stream);
            Result r = dev.ops().ffn.decode(dev, p, a);
            expect(r.ok(), "ffn fused BF16 launch: " + r.message);
            cu(cudaStreamSynchronize(stream), "ffn BF16 sync");
            Vf got(x.size());
            download_vec(dout, got);
            Vf gateW(gu_host.begin(), gu_host.begin() + static_cast<ptrdiff_t>(n_ff) * n_embd);
            Vf upW(gu_host.begin() + static_cast<ptrdiff_t>(n_ff) * n_embd, gu_host.end());
            Vf g = matmul_ref(gateW, n_ff, n_embd, x, rows);
            Vf u = matmul_ref(upW, n_ff, n_embd, x, rows);
            Vf h(g.size());
            for (size_t i = 0; i < h.size(); ++i) h[i] = static_cast<float>(silu_d(g[i]) * u[i]);
            Vf ref = matmul_ref(down_host, n_embd, n_ff, h, rows);
            for (size_t i = 0; i < ref.size(); ++i) ref[i] += x[i];
            compare_f32("ffn gated SwiGLU BF16 fused", got, ref, 1e-3);
        }
        release_plan(dev, pgu);
        release_plan(dev, pdown);
    }

    // 3) Ungated ReLU2, Q8_0 weights, decode rows=1 and prompt rows=8 (exercises generic/dp4a/MMA paths).
    {
        const int n_embd = 32, n_ff = 32;
        Vf up_dec, down_dec;
        auto up_bytes = make_q8_matrix(n_ff, n_embd, 31, up_dec);
        auto down_bytes = make_q8_matrix(n_embd, n_ff, 32, down_dec);
        WeightPlan pup, pdown;
        resolve_q8(dev, up_bytes, n_ff, n_embd, pup, "ffn ungated up Q8_0");
        resolve_q8(dev, down_bytes, n_embd, n_ff, pdown, "ffn ungated down Q8_0");
        FfnPlan p;
        p.n_embd = n_embd;
        p.n_ff = n_ff;
        p.up = pup;
        p.down = pdown;
        p.act = ActivationKind::ReLU2;
        p.add_residual = false;
        p.ops = &dev.ops().ffn;
        StagePlan sp;
        sp.ffn = &p;
        if (prepare_plan(dev, sp, false, "ffn ungated ReLU2 Q8_0")) {
            auto run_rows = [&](int rows, bool prompt, const char* label) {
                Vf x(static_cast<size_t>(rows) * n_embd);
                for (size_t i = 0; i < x.size(); ++i)
                    x[i] = static_cast<float>((static_cast<int>(i % 7) - 3) * 0.25f);
                DevBuf dx, dout;
                upload_vec(dx, x);
                dout.alloc(x.size() * sizeof(float));
                Result r;
                if (prompt) {
                    FfnPromptArgs a;
                    a.x = static_cast<const float*>(dx.p);
                    a.out = static_cast<float*>(dout.p);
                    a.rows = rows;
                    a.scratch = as_scratch(scratch);
                    a.stream = as_stream(stream);
                    r = dev.ops().ffn.prompt(dev, p, a);
                } else {
                    FfnDecodeArgs a;
                    a.x = static_cast<const float*>(dx.p);
                    a.out = static_cast<float*>(dout.p);
                    a.rows = rows;
                    a.scratch = as_scratch(scratch);
                    a.stream = as_stream(stream);
                    r = dev.ops().ffn.decode(dev, p, a);
                }
                expect(r.ok(), std::string("ffn ungated ReLU2 launch: ") + r.message);
                cu(cudaStreamSynchronize(stream), "ffn ungated sync");
                Vf got(x.size());
                download_vec(dout, got);
                // Mirror whichever public Q8_0 path this backend takes: int8-quantized activations for all
                // rows on the old-GPU backends (Ampere rows<8 and rows>=8, Turing/Pascal/Volta).
                const bool qact = quant_act_all_rows || rows >= 8;
                Vf xin = qact ? q8_act_quant_ref(x, rows, n_embd) : x;
                Vf up = matmul_ref(up_dec, n_ff, n_embd, xin, rows);
                Vf h(up.size());
                for (size_t i = 0; i < h.size(); ++i) {
                    const float v = up[i] > 0.0f ? up[i] : 0.0f;
                    h[i] = v * v;
                }
                if (qact) {
                    Vf tmp(h.size());
                    for (int r = 0; r < rows; ++r) {
                        Vf row = q8_act_quant_ref(Vf(h.begin() + r * n_ff, h.begin() + (r + 1) * n_ff), 1, n_ff);
                        std::copy(row.begin(), row.end(), tmp.begin() + r * n_ff);
                    }
                    h = tmp;
                }
                Vf ref = matmul_ref(down_dec, n_embd, n_ff, h, rows);
                compare_f32(label, got, ref, qact ? 2e-3 : 1e-4);
            };
            run_rows(1, false, "ffn ungated ReLU2 Q8_0 decode rows=1");
            run_rows(7, false, "ffn ungated ReLU2 Q8_0 decode rows=7");
            run_rows(8, true, "ffn ungated ReLU2 Q8_0 prompt rows=8");
        }
        release_plan(dev, pup);
        release_plan(dev, pdown);
    }
}

// ---- router: selection-only bias, legacy bias, softmax, NaN degenerate status, capture ---------------------

struct RouterExpect {
    std::vector<int32_t> ids;
    Vf weights;
    Vf logits;
    bool check_logits = true;
    uint32_t status = kRouterStatusOk;
};

bool router_case(Device& dev, cudaStream_t stream, DevBuf& scratch, const char* label, int n_embd, int n_expert,
                 int top_k, RouterScore score, bool normalize, float routed_scale, uint32_t flags, const Vf& W,
                 const Vf& x, const Vf* bias, const RouterExpect& exp, bool capture) {
    const int rows = 1;
    WeightPlan pw;
    if (!resolve_f32(dev, W, n_expert, n_embd, pw, label)) return false;
    DevBuf dx, dbias, dids, dw, dlogits, dstatus;
    upload_vec(dx, x);
    if (bias != nullptr) upload_vec(dbias, *bias);
    dids.alloc(static_cast<size_t>(rows) * top_k * sizeof(int32_t));
    dw.alloc(static_cast<size_t>(rows) * top_k * sizeof(float));
    dlogits.alloc(static_cast<size_t>(rows) * n_expert * sizeof(float));
    dstatus.alloc(rows * sizeof(uint32_t));
    RouterPlan p;
    p.router = pw;
    p.bias = bias != nullptr ? static_cast<const float*>(dbias.p) : nullptr;
    p.n_embd = n_embd;
    p.n_expert = n_expert;
    p.top_k = top_k;
    p.score = score;
    p.normalize = normalize;
    p.routed_scale = routed_scale;
    p.route_flags = flags;
    p.ops = &dev.ops().router;
    StagePlan sp;
    sp.router = &p;
    if (!prepare_plan(dev, sp, capture, label)) {
        release_plan(dev, pw);
        return false;
    }
    RouterOut out{static_cast<int32_t*>(dids.p), static_cast<float*>(dw.p), static_cast<float*>(dlogits.p),
                  static_cast<uint32_t*>(dstatus.p)};
    Result r = dev.ops().router.topk(dev, p, static_cast<const float*>(dx.p), rows, out, as_scratch(scratch),
                                     as_stream(stream));
    if (exp.status == kRouterStatusDegenerate) {
        // Eager router calls check RouterOut::status and return Error on degenerate rows (captured calls skip the
        // host check); the device status/ids/weights poison is still valid and checked below.
        expect(r.status == Status::Error && r.message.find("degenerate") != std::string::npos,
               std::string(label) + " returns Error on degenerate row: " + r.message);
    } else {
        expect(r.ok(), std::string(label) + " launch: " + r.message);
    }
    cu(cudaStreamSynchronize(stream), "router sync");
    std::vector<int32_t> ids(static_cast<size_t>(rows) * top_k);
    Vf w(static_cast<size_t>(rows) * top_k), logits(static_cast<size_t>(rows) * n_expert);
    uint32_t status = 0xFFFFFFFFu;
    download_vec(dids, ids);
    download_vec(dw, w);
    download_vec(dlogits, logits);
    cu(cudaMemcpy(&status, dstatus.p, sizeof(uint32_t), cudaMemcpyDeviceToHost), "router status");
    ++g_checks;
    const bool status_ok = status == exp.status;
    if (!status_ok) ++g_fail;
    const int id_mismatch = [&] {
        int m = 0;
        for (size_t i = 0; i < ids.size() && i < exp.ids.size(); ++i)
            if (ids[i] != exp.ids[i]) ++m;
        return m + static_cast<int>(ids.size() > exp.ids.size() ? ids.size() - exp.ids.size()
                                                                  : exp.ids.size() - ids.size());
    }();
    double wmax = 0.0;
    for (size_t i = 0; i < w.size() && i < exp.weights.size(); ++i)
        wmax = std::fmax(wmax, std::fabs(static_cast<double>(w[i]) - exp.weights[i]));
    double lmax = 0.0;
    if (exp.check_logits) {
        for (size_t i = 0; i < logits.size() && i < exp.logits.size(); ++i)
            lmax = std::fmax(lmax, std::fabs(static_cast<double>(logits[i]) - exp.logits[i]));
    }
    const bool ok = status_ok && id_mismatch == 0 && wmax <= 1e-4 && (!exp.check_logits || lmax <= 1e-5);
    std::printf("[router] %s status=%u ids_mismatch=%d weights_max_abs=%.6g logits_max_abs=%.6g %s\n", label,
                status, id_mismatch, wmax, lmax, ok ? "PASS" : "FAIL");
    if (!ok) {
        ++g_fail;
        std::printf("  ids got=[");
        for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
        std::printf("] weights got=[");
        for (size_t i = 0; i < w.size(); ++i) std::printf("%s%.7g", i ? "," : "", w[i]);
        std::printf("]\n");
    }
    if (capture && ok) {
        DevBuf cids, cw, clogits, cstatus;
        cids.alloc(dids.bytes);
        cw.alloc(dw.bytes);
        clogits.alloc(dlogits.bytes);
        cstatus.alloc(dstatus.bytes);
        RouterOut cout{static_cast<int32_t*>(cids.p), static_cast<float*>(cw.p), static_cast<float*>(clogits.p),
                       static_cast<uint32_t*>(cstatus.p)};
        const bool cap_ok = run_captured(
            stream,
            [&](Stream s) {
                return dev.ops().router.topk(dev, p, static_cast<const float*>(dx.p), rows, cout,
                                             as_scratch(scratch), s);
            },
            "router capture");
        if (cap_ok) {
            cu(cudaStreamSynchronize(stream), "router capture sync");
            std::vector<int32_t> cids_h(ids.size());
            Vf cw_h(w.size());
            download_vec(cids, cids_h);
            download_vec(cw, cw_h);
            const bool same_ids = cids_h == ids;
            compare_f32("router captured_vs_eager weights", cw_h, w, 0.0);
            expect(same_ids, "router captured_vs_eager ids identical");
        }
    }
    release_plan(dev, pw);
    return ok;
}

void test_router(Device& dev, cudaStream_t stream, DevBuf& scratch) {
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    // Case A: Python-derived selection-only sigmoid fixture (n_embd=4, n_expert=5, top_k=3, scale 2.5).
    {
        Vf W(static_cast<size_t>(5) * 4, 0.0f);
        const float logits[5] = {0.2f, -0.4f, 0.1f, 0.7f, -0.3f};
        for (int e = 0; e < 5; ++e) W[static_cast<size_t>(e) * 4] = logits[e];
        Vf x = {1.0f, 0.0f, 0.0f, 0.0f};
        Vf bias = {0.1f, 0.9f, -0.2f, 0.05f, 0.4f};
        RouterExpect sel;
        sel.ids = {1, 4, 3};
        sel.weights = {0.671065016f, 0.711607172f, 1.11732781f};
        sel.logits = {0.2f, -0.4f, 0.1f, 0.7f, -0.3f};
        router_case(dev, stream, scratch, "sigmoid selection_only", 4, 5, 3, RouterScore::Sigmoid, true, 2.5f,
                    kRouteBiasSelectionOnly, W, x, &bias, sel, true);
        RouterExpect leg;
        leg.ids = {3, 1, 0};
        leg.weights = {0.905050026f, 0.829467759f, 0.765482215f};
        leg.logits = {0.3f, 0.5f, -0.1f, 0.75f, 0.1f};
        router_case(dev, stream, scratch, "sigmoid legacy_bias", 4, 5, 3, RouterScore::Sigmoid, true, 2.5f, 0,
                    W, x, &bias, leg, false);
        // NaN status: NaN selection bias (selection-only) and NaN logit input (legacy/any).
        Vf bias_nan = bias;
        bias_nan[1] = nan_v;
        RouterExpect degen;
        degen.ids = {-1, -1, -1};
        degen.weights = {0.0f, 0.0f, 0.0f};
        degen.check_logits = false;
        degen.status = kRouterStatusDegenerate;
        router_case(dev, stream, scratch, "NaN selection bias degenerate", 4, 5, 3, RouterScore::Sigmoid, true,
                    2.5f, kRouteBiasSelectionOnly, W, x, &bias_nan, degen, false);
        Vf x_nan = x;
        x_nan[0] = nan_v;
        router_case(dev, stream, scratch, "NaN logit degenerate", 4, 5, 3, RouterScore::Sigmoid, true, 2.5f,
                    kRouteBiasSelectionOnly, W, x_nan, &bias, degen, false);
    }
    // Case B: Python-derived selection-only / legacy Softmax fixtures (n_embd=4, n_expert=4, top_k=2).
    {
        Vf W(static_cast<size_t>(4) * 4, 0.0f);
        const float logits[4] = {1.0f, 3.0f, 2.0f, 0.0f};
        for (int e = 0; e < 4; ++e) W[static_cast<size_t>(e) * 4] = logits[e];
        Vf x = {1.0f, 0.0f, 0.0f, 0.0f};
        Vf bias = {0.0f, 0.0f, 2.0f, -1.0f};
        RouterExpect sel;
        sel.ids = {2, 1};
        sel.weights = {0.268941421f, 0.731058579f};
        sel.logits = {1.0f, 3.0f, 2.0f, 0.0f};
        router_case(dev, stream, scratch, "softmax selection_only", 4, 4, 2, RouterScore::Softmax, true, 1.0f,
                    kRouteBiasSelectionOnly, W, x, &bias, sel, false);
        RouterExpect leg;
        leg.ids = {2, 1};
        leg.weights = {0.731058579f, 0.268941421f};
        leg.logits = {1.0f, 3.0f, 4.0f, -1.0f};
        router_case(dev, stream, scratch, "softmax legacy_bias", 4, 4, 2, RouterScore::Softmax, true, 1.0f, 0, W,
                    x, &bias, leg, false);
    }
}


}  // namespace

int main(int argc, char** argv) {
    int ordinal = 0;
    if (argc > 1) ordinal = std::atoi(argv[1]);
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess || count <= 0) {
        std::printf("SKIP: no CUDA device available (%s)\n", cudaGetErrorString(e));
        return 77;
    }
    if (ordinal < 0 || ordinal >= count) {
        std::printf("SKIP: CUDA device ordinal %d unavailable (%d visible)\n", ordinal, count);
        return 77;
    }
    if (!cu(cudaSetDevice(ordinal), "cudaSetDevice")) {
        std::printf("RESULT: FAIL (%d failures, %d checks)\n", g_fail, g_checks);
        return 1;
    }
    std::unique_ptr<Device> devp;
    std::string err;
    Result opened = cuda::open_cuda_device(ordinal, devp, &err);
    if (!opened.ok() || devp == nullptr) {
        std::printf("FAIL: open_cuda_device(%d): %s\n", ordinal, err.c_str());
        return 1;
    }
    cudaStream_t stream = nullptr;
    if (!cu(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate")) {
        std::printf("RESULT: FAIL (%d failures, %d checks)\n", g_fail, g_checks);
        return 1;
    }
    DevBuf scratch;
    if (!scratch.alloc(1024 * 1024)) {
        (void)cudaStreamDestroy(stream);
        return 1;
    }
    Device& dev = *devp;
    test_device(devp, ordinal, stream);
    test_codec(dev, stream, scratch);
    test_ffn(dev, stream, scratch);
    test_router(dev, stream, scratch);
    test_head(dev, stream, scratch);
    test_sample(dev, stream, scratch);
    test_moe(dev, stream, scratch);
    test_attention(dev, stream, scratch);
    test_mamba(dev, stream, scratch);
    test_attention_extra(dev, stream, scratch);
    test_gdn(dev, stream, scratch);
    test_moe_extra(dev, stream, scratch);
    (void)cu(cudaDeviceSynchronize(), "final cudaDeviceSynchronize");
    cu(cudaStreamDestroy(stream), "cudaStreamDestroy");
    if (g_fail == 0) {
        std::printf("RESULT: PASS (%s, cc %d.%d, %d checks)\n", dev.backend_name(), dev.caps().cc_major,
                    dev.caps().cc_minor, g_checks);
        return 0;
    }
    std::printf("RESULT: FAIL (%s, cc %d.%d, %d failures, %d checks)\n", dev.backend_name(), dev.caps().cc_major,
                dev.caps().cc_minor, g_fail, g_checks);
    return 1;
}
