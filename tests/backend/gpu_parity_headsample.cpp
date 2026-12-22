// tests/backend/gpu_parity_headsample.cpp - HeadOps logits and SampleOps draw GPU parity cases.
#include "gpu_parity_common.hpp"

using namespace basalt::backend;
using namespace gp;

namespace {

// Independent mirror of sample_general_kernel / sample_greedy_kernel semantics (documented splitmix64 contract).
struct SampleRefCfg {
    int n_vocab = 0;
    bool greedy = true;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float temperature = 0.0f;
    float repetition_penalty = 1.0f;
    int penalty_last_n = 0;
    uint64_t seed = 0;
    const Vf* logit_bias = nullptr;
    const std::vector<uint32_t>* allow_mask = nullptr;
    const std::vector<int32_t>* history = nullptr;
    const std::vector<uint64_t>* row_seeds = nullptr;
    const std::vector<uint64_t>* row_counters = nullptr;
};

uint64_t splitmix64_host(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

void sample_host_ref(const SampleRefCfg& c, int row, const Vf& logits, int32_t& token, std::vector<int32_t>* top_ids,
                     int n_top) {
    const int V = c.n_vocab;
    std::vector<float> s(V);
    for (int j = 0; j < V; ++j) {
        float v = logits[static_cast<size_t>(row) * V + j];
        if (c.logit_bias != nullptr) v += (*c.logit_bias)[j];
        if (c.allow_mask != nullptr) {
            const uint32_t word = (*c.allow_mask)[j >> 5];
            if ((word & (1u << (j & 31))) == 0) v = -3.402823466e+38F;
        }
        s[j] = v;
    }
    const bool history_penalty = c.history != nullptr && c.repetition_penalty != 1.0f && !c.history->empty();
    if (history_penalty) {
        const int len = static_cast<int>(c.history->size());
        const int n = c.penalty_last_n > 0 && c.penalty_last_n < len ? c.penalty_last_n : len;
        for (int i = 0; i < n; ++i) {
            const int tok = (*c.history)[static_cast<size_t>(len - n + i)];
            if (tok < 0 || tok >= V) continue;
            bool seen = false;
            for (int q = 0; q < i; ++q)
                if ((*c.history)[static_cast<size_t>(len - n + q)] == tok) seen = true;
            if (seen) continue;
            const float v = s[tok];
            s[tok] = v > 0.0f ? v / c.repetition_penalty : v * c.repetition_penalty;
        }
    }
    const bool greedy_mode = c.greedy || c.temperature <= 0.0f;
    if (greedy_mode) {
        float mx = -3.402823466e+38F;
        for (int j = 0; j < V; ++j) mx = std::fmax(mx, s[j]);
        int best = 0;
        for (int j = 0; j < V; ++j)
            if (s[j] == mx) {
                best = j;
                break;
            }
        token = best;
        if (top_ids != nullptr) {
            top_ids->assign(static_cast<size_t>(n_top), 0);
            std::vector<float> tmp = s;
            for (int k = 0; k < n_top; ++k) {
                int b = -1;
                float bv = -3.402823466e+38F;
                for (int j = 0; j < V; ++j)
                    if (tmp[j] > bv) {
                        bv = tmp[j];
                        b = j;
                    }
                (*top_ids)[static_cast<size_t>(k)] = b < 0 ? 0 : b;
                if (b >= 0) tmp[b] = -3.402823466e+38F;
            }
        }
        return;
    }
    const float temp = c.temperature > 0.0f ? c.temperature : 1.0f;
    float mx = -3.402823466e+38F;
    for (int j = 0; j < V; ++j) {
        s[j] /= temp;
        mx = std::fmax(mx, s[j]);
    }
    for (int j = 0; j < V; ++j) s[j] = std::exp(s[j] - mx);
    float sum = 0.0f;
    for (int j = 0; j < V; ++j) sum += s[j];
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    float max_p = 0.0f;
    for (int j = 0; j < V; ++j) {
        s[j] *= inv;
        max_p = std::fmax(max_p, s[j]);
    }
    if (c.min_p > 0.0f) {
        const float thresh = c.min_p * max_p;
        for (int j = 0; j < V; ++j)
            if (s[j] < thresh) s[j] = 0.0f;
    }
    if (c.top_k > 0 && c.top_k < V) {
        for (int k = 0; k < c.top_k; ++k) {
            int best = -1;
            float bv = -3.402823466e+38F;
            for (int j = 0; j < V; ++j)
                if (s[j] >= 0.0f && s[j] > bv) {
                    bv = s[j];
                    best = j;
                }
            if (best < 0 || bv <= 0.0f) break;
            s[best] = -s[best] - 1.0f;
        }
        for (int j = 0; j < V; ++j) s[j] = s[j] < 0.0f ? (-s[j] - 1.0f) : 0.0f;
    }
    if (c.top_p > 0.0f && c.top_p < 1.0f) {
        float cum = 0.0f;
        while (cum < c.top_p) {
            int best = -1;
            float bv = 0.0f;
            for (int j = 0; j < V; ++j)
                if (s[j] >= 0.0f && s[j] > bv) {
                    bv = s[j];
                    best = j;
                }
            if (best < 0 || bv <= 0.0f) break;
            s[best] = -s[best] - 1.0f;
            cum += bv;
        }
        for (int j = 0; j < V; ++j) s[j] = s[j] < 0.0f ? (-s[j] - 1.0f) : 0.0f;
    }
    float fsum = 0.0f;
    for (int j = 0; j < V; ++j) fsum += s[j];
    const float inv_f = fsum > 0.0f ? 1.0f / fsum : 0.0f;
    for (int j = 0; j < V; ++j) s[j] *= inv_f;
    if (top_ids != nullptr) {
        top_ids->assign(static_cast<size_t>(n_top), 0);
        for (int k = 0; k < n_top; ++k) {
            int best = -1;
            float bv = -1.0f;
            for (int j = 0; j < V; ++j)
                if (s[j] > bv) {
                    bv = s[j];
                    best = j;
                }
            (*top_ids)[static_cast<size_t>(k)] = best < 0 ? 0 : best;
            if (best >= 0) {
                bool dup = false;
                for (int q = 0; q < k; ++q)
                    if ((*top_ids)[static_cast<size_t>(q)] == best) dup = true;
                if (dup) {
                    bv = -1.0f;
                    best = -1;
                    for (int j = 0; j < V; ++j) {
                        bool used = false;
                        for (int q = 0; q < k; ++q)
                            if ((*top_ids)[static_cast<size_t>(q)] == j) used = true;
                        if (!used && s[j] > bv) {
                            bv = s[j];
                            best = j;
                        }
                    }
                    (*top_ids)[static_cast<size_t>(k)] = best < 0 ? 0 : best;
                }
            }
        }
    }
    const uint64_t seed = c.row_seeds != nullptr ? (*c.row_seeds)[static_cast<size_t>(row)] : c.seed;
    const uint64_t counter = c.row_counters != nullptr ? (*c.row_counters)[static_cast<size_t>(row)] : 0;
    const uint64_t bits = splitmix64_host(seed ^ (counter * 0x9e3779b97f4a7c15ULL));
    const float u = static_cast<float>((bits >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
    float cum = 0.0f;
    int chosen = 0;
    for (int j = 0; j < V; ++j) {
        if (s[j] <= 0.0f) continue;
        cum += s[j];
        chosen = j;
        if (u < cum) break;
    }
    token = chosen;
}

void run_sample_case(Device& dev, cudaStream_t stream, DevBuf& scratch, const char* label, const SampleRefCfg& cfg,
                     const Vf& logits, int rows, bool use_top_ids, int n_top, bool capture, bool expect_stat_zero = false) {
    const int V = cfg.n_vocab;
    DevBuf dlogits, dtokens, dtop, dbias, dmask, dhist, drseeds, drcounters;
    upload_vec(dlogits, logits);
    dtokens.alloc(static_cast<size_t>(rows) * sizeof(int32_t));
    SamplePlan p;
    p.n_vocab = V;
    p.greedy = cfg.greedy;
    p.top_k = cfg.top_k;
    p.top_p = cfg.top_p;
    p.min_p = cfg.min_p;
    p.temperature = cfg.temperature;
    p.repetition_penalty = cfg.repetition_penalty;
    p.penalty_last_n = cfg.penalty_last_n;
    p.seed = cfg.seed;
    p.ops = &dev.ops().sample;
    if (cfg.logit_bias != nullptr) {
        upload_vec(dbias, *cfg.logit_bias);
        p.logit_bias = static_cast<const float*>(dbias.p);
    }
    if (cfg.allow_mask != nullptr) {
        upload_vec(dmask, *cfg.allow_mask);
        p.allow_mask = static_cast<const uint32_t*>(dmask.p);
    }
    if (use_top_ids) dtop.alloc(static_cast<size_t>(rows) * n_top * sizeof(int32_t));
    SampleArgs a;
    a.logits = static_cast<const float*>(dlogits.p);
    a.tokens = static_cast<int32_t*>(dtokens.p);
    a.rows = rows;
    if (cfg.history != nullptr && !cfg.history->empty()) {
        upload_vec(dhist, *cfg.history);
        a.history = static_cast<const int32_t*>(dhist.p);
        a.history_len = static_cast<int>(cfg.history->size());
    }
    if (cfg.row_seeds != nullptr) {
        upload_vec(drseeds, *cfg.row_seeds);
        a.row_seeds = static_cast<const uint64_t*>(drseeds.p);
    }
    if (cfg.row_counters != nullptr) {
        upload_vec(drcounters, *cfg.row_counters);
        a.row_counters = static_cast<const uint64_t*>(drcounters.p);
    }
    if (use_top_ids) {
        a.top_ids = static_cast<int*>(dtop.p);
        a.n_top = n_top;
    }
    a.scratch = as_scratch(scratch);
    a.stream = as_stream(stream);
    StagePlan sp;
    sp.sample = &p;
    if (!prepare_plan(dev, sp, capture, label)) return;
    Result r = dev.ops().sample.draw(dev, p, a);
    if (!expect(r.ok(), std::string(label) + " launch: " + r.message)) return;
    cu(cudaStreamSynchronize(stream), "sample sync");
    std::vector<int32_t> tok(static_cast<size_t>(rows));
    download_vec(dtokens, tok);
    int mismatches = 0;
    std::vector<int32_t> ref_tok(static_cast<size_t>(rows));
    int top_mismatch = 0;
    std::vector<int32_t> got_top;
    if (use_top_ids) {
        got_top.resize(static_cast<size_t>(rows) * n_top);
        download_vec(dtop, got_top);
    }
    for (int row = 0; row < rows; ++row) {
        int32_t t = 0;
        std::vector<int32_t> ids;
        sample_host_ref(cfg, row, logits, t, use_top_ids ? &ids : nullptr, n_top);
        ref_tok[row] = t;
        if (t != tok[row]) ++mismatches;
        if (use_top_ids)
            for (int k = 0; k < n_top; ++k)
                if (ids[static_cast<size_t>(k)] != got_top[static_cast<size_t>(row) * n_top + k]) ++top_mismatch;
    }
    const bool ok = mismatches == 0 && (!use_top_ids || top_mismatch == 0);
    std::printf("[sample] %s tokens_mismatches=%d top_ids_mismatches=%d %s\n", label, mismatches, top_mismatch,
                ok ? "PASS" : "FAIL");
    if (!ok) {
        ++g_fail;
        for (int row = 0; row < rows && row < 8; ++row)
            std::printf("  row=%d got=%d ref=%d\n", row, tok[row], ref_tok[row]);
    }
    ++g_checks;
    if (expect_stat_zero) {
        int n0 = 0;
        for (int32_t t : tok) n0 += (t == 0);
        const int n1 = rows - n0;
        const bool sok = n0 > 100 && n1 > 10;
        std::printf("[sample] %s distribution token0=%d token1=%d %s\n", label, n0, n1, sok ? "PASS" : "FAIL");
        if (!sok) ++g_fail;
        ++g_checks;
    }
    if (capture) {
        DevBuf ctok, ctop;
        ctok.alloc(dtokens.bytes);
        if (use_top_ids) ctop.alloc(dtop.bytes);
        SampleArgs ca = a;
        ca.tokens = static_cast<int32_t*>(ctok.p);
        if (use_top_ids) ca.top_ids = static_cast<int*>(ctop.p);
        const bool cap_ok = run_captured(
            stream,
            [&](Stream s) {
                ca.stream = s;
                return dev.ops().sample.draw(dev, p, ca);
            },
            "sample capture");
        if (cap_ok) {
            cu(cudaStreamSynchronize(stream), "sample capture sync");
            std::vector<int32_t> ctok_h(static_cast<size_t>(rows));
            download_vec(ctok, ctok_h);
            int cap_mismatch = 0;
            for (int i = 0; i < rows; ++i) cap_mismatch += ctok_h[static_cast<size_t>(i)] != tok[static_cast<size_t>(i)];
            std::printf("[sample] %s captured_vs_eager mismatches=%d %s\n", label, cap_mismatch,
                        cap_mismatch == 0 ? "PASS" : "FAIL");
            if (cap_mismatch != 0) ++g_fail;
            ++g_checks;
        }
    }
}

}  // namespace

void test_head(Device& dev, cudaStream_t stream, DevBuf& scratch) {
    const std::string backend = dev.backend_name();
    const bool quant_all_rows = backend == "cuda-turing" || backend == "cuda-pascal" || backend == "cuda-volta" ||
                                backend == "cuda-ampere";

    auto run_head = [&](const char* label, WeightPlan& pw, const Vf& W_dec, int n_embd, int n_vocab, int rows,
                        const Vf& x, const Vf* norm_w, float eps, const Vf* bias, float logit_scale, float softcap,
                        bool qact_possible, bool captured) {
        DevBuf dx, dnorm, dbias, dout, dcap;
        upload_vec(dx, x);
        if (norm_w != nullptr) upload_vec(dnorm, *norm_w);
        if (bias != nullptr) upload_vec(dbias, *bias);
        dout.alloc(static_cast<size_t>(rows) * n_vocab * sizeof(float));
        HeadPlan p;
        p.n_embd = n_embd;
        p.n_vocab = n_vocab;
        p.weight = pw;
        p.norm_w = norm_w != nullptr ? static_cast<const float*>(dnorm.p) : nullptr;
        p.bias = bias != nullptr ? static_cast<const float*>(dbias.p) : nullptr;
        p.norm_eps = eps;
        p.softcap = softcap;
        p.logit_scale = logit_scale;
        p.ops = &dev.ops().head;
        StagePlan sp;
        sp.head = &p;
        if (!prepare_plan(dev, sp, captured, label)) return;
        HeadArgs a;
        a.x = static_cast<const float*>(dx.p);
        a.logits = static_cast<float*>(dout.p);
        a.rows = rows;
        a.scratch = as_scratch(scratch);
        a.stream = as_stream(stream);
        Result r = dev.ops().head.logits(dev, p, a);
        expect(r.ok(), std::string(label) + " launch: " + r.message);
        cu(cudaStreamSynchronize(stream), "head sync");
        Vf got(static_cast<size_t>(rows) * n_vocab);
        download_vec(dout, got);
        Vf in = norm_w != nullptr ? rmsnorm_ref(x, rows, n_embd, norm_w->data(), eps) : x;
        const bool qact = qact_possible && (quant_all_rows || rows >= 8);
        if (qact) in = q8_act_quant_ref(in, rows, n_embd);
        Vf ref = matmul_ref(W_dec, n_vocab, n_embd, in, rows);
        for (int rr = 0; rr < rows; ++rr)
            for (int v = 0; v < n_vocab; ++v) {
                double z = ref[static_cast<size_t>(rr) * n_vocab + v];
                if (bias != nullptr) z += (*bias)[v];
                z *= logit_scale;
                if (softcap > 0.0f) z = softcap * std::tanh(z / softcap);
                ref[static_cast<size_t>(rr) * n_vocab + v] = static_cast<float>(z);
            }
        compare_f32(label, got, ref, qact ? 2e-3 : 1e-4);
        if (captured) {
            dcap.alloc(dout.bytes);
            HeadArgs ca = a;
            ca.logits = static_cast<float*>(dcap.p);
            const bool cap_ok = run_captured(
                stream,
                [&](Stream s) {
                    ca.stream = s;
                    return dev.ops().head.logits(dev, p, ca);
                },
                "head capture");
            if (cap_ok) {
                cu(cudaStreamSynchronize(stream), "head capture sync");
                Vf cgot(got.size());
                download_vec(dcap, cgot);
                char lbl[160];
                std::snprintf(lbl, sizeof(lbl), "%s captured_vs_eager", label);
                compare_f32(lbl, cgot, got, 0.0);
            }
        }
    };

    // F32 head with final RMS norm + bias + logit scale + softcap, rows=2, capture.
    {
        const int n_embd = 8, n_vocab = 8, rows = 2;
        Vf W = pattern(static_cast<size_t>(n_vocab) * n_embd, 71);
        Vf x = pattern(static_cast<size_t>(rows) * n_embd, 72);
        Vf norm = pattern(n_embd, 73);
        Vf bias = pattern(n_vocab, 74);
        WeightPlan pw;
        resolve_f32(dev, W, n_vocab, n_embd, pw, "head F32");
        run_head("head F32 norm+bias+softcap", pw, W, n_embd, n_vocab, rows, x, &norm, 1e-5f, &bias, 1.7f, 5.0f,
                 false, true);
        release_plan(dev, pw);
    }
    // BF16 head weight (exact BF16 values), norm + bias, rows=2.
    {
        const int n_embd = 8, n_vocab = 8, rows = 2;
        Vf W = pattern(static_cast<size_t>(n_vocab) * n_embd, 81);
        std::vector<uint16_t> Wb(W.size());
        for (size_t i = 0; i < W.size(); ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &W[i], 4);
            Wb[i] = static_cast<uint16_t>(u >> 16);
        }
        Vf x = pattern(static_cast<size_t>(rows) * n_embd, 82);
        Vf norm = pattern(n_embd, 83);
        Vf bias = pattern(n_vocab, 84);
        WeightPlan pw;
        resolve_bf16(dev, Wb, n_vocab, n_embd, pw, "head BF16");
        run_head("head BF16 norm+bias", pw, W, n_embd, n_vocab, rows, x, &norm, 1e-5f, &bias, 1.25f, 0.0f, false,
                 false);
        release_plan(dev, pw);
    }
    // Q8_0 head weights rows=2 and rows=8 (quantized activation on all old-GPU backends).
    {
        const int n_embd = 32, n_vocab = 16;
        Vf Wdec;
        auto Wbytes = make_q8_matrix(n_vocab, n_embd, 91, Wdec);
        WeightPlan pw;
        resolve_q8(dev, Wbytes, n_vocab, n_embd, pw, "head Q8_0");
        Vf bias = pattern(n_vocab, 93);
        Vf x2 = pattern(static_cast<size_t>(2) * n_embd, 94);
        // No final norm on the Q8_0 cases: it keeps the F32 activation input exact so the int8 activation
        // quantisation comparison is not perturbed by float-vs-double rmsnorm rounding at a code boundary.
        run_head("head Q8_0 rows=2", pw, Wdec, n_embd, n_vocab, 2, x2, nullptr, 0.0f, &bias, 1.3f, 3.0f, true,
                 false);
        Vf x8 = pattern(static_cast<size_t>(8) * n_embd, 95);
        run_head("head Q8_0 rows=8", pw, Wdec, n_embd, n_vocab, 8, x8, nullptr, 0.0f, &bias, 1.3f, 3.0f, true,
                 false);
        // Q8_0 + final RMS norm: constant input/unit norm keeps every normalized activation equal and away from
        // int8 rounding boundaries (float-vs-double RMSNorm rounding otherwise flips a code by 1).
        Vf ones(n_embd, 1.0f), xconst(static_cast<size_t>(2) * n_embd, 0.5f);
        run_head("head Q8_0 norm+head", pw, Wdec, n_embd, n_vocab, 2, xconst, &ones, 1e-5f, &bias, 1.3f, 3.0f, true,
                 false);
        release_plan(dev, pw);
    }
    // I8 head weights with per-row fp32 scales; n_embd=8 keeps all backends on the exact generic decode path.
    {
        const int n_embd = 8, n_vocab = 8, rows = 2;
        std::vector<int8_t> wbytes(static_cast<size_t>(n_vocab) * n_embd);
        Vf scales(n_vocab), Wdec(static_cast<size_t>(n_vocab) * n_embd);
        for (int r = 0; r < n_vocab; ++r) {
            scales[r] = 0.125f * static_cast<float>((r % 7) + 1);
            for (int c = 0; c < n_embd; ++c) {
                const int q = ((r * 5 + c * 3) % 9) - 4;
                wbytes[static_cast<size_t>(r) * n_embd + c] = static_cast<int8_t>(q);
                Wdec[static_cast<size_t>(r) * n_embd + c] = static_cast<float>(q) * scales[r];
            }
        }
        WeightView v;
        v.data = wbytes.data();
        v.scales = scales.data();
        v.fmt = QuantFormat::I8;
        v.rows = n_vocab;
        v.cols = n_embd;
        v.row_bytes = n_embd;
        WeightPlan pw;
        resolve_plan(dev, v, TensorRole::Dense, pw, "head I8 row-scales");
        Vf x = pattern(static_cast<size_t>(rows) * n_embd, 96);
        Vf bias = pattern(n_vocab, 97);
        run_head("head I8 row-scales", pw, Wdec, n_embd, n_vocab, rows, x, nullptr, 0.0f, &bias, 1.0f, 0.0f, false,
                 false);
        release_plan(dev, pw);
    }
}

void test_sample(Device& dev, cudaStream_t stream, DevBuf& scratch) {
    // 1) Greedy fast path (no scratch): distinct argmax per row, including token 0 and last token.
    {
        const int V = 64, rows = 3;
        Vf logits(static_cast<size_t>(rows) * V, -1.0f);
        const int args[3] = {47, 0, 63};
        for (int r = 0; r < rows; ++r) logits[static_cast<size_t>(r) * V + args[r]] = 5.0f + r;
        SampleRefCfg cfg;
        cfg.n_vocab = V;
        cfg.greedy = true;
        cfg.temperature = 0.0f;
        run_sample_case(dev, stream, scratch, "greedy fast path distinct argmax", cfg, logits, rows, false, 0,
                        false);
    }
    // 2) Greedy general-kernel path (top_k forces scratch): regression for the token-0 min-reduction bug.
    {
        const int V = 131, rows = 3, n_top = 5;
        Vf logits(static_cast<size_t>(rows) * V);
        for (int r = 0; r < rows; ++r)
            for (int j = 0; j < V; ++j)
                logits[static_cast<size_t>(r) * V + j] = 0.01f * static_cast<float>((j * 37 + r * 11) % 97) - 2.0f;
        const int args[3] = {77, 1, 130};
        for (int r = 0; r < rows; ++r) logits[static_cast<size_t>(r) * V + args[r]] = 10.0f + r;
        SampleRefCfg cfg;
        cfg.n_vocab = V;
        cfg.greedy = true;
        cfg.top_k = n_top;
        cfg.temperature = 0.0f;
        run_sample_case(dev, stream, scratch, "greedy general path top_ids regression", cfg, logits, rows, true,
                        n_top, true);
    }
    // 3) Greedy with bias and allow_mask (fast path).
    {
        const int V = 16;
        Vf logits(V, 0.0f);
        logits[3] = 3.0f;
        logits[7] = 2.0f;
        Vf bias(V, 0.0f);
        bias[7] = 5.0f;
        SampleRefCfg cfg;
        cfg.n_vocab = V;
        cfg.greedy = true;
        cfg.logit_bias = &bias;
        run_sample_case(dev, stream, scratch, "greedy fast path bias flip", cfg, logits, 1, false, 0, false);
        std::vector<uint32_t> mask(1, 0xFFFFFFFFu);
        mask[0] &= ~(1u << 7);
        cfg.allow_mask = &mask;
        run_sample_case(dev, stream, scratch, "greedy fast path mask ban", cfg, logits, 1, false, 0, false);
    }
    // 4) Greedy with repetition penalty/history (general path).
    {
        const int V = 16;
        Vf logits(V, 0.0f);
        logits[0] = 2.0f;
        logits[5] = 1.5f;
        std::vector<int32_t> history = {0};
        SampleRefCfg cfg;
        cfg.n_vocab = V;
        cfg.greedy = true;
        cfg.repetition_penalty = 3.0f;
        cfg.penalty_last_n = 4;
        cfg.history = &history;
        run_sample_case(dev, stream, scratch, "greedy repetition penalty", cfg, logits, 1, false, 0, false);
    }
    // 5) Deterministic stochastic sampling (temperature / top-k / top-p / min-p / row seeds+counters).
    {
        const int V = 16, rows = 8;
        Vf logits(static_cast<size_t>(rows) * V);
        for (int r = 0; r < rows; ++r)
            for (int j = 0; j < V; ++j)
                logits[static_cast<size_t>(r) * V + j] = static_cast<float>(((j * 7 + r * 3) % 13) - 6) * 0.25f;
        std::vector<uint64_t> rseeds(rows), rcounters(rows);
        for (int r = 0; r < rows; ++r) {
            rseeds[r] = 0x123456789abcdef0ULL + 0x100ULL * static_cast<uint64_t>(r);
            rcounters[r] = static_cast<uint64_t>(r % 3);
        }
        {
            SampleRefCfg cfg;
            cfg.n_vocab = V;
            cfg.greedy = false;
            cfg.temperature = 1.0f;
            cfg.row_seeds = &rseeds;
            cfg.row_counters = &rcounters;
            run_sample_case(dev, stream, scratch, "stochastic temp=1.0 seeds/counters", cfg, logits, rows, false, 0,
                            false);
        }
        {
            SampleRefCfg cfg;
            cfg.n_vocab = V;
            cfg.greedy = false;
            cfg.temperature = 0.7f;
            cfg.top_k = 4;
            cfg.top_p = 0.9f;
            cfg.min_p = 0.05f;
            cfg.row_seeds = &rseeds;
            cfg.row_counters = &rcounters;
            run_sample_case(dev, stream, scratch, "stochastic top_k/top_p/min_p + top_ids", cfg, logits, rows, true,
                            3, false);
        }
        {
            SampleRefCfg cfg;
            cfg.n_vocab = V;
            cfg.greedy = false;
            cfg.temperature = 1.3f;
            cfg.top_k = 3;
            cfg.top_p = 0.75f;
            cfg.row_seeds = &rseeds;
            cfg.row_counters = &rcounters;
            run_sample_case(dev, stream, scratch, "stochastic top_k+top_p", cfg, logits, rows, false, 0, false);
        }
    }
    // 6) Statistical sanity: 256 draws from softmax([1,0]) should prefer token 0.
    {
        const int V = 2, rows = 256;
        Vf logits(static_cast<size_t>(rows) * V);
        for (int r = 0; r < rows; ++r) {
            logits[static_cast<size_t>(r) * V] = 1.0f;
            logits[static_cast<size_t>(r) * V + 1] = 0.0f;
        }
        std::vector<uint64_t> rseeds(rows), rcounters(rows);
        for (int r = 0; r < rows; ++r) {
            rseeds[r] = 777ULL + static_cast<uint64_t>(r) * 17ULL;
            rcounters[r] = static_cast<uint64_t>(r);
        }
        SampleRefCfg cfg;
        cfg.n_vocab = V;
        cfg.greedy = false;
        cfg.temperature = 1.0f;
        cfg.row_seeds = &rseeds;
        cfg.row_counters = &rcounters;
        run_sample_case(dev, stream, scratch, "stochastic softmax([1,0]) distribution", cfg, logits, rows, false, 0,
                        false, true);
    }
    // 7) top_p=0.5 keeps only the top token (p~0.731 > 0.5).
    {
        const int V = 2, rows = 8;
        Vf logits(static_cast<size_t>(rows) * V);
        for (int r = 0; r < rows; ++r) {
            logits[static_cast<size_t>(r) * V] = 1.0f;
            logits[static_cast<size_t>(r) * V + 1] = 0.0f;
        }
        std::vector<uint64_t> rseeds(rows), rcounters(rows);
        for (int r = 0; r < rows; ++r) {
            rseeds[r] = 42ULL + static_cast<uint64_t>(r);
            rcounters[r] = static_cast<uint64_t>(r);
        }
        SampleRefCfg cfg;
        cfg.n_vocab = V;
        cfg.greedy = false;
        cfg.temperature = 1.0f;
        cfg.top_p = 0.5f;
        cfg.row_seeds = &rseeds;
        cfg.row_counters = &rcounters;
        run_sample_case(dev, stream, scratch, "stochastic top_p=0.5 nucleus", cfg, logits, rows, false, 0, false);
    }
}
