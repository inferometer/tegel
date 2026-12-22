// tests/backend/gpu_parity_mixer_gdn.cpp - generic GDN mixer small fixture vs documented host scalar reference.
#include "gpu_parity_common.hpp"

using namespace basalt::backend;
using namespace gp;

namespace {

// Host reference of the documented generic GDN convention (ampere/pascal/turing/volta mixer_kernels.cu):
// qkv [channels][n_embd] -> conv1d+SiLU -> q/k L2 norm (q scaled 1/sqrt(S)) -> softplus/sigmoid gates ->
// [S][h_v][S] recurrence -> closing RMSNorm * norm_w * sigmoid(z) -> out projection.
void gdn_host_ref(int n_embd, int h_v, int S, int rows, const Vf& x, const Vf& qkvW, const Vf& zW, const Vf& aW,
                  const Vf& bW, const Vf& convW, const Vf& outW, const Vf* dt_bias, const Vf* a_log,
                  const Vf* norm_w, const Vf& state0, Vf& out, Vf& state_final) {
    const int channels = static_cast<int>(convW.size()) / 4;
    const int h_k = (channels / S - h_v) / 2;
    const int value_dim = h_v * S;
    Vf qkv = matmul_ref(qkvW, channels, n_embd, x, rows);
    Vf z = matmul_ref(zW, value_dim, n_embd, x, rows);
    Vf a = matmul_ref(aW, h_v, n_embd, x, rows);
    Vf b = matmul_ref(bW, h_v, n_embd, x, rows);
    std::vector<double> conv_state(static_cast<size_t>(3) * channels);
    for (size_t i = 0; i < conv_state.size(); ++i) conv_state[i] = state0[i];
    std::vector<double> rec(static_cast<size_t>(S) * h_v * S);
    for (size_t i = 0; i < rec.size(); ++i) rec[i] = state0[conv_state.size() + i];

    // 1) causal conv1d + SiLU, updating conv history.
    Vf xbc(static_cast<size_t>(rows) * channels);
    for (int c = 0; c < channels; ++c) {
        double h0 = conv_state[0 * channels + c], h1 = conv_state[1 * channels + c], h2 = conv_state[2 * channels + c];
        for (int t = 0; t < rows; ++t) {
            const double in = qkv[static_cast<size_t>(t) * channels + c];
            const double sum = h0 * convW[c * 4 + 0] + h1 * convW[c * 4 + 1] + h2 * convW[c * 4 + 2] +
                               in * convW[c * 4 + 3];
            h0 = h1;
            h1 = h2;
            h2 = in;
            xbc[static_cast<size_t>(t) * channels + c] = static_cast<float>(silu_d(sum));
        }
        conv_state[0 * channels + c] = h0;
        conv_state[1 * channels + c] = h1;
        conv_state[2 * channels + c] = h2;
    }
    // 2) q/k L2 normalization (q heads additionally scaled by 1/sqrt(S)).
    for (int t = 0; t < rows; ++t) {
        for (int h = 0; h < 2 * h_k; ++h) {
            const int base = t * channels + h * S;
            double ss = 0.0;
            for (int i = 0; i < S; ++i) ss += double(xbc[base + i]) * xbc[base + i];
            const double inv = 1.0 / std::sqrt(ss + 1e-6) * (h < h_k ? 1.0 / std::sqrt(S) : 1.0);
            for (int i = 0; i < S; ++i) xbc[base + i] = static_cast<float>(xbc[base + i] * inv);
        }
    }
    // 3) gates (softplus(a@x + dt_bias) * exp(a_log), sigmoid(b@x)).
    std::vector<double> gate(static_cast<size_t>(rows) * h_v), beta(static_cast<size_t>(rows) * h_v);
    for (int t = 0; t < rows; ++t) {
        for (int h = 0; h < h_v; ++h) {
            const double al = double(a[static_cast<size_t>(t) * h_v + h]) + (dt_bias ? (*dt_bias)[h] : 0.0);
            const double sa = a_log ? std::exp(double((*a_log)[h])) : 1.0;
            gate[static_cast<size_t>(t) * h_v + h] = softplus_host(al) * sa;
            beta[static_cast<size_t>(t) * h_v + h] = sigmoid_host(b[static_cast<size_t>(t) * h_v + h]);
        }
    }
    // 4) recurrence [S][h_v][S] (i, h, j) j fastest; q head h_v pairs with key head h % h_k.
    Vf o(static_cast<size_t>(rows) * value_dim, 0.0f);
    for (int t = 0; t < rows; ++t) {
        for (int h = 0; h < h_v; ++h) {
            const int kh = h % h_k;
            const double decay = std::exp(gate[static_cast<size_t>(t) * h_v + h]);
            const float* rowp = xbc.data() + static_cast<size_t>(t) * channels;
            const float* q = rowp + kh * S;
            const float* k = rowp + h_k * S + kh * S;
            const float* v = rowp + 2 * h_k * S + h * S;
            for (int j = 0; j < S; ++j) {
                double sk = 0.0;
                for (int i = 0; i < S; ++i) {
                    const size_t idx = (static_cast<size_t>(i) * h_v + h) * S + j;
                    rec[idx] *= decay;
                    sk += rec[idx] * k[i];
                }
                const double dv = (double(v[j]) - sk) * beta[static_cast<size_t>(t) * h_v + h];
                double osum = 0.0;
                for (int i = 0; i < S; ++i) {
                    const size_t idx = (static_cast<size_t>(i) * h_v + h) * S + j;
                    rec[idx] += double(k[i]) * dv;
                    osum += rec[idx] * q[i];
                }
                o[static_cast<size_t>(t) * value_dim + h * S + j] = static_cast<float>(osum);
            }
        }
    }
    // 5) closing RMSNorm * norm_w * sigmoid(z).
    for (int t = 0; t < rows; ++t) {
        for (int h = 0; h < h_v; ++h) {
            const int base = t * value_dim + h * S;
            double ss = 0.0;
            for (int j = 0; j < S; ++j) ss += double(o[base + j]) * o[base + j];
            const double inv = 1.0 / std::sqrt(ss / S + 1e-6);
            for (int j = 0; j < S; ++j) {
                double v = double(o[base + j]) * inv;
                if (norm_w) v *= (*norm_w)[j];
                v *= sigmoid_host(z[base + j]);
                o[base + j] = static_cast<float>(v);
            }
        }
    }
    // 6) out projection.
    out = matmul_ref(outW, n_embd, value_dim, o, rows);
    state_final.resize(state0.size());
    for (size_t i = 0; i < conv_state.size(); ++i) state_final[i] = static_cast<float>(conv_state[i]);
    for (size_t i = 0; i < rec.size(); ++i) state_final[conv_state.size() + i] = static_cast<float>(rec[i]);
}

}  // namespace

void test_gdn(Device& dev, cudaStream_t stream, DevBuf& scratch) {
    const int n_embd = 4, h_v = 2, S = 2, h_k = 2, conv_width = 4, rows = 3;
    const int channels = (2 * h_k + h_v) * S;  // 12
    const int value_dim = h_v * S;              // 4
    Vf qkvW = pattern(static_cast<size_t>(channels) * n_embd, 131, 0.0625f);
    Vf zW = pattern(static_cast<size_t>(value_dim) * n_embd, 132, 0.0625f);
    Vf aW = pattern(static_cast<size_t>(h_v) * n_embd, 133, 0.0625f);
    Vf bW = pattern(static_cast<size_t>(h_v) * n_embd, 134, 0.0625f);
    Vf convW = pattern(static_cast<size_t>(channels) * conv_width, 135, 0.125f);
    Vf outW = pattern(static_cast<size_t>(n_embd) * value_dim, 136, 0.125f);
    Vf dt_bias = {0.25f, -0.125f};
    Vf a_log = {-0.5f, 0.25f};
    Vf norm_w = {1.25f, 0.75f};
    Vf x = pattern(static_cast<size_t>(rows) * n_embd, 137, 0.25f);
    const size_t state_floats = static_cast<size_t>(3) * channels + static_cast<size_t>(S) * h_v * S;
    Vf state0 = pattern(state_floats, 138, 0.0625f);
    WeightPlan pq, pz, pa, pb, pc, po;
    resolve_f32(dev, qkvW, channels, n_embd, pq, "gdn qkv F32");
    resolve_f32(dev, zW, value_dim, n_embd, pz, "gdn z F32");
    resolve_f32(dev, aW, h_v, n_embd, pa, "gdn a F32");
    resolve_f32(dev, bW, h_v, n_embd, pb, "gdn b F32");
    resolve_f32(dev, convW, channels, conv_width, pc, "gdn conv F32");
    resolve_f32(dev, outW, n_embd, value_dim, po, "gdn out F32");
    DevBuf ddt, dal, dnorm, dstate, dx, dout;
    upload_vec(ddt, dt_bias);
    upload_vec(dal, a_log);
    upload_vec(dnorm, norm_w);
    upload_vec(dstate, state0);
    upload_vec(dx, x);
    dout.alloc(x.size() * sizeof(float));
    MixerPlan p;
    p.shape.kind = MixerKind::Gdn;
    p.shape.n_embd = n_embd;
    p.shape.n_head = h_v;
    p.shape.head_dim = S;
    p.shape.conv_width = conv_width;
    p.shape.inner_size = channels;
    p.shape.gated = true;
    p.qkv = pq;
    p.z = pz;
    p.a = pa;
    p.b = pb;
    p.conv = pc;
    p.out = po;
    p.dt_bias = static_cast<const float*>(ddt.p);
    p.a_log = static_cast<const float*>(dal.p);
    p.norm_w = static_cast<const float*>(dnorm.p);
    p.state = dstate.p;
    p.state_bytes = static_cast<int64_t>(state_floats * sizeof(float));
    p.ops = &dev.ops().mixer;
    StagePlan sp;
    sp.mixer = &p;
    if (prepare_plan(dev, sp, false, "gdn mixer")) {
        expect(p.backend_tag == static_cast<uint32_t>(channels), "gdn prepare sets channels tag");
        MixerArgs a;
        a.x = static_cast<const float*>(dx.p);
        a.out = static_cast<float*>(dout.p);
        a.rows = rows;
        a.scratch = as_scratch(scratch);
        a.stream = as_stream(stream);
        Result r = dev.ops().mixer.chunk(dev, p, a);
        expect(r.ok(), "gdn chunk launch: " + r.message);
        cu(cudaStreamSynchronize(stream), "gdn chunk sync");
        Vf got_out(x.size()), got_state(state_floats);
        download_vec(dout, got_out);
        download_vec(dstate, got_state);
        Vf ref_out, ref_state;
        gdn_host_ref(n_embd, h_v, S, rows, x, qkvW, zW, aW, bW, convW, outW, &dt_bias, &a_log, &norm_w, state0,
                     ref_out, ref_state);
        compare_f32("gdn generic mixer out vs host scalar ref", got_out, ref_out, 2e-4);
        compare_f32("gdn generic mixer state final vs host scalar ref", got_state, ref_state, 2e-4);
    }
    release_plan(dev, pq);
    release_plan(dev, pz);
    release_plan(dev, pa);
    release_plan(dev, pb);
    release_plan(dev, pc);
    release_plan(dev, po);
}
