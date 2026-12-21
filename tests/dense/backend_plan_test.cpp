// tests/dense/backend_plan_test.cpp - host-only tests for the dense stack's backend stage-op plan adapter (T5).
//
// Covers: compatibility/fallback reasons, format resolution through the T4 Ampere codec (Q8_0/F8 row scales/refusals),
// plan construction holding the selected device's OpTable pointers, prepare_stage_plan validation/capture policy,
// extension lookup (gdn_step/gdn_chunk) vs generic mixer mismatch refusal, mixed-device plan_multi_device, CPU expert
// bridge dispatch through OpTable::cpu, sampler parameter fallback rules and the environment mode parser.
// No GPU execution: devices use DeviceCaps::device_index = -1 (host-safe); run via tests/dense/run_host_tests.sh.
#include "dense/backend_plan.hpp"

#include "basalt/backend/cuda/arch.hpp"
#include "basalt/backend/device.hpp"
#include "basalt/backend/plan.hpp"
#include "basalt/models/qwen35/backend_ext.hpp"
#include "backend/fake_backend.hpp"
#include "backend/arch/ampere/ext_ampere.hpp"
#include "backend/arch/turing/ext_turing.hpp"
#if defined(BASALT_INFERRUM_PROFILE_LEGACY)
#include "backend/arch/pascal/ext_pascal.hpp"
#include "backend/arch/volta/ext_volta.hpp"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace basalt::backend::arch::ampere {
const Backend& make_backend();
}
namespace basalt::backend::arch::turing {
const Backend& make_backend();
}
#if defined(BASALT_INFERRUM_PROFILE_LEGACY)
namespace basalt::backend::arch::pascal {
const Backend& make_backend();
}
namespace basalt::backend::arch::volta {
const Backend& make_backend();
}
#endif

using namespace basalt;
using namespace basalt::backend;
using namespace basalt::dense;
using namespace basalt::dense::backend_detail;
namespace amp = basalt::backend::arch::ampere;

int run_qwen35_host_parity_tests();

namespace {

int fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++fails;
    }
}

bool contains(const std::string& s, const char* needle) { return s.find(needle) != std::string::npos; }

uintptr_t g_dummy_next = 0x10000;
template <class T>
T* dummy_ptr() {
    g_dummy_next += 0x100;
    return reinterpret_cast<T*>(g_dummy_next);
}

DeviceCaps caps86() {
    DeviceCaps c = cuda::cuda_caps_for(cuda::CudaArch::Sm86);
    c.device_index = -1;
    return c;
}

Linear q8_linear(int64_t rows, int64_t cols) {
    Linear l;
    l.type = 8;  // Q8_0
    l.w = dummy_ptr<void>();
    l.rows = rows;
    l.cols = cols;
    return l;
}

// Synthetic qwen35 geometry: n_embd 32, n_ff 64, n_vocab 64, 3 layers (GDN, attention, GDN), head_dim 256,
// GDN state 16 / 1 key head / 2 value heads.
Geometry make_geometry() {
    Geometry g;
    g.n_layers = 3;
    g.n_embd = 32;
    g.n_ff = 64;
    g.n_vocab = 64;
    g.n_head = 1;
    g.n_kv = 1;
    g.head_dim = 256;
    g.eps = 1e-6f;
    g.kinds = {Mixer::Gdn, Mixer::Attention, Mixer::Gdn};
    g.context_length = 1024;
    g.rope.rot = 64;
    g.rope.theta = 1e7f;
    g.rope.scaling.type = kernels::RopeScalingType::None;
    g.rope.scaling.freq_base = 1e7;
    g.gdn_state = 16;
    g.gdn_k_heads = 1;
    g.gdn_v_heads = 2;
    g.gdn_conv = 4;
    g.gdn_gate = kernels::GdnGate::Silu;
    return g;
}

Layer make_ffn_dense(Layer L, const Geometry& g) {
    L.gate = q8_linear(g.n_ff, g.n_embd);
    L.up = q8_linear(g.n_ff, g.n_embd);
    L.down = q8_linear(g.n_embd, g.n_ff);
    return L;
}

Layer make_gdn_layer(const Geometry& g) {
    Layer L;
    L.kind = Mixer::Gdn;
    L.attn_norm = dummy_ptr<float>();
    L.ffn_norm = dummy_ptr<float>();
    L.qkv = q8_linear(g.conv_channels(), g.n_embd);
    L.z = q8_linear(g.value_width(), g.n_embd);
    L.out = q8_linear(g.n_embd, g.value_width());
    L.w_ab = dummy_ptr<uint16_t>();
    L.dt = dummy_ptr<float>();
    L.ssm_a = dummy_ptr<float>();
    L.conv = dummy_ptr<float>();
    L.gamma = dummy_ptr<float>();
    return make_ffn_dense(L, g);
}

Layer make_attn_layer(const Geometry& g) {
    Layer L;
    L.kind = Mixer::Attention;
    L.attn_norm = dummy_ptr<float>();
    L.ffn_norm = dummy_ptr<float>();
    const int AQ = g.n_head * g.head_dim;
    const int KV = g.n_kv * g.head_dim;
    L.q = q8_linear(2 * AQ, g.n_embd);
    L.k = q8_linear(KV, g.n_embd);
    L.v = q8_linear(KV, g.n_embd);
    L.o = q8_linear(g.n_embd, AQ);
    L.q_norm = dummy_ptr<float>();
    L.k_norm = dummy_ptr<float>();
    return make_ffn_dense(L, g);
}

Weights make_weights(const Geometry& g) {
    Weights w;
    w.layers.push_back(make_gdn_layer(g));
    w.layers.push_back(make_attn_layer(g));
    w.layers.push_back(make_gdn_layer(g));
    w.embd = dummy_ptr<uint16_t>();
    w.out_norm = dummy_ptr<float>();
    w.head = q8_linear(g.n_vocab, g.n_embd);
    return w;
}

Options make_options() {
    Options o;
    o.arch = "qwen35";
    o.max_context = 1024;
    o.sessions = 1;
    o.backend_allow_generic_mixer = true;
    return o;
}

Result test_ext_gdn_step(Device&, const MixerPlan&, const MixerArgs&, const dense::backend_ext::GdnArgs&) {
    return not_implemented("test extension stub");
}
Result test_ext_gdn_chunk(Device&, const MixerPlan&, const MixerArgs&, const dense::backend_ext::GdnArgs&) {
    return not_implemented("test extension stub");
}
dense::backend_ext::Ops g_ext_ops{};
const void* test_ext_hook(const char* arch, uint32_t version) {
    if (arch != nullptr && std::strcmp(arch, "qwen35") == 0 && version == dense::backend_ext::kVersion)
        return &g_ext_ops;
    return nullptr;
}

void test_env_and_sampler_rules() {
    check(backend_mode_from_env(nullptr) == BackendMode::Auto, "env null -> auto");
    check(backend_mode_from_env("") == BackendMode::Auto, "env empty -> auto");
    check(backend_mode_from_env("auto") == BackendMode::Auto, "env auto -> auto");
    check(backend_mode_from_env("off") == BackendMode::Off && backend_mode_from_env("0") == BackendMode::Off &&
              backend_mode_from_env("false") == BackendMode::Off,
          "env off spellings");
    check(backend_mode_from_env("force") == BackendMode::Force && backend_mode_from_env("1") == BackendMode::Force &&
              backend_mode_from_env("on") == BackendMode::Force,
          "env force spellings");

    kernels::SamplerParams sp;
    std::string why;
    check(sample_params_supported(sp, &why), "default sampler params supported");
    sp.xtc_prob = 0.1f;
    check(!sample_params_supported(sp, &why) && contains(why, "xtc"), "xtc unsupported with reason");
    sp = kernels::SamplerParams{};
    sp.think_temperature = 0.7f;
    check(!sample_params_supported(sp, &why), "thinking temperature unsupported");
    sp = kernels::SamplerParams{};
    sp.penalty_freq = 0.2f;
    check(!sample_params_supported(sp, &why), "frequency penalty unsupported");
    sp = kernels::SamplerParams{};
    sp.penalty_repeat = 1.1f;
    sp.penalty_last_n = 32;
    check(sample_params_supported(sp, &why), "repetition penalty supported");
    sp = kernels::SamplerParams{};
    int32_t offs[2] = {0, 1};
    sp.row_offsets = offs;
    check(!sample_params_supported(sp, &why), "row_offsets unsupported");
    sp = kernels::SamplerParams{};
    sp.draw_drafts = true;
    check(!sample_params_supported(sp, &why), "draft sampling unsupported");
}

void test_ampere_plan_generic_mixer() {
    const Geometry g = make_geometry();
    const Weights w = make_weights(g);
    Options o = make_options();
    std::unique_ptr<Device> dev;
    check(create_device(amp::make_backend(), caps86(), dev).ok() && dev != nullptr, "ampere host device created");
    if (!dev) return;
    o.backend_devices = {dev.get()};

    // Without the extension and without force/allow_generic_mixer, GDN mismatch must refuse cleanly.
    Options strict = o;
    strict.backend_allow_generic_mixer = false;
    ModelPlans refused;
    std::string why;
    Result rr = build_model_plans(g, w, strict, *dev, refused, &why);
    check(!rr.ok() && rr.status == Status::Refused, "GDN mismatch refused without extension/force");
    check(contains(why, "gdn_step") && contains(why, "ssm_a"), "GDN refusal names needed extension/semantics");

    // With allow_generic_mixer (force mode) plans build through T4's codec/prepare and keep the device's ops pointers.
    ModelPlans plans;
    Result r = build_model_plans(g, w, o, *dev, plans, &why);
    check(r.ok(), "ampere model plans built with generic mixer");
    if (!r.ok()) {
        std::printf("  reason: %s\n", why.c_str());
        return;
    }
    check(plans.layers.size() == static_cast<size_t>(g.n_layers), "one plan entry per layer");
    check(plans.gdn_needs_extension && plans.ext == nullptr, "no extension reported");
    check(plans.warnings.size() >= 1 && contains(plans.warnings[0], "MixerOps"), "GDN mismatch warning recorded");

    // Layer 0 GDN mixer plan.
    const LayerPlans& l0 = plans.layers[0];
    check(l0.has_mixer && !l0.has_attention && l0.has_ffn, "layer0 mixer+ffn plans");
    check(l0.mixer.ops == &dev->ops().mixer, "mixer plan holds selected device mixer ops");
    check(l0.mixer.shape.kind == MixerKind::Gdn && l0.mixer.shape.inner_size == g.conv_channels(),
          "mixer shape inner_size");
    check(l0.mixer.qkv.data != nullptr && l0.mixer.qkv.rows == g.conv_channels() && l0.mixer.qkv.cols == g.n_embd,
          "mixer qkv weight resolved");
    check((l0.mixer.qkv.backend_tag & kWeightFlagDeviceResident) != 0, "device-resident weight tag set by codec");
    check(l0.mixer.a.rows == g.gdn_v_heads && l0.mixer.a.cols == g.n_embd && l0.mixer.a.device_fmt == QuantFormat::BF16,
          "mixer alpha BF16 rows resolved");
    check((l0.mixer.flags & dense::backend_ext::kMixerFlagGdnGateSilu) != 0 &&
              (l0.mixer.flags & dense::backend_ext::kMixerFlagGdnScaleDirect) != 0,
          "mixer flags record qwen35 GDN conventions");
    check(l0.mixer.state_bytes == (3u * g.conv_channels() + g.gdn_state * g.gdn_v_heads * g.gdn_state) * 4,
          "mixer state_bytes prepared (T4 generic layout)");
    check(l0.attn_norm != nullptr && l0.ffn_norm != nullptr, "pre-norm weights recorded for glue");
    check(l0.has_ffn && l0.ffn.ops == &dev->ops().ffn && l0.ffn.norm_w == nullptr && l0.ffn.add_residual,
          "ffn plan holds ops, pre-norm outside, residual enabled");
    check(l0.ffn.gate.rows == g.n_ff && l0.ffn.gate.cols == g.n_embd &&
              l0.ffn.down.rows == g.n_embd && l0.ffn.down.cols == g.n_ff,
          "ffn weight shapes");

    // Layer 1 attention plan.
    const LayerPlans& l1 = plans.layers[1];
    check(l1.has_attention && l1.attention.ops == &dev->ops().attention, "attention plan holds device ops");
    check(l1.attention.shape.gated_output && l1.attention.shape.n_head == g.n_head &&
              l1.attention.shape.head_dim == g.head_dim,
          "attention shape gated");
    check(l1.attention.q.rows == 2 * g.n_head * g.head_dim && l1.attention.o.cols == g.n_head * g.head_dim,
          "attention q/o projection shapes");
    check(l1.attention.q_norm != nullptr && l1.attention.k_norm != nullptr, "attention q/k norm pointers");
    check(l1.attention.shape.rope.rot_dim == g.rope.rot && l1.attention.shape.rope.theta == g.rope.theta,
          "rope desc mapped");
    check(std::fabs(l1.attention.shape.scale - 1.0f / 16.0f) < 1e-6f, "attention scale 1/16");

    // Head and sample.
    check(plans.has_head && plans.head.ops == &dev->ops().head, "head plan holds device head ops");
    check(plans.head.weight.rows == g.n_vocab && plans.head.weight.cols == g.n_embd &&
              plans.head.norm_w == w.out_norm,
          "head weight/norm");
    check(plans.has_sample && plans.sample.ops == &dev->ops().sample && plans.sample.n_vocab == g.n_vocab,
          "sample plan holds device sample ops");
    check(plans.multi_device_homogeneous && contains(plans.device_summary, "cuda-ampere"),
          "single-card multi-device plan summary");
}

void test_ampere_extension_path() {
    const Geometry g = make_geometry();
    const Weights w = make_weights(g);
    Options o = make_options();
    o.backend_allow_generic_mixer = false;

    static OpTable ext_table;
    static Backend ext_backend;
    g_ext_ops.gdn_step = &test_ext_gdn_step;
    g_ext_ops.gdn_chunk = &test_ext_gdn_chunk;
    const Backend& amp = amp::make_backend();
    ext_table = *amp.ops;
    ext_table.extension = &test_ext_hook;
    ext_backend = amp;
    ext_backend.name = "cuda-ampere-ext-test";
    ext_backend.ops = &ext_table;

    std::unique_ptr<Device> dev;
    check(create_device(ext_backend, caps86(), dev).ok() && dev != nullptr, "extension host device created");
    if (!dev) return;
    o.backend_devices = {dev.get()};
    ModelPlans plans;
    std::string why;
    Result r = build_model_plans(g, w, o, *dev, plans, &why);
    check(r.ok(), "extension plans built without generic mixer permission");
    if (!r.ok()) {
        std::printf("  reason: %s\n", why.c_str());
        return;
    }
    check(plans.ext == &g_ext_ops && plans.ext_gdn && !plans.gdn_needs_extension, "extension GDN ops registered");
    check(plans.warnings.empty(), "no GDN mismatch warning when extension provides gdn ops");
    check(plans.layers[0].mixer.ops == &dev->ops().mixer, "mixer ops still from selected card");
}

void test_f8_and_refusals() {
    const Geometry g = make_geometry();
    Weights w = make_weights(g);
    Options o = make_options();
    std::unique_ptr<Device> dev;
    check(create_device(amp::make_backend(), caps86(), dev).ok() && dev != nullptr, "device for format tests");
    if (!dev) return;
    o.backend_devices = {dev.get()};

    // F8 head with per-row device FP32 scales resolves (T4 Decode support + row scale contract).
    {
        Weights wf = w;
        wf.head.type = 44;  // F8_E4M3
        wf.head.row_scales = dummy_ptr<float>();
        ModelPlans plans;
        std::string why;
        Result r = build_model_plans(g, wf, o, *dev, plans, &why);
        check(r.ok(), "F8 head with row scales builds");
        if (r.ok()) {
            check(plans.head.weight.device_fmt == QuantFormat::F8_E4M3 && plans.head.weight.scales != nullptr,
                  "F8 head row scales passed through codec");
        } else {
            std::printf("  reason: %s\n", why.c_str());
        }
    }
    // F8 head with a single global tensor scale is refused by the adapter (T4 codec would ignore it).
    {
        Weights wf = w;
        wf.head.type = 44;
        wf.head.scale = dummy_ptr<float>();
        wf.head.row_scales = nullptr;
        ModelPlans plans;
        std::string why;
        Result r = build_model_plans(g, wf, o, *dev, plans, &why);
        check(!r.ok() && r.status == Status::Refused && contains(why, "global tensor scale"),
              "F8 global scale refused explicitly");
    }
    // NVFP4_PLANES dense weight: T4 codec reports None -> resolve refuses.
    {
        Weights wf = w;
        wf.layers[0].qkv.type = 45;  // NVFP4_PLANES
        ModelPlans plans;
        std::string why;
        Result r = build_model_plans(g, wf, o, *dev, plans, &why);
        check(!r.ok() && contains(why, "NVFP4_PLANES"), "NVFP4_PLANES weight refused naming format");
    }
    // Q8P (decode-plane window copy) refused.
    {
        Weights wf = w;
        wf.head.type = 108;
        ModelPlans plans;
        std::string why;
        Result r = build_model_plans(g, wf, o, *dev, plans, &why);
        check(!r.ok(), "Q8P head weight refused");
    }
    // Compatibility refusals.
    {
        Geometry bad = g;
        bad.moe_experts = 8;
        bad.moe_used = 2;
        bad.moe_ff = 16;
        Compatibility c = check_backend_compatibility(bad, o);
        check(!c.ok && contains(c.reasons.front(), "routed-expert"), "moe geometry refused with reason");
        ModelPlans plans;
        Result r = build_model_plans(bad, w, o, *dev, plans);
        check(!r.ok() && contains(r.message, "routed-expert"), "moe builder refusal reason");
    }
    {
        Options od = o;
        od.drafter = Drafter::Mtp;
        od.draft = true;
        Compatibility c = check_backend_compatibility(g, od);
        check(!c.ok && contains(c.reasons.front(), "drafting"), "drafting refused");
    }
    {
        Options okv = o;
        okv.kv_int8 = true;
        Compatibility c = check_backend_compatibility(g, okv);
        check(!c.ok && contains(c.reasons.front(), "quantized KV"), "quantized KV refused");
    }
    {
        Options orr = o;
        orr.kv_resident = 512;
        orr.max_context = 1024;
        Compatibility c = check_backend_compatibility(g, orr);
        check(!c.ok && contains(c.reasons.front(), "streaming"), "kv_resident far streaming refused");
        orr.kv_resident = 1024;  // equal to context: full resident, no far copy
        Compatibility c2 = check_backend_compatibility(g, orr);
        check(c2.ok, "kv_resident == context allowed (all cells resident)");
    }
    {
        Geometry ge = g;
        ge.eps = 1e-5f;
        Compatibility c = check_backend_compatibility(ge, o);
        check(!c.ok && contains(c.reasons.front(), "epsilon"), "attention eps mismatch refused");
    }
    {
        Options oo = o;
        oo.layer_begin = 2;
        oo.layer_end = 3;
        Compatibility c = check_backend_compatibility(g, oo);
        check(!c.ok && contains(c.reasons.front(), "layer-split"), "layer split card refused");
    }
    {
        Geometry gv = g;
        gv.n_vocab = 16;  // < n_embd
        Compatibility c = check_backend_compatibility(gv, o);
        check(!c.ok && contains(c.reasons.front(), "n_vocab"), "n_vocab < n_embd refused");
    }
}

void test_prepare_capture_policy() {
    const Geometry g = make_geometry();
    const Weights w = make_weights(g);
    Options o = make_options();
    std::unique_ptr<Device> dev;
    check(create_device(amp::make_backend(), caps86(), dev).ok() && dev != nullptr, "device for capture policy test");
    if (!dev) return;
    o.backend_devices = {dev.get()};

    static OpTable bad_table;
    static Backend bad_backend;
    const Backend& amp = amp::make_backend();
    bad_table = *amp.ops;
    bad_table.ffn.info.capturable = false;
    bad_backend = amp;
    bad_backend.name = "cuda-ampere-nocap-test";
    bad_backend.ops = &bad_table;
    std::unique_ptr<Device> bad_dev;
    check(create_device(bad_backend, caps86(), bad_dev).ok() && bad_dev != nullptr, "non-capturable test device");
    if (!bad_dev) return;
    ModelPlans plans;
    std::string why;
    Result r = build_model_plans(g, w, o, *bad_dev, plans, &why);
    check(!r.ok() && contains(why, "capturable"), "capture policy rejects non-capturable ffn stage");
}

void test_mixed_device_and_fake_backend() {
    const Geometry g = make_geometry();
    const Weights w = make_weights(g);
    Options o = make_options();
    o.backend_devices.clear();

    backend::test::FakeBackend fb86, fb75;
    backend::test::init_fake_backend(fb86, "cuda-ampere", 8, 6);
    backend::test::init_fake_backend(fb75, "cuda-turing", 7, 5);
    backend::test::reset_fake_counters();
    std::unique_ptr<Device> dev86, dev75;
    check(create_device(fb86.backend, backend::test::fake_caps("RTX 3070", 8, 6), dev86).ok() && dev86,
          "fake sm86 device");
    check(create_device(fb75.backend, backend::test::fake_caps("RTX 2070 SUPER", 7, 5), dev75).ok() && dev75,
          "fake sm75 device");
    if (!dev86 || !dev75) return;
    o.backend_devices = {dev86.get(), dev75.get()};
    ModelPlans plans;
    std::string why;
    Result r = build_model_plans(g, w, o, *dev86, plans, &why);
    check(r.ok(), "mixed sm86+sm75 fake devices plan");
    if (!r.ok()) {
        std::printf("  reason: %s\n", why.c_str());
        return;
    }
    check(!plans.multi_device_homogeneous, "mixed-arch plan reports homogeneous=false");
    check(contains(plans.device_summary, "RTX 3070") && contains(plans.device_summary, "RTX 2070 SUPER"),
          "multi-device summary names both cards");
    check(plans.layers[1].attention.ops == &dev86->ops().attention, "plans hold selected card's ops pointer");
    check(backend::test::fake_counters.prepare >= 4, "prepare hook called for layers/head/sample");
    check(backend::test::fake_counters.open == 2, "open hook called per card device");

    // A mixed card missing a required stage refuses with the failing stage/card message.
    backend::test::FakeBackend fb_missing;
    backend::test::init_fake_backend(fb_missing, "cuda-turing", 7, 5);
    fb_missing.ops.mixer.info.available = false;
    std::unique_ptr<Device> dev_missing;
    check(create_device(fb_missing.backend, backend::test::fake_caps("RTX 2070S", 7, 5), dev_missing).ok() &&
              dev_missing != nullptr,
          "fake missing-mixer device");
    if (dev_missing) {
        Options om = o;
        om.backend_devices = {dev86.get(), dev_missing.get()};
        ModelPlans weak;
        std::string wm;
        Result rm = build_model_plans(g, w, om, *dev86, weak, &wm);
        check(!rm.ok() && contains(wm, "mixer"), "missing mixer stage on a card refuses naming stage");
    }

    // CPU expert bridge through OpTable::cpu (fake counters).
    backend::test::reset_fake_counters();
    uint32_t host_gu[8] = {};
    uint32_t host_dn[8] = {};
    backend::CpuExpertPlan cp;
    Geometry gm = g;
    gm.moe_experts = 4;
    gm.moe_used = 2;
    gm.moe_ff = 8;
    Result cr = make_cpu_expert_plan(g, host_gu, host_dn, QuantFormat::F32, QuantFormat::F32, 16, 16, cp);
    check(!cr.ok(), "CPU expert plan refuses non-MoE geometry");
    cr = make_cpu_expert_plan(gm, host_gu, host_dn, QuantFormat::F32, QuantFormat::F32, 16, 16, cp);
    check(cr.ok() && cp.n_embd == g.n_embd && cp.n_expert == 4 && cp.n_ff == 8, "CPU expert plan for MoE geometry");
    float xbuf[32] = {}, outbuf[32] = {};
    int32_t ids[2] = {0, 1};
    float wts[2] = {0.5f, 0.5f};
    Result rr = run_cpu_experts(*dev86, cp, xbuf, outbuf, 1, ids, wts, 2, /*prompt=*/false, 1, Stream{});
    check(rr.ok() && backend::test::fake_counters.cpu_decode == 1 &&
              backend::test::fake_counters.last_cpu_decode_called,
          "CPU expert decode dispatched through OpTable::cpu");
    rr = run_cpu_experts(*dev86, cp, xbuf, outbuf, 1, ids, wts, 2, /*prompt=*/true, 1, Stream{});
    check(rr.ok() && backend::test::fake_counters.cpu_prompt == 1 &&
              backend::test::fake_counters.last_cpu_prompt_called,
          "CPU expert prompt dispatched through OpTable::cpu");
    {
        CpuExpertHook hook;
        hook.device = dev86.get();
        hook.plan = cp;
        hook.n_threads = 1;
        backend::ExpertTierHooks hooks = make_cpu_expert_hooks(hook);
        backend::ExpertLayerView layer{};
        Result hr = hooks.run_missed(hooks.user, layer, xbuf, outbuf, 1, ids, wts, 2, Stream{});
        check(hr.ok() && backend::test::fake_counters.cpu_decode == 2,
              "ExpertTierHooks::run_missed dispatches through CPU expert bridge");
    }
    check(!make_cpu_expert_plan(gm, nullptr, host_dn, QuantFormat::F32, QuantFormat::F32, 16, 16, cp).ok(),
          "CPU expert plan refuses null host blob");
}

void test_ampere_cpu_expert_real() {
    std::unique_ptr<Device> dev;
    check(create_device(amp::make_backend(), caps86(), dev).ok() && dev != nullptr, "ampere device for CPU expert");
    if (!dev) return;
    const float gu[4] = {1.0f, 0.0f, 0.0f, 1.0f};   // gate row [1,0], up row [0,1]
    const float dn[2] = {1.0f, 2.0f};                // down column [1,2]
    CpuExpertPlan plan;
    plan.n_embd = 2;
    plan.n_ff = 1;
    plan.n_expert = 1;
    plan.gate_up_fmt = QuantFormat::F32;
    plan.down_fmt = QuantFormat::F32;
    plan.gate_up_weights = gu;
    plan.down_weights = dn;
    plan.gate_up_expert_stride = sizeof(gu);
    plan.down_expert_stride = sizeof(dn);
    const float x[2] = {1.0f, 1.0f};
    float out[2] = {};
    const int32_t ids[1] = {0};
    const float wts[1] = {1.0f};
    Result r = run_cpu_experts(*dev, plan, x, out, 1, ids, wts, 1, /*prompt=*/false, 1, Stream{});
    check(r.ok(), "ampere CPU expert decode succeeds on host");
    const float silu1 = 1.0f / (1.0f + std::exp(-1.0f));
    check(std::fabs(out[0] - silu1) < 1e-5f && std::fabs(out[1] - 2.0f * silu1) < 1e-5f,
          "ampere CPU expert output matches SwiGLU reference");
}

void test_qwen35_extension_registration() {
    using namespace basalt::models::qwen35::backend_ext;
    const Result rr = register_extensions();
    check(rr.ok(), "register qwen35 dense extension in old-GPU backend registries");
    if (!rr.ok()) std::printf("  register reason: %s\n", rr.message.c_str());
    check(register_extensions().ok(), "repeated qwen35 extension registration is idempotent");
    const dense::backend_ext::Ops* ops = extension_ops();
    check(ops != nullptr && ops->gdn_step != nullptr && ops->gdn_chunk != nullptr &&
              ops->embed_rows != nullptr && ops->rms_norm != nullptr && ops->add_rows != nullptr,
          "qwen35 dense extension table callbacks populated");

    auto check_registry = [&](const Backend& b, cuda::CudaArch arch, const char* label) {
        DeviceCaps c = cuda::cuda_caps_for(arch);
        c.device_index = -1;
        std::unique_ptr<Device> dev;
        const Result cr = create_device(b, c, dev);
        check(cr.ok() && dev != nullptr, label);
        if (!dev) return;
        check(extension_for<dense::backend_ext::Ops>(*dev, "qwen35", dense::backend_ext::kVersion) == ops,
              "extension_for qwen35 v1 returns qwen35 table");
        check(extension_for<dense::backend_ext::Ops>(*dev, "qwen35moe", dense::backend_ext::kVersion) == ops,
              "extension_for qwen35moe v1 returns qwen35 table");
        check(extension_for<dense::backend_ext::Ops>(*dev, "qwen35", dense::backend_ext::kVersion + 1) == nullptr,
              "extension_for rejects wrong version");
        check(extension_for<dense::backend_ext::Ops>(*dev, "other", dense::backend_ext::kVersion) == nullptr,
              "extension_for rejects unknown arch");
        check(has_extension(*dev, "qwen35", dense::backend_ext::kVersion), "has_extension qwen35 v1");
    };
    check_registry(amp::make_backend(), cuda::CudaArch::Sm86, "ampere sm86 extension registry device");
    check_registry(backend::arch::turing::make_backend(), cuda::CudaArch::Sm75, "turing sm75 extension registry device");
#if defined(BASALT_INFERRUM_PROFILE_LEGACY)
    check_registry(backend::arch::pascal::make_backend(), cuda::CudaArch::Sm61, "pascal sm61 extension registry device");
    check_registry(backend::arch::volta::make_backend(), cuda::CudaArch::Sm70, "volta sm70 extension registry device");
#endif

    // Host-safe refusal paths: invalid/empty calls must return an Error before any kernel launch / CUDA call.
    std::unique_ptr<Device> dev;
    check(create_device(amp::make_backend(), caps86(), dev).ok() && dev != nullptr, "device for extension guard tests");
    if (dev) {
        MixerPlan plan;
        MixerArgs args;
        dense::backend_ext::GdnArgs gdn;
        check(!ops->gdn_step(*dev, plan, args, gdn).ok(), "extension gdn_step refuses empty plan before launch");
        check(!ops->embed_rows(*dev, nullptr, nullptr, 1, 8, nullptr, Stream{}).ok(),
              "extension embed_rows refuses null args before launch");
        check(!ops->rms_norm(*dev, nullptr, nullptr, nullptr, 1, 8, 1e-6f, Stream{}).ok(),
              "extension rms_norm refuses null args before launch");
        check(ops->add_rows(*dev, nullptr, nullptr, 0, Stream{}).ok(), "extension add_rows zero count is a no-op");

        // Host-safe Shape/format/scratch validation paths of gdn_step (returns before any kernel launch).
        static float host_f32[1024];
        plan = MixerPlan{};
        args = MixerArgs{};
        gdn = dense::backend_ext::GdnArgs{1e-6f};
        plan.shape.kind = MixerKind::Gdn;
        plan.shape.n_embd = 32;
        plan.shape.n_head = 2;
        plan.shape.head_dim = 16;
        plan.shape.conv_width = 4;
        plan.shape.state_size = 16;
        plan.shape.inner_size = 64;
        auto set_mat = [&](WeightPlan& m, int rows, int cols) {
            m.source_fmt = QuantFormat::F32;
            m.device_fmt = QuantFormat::F32;
            m.data = host_f32;
            m.rows = rows;
            m.cols = cols;
            m.row_bytes = static_cast<int64_t>(cols) * 4;
        };
        set_mat(plan.qkv, 64, 32);
        set_mat(plan.z, 32, 32);
        set_mat(plan.a, 2, 32);
        set_mat(plan.b, 2, 32);
        set_mat(plan.out, 32, 32);
        set_mat(plan.conv, 64, 4);
        plan.dt_bias = host_f32;
        plan.a_log = host_f32;
        plan.norm_w = host_f32;
        plan.state_bytes = static_cast<int64_t>((16 * 2 * 16 + 64 * 3) * 4);
        plan.flags = dense::backend_ext::kMixerFlagGdnGateSilu | dense::backend_ext::kMixerFlagGdnScaleDirect;
        args.x = host_f32;
        args.out = host_f32;
        args.rows = 1;
        args.state = host_f32;
        args.scratch = {host_f32, 0};
        Result vr = ops->gdn_step(*dev, plan, args, gdn);
        check(!vr.ok() && contains(vr.message, "scratch too small"),
              "extension gdn_step refuses too-small scratch before launch");
        plan.conv.device_fmt = QuantFormat::Q4_0;
        vr = ops->gdn_step(*dev, plan, args, gdn);
        check(!vr.ok() && contains(vr.message, "conv weight format must be F32/F16/BF16"),
              "extension gdn_step refuses unsupported conv format before launch");
        plan.conv.device_fmt = QuantFormat::F32;
        plan.qkv.rows = 63;
        vr = ops->gdn_step(*dev, plan, args, gdn);
        check(!vr.ok() && contains(vr.message, "qkv weight shape mismatch"),
              "extension gdn_step refuses mismatched weight shape before launch");
        plan.qkv.rows = 64;
        plan.state_bytes = 16;
        vr = ops->gdn_step(*dev, plan, args, gdn);
        check(!vr.ok() && contains(vr.message, "state_bytes too small"),
              "extension gdn_step refuses too-small state_bytes before launch");
    }

    // Auto planning must build on every enabled arch backend's device caps and prepare path, not only Ampere.
    auto check_plan_for = [&](const Backend& backend, cuda::CudaArch arch, const char* label) {
        const Geometry g = make_geometry();
        const Weights w = make_weights(g);
        Options o = make_options();
        o.backend_allow_generic_mixer = false;
        DeviceCaps c = cuda::cuda_caps_for(arch);
        c.device_index = -1;
        std::unique_ptr<Device> dev;
        check(create_device(backend, c, dev).ok() && dev != nullptr, label);
        if (!dev) return;
        o.backend_devices = {dev.get()};
        ModelPlans plans;
        std::string why;
        Result r = build_model_plans(g, w, o, *dev, plans, &why);
        check(r.ok(), "auto extension plan builds on each enabled arch backend");
        if (!r.ok()) {
            std::printf("  reason (%s): %s\n", label, why.c_str());
            return;
        }
        check(plans.ext == ops && plans.ext_gdn && !plans.gdn_needs_extension,
              "arch plan holds registered qwen35 extension GDN ops");
        bool mismatch = false;
        for (const std::string& warn : plans.warnings)
            if (contains(warn, "MixerOps") || contains(warn, "generic")) mismatch = true;
        check(!mismatch, "arch extension plan has no generic GDN mismatch warning");
    };
    check_plan_for(backend::arch::turing::make_backend(), cuda::CudaArch::Sm75, "turing plan device");
#if defined(BASALT_INFERRUM_PROFILE_LEGACY)
    check_plan_for(backend::arch::pascal::make_backend(), cuda::CudaArch::Sm61, "pascal plan device");
    check_plan_for(backend::arch::volta::make_backend(), cuda::CudaArch::Sm70, "volta plan device");
#endif
}

void test_qwen35_registry_clear_and_force_paths() {
    using namespace basalt::models::qwen35::backend_ext;
    const Geometry g = make_geometry();
    const Weights w = make_weights(g);
    std::unique_ptr<Device> dev;
    check(create_device(amp::make_backend(), caps86(), dev).ok() && dev != nullptr, "device for force/clear tests");
    if (!dev) return;

    // Force mode's generic-mixer permission must not displace a registered extension (extension preferred; no warning).
    {
        Options o = make_options();
        o.backend_allow_generic_mixer = true;
        o.backend_devices = {dev.get()};
        ModelPlans plans;
        std::string why;
        Result r = build_model_plans(g, w, o, *dev, plans, &why);
        check(r.ok() && plans.ext == extension_ops() && plans.ext_gdn && !plans.gdn_needs_extension,
              "force permission keeps registered qwen35 extension active");
        bool mismatch = false;
        for (const std::string& warn : plans.warnings)
            if (contains(warn, "MixerOps") || contains(warn, "generic")) mismatch = true;
        check(!mismatch, "force with extension records no generic mismatch warning");
    }

    // Clear all old-GPU extension registries: strict auto refuses GDN mismatch; force/generic permission builds with
    // the generic T4 mixer and records its warning.
    backend::arch::ampere::clear_extension_registry();
    backend::arch::turing::clear_extension_registry();
#if defined(BASALT_INFERRUM_PROFILE_LEGACY)
    backend::arch::pascal::clear_extension_registry();
    backend::arch::volta::clear_extension_registry();
#endif
    {
        Options strict = make_options();
        strict.backend_allow_generic_mixer = false;
        strict.backend_devices = {dev.get()};
        ModelPlans plans;
        std::string why;
        Result r = build_model_plans(g, w, strict, *dev, plans, &why);
        check(!r.ok() && r.status == Status::Refused && contains(why, "gdn_step"),
              "cleared registry strict auto refuses with extension reason");
    }
    {
        Options o = make_options();
        o.backend_allow_generic_mixer = true;
        o.backend_devices = {dev.get()};
        ModelPlans plans;
        std::string why;
        Result r = build_model_plans(g, w, o, *dev, plans, &why);
        check(r.ok() && plans.ext == nullptr && plans.gdn_needs_extension,
              "cleared registry force/generic path still builds generic mixer");
        if (r.ok()) {
            bool warned = false;
            for (const std::string& warn : plans.warnings)
                if (contains(warn, "generic T4 MixerOps")) warned = true;
            check(warned, "cleared registry generic path records mismatch warning");
        } else {
            std::printf("  reason: %s\n", why.c_str());
        }
    }
    // Re-register so any later tests see the extension again (idempotent after clear).
    check(register_extensions().ok(), "re-register qwen35 extension after clear");
    {
        Options strict = make_options();
        strict.backend_allow_generic_mixer = false;
        strict.backend_devices = {dev.get()};
        ModelPlans plans;
        std::string why;
        Result r = build_model_plans(g, w, strict, *dev, plans, &why);
        check(r.ok() && plans.ext == extension_ops() && plans.ext_gdn,
              "re-registered extension restores strict auto planning");
    }
}

void test_ampere_plan_auto_extension() {
    const Geometry g = make_geometry();
    const Weights w = make_weights(g);
    Options o = make_options();
    o.backend_allow_generic_mixer = false;   // default auto strictness: extension must carry GDN
    std::unique_ptr<Device> dev;
    check(create_device(amp::make_backend(), caps86(), dev).ok() && dev != nullptr, "ampere device for auto extension plan");
    if (!dev) return;
    o.backend_devices = {dev.get()};
    ModelPlans plans;
    std::string why;
    const Result r = build_model_plans(g, w, o, *dev, plans, &why);
    check(r.ok(), "auto plan succeeds with registered qwen35 dense extension");
    if (!r.ok()) {
        std::printf("  reason: %s\n", why.c_str());
        return;
    }
    check(plans.ext == basalt::models::qwen35::backend_ext::extension_ops(), "plan holds registered qwen35 extension table");
    check(plans.ext_gdn && !plans.gdn_needs_extension, "plan reports extension GDN ops active");
    bool mismatch_warning = false;
    for (const std::string& warn : plans.warnings)
        if (contains(warn, "MixerOps") || contains(warn, "generic")) mismatch_warning = true;
    check(!mismatch_warning, "no generic GDN mismatch warning when extension is active");
    const LayerPlans& l0 = plans.layers[0];
    check((l0.mixer.flags & dense::backend_ext::kMixerFlagGdnGateSilu) != 0 &&
              (l0.mixer.flags & dense::backend_ext::kMixerFlagGdnScaleDirect) != 0,
          "extension plan records qwen35 SiLU/direct-scale conventions");
    check(l0.mixer.state_bytes ==
              static_cast<int64_t>((static_cast<uint64_t>(g.gdn_state) * g.gdn_v_heads * g.gdn_state +
                                    static_cast<uint64_t>(g.conv_channels()) * 3) * 4),
          "upstream-layout GDN state size validated by prepare");
}

}  // namespace

int main() {
    test_env_and_sampler_rules();
    test_ampere_plan_generic_mixer();   // registry empty here: verifies auto fallback refusal before qwen35 registration
    test_qwen35_extension_registration();
    test_ampere_plan_auto_extension();
    test_qwen35_registry_clear_and_force_paths();
    fails += run_qwen35_host_parity_tests();
    test_ampere_extension_path();
    test_f8_and_refusals();
    test_prepare_capture_policy();
    test_mixed_device_and_fake_backend();
    test_ampere_cpu_expert_real();
    if (fails == 0) {
        std::printf("PASS: dense backend plan host tests\n");
        return 0;
    }
    std::printf("FAILED: %d dense backend plan host checks\n", fails);
    return 1;
}
