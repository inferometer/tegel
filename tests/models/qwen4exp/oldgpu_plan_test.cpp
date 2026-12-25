// tests/models/qwen4exp/oldgpu_plan_test.cpp - host tests for the Qwen4 old-GPU extension ABI, experts.layout parser,
// and capability/format/memory planner (no GPU, no CUDA calls).
//
// Covers:
//   * backend_ext ABI metadata: op names/masks, required_ops per geometry (MoE+PLE, no-PLE, dense), implemented_ops,
//     Phase 1+2 extension table registration (every op), extension_for lookup through a device OpTable::extension;
//   * experts.layout v5 parser: valid local-pack geometry (IQ4_XS gate_up / Q4_K down, 1,703,936 B blobs), malformed
//     header/lines/order/unknown-type/total-mismatch refusals;
//   * plan_oldgpu refusals naming exact missing extension ops (none registered, partial), missing generic T0 stages,
//     unsupported/Repack formats per role, unsupported KV formats, vision/drafter requests, dense-card fit
//     and host-RAM overrun;
//   * plan_oldgpu success with a complete fake extension: dense pack and MoE pack, single card and mixed sm86/sm75
//     cards, and the deterministic VRAM/host memory split math (real local UD-IQ4_XS byte sizes).
#include "basalt/models/qwen4exp/backend_ext.hpp"
#include "basalt/models/qwen4exp/oldgpu_plan.hpp"
#include "models/qwen4exp/oldgpu_history_rule.hpp"
#include "oldgpu/fit.hpp"

#include "basalt/backend/device.hpp"
#include "basalt/backend/ext.hpp"
#include "basalt/backend/ops.hpp"
#include "basalt/backend/plan.hpp"
#include "basalt/core/ram_load.hpp"
#include "backend/fake_backend.hpp"
#if defined(BASALT_TEGEL_OLDGPU)
#include "backend/arch/ampere/ext_ampere.hpp"
#include "backend/arch/turing/ext_turing.hpp"
#if defined(BASALT_TEGEL_PROFILE_LEGACY)
#include "backend/arch/pascal/ext_pascal.hpp"
#include "backend/arch/volta/ext_volta.hpp"
#endif
#endif

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::backend;
using namespace basalt::models::qwen4exp;
using namespace basalt::models::qwen4exp::backend_ext;
using namespace basalt::models::qwen4exp::oldgpu;

namespace {

int fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++fails;
    }
}

bool contains(const std::string& text, const std::string& needle) {
    return text.find(needle) != std::string::npos;
}

DeviceCaps caps(int major, int minor) {
    DeviceCaps c = test::fake_caps(major == 8 && minor == 6 ? "RTX 3070" : "RTX 2070 SUPER", major, minor);
    c.device_index = -1;  // host-only
    return c;
}

// ---- extension stubs ------------------------------------------------------------------------------------------

Result stub_linear(Device&, const LinearPlan&, const LinearArgs&) { return {}; }
Result stub_rms(Device&, const RmsNormArgs&) { return {}; }
Result stub_add(Device&, const AddRowsArgs&) { return {}; }
Result stub_hc_read(Device&, const HcPlan&, const HcReadArgs&) { return {}; }
Result stub_hc_write(Device&, const HcWriteArgs&) { return {}; }
Result stub_gdn_step(Device&, const GdnPlan&, const GdnArgs&) { return {}; }
Result stub_gdn_chunk(Device&, const GdnPlan&, const GdnArgs&) { return {}; }
Result stub_idx(Device&, const QsaIndexPlan&, const QsaIndexArgs&) { return {}; }
Result stub_select(Device&, const QsaSelectPlan&, const QsaSelectArgs&) { return {}; }
Result stub_qdec(Device&, const QsaAttnPlan&, const QsaAttnArgs&) { return {}; }
Result stub_qprompt(Device&, const QsaAttnPlan&, const QsaAttnArgs&) { return {}; }
Result stub_ple(Device&, const PlePlan&, const PleArgs&) { return {}; }
Result stub_shared(Device&, const SharedExpertGatedPlan&, const SharedExpertGatedArgs&) { return {}; }

backend::Result stub_routed_sum(backend::Device&, const RoutedSumArgs&) { return {}; }
backend::Result stub_row_products(backend::Device&, const RowProductsArgs&) { return {}; }
backend::Result stub_row_hc_open(backend::Device&, const RowHcOpenArgs*, int) { return {}; }
backend::Result stub_row_gdn(backend::Device&, const GdnPlan&, const RowGdnArgs&) { return {}; }
backend::Result stub_row_gdn_keep(backend::Device&, const RowGdnKeepArgs&) { return {}; }
backend::Result stub_row_history_keep(backend::Device&, const RowHistoryKeepArgs&) { return {}; }
backend::Result stub_row_best(backend::Device&, const RowBestArgs&) { return {}; }
backend::Result stub_routed_add(backend::Device&, const RoutedAddArgs&) { return {}; }
backend::Result stub_row_hc_read(backend::Device&, const RowHcReadArgs&) { return {}; }
backend::Result stub_norm_rope(backend::Device&, const NormRopeArgs&) { return {}; }

Ops full_ops() {
    Ops o;
    o.linear = &stub_linear;
    o.rms_norm = &stub_rms;
    o.add_rows = &stub_add;
    o.hc_read = &stub_hc_read;
    o.hc_write = &stub_hc_write;
    o.gdn_step = &stub_gdn_step;
    o.gdn_chunk = &stub_gdn_chunk;
    o.qsa_index_append = &stub_idx;
    o.qsa_select = &stub_select;
    o.qsa_decode_attn = &stub_qdec;
    o.qsa_prompt_attn = &stub_qprompt;
    o.ple_block = &stub_ple;
    o.shared_expert_gated = &stub_shared;
    o.routed_sum = &stub_routed_sum;
    o.row_products = &stub_row_products;
    o.row_hc_open = &stub_row_hc_open;
    o.row_gdn = &stub_row_gdn;
    o.row_gdn_keep = &stub_row_gdn_keep;
    o.row_history_keep = &stub_row_history_keep;
    o.row_best = &stub_row_best;
    o.routed_add = &stub_routed_add;
    o.norm_rope = &stub_norm_rope;
    o.row_hc_read = &stub_row_hc_read;
    return o;
}

// ---- fake device OpTable extension + codec support policy ----------------------------------------------------

const Ops g_ops = full_ops();

const void* test_extension_lookup(const char* model_arch, uint32_t version) {
    if (model_arch != nullptr && std::string(model_arch) == "qwen4exp" && version == kVersion) return &g_ops;
    return nullptr;
}

QuantFormat g_none_fmt = QuantFormat::Unknown;
QuantFormat g_repack_fmt = QuantFormat::Unknown;

bool is_gguf_block(QuantFormat f) {
    switch (f) {
        case QuantFormat::Q4_0:
        case QuantFormat::Q4_1:
        case QuantFormat::Q5_0:
        case QuantFormat::Q5_1:
        case QuantFormat::Q8_0:
        case QuantFormat::Q2_K:
        case QuantFormat::Q3_K:
        case QuantFormat::Q4_K:
        case QuantFormat::Q5_K:
        case QuantFormat::Q6_K:
        case QuantFormat::IQ4_NL:
        case QuantFormat::IQ4_XS:
        case QuantFormat::Q2_0:
            return true;
        default:
            return false;
    }
}

// Mirrors the T3 old-GPU policy the planner expects: BF16/F16/F32 Native, Q8_0 Native, other GGUF blocks
// Decode, IQ1_S Repack, Unknown None; per-test overrides g_none_fmt/g_repack_fmt.
SupportLevel test_supports_format(Device&, QuantFormat fmt, TensorRole role) {
    if (fmt == QuantFormat::Unknown) return SupportLevel::None;
    if (fmt == g_none_fmt) return SupportLevel::None;
    if (fmt == g_repack_fmt) return SupportLevel::Repack;
    if (role == TensorRole::Vision) return SupportLevel::None;
    if (role == TensorRole::Norm) {
        return (fmt == QuantFormat::F32 || fmt == QuantFormat::F16 || fmt == QuantFormat::BF16) ? SupportLevel::Native
                                                                                                : SupportLevel::None;
    }
    if (fmt == QuantFormat::F32 || fmt == QuantFormat::F16 || fmt == QuantFormat::BF16) return SupportLevel::Native;
    if (fmt == QuantFormat::Q8_0) return SupportLevel::Native;
    if (is_gguf_block(fmt)) return SupportLevel::Decode;
    if (fmt == QuantFormat::IQ1_S) return SupportLevel::Repack;
    return SupportLevel::None;
}

bool test_supports_kv(Device&, KvFormat fmt) { return fmt == KvFormat::F16 || fmt == KvFormat::INT8 || fmt == KvFormat::F32; }

struct FakeDevice {
    test::FakeBackend fb;
    std::unique_ptr<Device> dev;

    bool init(int major, int minor, bool with_extension = true, bool with_kv = true) {
        test::init_fake_backend(fb, major == 8 && minor == 6 ? "cuda-ampere" : "cuda-turing", major, minor);
        fb.ops.codec.supports_format = &test_supports_format;
        fb.ops.codec.supports_kv = with_kv ? &test_supports_kv : nullptr;
        if (with_extension) fb.ops.extension = &test_extension_lookup;
        std::string err;
        return test::make_fake_device(fb, caps(major, minor), dev).ok() && dev != nullptr;
    }
};

// ---- pack surveys ---------------------------------------------------------------------------------------------

ExpertsLayoutSummary local_experts_layout() {
    ExpertsLayoutSummary e;
    e.n_layers = 40;
    e.n_expert = 256;
    e.gate_up_fmt.assign(40, QuantFormat::IQ4_XS);
    e.down_fmt.assign(40, QuantFormat::Q4_K);
    e.blob_bytes.assign(40, 1703936);
    e.total_bytes = 17448304640ull;
    return e;
}

Geometry a3b_geometry() {
    Geometry g;
    g.n_layers = 40;
    g.n_embd = 2048;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.n_rot = 64;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 512;
    g.shared_ff = 512;
    g.n_vocab = 248320;
    g.context_length = 1048576;
    g.ssm_state_size = 128;
    g.ssm_k_heads = 16;
    g.ssm_v_heads = 32;
    g.ssm_d_conv = 4;
    g.ssm_conv_channels = 8192;
    g.ssm_value_dim = 4096;
    g.qsa_interval = 4;
    g.idx_q_heads = 4;
    g.idx_key_dim = 128;
    g.idx_top_k = 2048;
    g.idx_block = 4;
    g.hc = 4;
    g.hc_lr = 256;
    g.ple_dim = 128;
    g.has_ple = true;
    g.dense = false;
    g.gdn_gate_silu = false;
    g.norm_topk = true;
    g.eps = 1e-6f;
    return g;
}

// Byte sizes of the real pack Qwen4-35B-A3B-UD-IQ4_XS.basalt.
PackSurvey local_a3b_pack() {
    PackSurvey p;
    p.geo = a3b_geometry();
    p.dense_bytes = 809652736ull;
    p.gguf_bytes = 24224215040ull;
    p.ple_table_bytes = 21760487424ull;
    p.experts_bytes = 17448304640ull;
    p.hc8_bytes = 363796480ull;
    p.vision_bytes = 913770080ull;
    p.dense_formats = {QuantFormat::BF16, QuantFormat::F16, QuantFormat::F32};
    // Distinct native forms in the gguf section of the compat-bf16 pack (dense.index rows with dst_bytes == 0,
    // excluding token_embd/output/PLE): attention/GDN Q5_K rows and shared-expert/ssm_out Q8_0 rows.
    p.gguf_formats = {QuantFormat::Q5_K, QuantFormat::Q8_0};
    p.hc_fmt = QuantFormat::BF16;
    p.router_fmt = QuantFormat::BF16;
    p.norm_fmt = QuantFormat::F32;
    p.embedding_fmt = QuantFormat::Q5_K;
    p.head_fmt = QuantFormat::Q6_K;
    p.ple_table_fmt = QuantFormat::Q8_0;
    p.experts_layout = local_experts_layout();
    p.expert_count = p.experts_layout.expert_count();
    p.expert_blob_bytes = 1703936;
    p.has_ple_table = true;
    p.has_vision_pack = true;
    p.has_hc8_section = true;
    return p;
}

PackSurvey dense_pack() {
    PackSurvey p;
    p.geo = a3b_geometry();
    p.geo.n_expert = 0;
    p.geo.n_expert_used = 0;
    p.geo.n_ff = 12288;
    p.geo.has_ple = false;
    p.geo.dense = true;
    p.dense_bytes = 400ull << 20;
    p.gguf_bytes = 100ull << 20;
    p.dense_formats = {QuantFormat::BF16};
    p.gguf_formats = {QuantFormat::Q5_K};
    p.hc_fmt = QuantFormat::BF16;
    p.router_fmt = QuantFormat::BF16;
    p.norm_fmt = QuantFormat::F32;
    p.embedding_fmt = QuantFormat::Q5_K;
    p.head_fmt = QuantFormat::Q6_K;
    p.has_ple_table = false;
    return p;
}

PlanOptions text_options() {
    PlanOptions o;
    o.kv = "fp16";
    o.vram_reserve_bytes = 512ull << 20;
    return o;
}

DeviceSurvey survey_for(Device& dev, const Ops* ops, uint64_t free_bytes) {
    DeviceSurvey s;
    s.device = &dev;
    s.extension = ops;
    s.free_bytes = free_bytes;
    return s;
}

constexpr uint64_t kGiB = 1073741824ull;
constexpr uint64_t kMiB = 1048576ull;

// ---- tests ----------------------------------------------------------------------------------------------------

void test_abi_metadata() {
    check(std::string(op_name(OpBit::Linear)) == "linear", "op_name linear");
    check(std::string(op_name(OpBit::SharedExpertGated)) == "shared_expert_gated", "op_name shared_expert_gated");
    check(op_name(static_cast<OpBit>(1u << 30)) == nullptr, "op_name unknown bit null");
    std::string names;
    append_op_names(op_bit(OpBit::Linear) | op_bit(OpBit::HcRead) | op_bit(OpBit::PleBlock), names);
    check(names == "linear, hc_read, ple_block", "append_op_names preserves OpBit order");

    const Geometry a3b = a3b_geometry();
    check(required_ops(a3b) == kAllOps, "A3B requires every extension op ");
    Geometry no_ple = a3b;
    no_ple.has_ple = false;
    check(required_ops(no_ple) == (kAllOps & ~op_bit(OpBit::PleBlock)), "no-PLE geometry drops ple_block");
    const Geometry dense = dense_pack().geo;
    check(required_ops(dense) == (kAllOps & ~(op_bit(OpBit::PleBlock) | op_bit(OpBit::SharedExpertGated) |
                                           op_bit(OpBit::RoutedSum) |
                                           op_bit(OpBit::RoutedAdd))),
          "dense geometry requires linear+QSA+GDN+hc glue but no ple/shared expert");

    check(implemented_ops(nullptr) == 0, "null Ops has no implemented ops");
    Ops partial = full_ops();
    partial.qsa_select = nullptr;
    partial.norm_rope = nullptr;
    check(implemented_ops(&partial) == (kAllOps & ~(op_bit(OpBit::QsaSelect) | op_bit(OpBit::NormRope))),
          "implemented_ops derives from non-null pointers");

#if defined(BASALT_TEGEL_OLDGPU)
    check(implemented_ops(extension_ops()) == kAllOps,
          "extension table implements every op (Phase 1 + QSA Phase 2)");
#else
    check(implemented_ops(extension_ops()) == 0, "upstream profile keeps an empty old-GPU extension table");
#endif
    const Result reg = register_extensions();
#if defined(BASALT_TEGEL_OLDGPU)
    check(reg.ok(), "register_extensions registers the all-ops table");
    check(backend::arch::ampere::extension_lookup("qwen4exp", kVersion) == extension_ops(),
          "Ampere registry returns the model extension table");
    check(backend::arch::turing::extension_lookup("qwen4exp", kVersion) == extension_ops(),
          "Turing registry returns the model extension table");
#if defined(BASALT_TEGEL_PROFILE_LEGACY)
    check(backend::arch::pascal::extension_lookup("qwen4exp", kVersion) == extension_ops(),
          "Pascal registry returns the model extension table");
    check(backend::arch::volta::extension_lookup("qwen4exp", kVersion) == extension_ops(),
          "Volta registry returns the model extension table");
#endif
    check(backend::arch::ampere::extension_lookup("qwen4exp", kVersion + 1) == nullptr,
          "wrong version in registry returns null");
    check(backend::arch::ampere::extension_lookup("other", kVersion) == nullptr,
          "wrong arch in registry returns null");
#else
    check(reg.status == Status::NotImplemented, "upstream profile refuses old-GPU extension registration");
#endif
}

void test_extension_lookup_through_device() {
    FakeDevice f;
    check(f.init(8, 6, true), "fake sm86 device with extension hook");
    if (!f.dev) return;
    const Ops* ext = extension_for<Ops>(*f.dev, "qwen4exp", kVersion);
    check(ext == &g_ops, "extension_for finds qwen4exp v1 through OpTable::extension");
    check(extension_for<Ops>(*f.dev, "qwen4exp", kVersion + 1) == nullptr, "wrong extension version null");
    check(extension_for<Ops>(*f.dev, "qwen35", kVersion) == nullptr, "wrong arch extension null");
    FakeDevice noext;
    check(noext.init(8, 6, false), "fake sm86 device without extension hook");
    if (noext.dev) check(extension_for<Ops>(*noext.dev, "qwen4exp", kVersion) == nullptr, "absent hook returns null");
}

void test_experts_layout_parser() {
    const std::string good =
        "# experts v5: layer gu_type d_type offset blob_bytes (n_expert 256, total 872415232)\n"
        "0 23 12 0 1703936\n"
        "1 23 12 436207616 1703936\n";
    ExpertsLayoutSummary out;
    std::string err;
    check(parse_experts_layout(good, out, err), "parse valid v5 layout");
    check(out.n_layers == 2 && out.n_expert == 256 && out.total_bytes == 872415232ull,
          "layout counts and total bytes");
    check(out.gate_up_fmt.size() == 2 && out.gate_up_fmt[0] == QuantFormat::IQ4_XS &&
              out.down_fmt[1] == QuantFormat::Q4_K && out.blob_bytes[1] == 1703936,
          "layout formats IQ4_XS/Q4_K and blob size");
    check(out.expert_count() == 512, "expert_count n_layers*n_expert");
    QuantFormat gu = QuantFormat::Unknown, down = QuantFormat::Unknown;
    uint64_t blob = 0;
    check(out.uniform(&gu, &down, &blob) && gu == QuantFormat::IQ4_XS && down == QuantFormat::Q4_K &&
              blob == 1703936,
          "uniform layout accessors");

    // Real local expert layout text shape (40 layers of IQ4_XS/Q4_K).
    std::string local = "# experts v5: layer gu_type d_type offset blob_bytes (n_expert 256, total 17448304640)\n";
    for (int l = 0; l < 40; ++l)
        local += std::to_string(l) + " 23 12 " + std::to_string(static_cast<uint64_t>(l) * 436207616ull) +
                 " 1703936\n";
    ExpertsLayoutSummary local_out;
    check(parse_experts_layout(local, local_out, err) && local_out.uniform(&gu, &down, &blob) &&
              local_out.expert_count() == 10240 && blob == 1703936,
          "parse 40-layer local layout");

    ExpertsLayoutSummary bad;
    check(!parse_experts_layout("0 23 12 0 1703936\n", bad, err) && contains(err, "before the '# experts v5' header"),
          "layout line without header refused");
    check(!parse_experts_layout("# experts v5: layer gu_type d_type offset blob_bytes (n_expert 256, total 0)\n"
                                "1 23 12 0 1703936\n0 23 12 436207616 1703936\n",
                                bad, err) &&
              contains(err, "out of order"),
          "out-of-order layers refused");
    check(!parse_experts_layout("# experts v5: layer gu_type d_type offset blob_bytes (n_expert 256, total 0)\n"
                                "0 23 65535 0 1703936\n",
                                bad, err) &&
              contains(err, "unknown ggml type ids"),
          "unknown ggml type refused");
    check(!parse_experts_layout("# experts v5: layer gu_type d_type offset blob_bytes (n_expert 256, total 999)\n"
                                "0 23 12 0 1703936\n",
                                bad, err) &&
              contains(err, "disagrees with the layer sum"),
          "header total mismatch refused");
    check(!parse_experts_layout("# experts v5: layer gu_type d_type offset blob_bytes\n0 23 12 0 1703936\n", bad, err) &&
              contains(err, "no valid n_expert"),
          "missing n_expert refused");
    ExpertsLayoutSummary scaled;
    check(parse_experts_layout("# experts v6: layer gu_type d_type offset blob_bytes (n_expert 256, total 452988928)\n0 40 40 0 1769488\n", scaled, err) &&
              scaled.gate_up_fmt[0] == QuantFormat::NVFP4 && scaled.expert_count() == 256,
          "parse a v6 layout with NVFP4 blobs");
    const std::string v7 = "# experts v7: layer gu_type d_type offset blob_bytes up_type (n_expert 4, total 1200)\n0 23 12 0 100 23\n";
    check(parse_experts_layout(v7 + "1 8 12 400 200 8\n", scaled, err) && scaled.n_layers == 2 && scaled.offsets[1] == 400, "parse a v7 layout whose layers have one type for gate and up");
    check(!parse_experts_layout(v7 + "1 22 42 400 200 16\n", bad, err) &&
              contains(err, "the gate rows of layer 1 are in IQ2_S and its up rows in IQ2_XXS; gate and up rows of different types are not supported"),
          "gate and up rows of two types refused by their names");
    check(!parse_experts_layout("# experts v8: layer gu_type d_type offset blob_bytes up_type (n_expert 4, total 400)\n0 23 12 0 100 23\ne 0 0 23 12 23 100\n", bad, err) &&
              contains(err, "the experts of layer 0 have types of their own"),
          "a layer with experts of several types refused");
    check(!parse_experts_layout("# experts v9: (n_expert 4)\n", bad, err) && contains(err, "version 9 is not supported"), "a newer layout refused by its version");
    check(!parse_experts_layout("# experts v5: (n_expert 4)\n0 23 12 0 100\n1 8 12 300 200\n", bad, err) && contains(err, "disagrees with the layers before it"), "a gap between layers refused");
    check(parse_experts_layout("# experts v5: (n_expert 4)\n40 23 12 0 100\n", scaled, err, 40) && scaled.n_layers == 1, "the layout of a draft layer begins at its own number");
    ExpertsLayoutSummary nonuniform;
    const std::string mixed = "# experts v5: layer gu_type d_type offset blob_bytes (n_expert 4, total 0)\n"
                              "0 23 12 0 100\n1 8 12 400 200\n";
    check(parse_experts_layout(mixed, nonuniform, err) && !nonuniform.uniform(&gu, &down, &blob) &&
              nonuniform.total_bytes == 1200,
          "non-uniform layer formats parsed and reported non-uniform");
}

/// All a server's terminal shows of a plan that refuses.
std::string first_line(const OldGpuPlan& p) { return p.reason.substr(0, p.reason.find('\n')); }

void test_planner_refusals() {
    const PackSurvey pack = local_a3b_pack();
    FakeDevice f;
    check(f.init(8, 6), "fake sm86 device for refusal tests");
    if (!f.dev) return;
    const uint64_t free8 = 7 * kGiB + 512 * kMiB;  // 7.5 GiB card with 512 MiB reserve

    // 1. No extension registered.
    {
        const OldGpuPlan p = plan_oldgpu(pack, {survey_for(*f.dev, nullptr, free8)}, text_options());
        check(!p.supported && p.status == Status::Refused, "no extension: refused");
        check(contains(p.reason, "REFUSED"), "refusal reason banner");
        check(contains(p.reason, "no qwen4exp backend extension v1 registered on this device"),
              "no extension diagnostic");
        check(contains(first_line(p), "REFUSED: card ") && contains(first_line(p), "no qwen4exp backend extension v1"),
              "the first line names the card's refusal");
        for (const char* name : {"linear", "rms_norm", "add_rows", "norm_rope", "hc_read", "hc_write", "gdn_step",
                                 "gdn_chunk", "qsa_index_append", "qsa_select", "qsa_decode_attn",
                                 "qsa_prompt_attn", "ple_block", "shared_expert_gated", "routed_sum"}) {
            check(contains(p.reason, name), (std::string("missing op named: ") + name).c_str());
        }
        check(p.expert_count == 10240 && p.expert_blob_bytes == 1703936, "pack survey expert count/blob");
    }

    // 2. Partial extension: names only the missing ops.
    {
        Ops part = full_ops();
        part.gdn_chunk = nullptr;
        part.ple_block = nullptr;
        const OldGpuPlan p = plan_oldgpu(pack, {survey_for(*f.dev, &part, free8)}, text_options());
        check(!p.supported && contains(p.reason, "qwen4exp backend extension v1 is missing ops: gdn_chunk, ple_block"),
              "partial extension names exact missing ops");
        check(!contains(p.reason, "no qwen4exp backend extension"), "partial extension is not reported absent");
    }
    // 2b. The real Phase 1+2 extension table registers every op, so the planner accepts the local pack in both
    // supported KV modes (runtime wiring is still refused in engine_run, not by the planner).
#if defined(BASALT_TEGEL_OLDGPU)
    {
        const OldGpuPlan p = plan_oldgpu(pack, {survey_for(*f.dev, extension_ops(), free8)}, text_options());
        check(p.supported, "real all-ops extension table supports the local A3B pack (fp16 KV)");
        PlanOptions int8_opts = text_options();
        int8_opts.kv = "int8";
        const OldGpuPlan p8 = plan_oldgpu(pack, {survey_for(*f.dev, extension_ops(), free8)}, int8_opts);
        check(p8.supported, "real all-ops extension table supports the local A3B pack (int8 KV)");
    }
#endif
    // 2c. Phase 1 linear decoder format contract: dense formats outside its supported set are refused up front.
    {
        Ops full = full_ops();
        PackSurvey bad = local_a3b_pack();
        bad.dense_formats = {QuantFormat::Q2_K};
        const OldGpuPlan p = plan_oldgpu(bad, {survey_for(*f.dev, &full, free8)}, text_options());
        check(!p.supported && contains(p.reason, "not supported by the Qwen4 extension linear decoder") &&
                  contains(p.reason, "F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K"),
              "planner refuses dense formats the extension linear decoder cannot consume");
        PackSurvey ok_formats = local_a3b_pack();
        ok_formats.dense_formats = {QuantFormat::BF16, QuantFormat::F16, QuantFormat::F32};
        ok_formats.gguf_formats = {QuantFormat::Q5_K, QuantFormat::Q8_0, QuantFormat::Q4_K, QuantFormat::Q6_K};
        const OldGpuPlan p2 = plan_oldgpu(ok_formats, {survey_for(*f.dev, &full, free8)}, text_options());
        check(p2.supported, "planner accepts every format the Phase 1 extension linear decoder supports");
    }

    // 3. Missing generic T0 stage (moe) with a full extension.
    {
        FakeDevice g;
        check(g.init(8, 6), "fake sm86 device for missing-stage test");
        if (g.dev) {
            g.fb.ops.moe.info.available = false;
            const OldGpuPlan p = plan_oldgpu(pack, {survey_for(*g.dev, &g_ops, free8)}, text_options());
            check(!p.supported && contains(p.reason, "missing generic T0 backend stages: moe"),
                  "missing generic moe stage refused");
        }
    }

    // 4. Format refusals: unsupported head format, Repack-only format, and KV not advertised. The experts' are not the codec's.
    {
        g_none_fmt = QuantFormat::IQ4_XS;
        const OldGpuPlan p = plan_oldgpu(pack, {survey_for(*f.dev, &g_ops, free8)}, text_options());
        g_none_fmt = QuantFormat::Unknown;
        check(p.supported, "an expert format the codec does not know is no refusal");
    }
    {
        PackSurvey odd = pack;
        odd.experts_layout.down_fmt.back() = QuantFormat::TQ1_0;
        const OldGpuPlan p = plan_oldgpu(odd, {survey_for(*f.dev, &g_ops, free8)}, text_options());
        check(!p.supported && contains(p.reason, "REFUSED") && contains(p.reason, "experts: down rows in TQ1_0 are not supported"), "an expert type without a product refused by its side");
        odd.experts_layout.gate_up_fmt.back() = odd.experts_layout.down_fmt.back() = QuantFormat::TQ2_0;
        check(contains(plan_oldgpu(odd, {survey_for(*f.dev, &g_ops, free8)}, text_options()).reason, "gate and up rows in TQ2_0 with down rows in TQ2_0 are not supported"), "both sides named");
        odd.experts_layout.gate_up_fmt.back() = QuantFormat::NVFP4, odd.experts_layout.down_fmt.back() = QuantFormat::Q8_0;
        check(contains(plan_oldgpu(odd, {survey_for(*f.dev, &g_ops, free8)}, text_options()).reason, "gate and up rows in NVFP4 with down rows in Q8_0 are not supported"), "NVFP4 beside another type refused");
    }
    {
        g_none_fmt = QuantFormat::Q6_K;
        const OldGpuPlan p = plan_oldgpu(pack, {survey_for(*f.dev, &g_ops, free8)}, text_options());
        g_none_fmt = QuantFormat::Unknown;
        check(!p.supported && contains(p.reason, "weight format Q6_K for output head") &&
                  contains(p.reason, "unsupported by this backend"),
              "unsupported Q6_K head format refused with role");
    }
    {
        g_repack_fmt = QuantFormat::BF16;
        const OldGpuPlan p = plan_oldgpu(pack, {survey_for(*f.dev, &g_ops, free8)}, text_options());
        g_repack_fmt = QuantFormat::Unknown;
        check(!p.supported && contains(p.reason, "only load-time Repack to Q8_0 is available"),
              "Repack-only format refused (v1 does not wire load-time repack)");
    }
    {
        PlanOptions o = text_options();
        o.kv = "nvfp4";
        const OldGpuPlan p = plan_oldgpu(pack, {survey_for(*f.dev, &g_ops, free8)}, o);
        check(!p.supported && contains(p.reason, "QSA KV format 'nvfp4' is not supported"), "nvfp4 KV refused");
    }
    {
        FakeDevice g;
        check(g.init(8, 6, true, false), "fake device without KV codec callback");
        if (g.dev) {
            const OldGpuPlan p = plan_oldgpu(pack, {survey_for(*g.dev, &g_ops, free8)}, text_options());
            check(!p.supported && contains(p.reason, "does not advertise KV format 'fp16'"),
                  "backend without kv advertisement refused");
        }
    }

    // 5. Request-level refusals: vision, drafter, dense OOM, host RAM overrun.
    {
        PlanOptions o = text_options();
        o.vision_requested = true;
        const OldGpuPlan p = plan_oldgpu(pack, {survey_for(*f.dev, &g_ops, free8)}, o);
        check(!p.supported && contains(p.reason, "vision/image input is not implemented"), "vision request refused");
        check(contains(first_line(p), "REFUSED: vision/image input"), "the first line names the request's refusal");
    }
    {
        PlanOptions o = text_options();
        o.drafter_requested = true;
        const OldGpuPlan p = plan_oldgpu(pack, {survey_for(*f.dev, &g_ops, free8)}, o);
        check(!p.supported && contains(p.reason, "MTP/DFlash2/DMTP drafters are not implemented"), "drafter request refused");
    }
    {
        const OldGpuPlan p = plan_oldgpu(pack, {survey_for(*f.dev, &g_ops, 2 * kGiB)}, text_options());
        check(!p.supported && contains(p.reason, "dense weights") && contains(p.reason, "exceed this card's VRAM budget"),
              "dense weights exceeding VRAM refused");
    }
    {
        PackSurvey no_ple_table = pack;
        no_ple_table.has_ple_table = false;
        no_ple_table.ple_table_bytes = 0;
        const OldGpuPlan p = plan_oldgpu(no_ple_table, {survey_for(*f.dev, &g_ops, free8)}, text_options());
        check(!p.supported && contains(p.reason, "geometry declares PLE layers but the pack has no per_layer_token_embd"),
              "missing PLE table with PLE geometry refused");
    }
}

void test_planner_success_and_memory_math() {
    const PackSurvey pack = local_a3b_pack();
    check(pack.gguf_dense_bytes() == 2463727616ull, "gguf dense bytes = gguf - PLE table");
    check(pack.dense_load_bytes() == 3273380352ull, "dense load = dense + gguf dense");
    {
        PackSurvey held = pack;
        held.host_tensor_bytes = 500 * kMiB;
        check(held.dense_load_bytes() == pack.dense_load_bytes() - 500 * kMiB, "gguf tensors no card loads are not counted");
    }

    FakeDevice f;
    check(f.init(8, 6, true), "fake sm86 device for success test");
    if (!f.dev) return;
    const uint64_t free8 = 7 * kGiB + 512 * kMiB;  // 7.5 GiB card, 512 MiB reserve => 7 GiB budget
    const Ops* ext = extension_for<Ops>(*f.dev, "qwen4exp", kVersion);
    const OldGpuPlan p = plan_oldgpu(pack, {survey_for(*f.dev, ext, free8)}, text_options());
    check(p.supported && p.status == Status::Ok, "full extension + formats + KV: supported");
    if (!p.supported) std::printf("%s", p.reason.c_str());
    check(contains(p.reason, "old-GPU Qwen4 plan: supported"), "supported plan banner");
    check(contains(p.reason, "10240 blobs") && contains(p.reason, "IQ4_XS") && contains(p.reason, "Q4_K"),
          "plan text names expert count and formats");
    check(p.cards.size() == 1, "one card in plan");
    if (!p.cards.empty()) {
        const uint64_t budget = free8 - (512ull << 20);
        const uint64_t dense = pack.dense_load_bytes();
        const uint64_t expected_slots = 2490;  // (7 GiB budget - 3273380352 B dense) / 1703936 B = 2490
        check(p.cards[0].vram_budget_bytes == budget, "card VRAM budget after reserve");
        check(p.cards[0].dense_required_bytes == dense, "main card dense required bytes");
        check(p.cards[0].expert_slots == expected_slots, "expert slots = (budget - dense) / blob_bytes");
        check(p.expert_slots_vram == expected_slots && p.expert_slots_host == 10240 - expected_slots,
              "VRAM/host expert slot split");
        check(p.expert_bytes_host == (10240 - expected_slots) * 1703936ull, "host expert spill bytes");
        check(p.ple_table_bytes_host == 21760487424ull, "PLE table host bytes");
        check(contains(p.cards[0].label, "sm_86") && contains(p.cards[0].label, "cuda-ampere"),
              "card label names sm86/ampere");
    }

    // Mixed sm86 + sm75 cards: both surveyed independently; experts fill card 0 then card 1.
    FakeDevice f75;
    check(f75.init(7, 5, true), "fake sm75 device");
    if (f75.dev) {
        const OldGpuPlan two = plan_oldgpu(
            pack, {survey_for(*f.dev, ext, free8), survey_for(*f75.dev, &g_ops, 8 * kGiB)}, text_options());
        check(two.supported && two.cards.size() == 2, "mixed sm86/sm75 plan supported");
        if (two.supported) {
            check(contains(two.cards[1].label, "sm_75") && contains(two.cards[1].label, "cuda-turing"),
                  "second card label names sm75/turing");
            check(two.cards[1].dense_required_bytes == 0, "secondary card holds no dense load");
            check(two.cards[0].expert_slots + two.cards[1].expert_slots == two.expert_slots_vram,
                  "slots sum across cards");
            check(two.expert_slots_vram > p.expert_slots_vram, "second card increases total VRAM expert slots");
        }
        PlanOptions o = text_options();
        o.split = true;
        const uint64_t small = 3 * kGiB;   // less than the dense weights and the reserve, more than half of them
        const OldGpuPlan split = plan_oldgpu(pack, {survey_for(*f.dev, ext, small), survey_for(*f75.dev, &g_ops, small)}, o);
        check(split.supported && split.cards[0].dense_required_bytes == pack.dense_load_bytes() / 2 &&
                  split.cards[1].dense_required_bytes == pack.dense_load_bytes() / 2,
              "a split divides the dense weights over the cards");
        o.context = 262144;
        const OldGpuPlan uneven = plan_oldgpu(pack, {survey_for(*f.dev, ext, 8 * kGiB), survey_for(*f75.dev, &g_ops, 3 * kGiB)}, o);
        check(uneven.supported && uneven.warning.empty(), "an even share too large for one of two cards refuses nothing");
        const OldGpuPlan both = plan_oldgpu(pack, {survey_for(*f.dev, ext, small), survey_for(*f75.dev, &g_ops, small)}, o);
        check(both.supported && contains(both.warning, "--max-context"), "two cards that look too small together are a warning");
    }

    // INT8 KV accepted by old-GPU QSA v1.
    {
        PlanOptions o = text_options();
        o.kv = "int8";
        const OldGpuPlan kv8 = plan_oldgpu(pack, {survey_for(*f.dev, ext, free8)}, o);
        check(kv8.supported, "int8 KV accepted");
    }

}

/// What each PC does with the model: `available` RAM and `free` VRAM as a desktop leaves them.
void test_small_machines() {
    const PackSurvey pack = local_a3b_pack();
    FakeDevice f;
    check(f.init(8, 6, true), "fake card of a small machine");
    if (!f.dev) return;
    const Ops* ext = extension_for<Ops>(*f.dev, "qwen4exp", kVersion);
    const auto machine = [&](const char* name, uint64_t available, uint64_t free, int64_t context) {
        platform::HostMemory m;
        m.available = m.pinnable = m.host_available = m.host_pinnable = available;
        m.cgroup_limit = m.cgroup_available = m.cgroup_free = ~0ull;
        PlanOptions o = text_options();
        o.vram_reserve_bytes = 300 * kMiB;
        o.context = context;
        o.copies_state = o.ram_known = true;
        o.host_ram_bytes = core::ram_tier_room(m, core::plan_reserve(platform::kDefaultRamReserveBytes), true);
        const OldGpuPlan p = plan_oldgpu(pack, {survey_for(*f.dev, ext, free)}, o);
        std::printf("%s: context %lld: %llu experts on the card, %llu in RAM, %llu in the file\n", name, static_cast<long long>(context),
                    static_cast<unsigned long long>(p.expert_slots_vram), static_cast<unsigned long long>(p.expert_slots_ram),
                    static_cast<unsigned long long>(p.expert_slots_host - p.expert_slots_ram));
        return p;
    };
    const OldGpuPlan small = machine("16 GB / 8 GB", 13 * kGiB, 7 * kGiB + 400 * kMiB, 32768);
    check(small.supported, "16 GB of RAM start");
    check(small.expert_slots_ram > 5000 && small.expert_slots_ram * small.expert_blob_bytes <= 9 * kGiB && contains(small.reason, "come from the SSD"),
          "all of the RAM's room holds experts, and the plan says what comes from the SSD");
    const OldGpuPlan usual = machine("32 GB / 8 GB", 28 * kGiB, 7 * kGiB + 400 * kMiB, 32768);
    check(usual.supported && usual.expert_slots_ram == usual.expert_slots_host && !contains(usual.reason, "read from the SSD"), "32 GB hold every expert");
    check(usual.file_bytes_per_token == 0, "and nothing is read for a token");
    const OldGpuPlan narrow = machine("32 GB / 6 GB", 28 * kGiB, 5 * kGiB + 500 * kMiB, 32768);
    check(narrow.supported && narrow.expert_slots_vram > 500 && narrow.expert_slots_vram < usual.expert_slots_vram, "6 GB of VRAM hold fewer");
    const OldGpuPlan none = machine("4 GB free / 8 GB", 4 * kGiB, 7 * kGiB + 400 * kMiB, 32768);
    std::printf("%s", small.reason.c_str());
    check(none.supported && none.expert_slots_ram == 0 && none.file_bytes_per_token > 80'000'000, "without room in RAM all are read from the file");
    const OldGpuPlan close = machine("20 GB / 8 GB", 17 * kGiB, 7 * kGiB + 400 * kMiB, 32768);
    check(close.expert_slots_ram > 7000 && close.expert_slots_ram < close.expert_slots_host,
          "a little too small: the page cache keeps no more than what stays in the file");

    using basalt::oldgpu::to_lock;
    check(to_lock(41 * kGiB, 34 * kGiB, 4 * kGiB) == 37 * kGiB && to_lock(36 * kGiB, 34 * kGiB, 4 * kGiB) == 34 * kGiB, "copies of the cards' experts leave the page cache its part");
    check(to_lock(9 * kGiB, 13 * kGiB, 4 * kGiB) == 9 * kGiB && to_lock(9 * kGiB, 13 * kGiB, 0) == 9 * kGiB, "experts that no card has come before it");

    // the context
    const RunBytes run = run_bytes(pack.geo, pack.geo.n_layers, 32768, false, true, pack.expert_blob_bytes);
    check(run.conversation > 700 * kMiB && run.conversation < 900 * kMiB, "a conversation of 32768 tokens: 640 MiB of KV cache and what goes with it");
    const OldGpuPlan over = machine("32 GB / 6 GB", 28 * kGiB, 5 * kGiB + 500 * kMiB, 1 << 20);
    check(!over.supported && contains(over.reason, "a context of 1048576 tokens takes") && contains(over.reason, "is the most with --kv fp16"),
          "a context that does not fit is refused with the longest that does");
    const uint64_t room = 5 * kGiB + 200 * kMiB - pack.dense_load_bytes();
    const int64_t fp16 = longest_context(pack.geo, pack.geo.n_layers, false, true, pack.expert_blob_bytes, room);
    const int64_t int8 = longest_context(pack.geo, pack.geo.n_layers, true, true, pack.expert_blob_bytes, room);
    check(fp16 > 32768 && int8 > fp16 && run_bytes(pack.geo, pack.geo.n_layers, fp16, false, true, pack.expert_blob_bytes).total() <= room &&
              run_bytes(pack.geo, pack.geo.n_layers, fp16 + 1024, false, true, pack.expert_blob_bytes).total() > room,
          "the longest context is the longest");

    // what the experts may page-lock and what the page cache keeps are two things
    PlanOptions ram = text_options();
    ram.ram_known = true;
    const auto with = [&](uint64_t lock, uint64_t cache) {
        ram.host_ram_bytes = lock, ram.page_cache_bytes = cache;
        return plan_oldgpu(pack, {survey_for(*f.dev, ext, 8 * kGiB)}, ram);
    };
    const OldGpuPlan empty = with(0, 0), budget = with(4 * kGiB, 20 * kGiB), mapped = with(0, UINT64_MAX), short_of = with(4 * kGiB, 4 * kGiB);
    check(empty.supported && contains(empty.warning, "RAM has no room for experts") && contains(empty.warning, "--ram-reserve-mib"), "a start without free RAM says so");
    check(budget.warning.empty() && contains(budget.reason, "are read through the page cache") && budget.file_bytes_per_token == 0 && budget.expert_slots_ram > 2000 && budget.expert_slots_ram < 2530,
          "--resident-budget-gib on a PC with room: the page cache has the others");
    check(mapped.warning.empty() && mapped.expert_slots_ram == 0 && contains(mapped.reason, "0.00 GiB of them held in RAM"), "--mmap-experts holds none and is no warning");
    check(short_of.warning.empty() && contains(short_of.reason, "come from the SSD") && short_of.file_bytes_per_token > 0, "and without room they come from the SSD");

    // a long context's K/V in RAM: counted once, there
    PlanOptions o = text_options();
    o.context = 131072;
    o.history_moves = true;
    const auto card = [&](uint64_t free) {
        DeviceSurvey d = survey_for(*f.dev, ext, free);
        d.link_bytes = 12e9;
        return d;
    };
    const uint64_t kv = history_bytes(pack.geo, o);
    check(kv == 131072ull * 20480, "the K/V of 128K tokens");
    const auto host = [&](double room, uint64_t of) {
        HistoryRam r;
        r.kv = static_cast<double>(of), r.room = room, r.experts = static_cast<double>(pack.experts_bytes);
        r.alone = room, r.beside = std::max(0.0, room - r.kv);
        return r;
    };
    HistoryPlace p;
    check(history_in_ram(pack, {card(4 * kGiB)}, o, host(20.0 * kGiB, kv), &p) == kv && p.needs_ram, "a K/V that the card cannot hold goes to RAM");
    const DeviceSurvey tight = card(6 * kGiB + 512 * kMiB);
    check(history_in_ram(pack, {tight}, o, host(20.0 * kGiB, kv), &p) == kv && p.needs_ram && p.most > 2 * shape::kHistoryCells && p.most < o.context, "a card just too small for it");
    PlanOptions most = o;
    most.context = p.most;
    const bool holds = plan_oldgpu(pack, {tight}, most).supported;
    most.context += 1024;
    check(holds && !plan_oldgpu(pack, {tight}, most).supported, "holds the context it names and no longer one");
    check(history_in_ram(pack, {card(4 * kGiB)}, o, host(2.0 * kGiB, kv), &p) == 0 && p.warn, "not when RAM has no room for it");
    check(history_in_ram(pack, {card(4 * kGiB)}, o, host(static_cast<double>(UINT64_MAX), kv)) == kv, "RAM that cannot be read counts as enough");

    // one that fits goes to RAM where a token takes less time and RAM still has room for every expert off the card
    DeviceSurvey good = card(8 * kGiB);
    good.link_bytes = 15.75e9;
    check(history_in_ram(pack, {good}, o, host(40.0 * kGiB, kv), &p) == kv && !p.needs_ram && contains(p.note, "to RAM: in RAM it saves") && !contains(p.note, "SSD"), "with RAM for all: there");
    check(history_in_ram(pack, {good}, o, host(static_cast<double>(pack.experts_bytes), kv), &p) == kv, "the experts on the card need no room in RAM");
    check(history_in_ram(pack, {good}, o, host(8.0 * kGiB, kv), &p) == 0 && !p.warn && contains(p.note, "more of the experts to the SSD"), "with little RAM: on the card");
    uint64_t least = 0;   // the threshold: the experts off the card and the K/V, no more
    for (uint64_t mib = 8 * 1024; mib <= 24 * 1024 && least == 0; mib += 64)
        if (history_in_ram(pack, {good}, o, host(static_cast<double>(mib * kMiB), kv)) == kv) least = mib * kMiB;
    PlanOptions there_o = o;
    there_o.history_ram_bytes = kv;
    const uint64_t off = plan_oldgpu(pack, {good}, there_o).expert_bytes_host;
    check(least >= off + kv - 64 * kMiB && least <= off + kv + 128 * kMiB, "from the RAM on that holds both");
    DeviceSurvey slow = good;
    slow.link_bytes = 4e9;
    check(history_in_ram(pack, {slow}, o, host(40.0 * kGiB, kv), &p) == 0 && contains(p.note, "to VRAM"), "behind a slow link: on the card");

    // what the rule leaves on the card the plan accepts, a draft layer beside it or not
    int refused = 0, on_card = 0;
    for (const uint64_t drafter : {uint64_t{0}, uint64_t{627068249}})
        for (const bool int8 : {false, true})
            for (uint64_t mib = 5120; mib <= 11264; mib += 128)
                for (int64_t context = 45056; context <= 1048576; context += context < 262144 ? 1024 : 8192) {
                    PlanOptions c = o;
                    c.context = context, c.drafter_bytes = drafter, c.copies_state = drafter > 0, c.kv = int8 ? "int8" : "fp16";
                    DeviceSurvey d = card(mib * kMiB);
                    d.link_bytes = 3e9;
                    c.history_ram_bytes = history_in_ram(pack, {d}, c, host(static_cast<double>(UINT64_MAX), history_bytes(pack.geo, c)));
                    if (c.history_ram_bytes > 0) continue;
                    ++on_card;
                    refused += plan_oldgpu(pack, {d}, c).supported ? 0 : 1;
                }
    check(on_card > 1000 && refused == 0, "the plan refuses none that the rule leaves on the card");

    PlanOptions given = o;
    given.kv_resident = 40960;
    check(history_in_ram(pack, {card(7 * kGiB)}, given, host(0, kv)) == kv, "--kv-resident says so");
    given.kv_resident = 0, given.history_moves = false;
    check(history_in_ram(pack, {card(4 * kGiB)}, given, host(20.0 * kGiB, kv)) == 0, "a model it is untested for keeps its K/V on the card");
    const OldGpuPlan here = plan_oldgpu(pack, {card(7 * kGiB)}, o);
    o.history_ram_bytes = kv;
    const OldGpuPlan there = plan_oldgpu(pack, {card(7 * kGiB)}, o);
    check(here.supported && there.supported && here.cards[0].run.conversation - there.cards[0].run.conversation == kv - 20480ull * 20480 &&
              there.expert_slots_vram > here.expert_slots_vram && contains(there.reason, "of RAM before them"),
          "the card keeps the resident cells and holds more experts");
    std::printf("6 GB: --max-context up to %lld with fp16, %lld with int8\n", static_cast<long long>(fp16), static_cast<long long>(int8));
}

void test_dense_pack_plan() {
    const PackSurvey pack = dense_pack();
    FakeDevice f;
    check(f.init(8, 6), "fake sm86 device for dense pack");
    if (!f.dev) return;
    Ops ops = full_ops();
    ops.ple_block = nullptr;
    ops.shared_expert_gated = nullptr;
    // Dense pack does not need Router/Moe/CpuExpert or PLE/shared-expert ops.
    f.fb.ops.router.info.available = false;
    f.fb.ops.moe.info.available = false;
    f.fb.ops.cpu.info.available = false;
    const OldGpuPlan p = plan_oldgpu(pack, {survey_for(*f.dev, &ops, 8 * kGiB)}, text_options());
    check(p.supported, "dense pack needs no experts/PLE/shared-expert ops or generic MoE stages");
    if (!p.supported) std::printf("%s", p.reason.c_str());
    check(p.expert_count == 0 && p.expert_slots_vram == 0 && p.expert_bytes_host == 0, "dense pack has no experts");
    check(contains(p.reason, "dense MLP"), "dense pack diagnostic");
}

void test_required_ops_without_ple_geometry() {
    PackSurvey pack = local_a3b_pack();
    pack.geo.has_ple = false;
    pack.has_ple_table = false;
    pack.ple_table_bytes = 0;
    pack.gguf_bytes -= 21760487424ull;  // drop the PLE table from the gguf section too
    FakeDevice f;
    check(f.init(8, 6), "fake sm86 device for no-PLE plan");
    if (!f.dev) return;
    Ops ops = full_ops();
    ops.ple_block = nullptr;
    const OldGpuPlan p = plan_oldgpu(pack, {survey_for(*f.dev, &ops, 7 * kGiB)}, text_options());
    check(p.supported, "no-PLE geometry does not require ple_block");
    if (!p.supported) std::printf("%s", p.reason.c_str());
}

}  // namespace

int main() {
    test_abi_metadata();
    test_extension_lookup_through_device();
    test_experts_layout_parser();
    test_planner_refusals();
    test_planner_success_and_memory_math();
    test_small_machines();
    test_dense_pack_plan();
    test_required_ops_without_ple_geometry();
    if (fails == 0) {
        std::printf("qwen4exp_oldgpu_plan_test: ok\n");
        return 0;
    }
    std::printf("qwen4exp_oldgpu_plan_test: %d failure(s)\n", fails);
    return 1;
}
