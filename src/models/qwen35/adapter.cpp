// src/models/qwen35/adapter.cpp - the Qwen3.5-family dense hybrid (Qwen3.8-27B): registers the architecture and hands out its loader.
#include "basalt/model/flag_table.hpp"
#include "models/qwen35/loaded.hpp"
#if defined(BASALT_TEGEL_OLDGPU)
#include "models/qwen35/oldgpu/model.hpp"
#endif

namespace basalt::models::qwen35 {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    explicit Adapter(bool moe) : moe_(moe) {}
    const char* arch() const override { return moe_ ? "qwen35moe" : "qwen35"; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    std::unique_ptr<model::LoadedModel> make_model() const override {
#if defined(BASALT_TEGEL_OLDGPU)
        return std::make_unique<oldgpu::Model>();   // both variants: the dense model and the one with routed experts
#else
        return std::make_unique<Loaded>();
#endif
    }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override {
        if (own()) out.reason = "qwen35: no dry run for this card's runtime";
        else qwen35::plan_memory(ask, out);
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "qwen"}; }
    PreTokenizer pretokenizer() const override { return {"qwen35", program::tokenizer::pretok_qwen35}; }
    model::TokenNames token_names() const override { return program::qwen_token_names(); }
    program::grammar::ToolForm tool_form() const override { return program::qwen_tool_form(); }
    // with the KV pool the slots are state slots, as many as kMaxRunning, their windows packed into batch windows of
    // kBatch rows
    int max_slots() const override {
#if defined(BASALT_TEGEL_OLDGPU)
        if (own()) return oldgpu::Model::kMostChats;   // conversations side by side (oldgpu/model.hpp)
#endif
        return kMaxRunning;
    }
    int quality_window() const override { return 0; }
    // the slots cost their recurrent state alone while every cell backs from the KV pool (not with --kv-resident, nor on a
    // layer split, whose later layers' cells sit on the cards that hold them)
    bool pooled_slots(const program::CommonOptions& o) const override {
        if (own()) return false;
        const size_t b = o.gpu_mode.find_first_not_of(" \t"), e = o.gpu_mode.find_last_not_of(" \t");
        const bool split = b != std::string::npos && o.gpu_mode.compare(b, e - b + 1, "split") == 0;   // (--gpu-mode, as given)
        return o.kv_resident == 0 && !split;
    }
    // with a second card (a peer's prompt split or a layer split) a prompt reads alone (dense prefill_window_rows)
    bool reads_beside(const program::CommonOptions& o) const override { return !own() && o.gpu_mode.find_first_not_of(" \t") == std::string::npos; }
    bool before_sm80() const override { return own(); }
    bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs&, program::CommonOptions& o, int&) const override {
        if (row.id == model::Flag::row_inputs) {
            o.row_inputs = value.text != nullptr ? value.text : "";
            return true;
        }
        if (row.id != model::Flag::side_queues) return false;
        o.side_queues = value.text != nullptr ? value.text : "auto";
        return true;
    }
    std::vector<model::Flag> unread_flags() const override {   // the dense model has no experts
        if (own()) {
            if (moe_) return {model::Flag::resident_budget_gib};
            return {model::Flag::resident_budget_gib, model::Flag::expert_profile};
        }
        std::vector<model::Flag> unread{model::Flag::max_running, model::Flag::resident_budget_gib, model::Flag::expert_profile};
        if (moe_) unread.push_back(model::Flag::side_queues);
        unread.push_back(model::Flag::row_inputs);
        return unread;
    }
    // peer: one prompt stage (on this card's runtime with routed experts: a helper card for experts); split: up to 8 cards
    // (this card's runtime: two)
    bool shares_prompt_experts() const override { return own() && moe_; }   // the expert tier of this card's runtime
    program::GpuModes gpu_modes() const override { return own() ? oldgpu_modes() : program::GpuModes{2, 8, 0}; }


    // the pack's drafter runs in windows of up to 16 unless --spec says otherwise (0 or 1: plain decode)
    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? o.spec : 0;
        return has_drafter(o.model) ? default_spec(o.model) : 0;
    }

    // the old cards' runtime: 8-bit cells are measured with the routed variant only (docs/oldgpu/QWEN36_35B.md)
    model::KvFormats kv_formats() const override {
        if (own()) return moe_ ? model::KvFormats{{"fp16"}, {"int8"}} : model::KvFormats{{"fp16"}};
        return {{"fp16"}, {"int8"}, {"nvfp4"}, {"k8v5", true}};
    }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt qwen35")) return code;
        if (own()) {   // auto, the default: the model's rule (oldgpu Model::kRowInputs)
            if (!model::own_choice(model::Flag::row_inputs, {"auto", "fp32", "int16", "int8"}, o.row_inputs, "basalt qwen35")) return 2;
            if (o.row_inputs == "int16" || o.row_inputs == "int8")
                o.lossy.push_back({"--row-inputs " + o.row_inputs, "--row-inputs " + o.row_inputs + " rounds the inputs of written tokens' large products"});
        }
        if ((o.kv == "nvfp4" || o.kv == "k8v5") && o.kv_resident > 0) {
            basalt::log::error("basalt qwen35", "--kv %s keeps every cell on the card: leave --kv-resident off", o.kv.c_str());
            return 2;
        }
        if (const auto code = model::check_rope_flags(o.rope, "basalt qwen35")) return code;
        if (o.kv_resident < 0) {
            basalt::log::error("basalt qwen35", "--kv-resident %lld: cells per attention layer kept in VRAM, or 0 (all)",
                               (long long) o.kv_resident);
            return 2;
        }
        if (own() && (o.kv_resident != 0 || !model::rope_flag_words(o.rope).empty())) {
            basalt::log::error("basalt qwen35", "%s: not on this card's runtime", o.kv_resident != 0 ? "--kv-resident" : "rope scaling");
            return 2;
        }
        int spec_limit = own() ? oldgpu_window(o.model) : 16;
        if (o.spec_given && o.spec > 16 && !moe_) {
            core::ModelFile file;
            std::string err;
            if (file.open(o.model, err) && file.load_meta(err)) {
                const core::Json* tensors = file.meta().get("tensors");
                if (tensors && tensors->get("dflash.selector.unary_scale")) spec_limit = 32;
            }
        }
        if (o.spec_given && (o.spec < 0 || o.spec > spec_limit)) {
            basalt::log::error("basalt qwen35", "--spec %d: 0 (off) to %d", o.spec, spec_limit);
            return 2;
        }
        if (!o.spec_given) o.spec = has_drafter(o.model) ? default_spec(o.model) : 0;
        if (o.spec >= 2 && !has_drafter(o.model)) {
            basalt::log::warn("basalt qwen35", "--spec %d off: the pack has no drafter layer", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }

private:
    static constexpr int kMaxRunning = 64;
    // a routed-expert layer reads a different expert set for each row of a window, so its best window is shorter
    // this card's runtime: the routed variant's window of 4 is the dense model's measured choice until its own is
    // (docs/oldgpu/QWEN36_35B.md), with --spec up to 8
    int default_spec(const std::string& path) const { return own() ? (moe_ ? oldgpu_layer_window() : oldgpu_window(path)) : moe_ ? 8 : 16; }
    /// Whether the model runs on the runtime for cards without FP8 tensor cores.
    bool own() const {
#if defined(BASALT_TEGEL_OLDGPU)
        return true;
#else
        return false;
#endif
    }
    /// The longest window of that runtime: the block drafter's where the pack has the one it runs and with routed experts,
    /// else the one-layer drafter's.
    int oldgpu_window(const std::string& path) const {
#if defined(BASALT_TEGEL_OLDGPU)
        return moe_ || has_tensor(path, {"dflash.fc.weight"}) ? oldgpu::Stage::kWindow : oldgpu::Stage::kLayerWindow;
#else
        (void) path;
        return 0;
#endif
    }
    static constexpr int oldgpu_layer_window() {
#if defined(BASALT_TEGEL_OLDGPU)
        return oldgpu::Stage::kLayerWindow;
#else
        return 0;
#endif
    }
    /// Whether the pack at `path` has one of the tensors.
    static bool has_tensor(const std::string& path, std::initializer_list<const char*> names) {
        core::ModelFile file;
        std::string err;
        if (path.empty() || !file.open(path, err) || !file.load_meta(err)) return false;
        const core::Json* t = file.meta().get("tensors");
        return t != nullptr && std::any_of(names.begin(), names.end(), [&](const char* name) { return t->get(name) != nullptr; });
    }
    /// This card's runtime: a split over two cards, and with routed experts a helper card.
    program::GpuModes oldgpu_modes() const {
        if (moe_) return {2, 2, 0, true, false, true};   // peer: the second card holds and computes experts; auto: by what fits
        return {0, 2, 0};
    }
    /// The block drafter's feature projection is one matrix in a pack for this runtime, and a matrix a tap in the others.
    static bool has_drafter(const std::string& path) { return has_tensor(path, {"mtp.fc.weight", "dflash.fc.0.weight", "dflash.fc.weight"}); }
    bool moe_;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(false); }
std::unique_ptr<model::ModelAdapter> make_moe_adapter() { return std::make_unique<Adapter>(true); }

}  // namespace basalt::models::qwen35

// The routed-expert variant is the same adapter and layers with a routed-expert FFN, so it is registered from this library
// as its own architecture id; the composition root finds it as basalt::models::qwen35moe::make_adapter().
namespace basalt::models::qwen35moe {
std::unique_ptr<model::ModelAdapter> make_adapter() { return qwen35::make_moe_adapter(); }
}  // namespace basalt::models::qwen35moe
