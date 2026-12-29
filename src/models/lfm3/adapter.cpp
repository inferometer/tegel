// src/models/lfm3/adapter.cpp - LiquidAI's LFM3: dense layers that mix their rows by a short convolution or by attention.
//
// The chat template writes ChatML turns, thinking in <think> </think> and the Qwen family's <tool_call><function=...> calls.
// llama.cpp names the tokenizer's split `lfm2`: Llama 3's expression, which is the one of the glm4 split, with ignore_merges.
#include "models/lfm3/adapter.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/kv_formats.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/program/glm_forms.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/lfm3/meta.hpp"
#if defined(BASALT_TEGEL_OLDGPU)
#include "models/lfm3/oldgpu/model.hpp"
#endif

namespace basalt::models::lfm3 {
namespace {

#if !defined(BASALT_TEGEL_OLDGPU)
/// The model's one runtime is the one of the old-GPU profiles.
class NoRuntime final : public model::LoadedModel {
public:
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return 0; }
    model::Result plan(const model::LoadRequest&, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) override { return refusal(); }
    model::Result attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) override { return refusal(); }

private:
    static model::Result refusal() { return {model::Status::NotImplemented, "lfm3 runs in a build with TEGEL_PROFILE=modern or legacy"}; }
    model::ModelDesc desc_;
};
#endif

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
#if defined(BASALT_TEGEL_OLDGPU)
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<oldgpu::Model>(); }
    bool before_sm80() const override { return true; }
    std::vector<model::Flag> unread_flags() const override {   // one conversation at a time, and no experts
        return {model::Flag::max_running, model::Flag::resident_budget_gib, model::Flag::expert_profile};
    }
    void plan_memory(const model::MemoryAsk&, model::MemoryPlan& out) const override { out.reason = "lfm3: no dry run for this card's runtime"; }
#else
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<NoRuntime>(); }
    void plan_memory(const model::MemoryAsk&, model::MemoryPlan& out) const override { out.reason = "lfm3: no dry run for its runtime"; }
#endif
    program::GpuModes gpu_modes() const override { return {0, 0}; }
    int max_slots() const override { return 1; }
    model::KvFormats kv_formats() const override { return {{"fp16"}}; }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "lfm2"}; }
    PreTokenizer pretokenizer() const override { return {"lfm2", program::tokenizer::pretok_glm4, true}; }
    model::TokenNames token_names() const override { return {{"<|im_end|>", "<|endoftext|>"}, "<|im_start|>", "", "", "assistant", "system"}; }
    // several calls of a turn stand two newlines apart
    program::grammar::ToolForm tool_form() const override { return program::qwen_tool_form(); }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt lfm3")) return code;
        if (o.spec_given) return std::nullopt;
        // without a drafter a server's windows hold what a reply repeats of its conversation (prompt lookup)
        const int block = draft_block(o.model);
        if (block > 0) o.spec = block;
        else if (o.serve && o.suffix_draft > 0 && !o.reproducible) o.spec = 8;
        return std::nullopt;
    }
    int planned_spec(const program::CommonOptions& o) const override { return o.spec_given ? o.spec : draft_block(o.model); }

private:
    /// The drafter's block (its widest window) when the pack holds one, else 0.
    static int draft_block(const std::string& path) {
        core::ModelFile file;
        std::string err;
        const core::Json* kv = !path.empty() && file.open(path, err) && file.load_meta(err) ? file.meta().get("gguf_kv") : nullptr;
        const core::Json* n = kv ? kv->get("lfm3.dflash.block_size") : nullptr;
        return n ? static_cast<int>(n->num()) : 0;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::lfm3
