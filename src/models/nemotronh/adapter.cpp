// Nemotron-H / Nemotron Cascade 3 adapter: registers the architecture (and the GGUF spellings nemotron_h_moe /
// nemotron_h), validates and describes the file from its metadata, and hands out the runtime.
//
// Text-level answers from the release's tokenizer and chat_template.jinja:
//   - turns are `<|im_start|>` ROLE ... `<|im_end|>` (ChatML); the model's own turn opens with `assistant`, a system
//     turn with `system`; `</s>` and `<|im_end|>` are the end-of-turn tokens;
//   - the tool call form is the Qwen family's `<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n
//     </function>\n</tool_call>`;
//   - thinking is a `<think> ... </think>` block (the grammar guard's default);
//   - the tokenizer pre-tokenizer is pixtral: the o200k cased split without contractions, one digit per piece, and BPE's
//     ignore_merges. GGUFs label it `tekken`; the converter normalizes the pack's tokenizer.json to `pixtral`, and the
//     adapter registers `pixtral`, `tekken` and `nemotronh` as the same split so either label loads.
#include "models/nemotronh/adapter.hpp"

#include "basalt/model/flag_table.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/kv_formats.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/nemotronh/meta.hpp"
#if defined(BASALT_TEGEL_OLDGPU)
#include "models/nemotronh/oldgpu/model.hpp"
#endif
#include "pretok_cased.hpp"

#include <memory>
#include <optional>

namespace basalt::models::nemotronh {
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
    static model::Result refusal() { return {model::Status::NotImplemented, "nemotronh runs in a build with TEGEL_PROFILE=modern or legacy"}; }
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
    std::vector<model::Flag> unread_flags() const override {   // one conversation at a time
        return {model::Flag::max_running, model::Flag::resident_budget_gib};
    }
    bool shares_prompt_experts() const override { return true; }
    program::GpuModes gpu_modes() const override { return {0, 2}; }   // split: the later layers on the second card
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { oldgpu::Model::plan_memory(ask, out); }
#else
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<NoRuntime>(); }
    program::GpuModes gpu_modes() const override { return {0, 0, 0, false}; }
    void plan_memory(const model::MemoryAsk&, model::MemoryPlan& out) const override { out.reason = "nemotronh: no dry run for its runtime"; }
#endif
    // --prefill: the longest prompt chunk
    bool apply_flag(const model::FlagRow& row, const model::FlagValue&, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        return row.id == model::Flag::prefill && model::read_prompt_chunk(row, args, o.prompt_chunk, code);
    }

    // One sequence: the Mamba-2 state and conv history are per sequence and there is no batch window yet.
    int max_slots() const override { return 1; }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "nemotronh"}; }

    model::KvFormats kv_formats() const override { return {{"fp16"}}; }

    PreTokenizer pretokenizer() const override {
        return PreTokenizer{"pixtral", program::tokenizer::pretok_pixtral, true, false};
    }
    std::vector<PreTokenizer> pretokenizers() const override {
        PreTokenizer pixtral{"pixtral", program::tokenizer::pretok_pixtral, true, false};
        PreTokenizer tekken{"tekken", program::tokenizer::pretok_pixtral, true, false};
        PreTokenizer self{"nemotronh", program::tokenizer::pretok_pixtral, true, false};
        return {pixtral, tekken, self};
    }

    // ChatML turns; the ChatML <|im_start|> opens a turn and `assistant` opens the model's own reply; no vision pads.
    model::TokenNames token_names() const override {
        return {{"<|im_end|>", "</s>"}, "<|im_start|>", "", "", "assistant", "system"};
    }

    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f = program::qwen_tool_form();
        f.after_calls = "\n";
        return f;
    }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt nemotronh")) return code;
#if defined(BASALT_TEGEL_OLDGPU)
        // no drafter: a server's windows hold what a reply repeats of its conversation (prompt lookup)
        if (!o.spec_given && o.serve && o.suffix_draft > 0 && !o.reproducible) o.spec = 4;
#endif
        return std::nullopt;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() {
    // The pack's gguf_kv keeps the source GGUF's architecture name; register aliases for both spellings (the same
    // adapter still reports the Basalt id kArch to the flag table and plans).
    if (model::find_adapter(kGgufArchMoe) == nullptr)
        model::register_adapter(std::make_unique<Adapter>(), kGgufArchMoe);
    if (model::find_adapter(kGgufArchDense) == nullptr)
        model::register_adapter(std::make_unique<Adapter>(), kGgufArchDense);
    return std::make_unique<Adapter>();
}

}  // namespace basalt::models::nemotronh
