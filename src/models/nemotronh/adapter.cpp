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

#include "basalt/model/kv_formats.hpp"
#include "basalt/model/route_flags.hpp"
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

constexpr float kRoutePriorBare = 0.5f;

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
    program::GpuModes gpu_modes() const override { return {0, 2, 0, true, false, true}; }   // split: the later layers on the second card
#else
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<NoRuntime>(); }
    program::GpuModes gpu_modes() const override { return {0, 0, 0, false}; }
#endif
    void plan_memory(const model::MemoryAsk&, model::MemoryPlan& out) const override { out.reason = "nemotronh: no dry run for its runtime"; }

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

    program::grammar::ToolForm tool_form() const override { return program::qwen_tool_form(); }

    // --kv fp16 only; the routing flags are accepted for ExpertTier once it is wired, like the other MoE models.
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt nemotronh")) return code;
        int top_k = 0;
        if (o.route.tail_skip != 0 || o.route.prior != 0.0f) {
            core::ModelFile file;
            std::string err;
            const core::Json* geo = !o.model.empty() && file.open(o.model, err) && file.load_meta(err)
                                        ? file.meta().get("geometry") : nullptr;
            const core::Json* used = geo ? geo->get("expert_used_count") : nullptr;
            top_k = used && used->is_number() ? (int) used->num() : 0;
        }
        return model::finish_route_flags(o, top_k, kRoutePriorBare, "basalt nemotronh");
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
