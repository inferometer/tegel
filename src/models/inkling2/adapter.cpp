// Inkling 2 adapter: registers the architecture, validates and describes the file from its `inkling2.*` metadata, and
// loads the pack into an InklingModel.
#include "models/inkling2/adapter.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/log.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/program/options.hpp"
#include "models/inkling2/dflash2.hpp"   // DSPARK HOOK
#include "models/inkling2/dspark.hpp"   // DSPARK HOOK
#include "models/inkling2/meta.hpp"
#include "models/inkling2/model.hpp"
#include "models/inkling2/sizing.hpp"
#if defined(BASALT_TEGEL_OLDGPU)
#include "models/inkling2/oldgpu/model.hpp"
#endif

#include <cstdlib>

namespace basalt::models::inkling2 {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
#if defined(BASALT_TEGEL_OLDGPU)
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<oldgpu::Model>(); }
    bool before_sm80() const override { return true; }
    std::vector<model::Flag> unread_flags() const override {   // the drafter takes no token list
        return {model::Flag::resident_budget_gib, model::Flag::draft_vocab};
    }
    bool shares_prompt_experts() const override { return true; }
#else
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<InklingModel>(); }
#endif
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "inkling2"}; }
    // A call is its own block: <|message_model|>NAME<|content_invoke_tool_json|>{"name":NAME,"args":{...}}<|end_message|>.
    // A block that opens with a name, not a content tag, starts a call.
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<|message_model|>";
        f.fn_mid = "<|content_invoke_tool_json|>{\"name\":{name},\"args\":";
        f.fn_close = "}";
        f.call_close = "<|end_message|>";
        f.json_args = true;
        f.sorted_args = true;   // the template writes a call's arguments with dictsort
        f.trigger_pattern = "<\\|message_model\\|>[^<]";
        return f;
    }
    // A reply is a list of blocks, each opened by <|message_model|> and ended by <|end_message|>: thinking blocks
    // (<|content_thinking|>), then the answer (<|content_text|>, or text right after the header).
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.header = "<|message_model|>";
        f.think_open = "<|content_thinking|>";
        f.think_close = "<|end_message|>";
        f.answer_open = "<|content_text|>";
        return f;
    }
    PreTokenizer pretokenizer() const override { return {"inkling2", pretok_inkling2, kIgnoreMerges}; }
    // GGUF-converted packs from llama.cpp may name the o200k pre-tokenizer `gpt-4o` instead of `inkling2`.
    std::vector<PreTokenizer> pretokenizers() const override {
        PreTokenizer t = pretokenizer();
        t.name = "gpt-4o";
        return {pretokenizer(), t};
    }
#if defined(BASALT_TEGEL_OLDGPU)
    program::GpuModes gpu_modes() const override { return {2, 2, 0, true, false, true}; }   // peer: the second card holds and computes experts; split: it runs the later layers; auto: by the cards' rates
    void plan_memory(const model::MemoryAsk&, model::MemoryPlan& out) const override { out.reason = "inkling2: no dry run for this card's runtime"; }
    int max_slots() const override { return oldgpu::Model::kMostChats; }   // conversations side by side (oldgpu/model.hpp)
    // a prompt is read on the engine's own thread while the other conversations wait: kernels load on first use, as with one
    bool reads_beside(const program::CommonOptions&) const override { return false; }
    model::KvFormats kv_formats() const override { return {{"fp16"}, {"int8"}, {"zha", true}}; }
#else
    // peer: the second card holds and computes experts the main card cannot (model.hpp peer_held); split: it runs the later layers (card_of)
    int max_slots() const override { return basalt::kernels::kWindowSegsMax; }   // segments of one batch window
    // an idle slot on the KV pool costs its counters alone
    bool pooled_slots(const program::CommonOptions&) const override { return true; }
    // on two cards (a gpu-mode) a prompt reads alone (Session::prefill_window_rows)
    bool reads_beside(const program::CommonOptions& o) const override { return o.gpu_mode.find_first_not_of(" \t") == std::string::npos; }
    program::GpuModes gpu_modes() const override { return {2, 2, 0}; }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { inkling2::plan_memory(ask, out); }
    model::KvFormats kv_formats() const override { return {{"fp16"}, {"fp8"}, {"int8"}, {"nvfp4"}}; }
#endif

    // --kv: the attention caches; --spec, --draft-log: drafter windows
    bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs&, program::CommonOptions&, int&) const override {
        if (row.id != model::Flag::draft_vocab) return false;
        dflash2_vocab_file() = value.text;   // DSPARK HOOK
        return true;
    }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt inkling2")) return code;
#if !defined(BASALT_TEGEL_OLDGPU)
        dspark_finish_flags(o);   // DSPARK HOOK
#endif
        return std::nullopt;
    }

    // <|content_model_end_sampling|> ends a reply, <|message_user|> opens the user's turn, runs of <|unused_200054|> hold a
    // picture's rows.
    model::TokenNames token_names() const override {
        return {{"<|content_model_end_sampling|>"}, "<|message_user|>", "<|unused_200054|>", "", "", ""};
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::inkling2
