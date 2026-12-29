// src/models/qwen4exp/oldgpu_session.cpp - see oldgpu_session.hpp.
#include "models/qwen4exp/oldgpu_session.hpp"

#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "program/serve/session_engine.hpp"

#include <memory>

namespace basalt::models::qwen4exp::oldgpu {

namespace {

using model::Result;
using model::Status;

/// The runtime loaded the model already, so there is nothing to plan or attach.
class ServedModel final : public model::LoadedModel {
public:
    ServedModel(const core::ModelGeometry& gm, int64_t n_vocab) {
        desc_.arch = "qwen4exp";
        desc_.n_layers = gm.n_layers;
        desc_.n_embd = gm.n_embd;
        desc_.n_vocab = n_vocab;
        desc_.n_expert = gm.n_expert;
        desc_.n_expert_used = gm.n_expert_used;
        desc_.n_ff_exp = gm.n_ff;
    }
    const model::ModelDesc& desc() const override { return desc_; }
    Result plan(const model::LoadRequest&, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) override {
        return {Status::Error, "qwen4exp starts through its own load"};
    }
    Result attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) override {
        return {Status::Error, "qwen4exp starts through its own load"};
    }

private:
    model::ModelDesc desc_;
};

}  // namespace

int serve(Options& o, core::ModelFile& file, const core::ModelGeometry& gm, model::Conversation& c, model::ConversationSlots& slots, int chats) {
    const model::ModelAdapter* adapter = model::find_adapter("qwen4exp");
    if (adapter == nullptr) {
        basalt::log::error("basalt serve", "the qwen4exp adapter is not registered");
        return 1;
    }
    model::Started started;
    started.model = std::make_unique<ServedModel>(gm, c.vocab());
    const std::string kv = o.kv.empty() ? "fp16" : o.kv;
    std::vector<std::unique_ptr<model::Conversation>> views;   // a slot's view of the runtime, with two or more conversations
    for (int i = 0; i < chats; ++i) {
        views.push_back(model::conversation_slot(c, slots, i));
        started.sessions.push_back(model::make_slot_session(*views.back(), slots, i, kv));
    }
    if (chats == 0) started.sessions.push_back(model::make_conversation_session(c, kv));
    return program::serve::run_session(o, file, *adapter, started);
}

}  // namespace basalt::models::qwen4exp::oldgpu
