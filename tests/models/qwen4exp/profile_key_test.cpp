// tests/models/qwen4exp/profile_key_test.cpp - the name of the expert profile a pack asks for (data/profiles/<key>.prof):
// a pack with its MTP block asks for the trunk's, as the pack without it does.
#include "basalt/core/model_file.hpp"
#include "models/qwen4exp/cli/options.hpp"

#include <cstdio>
#include <string>

namespace {

int failures = 0;

std::string key_of(const std::string& text) {
    basalt::core::Json j;
    std::string err;
    if (!basalt::core::parse_json(text.data(), text.size(), j, err)) return "unreadable: " + err;
    return basalt::models::qwen4exp::cli::profile_key(j);
}

void check(const std::string& got, const char* want, const char* what) {
    if (got != want) std::printf("FAIL %s: '%s', not '%s'\n", what, got.c_str(), want), ++failures;
}

}  // namespace

int main() {
    check(key_of(R"({"gguf_kv":{"general.architecture":"qwen4exp","qwen4exp.block_count":40,"qwen4exp.expert_count":256}})"), "qwen4exp-40x256", "the trunk alone");
    check(key_of(R"({"gguf_kv":{"general.architecture":"qwen4exp","qwen4exp.block_count":41,"qwen4exp.expert_count":256,"qwen4exp.nextn_predict_layers":1}})"),
          "qwen4exp-40x256", "with its MTP block");
    check(key_of(R"({"gguf_kv":{"general.architecture":"qwen4exp","qwen4exp.block_count":41,"qwen4exp.expert_count":256}})"), "qwen4exp-41x256",
          "41 layers and no word of a drafting block stay 41");
    check(key_of(R"({"gguf_kv":{"general.architecture":"qwen4exp","qwen4exp.block_count":48,"qwen4exp.expert_count":512,"qwen4exp.nextn_predict_layers":0}})"),
          "qwen4exp-48x512", "no drafting block");
    check(key_of(R"({"gguf_kv":{"general.architecture":"qwen4exp","qwen4exp.block_count":1,"qwen4exp.expert_count":256,"qwen4exp.nextn_predict_layers":1}})"), "qwen4exp-1x256",
          "a count that would leave no layer is not taken off");
    check(key_of(R"({"gguf_kv":{"qwen4exp.block_count":40}})"), "", "no architecture, no key");
    if (failures == 0) std::printf("qwen4exp_profile_key_test: ok\n");
    return failures == 0 ? 0 : 1;
}
