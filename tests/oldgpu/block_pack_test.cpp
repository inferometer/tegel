// tests/oldgpu/block_pack_test.cpp - a pack's DFlash 2 section as the old cards' drafter reads it: the
// settings, the tensors under the drafter's names, a matrix's scale, and what is refused (host only).
#include "oldgpu/block_pack.hpp"

#include "basalt/backend/types.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using basalt::backend::QuantFormat;
using basalt::oldgpu::BlockPack;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) ++failures, std::printf("FAILED: %s\n", what.c_str());
}

std::string meta(const std::string& targets, const std::string& tensors) {
    return R"({"dflash2":{"layers":5,"block":8,"mask_token_id":77,"target_layers":)" + targets +
           R"(,"window":2048,"causal":true,"heads":16,"kv_heads":2,"head_dim":128,"ff":6144,"rope_theta":10000000.0,"eps":1e-06,"conv_group":16,"rank":256,"top_k":16,"tensors":{)" +
           tensors + "}}}";
}

bool open(BlockPack& p, const std::string& text, const std::vector<uint8_t>& section, std::string& err, bool readouts = false) {
    basalt::core::Json j;
    return basalt::core::parse_json(text.data(), text.size(), j, err) && p.open(j, section.data(), section.size(), 40, 2048, 1000, err, readouts);
}

}  // namespace

int main() {
    const std::vector<uint8_t> section(4096);
    const std::string tensors = R"("fc.weight":{"offset":64,"bytes":128,"type":"NVFP4_PLANES","scale":0.5},)"
                                R"("layers.3.self_attn.q_proj.weight":{"offset":256,"bytes":32,"type":"Q8_0"},)"
                                R"("layers.3.mlp_conv.base_kernel":{"offset":512,"bytes":16},)"
                                R"("candidate_selector.predecessor_codebook":{"offset":1024,"bytes":512,"type":"BF16"},)"
                                R"("something.else":{"offset":999999,"bytes":1})";
    BlockPack p;
    std::string err;
    check(open(p, meta("[19,23,35]", tensors), section, err), "a drafter's section: " + err);
    check(p.shape().layers == 5 && p.shape().block == 8 && p.shape().mask_id == 77 && p.shape().window == 2048 && p.shape().causal && p.shape().n_head == 16 &&
              p.shape().n_kv == 2 && p.shape().n_ff == 6144 && p.shape().taps == 3 && p.shape().width == 2048 && p.shape().vocab == 1000 && p.shape().rope_base == 1e7f,
          "the settings");
    check(p.layers() == std::vector<int>({20, 24, 36}), "a tap is the input of the layer after its target");
    const auto t = p.tensors();
    basalt::oldgpu::PackTensor x;
    check(t("fc.weight", x) && x.type == static_cast<int>(QuantFormat::NVFP4_PLANES) && x.at == section.data() + 64 && x.bytes == 128, "fc.weight");
    float scale = 0.0f;
    check(t("fc.scale", x) && x.type == static_cast<int>(QuantFormat::F32) && x.bytes == 4 && (std::memcpy(&scale, x.at, 4), scale == 0.5f), "a matrix's scale from its record");
    check(t("blk.3.attn_q.weight", x) && x.type == static_cast<int>(QuantFormat::Q8_0) && x.at == section.data() + 256, "a layer's projection by the drafter's name");
    check(!t("blk.3.attn_q.scale", x), "no scale where the record has none");
    check(t("blk.3.ffn_conv.base", x) && x.type == static_cast<int>(QuantFormat::BF16) && x.bytes == 16, "a record without a type is BF16");
    check(t("selector.pred", x) && x.bytes == 512, "a codebook");
    check(!t("blk.0.attn_q.weight", x) && !t("something.else", x), "a tensor the section lacks");
    check(!open(p, meta("[19,39]", tensors), section, err), "a target that is the model's last layer is refused");
    const auto readout = [&](const std::string& targets, const char* mode) { return meta(targets + ",\"tap_mode\":\"" + mode + "\"", tensors); };
    check(open(p, readout("[5,21,40]", "readout"), section, err, true) && p.layers() == std::vector<int>({5, 21, 40}), "readouts are named by the layer that reads them, the head's by the layers' number: " + err);
    check(!open(p, readout("[5,41]", "readout"), section, err, true), "a readout past the head's is refused");
    check(!open(p, readout("[5]", "readout"), section, err) && !open(p, meta("[5]", tensors), section, err, true), "a drafter whose taps the model does not give is refused: " + err);
    check(!open(p, meta("[23,19]", tensors), section, err) && !open(p, meta("[19,19]", tensors), section, err), "targets out of order are refused");
    const auto with = [&](const std::string& from, const std::string& to) {
        std::string text = meta("[19,23,35]", tensors);
        return text.replace(text.find(from), from.size(), to);
    };
    check(!open(p, with(R"("head_dim":128)", R"("head_dim":64)"), section, err) && err.find("64") != std::string::npos, "heads of another width are refused: " + err);
    check(!open(p, with(R"("kv_heads":2)", R"("kv_heads":8)"), section, err), "a group of two heads is refused");
    check(!open(p, meta("[19]", R"("fc.weight":{"offset":4000,"bytes":128})"), section, err) && err.find("fc.weight") != std::string::npos, "a tensor past the section is refused: " + err);
    check(!open(p, meta("[19]", R"("fc.weight":{"offset":0,"bytes":128,"type":"Q4_K"})"), section, err), "an unknown type is refused");
    check(!open(p, R"({"dflash2":{"layers":5}})", section, err), "a section without its settings is refused");
    std::printf("oldgpu block pack: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
