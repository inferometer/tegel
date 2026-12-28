// src/models/inkling2/oldgpu/zha_refs.cpp - see zha_refs.hpp. The file's format is PolyStrata's (pull request #336): the
// int32 magic, tokens a chunk, queries a head and visits; then for each visit its int32 layer and pass and its FP32 queries.
#include "models/inkling2/oldgpu/zha_refs.hpp"

#include "basalt/platform/file.hpp"
#include "oldgpu/zha.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>

namespace basalt::models::inkling2::oldgpu {

bool zha_refs(const Geometry& g, std::vector<Visit>& visits, std::vector<float>& refs, std::string& err) {
    namespace zha = basalt::oldgpu::zha;
    constexpr int32_t kMagic = 0x5A484152;
    visits.clear(), refs.clear();
    for (int l = 0; l < g.n_layers; ++l)
        for (const Visit& v : g.visits)
            if (v.layer == l && !g.swa[static_cast<size_t>(l)]) visits.push_back(v);
    if (g.head_dim != zha::kDim || g.n_head != g.n_head_kv * zha::kPer || visits.empty()) return err = "--kv zha is for Inkling 2 Mini", false;
    const std::string path = basalt::platform::install_root() + "/data/zha/inkling-2-mini-refs-c64-r4.bin";
    const std::unique_ptr<FILE, int (*)(FILE*)> f(basalt::platform::open_file_utf8(path.c_str(), "rb"), &std::fclose);
    if (!f) return err = "--kv zha needs its reference queries, and " + path + " does not open", false;
    const auto read = [&](void* to, size_t bytes) { return std::fread(to, 1, bytes, f.get()) == bytes; };
    int32_t head[4] = {};
    if (!read(head, sizeof head) || head[0] != kMagic || head[1] != zha::kChunk || head[2] != zha::kRefs) return err = path + " is not a file of reference queries this engine reads", false;
    const std::string other = path + " is for a model with other full layers: --kv zha is for Inkling 2 Mini";
    if (head[3] != static_cast<int32_t>(visits.size())) return err = other, false;
    const size_t per = static_cast<size_t>(g.n_head_kv) * zha::kRefs * zha::kDim;
    refs.resize(visits.size() * per);
    for (size_t i = 0; i < visits.size(); ++i) {
        int32_t of[2] = {};
        if (!read(of, sizeof of) || of[0] != visits[i].layer || of[1] != visits[i].pass) return err = other, false;
        if (!read(refs.data() + i * per, per * sizeof(float))) return err = path + " ends early", false;
    }
    for (const float x : refs)
        if (!std::isfinite(x)) return err = path + " holds a value that is no number", false;
    return std::fgetc(f.get()) == EOF || (err = path + " is longer than its visits", false);
}

}  // namespace basalt::models::inkling2::oldgpu
