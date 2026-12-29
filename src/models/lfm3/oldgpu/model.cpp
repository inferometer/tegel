// src/models/lfm3/oldgpu/model.cpp - see model.hpp.
#include "models/lfm3/oldgpu/model.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "models/lfm3/meta.hpp"
#include "oldgpu/cells.hpp"
#include "oldgpu/fit.hpp"

#include <algorithm>
#include <cstdio>
#include <utility>

namespace basalt::models::lfm3::oldgpu {

namespace {

constexpr int64_t kContext = 32768;   // without --max-context
constexpr int kReserveMib = 128;      // the card keeps free without --vram-reserve-mib

std::string gib(uint64_t b) {
    char t[32];
    std::snprintf(t, sizeof t, "%.2f GiB", static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0));
    return t;
}

}  // namespace

Stage::Setup Model::setup(const model::LoadRequest& req, int64_t context) const {
    Stage::Setup s;
    s.pack = &pack_, s.file = map_.data();
    s.device = req.gpus.cards.empty() ? 0 : req.gpus.cards.front().device;
    s.context = context;
    s.chunk = static_cast<int>(std::min<int64_t>(kChunk, context));
    s.window = std::clamp(req.spec, 1, std::min(kWindow, s.chunk));
    s.half_cores = core::devices_tensor_cores({s.device});
    return s;
}

basalt::oldgpu::Dflash2::Setup Model::drafter(const Stage::Setup& s) const {
    const DraftGeometry& g = pack_.geo.draft;
    basalt::oldgpu::Dflash2::Setup d;
    basalt::oldgpu::Dflash2Shape& sh = d.shape;
    sh.layers = g.layers, sh.block = g.block, sh.mask_id = g.mask_id, sh.n_head = g.n_head, sh.n_kv = g.n_kv, sh.hd = g.hd, sh.n_ff = g.n_ff, sh.window = kDraftWindow;
    sh.conv_group = g.conv_group, sh.rank = g.rank, sh.top_k = g.top_k, sh.taps = static_cast<int>(g.targets.size()), sh.eps = g.eps, sh.rope_base = g.rope_base;
    sh.width = pack_.geo.n_embd, sh.vocab = pack_.geo.n_vocab;
    d.pack = [all = tensors(pack_, map_.data())](const std::string& name, basalt::oldgpu::PackTensor& out) { return all("dflash." + name, out); };
    d.context = s.context, d.chunk = s.chunk, d.half_cores = s.half_cores, d.device = s.device;
    d.embed = [this](const int32_t* tokens, int rows, float* out, std::string& err) { return Stage::embedding(pack_, map_.data(), tokens, rows, out, err); };
    if (stage_) d.stream = stage_->stream(), d.head = &stage_->head_matrix();
    return d;
}

bool Model::fits(const model::LoadRequest& req, int64_t context, bool draft, uint64_t& need, uint64_t& room) {
    Stage::Setup s = setup(req, context);
    if (draft) s.window = std::min(kWindow, s.chunk);
    const core::OnDevice on(s.device);
    size_t free = 0, all = 0;
    if (!good(core::gpu_mem_info(&free, &all), "free memory", err_) || !Stage::need(s, need, err_)) return false;
    const uint64_t keep = static_cast<uint64_t>(std::max(0, req.vram_reserve_given ? req.vram_reserve_mib : kReserveMib)) << 20;
    room = free - std::min<uint64_t>(free, keep);
    if (uint64_t more = 0; draft) {
        if (!basalt::oldgpu::Dflash2::need(drafter(s), more, err_)) return false;
        need += more;
    }
    return need <= room;
}

model::Result Model::plan(const model::LoadRequest& req, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    const auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "lfm3: " + e}; };
    if (req.paths.empty()) return fail("no model path");
    if (req.sessions > 1) return {model::Status::Refused, "lfm3: one slot only on this card"};
    if (req.vision) return fail("--vision: a text model");
    if (!open_pack(req.paths.front(), pack_, err_)) return fail(err_);
    const Geometry& g = pack_.geo;
    desc_.arch = kArch;
    desc_.n_layers = g.n_layers, desc_.n_embd = g.n_embd, desc_.n_vocab = g.n_vocab, desc_.context_length = g.context_length;
    context_ = req.max_context > 0 ? req.max_context : kContext;
    if (g.context_length > 0 && context_ > g.context_length)
        return fail("--max-context " + std::to_string(context_) + " is over the model's " + std::to_string(g.context_length));
    auto map = platform::MappedFile::open_ro(req.paths.front(), &err_);
    if (!map) return fail(err_);
    map_ = std::move(*map);
    uint64_t need = 0, room = 0;
    bool draft = req.draft && g.draft.layers > 0 && req.spec > 1;
    if (draft && !fits(req, context_, true, need, room)) {
        if (!err_.empty()) return fail(err_);
        basalt::log::warn("basalt lfm3", "no room for the drafter beside the model: decoding without it");
        draft = false;
    }
    if (!draft && !fits(req, context_, false, need, room)) {
        if (!err_.empty()) return fail(err_);
        const int64_t longest = basalt::oldgpu::largest_to_fit(1024, context_, [&](int64_t context) {
            uint64_t n = 0, r = 0;
            return fits(req, context, false, n, r);
        });
        return fail("a context of " + std::to_string(context_) + " needs " + gib(need) + " and " + gib(room) + " are free" +
                    (longest > 0 ? "; --max-context " + std::to_string(longest) + " is the most that fits" : "; no context fits"));
    }
    Stage::Setup s = setup(req, context_);
    if (draft) s.window = std::min(kWindow, s.chunk);
    chunk_ = s.chunk, window_ = std::clamp(req.spec, 1, s.window), lookup_ = s.window;
    quick_ = draft && s.half_cores;
    stage_ = std::make_unique<Stage>();
    if (!stage_->open(s, err_)) return fail(err_);
    basalt::log::info("basalt lfm3", "card %d: %d layers and the head, context %lld, fp16 KV %s, %s in all", s.device, g.n_layers, static_cast<long long>(context_),
                      gib(stage_->kv_bytes()).c_str(), gib(need).c_str());
    if (draft) {
        drafter_ = std::make_unique<basalt::oldgpu::Dflash2>();
        if (!drafter_->open(drafter(s), err_)) return fail(err_);
        basalt::log::info("basalt lfm3", "drafter: DFlash 2, %d layers, blocks of %d, %s", g.draft.layers, g.draft.block, gib(drafter_->bytes()).c_str());
    }
    return {};
}

model::Result Model::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (!stage_) return {model::Status::Error, "lfm3: the model is not planned"};
    sessions.push_back(model::make_conversation_session(*this, "fp16"));
    return {};
}

bool Model::feed(const int32_t* tokens, int n, bool prompt) {
    if (n < 1 || n > chunk_ || pos_ + n > context_ || (!prompt && n > lookup_)) return err_ = "a feed outside the chunk or the context", false;
    const bool cores = prompt ? long_ : quick_;
    Stage::Tap tap;
    if (drafter_) {
        const core::OnDevice on(stage_->device());
        if (!drafter_->begin(n, cores, nullptr, nullptr, 0, err_)) return false;
        tap = [this, cores](int l, const float* x, int rows, std::string& err) {
            const std::vector<int>& at = pack_.geo.draft.targets;
            const auto it = std::find(at.begin(), at.end(), l);
            return it == at.end() || drafter_->tap(static_cast<int>(it - at.begin()), x, 0, rows, cores, nullptr, 0, err);
        };
    }
    if (!stage_->forward(tokens, n, pos_, cores, tap, err_) || (drafter_ && !drafter_->commit(n, pos_, cores, err_))) return false;
    pos_ += n;
    last_rows_ = n;
    head_row_ = 0, head_rows_ = prompt ? 0 : n;
    return prompt || stage_->head(0, n, err_, quick_);
}

bool Model::keep(int64_t position) {
    if (position == pos_) return true;
    if (position > pos_ || position <= pos_ - last_rows_) return err_ = "position " + std::to_string(position) + " is not in the last window, which ends at " + std::to_string(pos_), false;
    last_rows_ -= static_cast<int>(pos_ - position);
    pos_ = position;
    return true;
}

bool Model::draft(int32_t anchor, int n, const std::function<bool(int, int)>&, int32_t* ids, float* chance, int& made) {
    n = std::clamp(n, 0, static_cast<int>(std::clamp<int64_t>(context_ - pos_ - 1, 0, drafter_->drafts())));
    return drafter_->draft(anchor, pos_, n, ids, chance, made, err_);
}

void Model::running_state(core::RunningState& s) const {
    stage_->rings(s.regions);
    if (drafter_) drafter_->rings(s.regions);
    s.stream = stage_->stream();
}

bool Model::have_head(int row) {
    if (row < 0 || row >= last_rows_) return err_ = "logits of a row that was not fed", false;
    if (row >= head_row_ && row < head_row_ + head_rows_) return true;
    head_row_ = row, head_rows_ = 1;
    return stage_->head(row, 1, err_);
}

bool Model::logits(int row, std::vector<float>& out) {
    out.resize(static_cast<size_t>(pack_.geo.n_vocab));
    return have_head(row) && stage_->logits(row - head_row_, out.data(), err_);
}

bool Model::shortlist(int row, int n, float temperature, model::ShortList& out) {
    return have_head(row) && stage_->shortlist(row - head_row_, n, temperature, out, err_);
}

std::vector<model::ConversationCells> Model::cells(int64_t positions) const {
    std::vector<model::ConversationCells> all;
    const Geometry& g = pack_.geo;
    const size_t row = static_cast<size_t>(g.n_kv) * static_cast<size_t>(g.hd) * sizeof(uint16_t);
    for (const gqa::Cells& c : stage_->full_cells()) all.push_back(basalt::oldgpu::cells_of(stage_->device(), positions, g.n_kv, g.hd, {{c.k, row}, {c.v, row}}));
    return all;
}

bool Model::copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) {
    return device == stage_->device() && basalt::oldgpu::copy_cells(device, stage_->stream(), to, from, bytes, to_host);
}

}  // namespace basalt::models::lfm3::oldgpu
