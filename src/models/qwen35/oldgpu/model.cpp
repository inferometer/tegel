// src/models/qwen35/oldgpu/model.cpp - see model.hpp.
#include "models/qwen35/oldgpu/model.hpp"

#include "backend/common/lowbit_decode.hpp"
#include "backend/common/lowbit_geometry.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/vision/preprocess.hpp"
#include "models/qwen35/meta.hpp"
#include "oldgpu/cells.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <thread>
#include <utility>

namespace basalt::models::qwen35::oldgpu {
namespace {

constexpr int64_t kContext = 16384;      // without --max-context
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
/// What the driver takes beside the stage's own memory: the kernels at their first launch.
constexpr uint64_t kKernels = 192ull << 20;

std::string gib(uint64_t b) {
    char t[32];
    std::snprintf(t, sizeof t, "%.2f GiB", static_cast<double>(b) / kGiB);
    return t;
}

}  // namespace

Model::~Model() { cudaFreeHost(rows_h_); }

bool Model::place(const model::LoadRequest& req, std::vector<Stage::Setup>& setups) {
    const int layers = pack_.geo.n_layers;
    const uint64_t reserve = static_cast<uint64_t>(std::max(0, req.vram_reserve_given ? req.vram_reserve_mib : models::kQwen35Reserve.mib)) << 20;
    const std::vector<model::GpuCards::Card>& cards = req.gpus.cards;
    std::vector<int64_t> free;
    for (size_t i = 0; i < std::clamp<size_t>(cards.size(), 1, 2); ++i) {
        Stage::Setup s;
        s.pack = &pack_;
        s.device = cards.empty() ? 0 : cards[i].device;
        s.last = layers;
        s.context = context_, s.chunk = static_cast<int>(std::min<int64_t>(chunk_, context_)), s.window = window_;
        s.threads = req.pool_workers;
        setups.push_back(s);
        const core::OnDevice on(s.device);
        size_t f = 0, all = 0;
        if (const cudaError_t e = cudaMemGetInfo(&f, &all); e != cudaSuccess) return err_ = std::string("free memory: ") + cudaGetErrorString(e), false;
        free.push_back(static_cast<int64_t>(f) - static_cast<int64_t>(reserve + kKernels));
    }
    const bool cores = core::devices_tensor_cores({setups.front().device, setups.back().device});
    for (Stage::Setup& s : setups) s.half_cores = cores;
    /// The bytes setup i leaves free on its card, below 0 when it does not fit.
    const auto left = [&](size_t i, int64_t& out) {
        const uint64_t need = Stage::need(setups[i], err_);
        out = free[i] - static_cast<int64_t>(need);
        return need > 0;
    };
    if (setups.size() > 1) {
        const auto cut = [&](int at) { setups[0].last = setups[1].first = at; };
        if (req.gpus.given.size() == 2) {
            cut(std::clamp(static_cast<int>(std::lround(req.gpus.given[0] * layers)), 1, layers - 1));
        } else {   // where the first card leaves no more free than the second
            int lo = 1, hi = layers - 1;
            while (lo < hi) {
                int64_t a = 0, b = 0;
                cut((lo + hi) / 2);
                if (!left(0, a) || !left(1, b)) return false;
                if (a > b) lo = (lo + hi) / 2 + 1;
                else hi = (lo + hi) / 2;
            }
            cut(lo);
        }
        two_cards_ = "split:" + std::to_string(setups[0].last) + "/" + std::to_string(layers);
    }
    // the fewest MLPs in host memory with which each card holds the rest
    for (size_t i = 0; i < setups.size(); ++i) {
        Stage::Setup& s = setups[i];
        int64_t room = 0;
        if (!left(i, room)) return false;
        if (room >= 0) continue;
        int lo = 1, hi = s.last - s.first;
        s.hosted = hi;
        if (!left(i, room)) return false;
        if (room < 0)
            return err_ = "card " + std::to_string(s.device) + " lacks " + gib(static_cast<uint64_t>(-room)) + " for layers " + std::to_string(s.first) + " to " + std::to_string(s.last - 1) +
                          " with a context of " + std::to_string(context_) + ", with every MLP in host memory; a smaller --max-context takes less", false;
        while (lo < hi) {
            s.hosted = (lo + hi) / 2;
            if (!left(i, room)) return false;
            if (room < 0) lo = s.hosted + 1;
            else hi = s.hosted;
        }
        s.hosted = lo;
    }
    return true;
}

model::Result Model::plan(const model::LoadRequest& req, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) try {
    const auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "qwen35: " + e}; };
    if (req.paths.empty()) return fail("no model path");
    if (req.sessions > 1) return {model::Status::Refused, "qwen35: one slot only on this card"};
    pack_.file = std::make_unique<GgufFile>(req.paths.front());
    for (const TensorInfo& t : pack_.file->tensors()) pack_.tensors[t.name] = &t;
    pack_.geo = geometry(*pack_.file, err_);
    if (!err_.empty()) return fail(err_);
    desc_ = describe_meta(*pack_.file);
    const int64_t longest = pack_.geo.context_length;
    context_ = req.max_context > 0 ? req.max_context : longest > 0 ? std::min(kContext, longest) : kContext;
    if (longest > 0 && context_ > longest) return fail("--max-context " + std::to_string(context_) + " is over the model's " + std::to_string(longest));
    if (req.draft && req.spec > 1 && pack_.find("mtp.fc.weight") != nullptr) window_ = std::min(req.spec, Stage::kWindow);

    std::vector<Stage::Setup> setups;
    if (!place(req, setups)) return fail(err_);
    if (chunk_ < kLongChunk && std::any_of(setups.begin(), setups.end(), [](const Stage::Setup& s) { return s.hosted > 0; })) {
        chunk_ = kLongChunk, setups.clear();
        if (!place(req, setups)) return fail(err_);
    }
    const size_t row = static_cast<size_t>(pack_.geo.n_embd);
    if (const cudaError_t e = cudaHostAlloc(reinterpret_cast<void**>(&rows_h_), static_cast<size_t>(chunk_) * row * 4 * (window_ > 1 ? 2 : 1), cudaHostAllocPortable); e != cudaSuccess)
        return fail(std::string("page-locked memory: ") + cudaGetErrorString(e));
    for (const Stage::Setup& s : setups) {
        stages_.push_back(std::make_unique<Stage>());
        if (!stages_.back()->open(s, err_)) return fail(err_);
        basalt::log::info("basalt qwen35", "card %d: layers %d to %d, %d of their MLPs in host memory, context %lld, fp16 KV %s%s", s.device, s.first, s.last - 1, s.hosted,
                          static_cast<long long>(context_), gib(stages_.back()->kv_bytes()).c_str(), s.window > 1 && s.last == pack_.geo.n_layers ? ", the drafter" : "");
    }
    good_to_ = context_;
    if (req.vision && !open_pictures(req.paths.front())) return fail(err_);
    if (split() && !behind_.open(static_cast<size_t>(chunk_) * row * (window_ > 1 ? 2 : 1), [this](const float* in, int rows, int64_t pos, std::string& err) { return read(in, rows, pos, err); }, err_))
        return fail(err_);
    return {};
} catch (const std::exception& e) {
    return {model::Status::Error, std::string("qwen35: ") + e.what()};
}

model::Result Model::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (stages_.empty()) return {model::Status::Error, "qwen35: the model is not planned"};
    sessions.push_back(model::make_conversation_session(*this, "fp16"));
    return {};
}

bool Model::reset() {
    std::string dropped;   // a failed prompt's state goes with it
    if (split()) (void) behind_.settle(dropped);
    err_.clear();
    if (!end_region()) return false;
    pos_ = 0, fed_rows_ = 0;
    pics_.clear();
    for (const auto& s : stages_)
        if (!s->reset(err_)) return false;
    return true;
}

bool Model::embed(const int32_t* tokens, int n, float* out) {
    namespace lowbit = backend::lowbit;
    const TensorInfo* t = pack_.find("token_embd.weight");
    const int E = pack_.geo.n_embd;
    const auto type = static_cast<backend::QuantFormat>(t != nullptr ? t->type : 0);
    int elems = 0, bytes = 0;
    if (t == nullptr || !lowbit::geometry(type, elems, bytes) || E % elems != 0 || t->elements() != static_cast<uint64_t>(E) * static_cast<uint64_t>(pack_.geo.n_vocab))
        return err_ = "token_embd.weight is missing or of a type this runtime does not read", false;
    const uint8_t* base = pack_.file->tensor_data(*t);
    const size_t row = static_cast<size_t>(E / elems) * static_cast<size_t>(bytes);
    for (int r = 0; r < n; ++r) {
        if (tokens[r] < 0 || tokens[r] >= pack_.geo.n_vocab) return err_ = "token " + std::to_string(tokens[r]) + " is outside the vocabulary", false;
        const uint8_t* from = base + static_cast<size_t>(tokens[r]) * row;
        float* to = out + static_cast<size_t>(r) * static_cast<size_t>(E);
        if (type == backend::QuantFormat::BF16)
            for (int i = 0; i < E; ++i) to[i] = lowbit::bf16_to_f32(lowbit::ld16(from + 2 * i));
        else
            for (int i = 0; i < E; ++i) to[i] = lowbit::decode_elem(type, from + i / elems * bytes, i % elems);
    }
    return true;
}

bool Model::read(const float* in, int rows, int64_t pos, std::string& err) {
    Stage& s = last();
    const float* tokens = in + static_cast<size_t>(rows) * static_cast<size_t>(pack_.geo.n_embd);
    const int pending = window_ > 1 ? static_cast<int>(pos - s.followed()) : 0;   // the position before the chunk's
    if (pending > 0 && !s.follow(tokens, 1, Stage::Rows::window, err)) return false;
    if (!s.take(in, rows, err) || !s.forward(rows, pos, how_, err)) return false;
    if (window_ > 1 && rows > 1 && !s.follow(tokens + pack_.geo.n_embd, rows - 1, how_, err)) return false;
    return s.drain(err);
}

bool Model::catch_up(int32_t token) {
    Stage& s = last();
    const int rows = static_cast<int>(pos_ - s.followed());
    if (rows <= 0) return true;
    // the tokens after the last window's rows, then the one at position()
    int32_t next[Stage::kWindow];
    for (int i = 0; i + 1 < rows; ++i) next[i] = window_tokens_[s.followed() + 1 + i - fed_pos_];
    next[rows - 1] = token;
    few_h_.resize(static_cast<size_t>(rows) * static_cast<size_t>(pack_.geo.n_embd));
    return embed(next, rows, few_h_.data()) && s.follow(few_h_.data(), rows, Stage::Rows::window, err_);
}

bool Model::feed(const int32_t* tokens, int n, bool prompt) {
    err_.clear();
    if (n < 1 || n > (prompt ? chunk_ : window_) || pos_ + n > context_) return err_ = "a feed outside the chunk or the context", false;
    if (!end_region() || (!prompt && !settle())) return false;
    if (!note_pictures(pos_, n, prompt) || !place_rows(pos_ + n)) return false;
    const size_t E = static_cast<size_t>(pack_.geo.n_embd), values = static_cast<size_t>(n) * E;
    const bool drafting = window_ > 1;
    // a prompt's later chunks leave one cell open, which read() fills
    if (drafting && !(prompt && fed_prompt_) && (!settle() || !catch_up(tokens[0]))) return false;
    Stage& s = *stages_.front();
    const bool seen = prompt && !spans_.empty();
    if (seen) {   // a picture's cells take their rows below, whatever token stands there
        text_ids_.assign(tokens, tokens + n);
        for (int i = 0; i < n; ++i)
            if (picture_row(pos_ + i) != nullptr) text_ids_[static_cast<size_t>(i)] = 0;
    }
    if (!s.drain(err_) || !embed(seen ? text_ids_.data() : tokens, n, rows_h_)) return false;   // the last chunk may still read rows_h_
    for (int i = 0; seen && i < n; ++i)
        if (const float* row = picture_row(pos_ + i)) std::copy_n(row, E, rows_h_ + static_cast<size_t>(i) * E);
    if (split()) {
        if (!s.take(rows_h_, n, err_) || !s.forward(n, pos_, prompt ? how_ : Stage::Rows::window, err_)) return false;
        float* across = behind_.buffer(err_);
        if (across == nullptr || !s.give(across, n, err_)) return false;
        if (prompt) {
            if (drafting) std::copy_n(rows_h_, values, across + values);
            behind_.queue(n, pos_);
        } else if (!last().take(across, n, err_) || !last().forward(n, pos_, Stage::Rows::window, err_)) {
            return false;
        }
    } else if (prompt) {
        if (drafting) std::copy_n(rows_h_, values, rows_h_ + values);
        if (!read(rows_h_, n, pos_, err_)) return false;
    } else if (!s.take(rows_h_, n, err_) || !s.forward(n, pos_, Stage::Rows::window, err_)) {
        return false;
    }
    if (!prompt) {
        std::copy_n(tokens, n, window_tokens_);
        if (!last().heads(best_, err_)) return false;
    }
    fed_pos_ = pos_, fed_rows_ = n, fed_prompt_ = prompt;
    pos_ += n;
    return true;
}

bool Model::logits(int row, std::vector<float>& out) {
    if (row < 0 || row >= fed_rows_) return err_ = "logits of a row that was not fed", false;
    out.resize(static_cast<size_t>(pack_.geo.n_vocab));
    return last().logits(row, fed_prompt_, out.data(), err_);
}

bool Model::likeliest(int row, int32_t& token) {
    if (row < 0 || row >= fed_rows_) return err_ = "a token of a row that was not fed", false;
    token = fed_prompt_ ? -1 : best_[row];
    return true;
}

bool Model::keep(int64_t position) {
    err_.clear();
    if (position == pos_) return true;
    const int64_t rows = position - fed_pos_;
    if (fed_prompt_ || rows < 1 || rows >= fed_rows_) return err_ = "a position outside the last window", false;
    for (const auto& s : stages_)
        if (!s->keep(static_cast<int>(rows), err_)) return false;
    pos_ = position;
    return true;
}

bool Model::draft(int32_t anchor, int n, const std::function<bool(int, int)>& need, int32_t* ids, float* chance, int& made) {
    made = 0;
    err_.clear();
    if (!settle()) return false;
    Stage& s = last();
    n = static_cast<int>(std::min<int64_t>(n, context_ - pos_ - 1));
    if (window_ < 2 || pos_ == 0 || n < 1 || s.followed() >= pos_) return true;
    if (!catch_up(anchor)) return false;
    for (;;) {
        if (!s.drafted(ids[made], chance[made], err_)) return false;
        if (++made == n || !need(made, n)) return true;
        few_h_.resize(static_cast<size_t>(pack_.geo.n_embd));
        if (!embed(ids + made - 1, 1, few_h_.data()) || !s.chain(few_h_.data(), pos_ - 1 + made, err_)) return false;
    }
}

void Model::restored(int64_t position) {
    (void) end_region();
    pos_ = position, fed_rows_ = 0;
    drop_pictures(position);
    for (const auto& s : stages_) s->restored(position);
}

/// The state's own pictures, those that start below it.
void Model::restored_head(const uint8_t* head) {
    if (pictures_head() != 0) basalt::oldgpu::read_pictures(head, pos_, pics_);
}

void Model::running_state(core::RunningState& s) const {
    stages_.front()->running_state(s.regions);
    s.stream = stages_.front()->stream();
    if (split()) {
        last().running_state(s.peer_regions);
        s.peer_stream = last().stream();
        s.peer_device = last().device();
    }
    if (pictures_head() == 0) return;
    // the conversation's pictures: a state's positions follow from them
    s.head.resize(pictures_head());
    basalt::oldgpu::write_pictures(pics_, s.head.data());
}

std::vector<model::ConversationCells> Model::cells(int64_t positions) const {
    std::vector<model::ConversationCells> all;
    constexpr size_t kRow = basalt::oldgpu::attention::kDim * sizeof(uint16_t);
    for (const auto& s : stages_)
        for (const basalt::oldgpu::attention::Cache& c : s->caches())
            all.push_back(basalt::oldgpu::cells_of(s->device(), positions, 1, basalt::oldgpu::attention::kDim, {{c.k, kRow}, {c.v, kRow}}));
    return all;
}

bool Model::copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) {
    if (!end_region()) return false;
    for (const auto& s : stages_)
        if (s->device() == device) return basalt::oldgpu::copy_cells(device, s->stream(), to, from, bytes, to_host);
    return false;
}

model::WeightPlaces Model::weight_places() const {
    model::WeightPlaces w;
    for (const auto& s : stages_) w.trunk_host += s->hosted_bytes();
    if (const TensorInfo* t = pack_.find("token_embd.weight")) w.trunk_host += tensor_payload_bytes(*t);
    return w;
}

// ---- pictures ----------------------------------------------------------------------------------------------------------

bool Model::open_pictures(const std::string& path) {
    core::ModelFile file;
    std::string why;
    if (!file.open(path, why)) return err_ = "--vision: " + path + " is no pack with a vision tower (" + why + "); attach one with tools/convert/convert.py --mmproj FILE --into PACK", false;
    const core::OnDevice on(stages_.front()->device());
    const unsigned cores = std::thread::hardware_concurrency();
    if (!pictures_.open(file.range("vision/mmproj"), "qwen3vl_merger", pack_.geo.n_embd, core::device_tensor_cores(), static_cast<int>(std::max(1u, cores / 2)), why))
        return err_ = "--vision: " + why, false;
    vision_ = true;
    basalt::log::info("basalt qwen35", "pictures: the vision tower waits in RAM (%s page-locked); a picture's encoder takes free memory of card %d or the end of its KV cache",
                      gib(pictures_.host_bytes()).c_str(), stages_.front()->device());
    return true;
}

bool Model::end_region() {
    if (!lost_.empty()) return err_ = lost_, false;
    if (stages_.empty() || !stages_.front()->lent()) return true;
    const core::OnDevice on(stages_.front()->device());
    pictures_.done();
    if (stages_.front()->give_back(lost_)) return true;
    return err_ = lost_, false;
}

bool Model::encode_canvas(const std::vector<float>& patches, vision::Size canvas, std::vector<float>& rows) {
    err_.clear();
    if (!pictures_.opened()) return err_ = "this engine encodes no pictures: start it with --vision", false;
    if (!lost_.empty()) return err_ = lost_, false;
    if (!settle()) return false;
    Stage& s = *stages_.front();
    const core::OnDevice on(s.device());
    std::string why;
    // one region for a request's pictures: a second, larger picture gives the first one's back before it asks
    const auto room = [&](uint64_t bytes) { return end_region() ? s.lend(bytes, kSpare, pos_) : nullptr; };
    if (pictures_.encode(patches, canvas, room, rows, why)) return true;
    (void) end_region();
    return err_ = why, false;
}

bool Model::encode_picture(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    vision::Image img;
    std::vector<uint8_t> alpha;
    if (!vision::decode_image(data, bytes, img, err_, vision::kMaxImagePixels, &alpha)) return false;
    vision::over_white(img, alpha);
    const vision::Geometry geo;   // the processor's limits, as Basalt's runtime of the model takes them (dense/session_prompt.cpp)
    const vision::Size sz = vision::fit_size(img.w, img.h, geo);
    std::vector<float> planar, patches;
    vision::normalize_planar(vision::to_canvas(img, sz), planar);
    vision::patchify(planar, sz, geo, patches);
    if (!encode_canvas(patches, sz, rows)) return false;
    n_rows = static_cast<int>(rows.size() / static_cast<size_t>(pack_.geo.n_embd));
    grid = {sz.w / (geo.patch * geo.merge), sz.h / (geo.patch * geo.merge)};
    return true;
}

bool Model::encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) { return encode_canvas(patches, vision::Size{w, h}, rows); }

bool Model::note_pictures(int64_t from, int n, bool prompt) {
    drop_pictures(from);
    if (!prompt) return true;
    for (const model::PrefillImageSpan& sp : spans_) {
        if (sp.pos < from || sp.pos >= from + n || sp.n_rows <= 0) continue;
        if (static_cast<int>(pics_.size()) >= kMostPictures) return err_ = "the conversation holds " + std::to_string(kMostPictures) + " pictures already", false;
        pics_.push_back({static_cast<int32_t>(sp.pos), sp.n_rows, sp.grid.nx, sp.grid.ny});
    }
    return true;
}

const float* Model::picture_row(int64_t cell) const {
    for (const model::PrefillImageSpan& sp : spans_)
        if (cell >= sp.pos && cell < sp.pos + sp.n_rows && sp.rows != nullptr) return sp.rows + (cell - sp.pos) * pack_.geo.n_embd;
    return nullptr;
}

/// The rows from the first cell that another list of pictures placed otherwise are made again, a step ahead; without
/// pictures they are a text's again. A text's row is cos and sin of position x theta^(-pair / pairs), as Stage::buffers
/// makes it, so a cell without pictures before it gets the bits it had.
bool Model::place_rows(int64_t to) {
    if (pics_.empty() && table_pics_.empty()) return true;
    size_t same = 0;
    while (same < pics_.size() && same < table_pics_.size() && pics_[same] == table_pics_[same]) ++same;
    if (same < pics_.size() || same < table_pics_.size()) {
        int64_t first = context_;
        if (same < pics_.size()) first = std::min<int64_t>(first, pics_[same].start);
        if (same < table_pics_.size()) first = std::min<int64_t>(first, table_pics_[same].start);
        good_to_ = std::min(good_to_, first);
        table_pics_ = pics_;
    }
    // the drafter's cells lie past the window's
    const int64_t from = good_to_, need = std::min(context_, to + Stage::kWindow + 1);
    if (!pics_.empty() && from >= need) return true;
    const int64_t end = pics_.empty() ? dirty_to_ : std::min(context_, need + kTableStep);
    if (end > from) {
        if (!settle()) return false;   // a chunk still read behind this one keeps its angles
        const kernels::RopeSpec& rope = pack_.geo.rope;
        const int half = rope.rot / 2;
        turn_rows_.resize(static_cast<size_t>(end - from) * static_cast<size_t>(half) * 2);
        std::vector<int64_t> at(static_cast<size_t>(end - from) * 3);
        basalt::oldgpu::picture_positions(pics_, from, end, at.data());
        for (int i = 0; i < half; ++i) {
            const double step = std::pow(static_cast<double>(rope.theta), -static_cast<double>(i) / half);
            const int axis = std::clamp<int>(rope.axis[i], 0, 2);
            for (int64_t c = 0; c < end - from; ++c) {
                const double p = static_cast<double>(std::min<int64_t>(at[static_cast<size_t>(c) * 3 + static_cast<size_t>(axis)], context_ - 1));
                float* const out = turn_rows_.data() + (static_cast<size_t>(c) * static_cast<size_t>(half) + static_cast<size_t>(i)) * 2;
                out[0] = static_cast<float>(std::cos(p * step)), out[1] = static_cast<float>(std::sin(p * step));
            }
        }
        for (const auto& s : stages_)
            if (!s->turns(from, end, turn_rows_.data(), err_)) return false;
    }
    if (pics_.empty()) good_to_ = context_, dirty_to_ = 0;
    else good_to_ = end, dirty_to_ = std::max(dirty_to_, end);
    return true;
}

std::vector<model::ModelSession::CardKv> Model::card_kv() const {
    std::vector<model::ModelSession::CardKv> v;
    for (const auto& s : stages_) v.push_back({s->device(), s->kv_bytes()});
    return v;
}

}  // namespace basalt::models::qwen35::oldgpu
