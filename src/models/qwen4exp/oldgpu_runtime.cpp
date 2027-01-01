// src/models/qwen4exp/oldgpu_runtime.cpp - Qwen4 old-GPU text runtime (one card or a layer split over two, single slot).
//
// This is the model-owned forward loop for old GPUs, behind the command line (generate) and the server
// (oldgpu_session.hpp).  It deliberately does not touch the upstream Blackwell
// prefill/decode/capture machinery: dense weights go through the old-GPU codec (resolve_weight -> device form),
// every Qwen4-specific block goes through the model extension ops (backend_ext.hpp), routed experts run on the card
// where the VRAM tier holds them and through OpTable::cpu(CpuExpertOps) over the mapped `experts` section otherwise, the PLE n-gram rows are gathered from the mapped
// `gguf` section on the host, and the final head logits are sampled on the host (greedy baseline + simple sampling).
//
// A short prompt part read through the rows' path (feed): the idea is Basalt's, which reads such a part through its decode
// windows (Basalt-Ampere 4aaccf2ab, MIT); the code is this runtime's own.
//
// Layout sources for the pack sections, tensor names and Qwen4 semantics:
//   * include/basalt/models/qwen4exp/backend_ext.hpp (ops contracts + QSA/GDN/HC/PLE/shared layouts),
//   * src/models/qwen4exp/load/{engine_run,model,weights,layer_plan}.cpp,
//   * src/models/qwen4exp/decode/{layer_run,layer_ops}.cpp and prefill/{layer,gdn,qsa,ple}.cpp,
//   * tools/convert/model_sections.py (dense.index / experts / experts.layout),
//   * include/basalt/models/qwen4exp/kernels/{ngram,rope}.hpp (host n-gram hash + float64 rope table).
#include "basalt/models/qwen4exp/oldgpu_runtime.hpp"
#include "basalt/models/qwen4exp/oldgpu_plan.hpp"

#if defined(BASALT_TEGEL_OLDGPU)

#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/models/qwen4exp/backend_ext.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/rope.hpp"
#include "models/qwen4exp/cli/options.hpp"
#include "models/qwen4exp/cli/report.hpp"
#include "models/qwen4exp/backend_ext_prompt.hpp"
#include "models/qwen4exp/backend_ext_prompt_qsa.hpp"
#include "models/qwen4exp/host_routing.hpp"
#include "models/qwen4exp/host_rows.hpp"
#include "model/conversation_slots.hpp"
#include "model/host_sampler.hpp"
#include "models/qwen4exp/oldgpu_expert_flights.hpp"
#include "models/qwen4exp/oldgpu_help_rule.hpp"
#include "models/qwen4exp/oldgpu_history.hpp"
#include "models/qwen4exp/oldgpu_host_experts.hpp"
#include "models/qwen4exp/oldgpu_prompt_rows.hpp"
#include "models/qwen4exp/oldgpu_session.hpp"
#include "models/qwen4exp/oldgpu_table_check.hpp"
#include "models/qwen4exp/oldgpu_unread.hpp"
#include "models/qwen4exp/oldgpu_windows.hpp"
#include "oldgpu/block_pack.hpp"
#include "oldgpu/block_span.hpp"
#include "oldgpu/card_clock.hpp"
#include "oldgpu/card_rates.hpp"
#include "oldgpu/cell_copies.hpp"
#include "oldgpu/dflash2.hpp"
#include "oldgpu/picture_positions.hpp"
#include "oldgpu/pictures.hpp"
#include "oldgpu/host_share.hpp"
#include "oldgpu/head_shortlist.hpp"
#include "oldgpu/q16_rows.hpp"
#include "oldgpu/row_experts_int16.hpp"
#include "oldgpu/miss_share.hpp"
#include "oldgpu/pack_form.hpp"
#include "oldgpu/parts.hpp"
#include "oldgpu/read_stop.hpp"
#include "oldgpu/row_experts.hpp"
#include "oldgpu/side_queues.hpp"
#include "oldgpu/top_logits.hpp"
#include "basalt/spec/draft_policy.hpp"
#include "program/cli/tokens.hpp"
#include "oldgpu/file_stream.hpp"
#include "oldgpu/growing_kv.hpp"
#include "oldgpu/one_on_card.hpp"
#include "oldgpu/ram_experts.hpp"
#include "basalt/program/conv_cache.hpp"
#include "models/qwen4exp/meta.hpp"
#include "basalt/backend/device.hpp"
#include "basalt/backend/plan.hpp"
#include "basalt/backend/stages/cpu.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/invalid_number.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_store.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/expert_heat.hpp"
#include "basalt/core/layer_cut.hpp"
#include "basalt/core/expert_uploads.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/ram_table.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/bf16_bits.hpp"
#include "backend/common/cpu_expert_run.hpp"
#include "backend/common/lowbit_decode.hpp"
#include "backend/common/weight_memory.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/model/rope_flags.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/vision_geometry.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <thread>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::oldgpu {
namespace {

using backend::QuantFormat;
using basalt::oldgpu::in_parts;
using basalt::oldgpu::MissShare;
using backend::TensorRole;
using backend::WeightPlan;
using basalt::oldgpu::kMostTop;
using basalt::oldgpu::on_thread;
using basalt::oldgpu::top_room;
using basalt::oldgpu::TopLogit;
using namespace backend_ext;

const char* cuda_text(cudaError_t e) {
    const char* s = cudaGetErrorString(e);
    return s != nullptr ? s : "unknown CUDA error";
}

constexpr int64_t kQsaPageSize = 4;
constexpr int64_t kLongAnswer = 64;             ///< tokens; a shorter one beside a long chat does not pay for the experts' room: 73 us each way for 2 MiB

// --decode-timing: wall time per stage.  Each mark waits for the stream, so the total is slower than an untimed run.
enum Stage : int { kStagePle, kStageHc, kStageGdn, kStageQsa, kStageRouter, kStageShared, kStageExperts, kStageHead, kStageHost, kStageDraft, kStageCount };
constexpr const char* kStageNames[kStageCount] = {"ple", "hc", "gdn", "qsa", "router", "shared", "experts", "head", "host", "draft"};

// One meta.tensors entry (offsets in `meta.tensors` are relative to the gguf section).
struct MetaTensor {
    int type_id = -1;
    QuantFormat fmt = QuantFormat::Unknown;
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t row_bytes = 0;
    uint64_t bytes = 0;
    const uint8_t* data = nullptr;   // in the mapped pack
    const uint8_t* scales = nullptr;   // where the pack has int8 or FP8 rows (`data`) with a scale each: stored() makes `fmt` of them
};

struct DenseRow {
    int kind = 0;
    uint64_t src_off = 0;
    uint64_t src_bytes = 0;
    const uint8_t* data = nullptr;   // in the mapped pack; null for a native row
    uint64_t dst_bytes = 0;
    int64_t ne0 = 0;
    int64_t ne1 = 0;
};

struct ExpertLayoutRow {
    QuantFormat gate_fmt = QuantFormat::Unknown, up_fmt = QuantFormat::Unknown;
    QuantFormat down_fmt = QuantFormat::Unknown;
    uint64_t offset = 0;       // inside the experts section
    uint64_t blob_bytes = 0;   // one expert: [gate_up][down][NVFP4's scales]
    uint64_t gate_bytes = 0;
    uint64_t gu_bytes = 0;     // gate_up bytes inside one blob
    uint64_t down_bytes = 0;
    uint64_t scale_bytes = 0;  // the FP32 scales {gate, up, down, 0} behind an NVFP4 expert's down rows
    bool mixed() const { return gate_fmt != up_fmt; }
};

/// The routing of every row.
bool router_topk_host(const float* logits, int rows, int n_expert, int top_k, bool renorm, std::vector<int32_t>& ids,
                      std::vector<float>& weights, std::string& err) {
    const size_t slots = static_cast<size_t>(std::max(rows, 0)) * static_cast<size_t>(std::max(top_k, 0));
    ids.assign(slots, 0);
    weights.assign(slots, 0.0f);
    return in_parts(rows, err, [&](int from, int to, std::string& e) {
        return router_topk_rows(logits, from, to - from, n_expert, top_k, renorm, ids, weights, e);
    });
}

bool row_bytes_for_format(QuantFormat fmt, int64_t cols, int64_t& row_bytes, std::string& err) {
    int elems = 0, bbytes = 0;
    if (cols <= 0 || !backend::quant_block_geometry(fmt, elems, bbytes) || elems <= 0 || bbytes <= 0) {
        err = std::string("no block geometry for format ") + backend::quant_format_name(fmt);
        return false;
    }
    if (cols % elems != 0) {
        err = std::string("width is not whole blocks for ") + backend::quant_format_name(fmt);
        return false;
    }
    row_bytes = (cols / elems) * bbytes;
    return true;
}

// The complete old-GPU Qwen4 runtime for one single-slot session.
class OldGpuQwen4Runtime final : public model::Conversation, public model::ConversationSlots {
public:
    OldGpuQwen4Runtime(Options& o, core::ModelFile& model_file, const core::ModelGeometry& gm, int64_t n_vocab,
                       float model_eps, const Card& card)
        : o_(o),
          model_file_(model_file),
          gm_(gm),
          n_vocab_(n_vocab),
          eps_(model_eps),
          device_(*card.device),
          ext_(*card.ops),
          hi_(gm.n_layers) {}
    ~OldGpuQwen4Runtime() override {
        prompt_rows_.coming({});
        (void) join();
        next_.reset();
        const core::OnDevice on(dev_index_);
        cleanup();
    }

    OldGpuQwen4Runtime(const OldGpuQwen4Runtime&) = delete;
    OldGpuQwen4Runtime& operator=(const OldGpuQwen4Runtime&) = delete;

    /// Runs the model on this card, or with `next` its first layers here and the rest there.
    int run(std::unique_ptr<OldGpuQwen4Runtime> next, int64_t vram_context);

    // ConversationSlots: the conversations take turns
    bool select(int slot) override;
    int slots_rows() const override { return chats_.empty() ? 0 : kRowTokens; }
    bool windows_in_turn() const override { return true; }
    bool feed_slots(std::span<const model::SlotRows> rows) override;

    // Conversation
    int64_t vocab() const override { return n_vocab_; }
    int64_t max_context() const override { return o_.max_context; }
    int64_t position() const override { return position_; }
    bool reset() override;
    int feed_rows() const override { return static_cast<int>(plan_.rows > 0 ? plan_.rows : usual_rows_); }
    int block_rows() const override { return backend_ext::cuda::kPromptBlockRows; }
    int next_rows(int64_t left) const override;
    void reading(int64_t tokens, bool rounded) override { reading_ = tokens, rounded_ = rounded, read_from_ = -1, plan_ = plan_chunks(tokens); }
    void coming(std::span<const int32_t> tokens) override;
    bool hold(int64_t positions) override;
    bool refused() const override { return refused_; }
    void trim(int64_t positions) override;
    void no_logits() override { unread_.ask(); }
    bool feed(const int32_t* tokens, int n, bool prompt) override;
    bool settle() override;
    void stop_when(std::function<bool()> stop) override {
        for (OldGpuQwen4Runtime* r = this; r != nullptr; r = r->next_.get()) r->stop_.when(stop);
    }
    int every_window_to() const override { return backend_ext::kEveryRowCount; }
    int window_rows() const override { return windows_ ? std::min(o_.spec, kRowTokens) : 1; }
    int lookup_rows() const override { return copy_windows(window_rows(), copy_rows_).copies; }
    bool lookup_held() const override { return copy_windows(window_rows(), copy_rows_).held; }
    bool keep(int64_t position) override;
    bool keep_exact(int64_t position) override;
    bool drafts() const override { return !o_.mtp.empty(); }
    /// A server proposes the text that followed an earlier occurrence of the reply's last tokens: windows need no draft layer.
    bool lookup_drafts() const { return cli::oldgpu_lookup_windows(o_, lookup_measured_); }
    bool draft(int32_t anchor, int n, const std::function<bool(int, int)>& need, int32_t* ids, float* chance, int& made) override;
    bool logits(int row, std::vector<float>& out) override;
    bool likeliest(int row, int32_t& token) override;
    bool shortlist(int row, int n, float temperature, model::ShortList& out) override;
    void set_history(const int32_t* tokens, int64_t n) override;
    void running_state(core::RunningState& s) const override;
    bool saving() override;
    void restored_head(const uint8_t* head) override;
    std::string state_form() const override;
    void restored(int64_t position) override;
    bool sets_aside() const override { return keeps_before_; }
    void aside() override { aside_next_ = true; }
    void aside_state(core::RunningState& s) const override { state_of(s, true); }
    std::vector<model::ConversationCells> cells(int64_t positions) const override;
    int64_t pooled_cells() const override { return gm_.idx_block; }
    /// The page cache has a use for them only where the file system gives no other way to read them.
    uint64_t weights_in_file() const override {
        return (file_.reads().unbuffered() ? 0 : experts_in_file_) + (next_ != nullptr ? next_->weights_in_file() : 0);
    }
    bool copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) override;
    bool move_cells(std::span<const model::CellPiece> pieces, bool to_host) override;
    model::ModelSession::ExpertCounts expert_counts() const override;
    std::vector<model::ModelSession::CardExperts> card_experts() const override;
    double off_card_expert_share() const override;
    double draft_gain() const override;
    std::vector<model::ModelSession::CardKv> card_kv() const override;
    model::WeightPlaces weight_places() const override;
    const std::string& error() const override { return err_; }
    bool takes_pictures() const override { return o_.vision; }
    int32_t picture_token() const override { return static_cast<int32_t>(o_.image_pad_id); }
    bool encode_picture(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) override;
    bool reads_patches() const override { return pictures_.opened(); }
    bool encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) override;
    void pictures_done() override;
    void pictures(std::span<const model::PrefillImageSpan> spans) override { spans_ = spans; }

private:
    // Pictures. A picture's rows stand in for the embeddings of its cells' tokens, and its cells rotate by time, height
    // and width (oldgpu/picture_positions.hpp). The kernels read a cell's cos and sin at the cell's row of the table, so
    // with pictures in the conversation the rows from the first picture on hold those angles, pair by pair (pair i turns
    // by axis i % 3), and the kernels are the ones a text runs.
    using Picture = basalt::oldgpu::Picture;
    static constexpr int kMostPictures = core::kRunningMaxImages;
    static constexpr int64_t kTableStep = 4096;   // cells the table's rows are made ahead of a conversation with pictures
    std::vector<Picture> pics_;          // the conversation's, by position; a later card's are those of the chunk it was handed
    std::span<const model::PrefillImageSpan> spans_;   // of the read under way
    basalt::oldgpu::PatchPictures pictures_;           // the encoder, with --vision in the engine
    bool region_lent_ = false;           // the encoder has the tier's last places
    std::vector<float> h_cos_, h_sin_;   // the table as built, kept with --vision
    std::vector<float> cos_rows_, sin_rows_;
    std::vector<Picture> table_pics_;    // the pictures the card's table has rows for
    int64_t good_to_ = 0;                // the table's rows below this are those of table_pics_
    int64_t dirty_to_ = 0;               // the rows from this on are as built
    bool open_pictures();
    uint8_t* lend_region(uint64_t bytes);
    void end_region();
    bool note_pictures(int64_t from, int n, bool prompt);
    void drop_pictures(int64_t from) { std::erase_if(pics_, [&](const Picture& q) { return q.start >= from; }); }
    const float* picture_row(int64_t cell) const;
    bool place_rows(int64_t to);
    bool encode_canvas(const std::vector<float>& patches, basalt::vision::Size canvas, std::vector<float>& rows);
    size_t pictures_head() const { return o_.vision ? sizeof(int32_t) * (1 + 4 * static_cast<size_t>(kMostPictures)) : 0; }

    struct LayerRuntime {
        HcPlan hc_attn;
        HcPlan hc_ffn;
        bool is_qsa = false;
        int qsa_slot = -1;
        int gdn_slot = -1;
        GdnPlan gdn;

        // QSA layer plans/buffers
        QsaIndexPlan qsa_idx_plan;
        QsaSelectPlan qsa_sel_plan;
        QsaAttnPlan qsa_attn_plan;
        LinearPlan qsa_q_plan;
        LinearPlan qsa_k_plan;
        LinearPlan qsa_v_plan;
        LinearPlan qsa_o_plan;
        LinearPlan qsa_idx_k_plan;
        LinearPlan qsa_idx_q_plan;
        const float* qsa_q_norm = nullptr;
        const float* qsa_k_norm = nullptr;
        const float* qsa_iq_norm = nullptr;
        const float* qsa_ik_norm = nullptr;
        QsaIndexerBuffers qsa_ib;
        QsaKvPools qsa_on_card;     // the K/V, unless history_ has it

        // MoE / shared / router
        SharedExpertGatedPlan shared;
        LinearPlan router;
        backend::CpuExpertPlan cpu;
    };

    Options& o_;
    core::ModelFile& model_file_;
    const core::ModelGeometry& gm_;
    int64_t n_vocab_;
    float eps_;
    backend::Device& device_;
    const backend_ext::Ops& ext_;

    // The layers this card runs, and the card that runs those after them. A long prompt chunk runs there on a thread of
    // its own while this card starts the next one.
    int64_t lo_ = 0, hi_ = 0;
    std::unique_ptr<OldGpuQwen4Runtime> next_;
    std::thread behind_;        // the chunk under way on this card, started by the card before it
    bool behind_ok_ = true;
    bool start();
    void count_dense(std::vector<double>& layers, double& head) const;
    core::LayerCut split_layer(core::CutCard here, core::CutCard there) const;
    bool run_stage(int rows, int64_t pos0, bool prompt);
    bool hand_over(int rows, int64_t pos0, bool prompt, bool aside);
    bool take_over(int rows, int64_t pos0, bool prompt);
    bool hand_on(int rows, int64_t pos0, bool prompt, bool aside);
    bool join();

    std::string err_;
    bool timing_ = false;
    double stage_ms_[kStageCount] = {};
    std::chrono::steady_clock::time_point stage_t0_;
    bool mark(Stage stage);
    void report_stages(const char* phase, int64_t tokens);
    void report_host(const char* phase);
    int dev_index_ = -1;
    cudaStream_t stream_ = nullptr;

    // Pack mapping / tables
    platform::MappedFile map_;
    std::unique_ptr<basalt::GgufFile> gguf_;
    uint64_t experts_off_ = 0;
    std::map<std::string, DenseRow> dense_rows_;
    std::map<std::string, MetaTensor> meta_tensors_;
    std::vector<ExpertLayoutRow> expert_layers_;

    // Routed experts resident on the card (whole pack blobs); the CPU runs the rest from the mapped section
    core::ExpertCache tier_;    // the slots' memory
    core::ExpertHeat heat_;     // who is in which slot, or on the way there
    static constexpr int kUploads = 24;       // experts on their way into the tier at once
    static constexpr double kHeatHalfLife = 25.0;   // tokens: generated text returns to an expert soon or not for long
    static constexpr double kHeatHalfLifeFile = 50.0;   // the same where every change of places costs a read of the file
    static constexpr double kPromptHeat = 0.3;      // a use by a long prompt chunk against one by a generated token
    core::ExpertUploads uploads_;
    bool on_card(int64_t layer, int64_t expert) const {
        const int32_t slot = heat_.slot_of(layer, expert);
        return slot != core::ExpertHeat::kNone && uploads_.holds(slot);
    }
    std::vector<std::pair<int32_t, int32_t>> cpu_misses_;
    bool admit_misses();
    // Decoding, some of a layer's misses cross the link while the CPU computes the others, and ahead of them those the next
    // layer is likely to have.  They land in the upload buffer; the hot ones move on into the tier.
    MissShare share_;
    ExpertFlights flights_;
    std::chrono::steady_clock::time_point stage_end_;   // of the experts of layer stage_end_layer_
    int64_t stage_end_layer_ = -1;
    uint8_t* flight_place(int k) const { return d_stream_buf_ + static_cast<uint64_t>(k) * stream_blob_; }
    // A layer's experts on the card, and after them those that land while they run.
    struct Launch {
        std::vector<backend::mx::Item> runs[3];   // by the tokens that share an expert: 4, 2, 1
        int items() const { return static_cast<int>(runs[0].size() + runs[1].size() + runs[2].size()); }
    } here_, landing_;
    basalt::oldgpu::ExpertShape expert_shape_;
    /// The launch's experts over d_mixed_ into d_card_slots_; `h` holds n_ff floats an item.
    bool launch_experts(int64_t li, const Launch& l, int rows, float* h);
    /// The layer's experts by rows, for the `rows` rows of d_mixed_: in FP32, or with --row-inputs int16 for a few rows in 16 bits, as on the CPU.
    bool own_experts(int64_t li, const ExpertLayoutRow& ex, const backend::mx::Item* items, backend::mx::Item* on_card, const backend::mx::Runs& runs, int rows, float* h, float* out);
    double uploads_us(int64_t layer) const { return uploads_.under_way() * share_.link_us()[static_cast<size_t>(layer)]; }
    double link_busy_us(int64_t layer) const { return std::max(flights_.busy_us(), uploads_us(layer)); }   // the uploads went first
    bool send_expert(int64_t layer, int32_t expert);
    bool send_misses(int64_t li, const std::vector<int32_t>& ids);
    bool send_ahead(int64_t li, const float* logits, int rows, int on_cpu, double holds);
    bool keep_flights(int64_t li, const std::vector<ExpertFlights::Flight>& used);
    int64_t routed_ = 0, routed_card_ = 0, routed_link_ = 0;   // the first without the last
    bool long_pieces_fit(uint64_t taken);
    bool fill_expert_tier();
    bool open_flights(double link_rate);

    // Experts the tier lacks pass through two halves of a device buffer: one uploads while the other computes
    static constexpr int kStreamBlobs = shape::kStreamBlobs;   // blobs in a part of the upload buffer
    static constexpr int kStreamParts = 12;    // the parts are filled and read in turn
    static constexpr int kMostParts = 24;      // of a layer whose experts are smaller than the largest
    static constexpr int kAheadParts = 2;      // parts on the link while a layer's experts are not known yet
    static constexpr int kOwnParts = shape::kOwnParts;        // of them a chunk without borrowed places has
    static_assert(ExpertFlights::kMost <= kOwnParts * kStreamBlobs);
    static constexpr int kItemsPerCall = 4096;   // (expert, row) pairs one launch takes, or twice as many: items_per_call()
    static constexpr int kItemsPerSum = 5 * kItemsPerCall;   // whose outputs join the rows' sums at once
    /// The same in a chunk that takes several sums, each of which reads and writes the rows' sums in the card's memory: 8,192 rows
    /// of eight experts take three in place of four. Twice as many outputs (two sums) brought at most 0.6 % more for 168 MB.
    static constexpr int kItemsPerLongSum = 6 * kItemsPerCall;
    bool one_sum(int64_t rows) const { return rows * gm_.n_expert_used <= kItemsPerSum; }
    /// A chunk whose outputs fill several sums runs its experts in ascending order, none before the routes are known: its buffer
    /// holds all a layer may lack, so that the link works through the layer's other stages.
    int stream_parts(int64_t rows) const { return one_sum(rows) || !ram_held_ ? kStreamParts : kMostParts; }
    static constexpr double kDraftGain = 0.03;   // what the windows' times, as they vary, do not tell from no gain
    static constexpr int kCopyExactRows = 64;    // of a cut copy window, at least this many of the last kept rows are read in single rows' bits
    static constexpr int kReadAheadRows = 128;   // a chunk this long uses at least half of a layer's hottest experts
    static constexpr int kStreamRows = 3;     // rows an expert must average before its upload beats the CPU
    uint8_t* d_stream_buf_ = nullptr;
    int stream_parts_ = 0;                    // its parts of the largest blobs
    uint64_t stream_blob_ = 0;                // bytes of a place for the largest
    int layer_parts_ = 0;                     // its parts for the layer it serves
    uint64_t layer_blob_ = 0;                 // bytes from one of that layer's blobs to the next
    int last_use_ = -1;                       // the part the last launch read
    // An expert that only the file has goes through page-locked parts of as many blobs, which `file_` fills ahead of the card
    static constexpr int kFileParts = shape::kFileParts;
    basalt::oldgpu::FileStream file_;
    int file_fd_ = -1;
    uint8_t* h_file_ = nullptr;
    uint64_t file_place_ = 0;             // bytes from one blob to the next there
    cudaEvent_t file_sent_[kFileParts] = {};
    int64_t announced_ = -1;              // the last layer of this chunk whose experts `file_` knows
    bool open_file();
    void announce(int64_t li, const std::vector<int32_t>& experts);
    void announce(int64_t li);
    // One that the CPU is to run goes to RAM for good, where the least used gives way
    static constexpr size_t kCold = 64;
    std::vector<size_t> cold_;                      // experts in RAM, the least used last
    std::vector<size_t> visiting_;                  // experts in h_file_ for one layer: RAM had no place
    std::vector<size_t> entering_;                  // experts whose bytes are on their way to their places in RAM
    bool cached_ = false;                           // the page cache has room for what stays in the file
    bool make_room(int64_t li);
    void fetch(int64_t li, const std::vector<int32_t>& experts);
    bool fetched();
    void end_visits();
    cudaStream_t up_stream_ = nullptr;
    cudaEvent_t routed_at_ = nullptr;    // a layer's routes, or its router logits, are on the host
    bool card_routes_ = true;            // until the card's kernel refuses the model's experts
    int64_t routes_ = 0, routes_left_ = 0;   // since the last report: rows the card routed, and those of them it left to the host
    cudaEvent_t chunk_sent_ = nullptr;   // the chunk's rows are on the card: they go before the first layer's experts
    cudaEvent_t up_done_[kMostParts] = {}, use_done_[kMostParts] = {};
    int64_t ahead_layer_ = -1;                      // whose experts are read ahead
    std::vector<std::vector<int32_t>> ahead_;       // those on their way or there, by part and place
    std::vector<int32_t> wanted_;                   // its experts off the card, in the order they are to be sent
    size_t wanted_sent_ = 0;                        // the first of them, sent already
    bool more_ahead() const { return wanted_sent_ < wanted_.size(); }

    // On a split a prompt of one chunk runs one card's layers after the other's.  The card that waits then sends and computes a part of the
    // experts the other one lacks; their outputs join the same sums, so no bit depends on who computed them.  Only for a model that has
    // most of its experts in RAM: Flash-Next.
    static constexpr int64_t kHelpedExperts = 512;   // a layer's, from which on it pays: Qwen4's 256 lie on two cards for the most part
    static constexpr int kHelpPart = 8;              // experts sent together: the smaller part suits the slower link
    static constexpr int64_t kHelpRows = 1024;       // rows of a launch there
    static constexpr double kHelpFixedUs = 500.0;    // from the last expert's arrival there to its rows here, beside what they take by number
    static constexpr double kHelpGainUs = 200.0;     // a layer must end this much earlier
    OldGpuQwen4Runtime* helper_ = nullptr;           // the other card
    std::unique_ptr<prefill::PeerShare> help_;       // of this card's layers' experts, there
    bool helped_ = false;                            // the chunk under way is
    std::vector<int32_t> help_ahead_;                // experts sent there before the routes are known
    bool help_pays_ = true;                          // it took some in the chunk's last layer that had any to give: only then are more sent ahead
    double help_rate_ = 0.0;                         // bytes a us its link carries beside the chunk's other work
    bool no_help_told_ = false;
    double link_rate_ = 0.0;                         // bytes a us, measured at the start
    void open_help(OldGpuQwen4Runtime& other);
    void settle_help(OldGpuQwen4Runtime& other);
    /// Whether the helper computes a layer's experts: the integer products alone have the same bits on every card, and it takes no scales
    /// an expert brings along.
    bool help_covers(int64_t li) const {
        const ExpertLayoutRow& ex = expert_layers_[static_cast<size_t>(li)];
        return ex.scale_bytes == 0 && rounded_alike(ex) && backend_ext::cuda::prompt_experts_cover(experts_plan(ex), false);
    }
    /// Whether gate and up take the same rounded input, which the helper, the CPU and a long chunk's launches get once.
    static bool rounded_alike(const ExpertLayoutRow& ex) {
        return !ex.mixed() || prefill::mmq::activation_layout(static_cast<int>(ex.gate_fmt)) == prefill::mmq::activation_layout(static_cast<int>(ex.up_fmt));
    }
    backend_ext::RoutedExpertsPlan experts_plan(const ExpertLayoutRow& ex) const {
        return {ex.up_fmt, ex.down_fmt, static_cast<int>(gm_.n_embd), static_cast<int>(gm_.n_ff), ex.gate_fmt};
    }
    bool helps(int64_t li) const { return helped_ && help_covers(li); }
    /// The bytes between experts of a layer in the helper's memory: whole blocks of both formats, the zeros behind an expert included.
    uint64_t help_stride(int64_t li) const;
    prefill::PeerShare::Layer help_layer(int64_t li) const;
    /// `by_expert`: the slots of the routing, row * top_k + rank, that name each expert. `uses`: CardItems::uses_due, or null when
    /// they are counted already.
    bool run_card_experts(LayerRuntime& L, const std::vector<std::vector<int32_t>>& by_expert, const int32_t* uses, const float* weights,
                          int rows, int top_k, bool stream_misses, int& n_items);
    /// The (expert, row) pairs the card runs of a layer, in launches, and the rows' sums over them.
    struct CardItems {
        struct Call {
            size_t first_batch = 0, batch = 0;   // the uploads its first and last experts come from, 0: none so far
            int from = 0, count = 0;
            backend::mx::Runs runs;
            int span = 0, n_spans = 0, bounds = 0, max_rows = 0;   // its share of the experts
            int part = 0;                                          // and of an MXFP8 expert's parts
            std::array<int, 3> parts{};
        };
        struct Sum {   // calls whose outputs d_card_slots_ holds together
            size_t last_call = 0;
            int from = 0, count = 0;
            int span = 0, n_spans = 0;
            int rows = 0, n_rows = 0;   // the rows it adds to
        };
        struct Span {
            int32_t expert;
            const uint8_t* blob;
            const int32_t* slots;   // of the routing: row * top_k + rank
            int count;
        };
        struct Upload {
            std::vector<int32_t> experts, places;   // the places in its part of the upload buffer, (upload - 1) % layer_parts_
        };
        std::vector<Call> calls;
        std::vector<Sum> sums;
        std::vector<Span> spans;
        std::vector<Upload> uploads;   // from the second on; those below first_upload are on their way
        size_t first_upload = 1;
        int n_items = 0, n_bounds = 0, n_sums = 0, n_parts = 0;
        bool prompt = false;   // in the prompt arithmetic's products
        bool fp8 = false;      // which take a table of parts too
        std::vector<int32_t> item_of;   // by slot
        // What the host owes a long chunk that the first launches do not need, so that the card starts before it is done: the routed
        // experts, whose uses count before one of them takes a place, and their weights, whose tables the first sum reads.
        const int32_t* uses_due = nullptr;
        const float* sums_due = nullptr;
        // The helper's experts: those sent ahead, of which it runs the first help_kept, then the ones named after the routing.  Its items follow the card's.
        std::vector<int32_t> help;
        size_t help_sent = 0, help_kept = 0;
        int help_items = 0;
        std::vector<uint8_t> there;   // by expert: the helper runs it
        // The CPU's experts.  Its items follow the helper's.
        std::vector<int32_t> host;
        std::vector<HostExperts::Expert> host_experts;
        int host_items = 0;
    };
    bool plan_calls(int64_t li, const std::vector<std::vector<int32_t>>& by_expert, int rows, bool stream_misses, CardItems& c);
    void fill_items(int64_t li, int top_k, CardItems& c);
    void fill_sums(const float* weights, int rows, int top_k, CardItems& c);
    bool send_items(int64_t li, int rows, const CardItems& c);
    bool send_sums(int rows, const CardItems& c);
    bool launch_calls(LayerRuntime& L, int rows, CardItems& c);
    void count_uses(int64_t li, const int32_t* ids, int rows);
    bool host_covers(int64_t li) const;
    int64_t host_rows() const;
    void share_host(const std::vector<std::vector<int32_t>>& by_expert, const basalt::oldgpu::HostShare::Layer& l, int rows, CardItems& c);
    void choose_help(int64_t li, const std::vector<std::vector<int32_t>>& by_expert, int rows, CardItems& c);
    bool launch_help(int64_t li, const std::vector<std::vector<int32_t>>& by_expert, int rows, int top_k, CardItems& c);
    // Of a long chunk's experts that are off the card the CPU computes those with the fewest rows, the link brings the others.
    HostExperts host_;
    basalt::oldgpu::HostShares host_share_;
    basalt::oldgpu::CardClock card_clock_;          // the card's products of a layer whose experts the CPU may share
    int timed_rows_ = 0;                            // that layer's chunk; 0: none
    unsigned clocked_ = 0;                          // layers that could have been timed
    int64_t host_experts_ = 0, host_off_ = 0, host_tier_ = 0, host_layers_ = 0;   // since the last report: its experts, of those off the card, and those of its experts the tier takes afterwards
    HostExperts::Took host_took_;
    void choose_host(int64_t li, const std::vector<std::vector<int32_t>>& by_expert, const std::vector<int32_t>& order, const std::vector<int32_t>& sent, int rows, CardItems& c);
    void admit_later(int64_t li, const std::vector<int32_t>& bound, const CardItems& c);
    void add_host(int64_t li, const std::vector<std::vector<int32_t>>& by_expert, int top_k, CardItems& c);

    // A long chunk's experts as prompt products: each item's row, and for every call its experts' matrices and bounds.
    bool prompt_products_ = false;
    int32_t *h_item_rows_ = nullptr, *d_item_rows_ = nullptr;
    int32_t *h_bounds_ = nullptr, *d_bounds_ = nullptr;
    const void **h_matrices_ = nullptr, **d_matrices_ = nullptr;   // gate/up, then down from max_spans_ on, then, where a layer has both types, up
    bool mixed_ = false;   // a layer's gate and up rows differ in type
    size_t max_spans_ = 0;
    backend::mx::Part *h_parts_ = nullptr, *d_parts_ = nullptr;   // of MXFP8 experts: gate/up, then down from max_parts_ on
    size_t max_parts_ = 0;
    /// --prompt-products fast in force: the three roundings were measured on runs whose cards all have FP16 tensor cores.
    bool products_fast() const { return o_.products_fast && half_cores_; }
    bool half_cores_ = false;   // every card of the run has FP16 tensor cores, which such experts' long chunks take
    /// --prompt-attention in force: a long prompt's attention rounds once. Known when every card of the run has started.
    bool attention_once() const { return shape::attention_once(o_.prompt_attention, gm_.ssm_v_heads, half_cores_); }
    bool prompt_covers(int64_t layer) const {
        const ExpertLayoutRow& ex = expert_layers_[static_cast<size_t>(layer)];
        return prompt_products_ && backend_ext::cuda::prompt_experts_cover(experts_plan(ex), half_cores_);
    }
    /// Whether the chunk's rows are rounded for the layer's experts before their routes are known.
    bool rounds_once(int64_t li) const {
        const ExpertLayoutRow& ex = expert_layers_[static_cast<size_t>(li)];
        return long_ && prompt_covers(li) && ex.up_fmt != QuantFormat::MXFP8 && rounded_alike(ex);
    }
    /// The pairs of a long chunk's launch over `experts` of a layer's experts: twice as many where it needs no room for gate and up.
    int items_per_call(int64_t li, int experts) const {
        const bool in_codes = rounds_once(li) && backend_ext::cuda::prompt_experts_in_codes(experts_plan(expert_layers_[static_cast<size_t>(li)]));
        return in_codes && experts <= prefill::mmq::kPairExperts ? 2 * kItemsPerCall : kItemsPerCall;
    }
    int32_t *h_sum_rows_ = nullptr, *d_sum_rows_ = nullptr;       // for every call the rows its outputs go to, and
    int32_t *h_sum_bounds_ = nullptr, *d_sum_bounds_ = nullptr;   // where in d_route_src_ and d_route_w_ theirs start
    // This card's layers' experts in page-locked RAM, which the card reads without a staging copy: all of them, or on a
    // machine with less RAM as many of those off the card as it has room for. The others stay in the mapped file.
    basalt::oldgpu::RamExperts ram_;
    bool ram_whole_ = false;                       // all of them, for good
    bool ram_held_ = false;                      // some of them at least; those that neither it nor the file is to serve stay in the tier's first places
    std::vector<const uint8_t*> blobs_;            // by expert: its bytes in host memory
    std::vector<std::pair<int32_t, int32_t>> ranked_;   // (layer, expert), the most used first
    uint64_t experts_on_card_ = 0;                 // bytes of the experts the tier was filled with
    uint64_t experts_in_file_ = 0;                 // bytes of the experts neither on the card nor in RAM after the load
    size_t expert_key(int64_t layer, int64_t expert) const { return static_cast<size_t>(layer * gm_.n_expert + expert); }
    bool rank_experts();
    basalt::oldgpu::RamExperts::Setup ram_setup() const;
    uint64_t experts_bytes() const;
    bool hold_all();
    bool hold_rest(OldGpuQwen4Runtime* next);
    bool hold_part(uint64_t room, const RamRoom& ram, bool cached);
    int64_t loan_from(int64_t places, int64_t rows) const;
    int64_t steady_places() const;
    void say_shortage(const RamRoom& ram, uint64_t all, const OldGpuQwen4Runtime* next) const;
    uint64_t file_offset(int64_t layer, int64_t expert) const {
        const ExpertLayoutRow& ex = expert_layers_[static_cast<size_t>(layer)];
        return experts_off_ + ex.offset + static_cast<uint64_t>(expert) * ex.blob_bytes;
    }
    const uint8_t* in_file(int64_t layer, int64_t expert) const { return map_.data() + file_offset(layer, expert); }
    void leave_ram(size_t expert);
    uint8_t* enter_ram(size_t expert);
    std::vector<size_t> coldest_in_ram(size_t n) const;
    /// The zeros an expert needs after it on a card, and its place there with them.
    uint64_t expert_tail(int64_t layer) const {
        return prefill::mmq::read_past_bytes(static_cast<int>(expert_layers_[static_cast<size_t>(layer)].down_fmt), gm_.n_ff);
    }
    uint64_t expert_place(int64_t layer) const {
        return (expert_layers_[static_cast<size_t>(layer)].blob_bytes + expert_tail(layer) + 255) / 256 * 256;
    }
    const uint8_t* expert_blob(int64_t layer, int64_t expert) const { return blobs_[expert_key(layer, expert)]; }
    /// Whether the card's link can read the expert where it lies.
    bool in_ram(int64_t layer, int64_t expert) const { return ram_whole_ || ram_.find(layer, expert) != nullptr; }

    // Embedding / PLE side tables (host mapped)
    QuantFormat embed_fmt_ = QuantFormat::Unknown;
    int64_t embed_rows_ = 0;
    int64_t embed_cols_ = 0;
    int64_t embed_row_bytes_ = 0;
    const uint8_t* embed_base_ = nullptr;

    bool has_ple_ = false;
    QuantFormat ple_table_fmt_ = QuantFormat::Unknown;
    int64_t ple_table_rows_ = 0;
    int64_t ple_table_cols_ = 0;
    int64_t ple_table_row_bytes_ = 0;
    const uint8_t* ple_table_base_ = nullptr;
    uint64_t ple_table_at_ = 0;   ///< in the model file
    core::RamTable ple_ram_;   // --ple-io ram: the table whole, else its rows come through the page cache
    int64_t ple_conv_kernel_ = 4;
    int64_t ple_dilation_ = 3;
    int64_t ple_history_rows_ = 9;

    // Rope/scaling
    basalt::kernels::RopeScaling rope_scaling_;
    int64_t max_context_ = 0;
    int64_t context_length_model_ = 0;
    int64_t max_pos_ = 0;

    // Runtime geometry / sizing
    // Rows a layer's experts see together: one upload serves them all, so one card takes long chunks.  Of two cards one
    // waits during the first chunk and the other during the last, which short chunks keep short: plan_chunks() weighs the two.
    // Without a plan a prompt's last chunk may have a piece more.
    static constexpr int64_t kChunkRows = shape::kChunkRows;
    static constexpr int64_t kSplitChunkRows = shape::kSplitChunkRows;
    static constexpr int64_t kPieceRows = shape::kPieceRows;    // rows the dense stages take at a time, which bounds their scratch
    static_assert(kPieceRows % backend_ext::cuda::kPromptBlockRows == 0, "a chunk ends where its kernels' blocks do");
    static constexpr int kCpuRows = backend_ext::kFewRows;           // feeds up to this may leave experts to the CPU
    static_assert(kCpuRows == kExactRows, "exact and rounded part where the kernels do");
    int64_t reading_ = 0;      // tokens the feeds read together
    bool rounded_ = false;     // in a long prompt's arithmetic
    int64_t read_from_ = 0;    // the position of the first of them, -1 before they start
    bool fp32_attention_ = false;   // another card of the run lacks the prompt attention's tensor cores
    bool long_ = false;        // the chunk is of more than kCpuRows of them: prompt arithmetic, and no expert runs on the CPU
    int64_t chunk_rows_ = 1;   // the most a chunk may hold
    int64_t usual_rows_ = 1;   // what one takes of a longer prompt
    int64_t most_rows_ = kChunkRows;   // the most a prompt's plan may give one; see longest_chunk()
    core::LayerCut cut_;       // the split, with a chunk's times at kSplitChunkRows; of one card only `here`
    std::vector<core::CutLayer> cut_layers(double& head) const;
    core::CutPart one_card();
    int64_t longest_chunk(const RamRoom& ram, uint64_t experts) const;
    core::ChunkPlan plan_;     // the chunks of what the feeds read together; no rows: chunks of usual_rows_
    core::ChunkPlan plan_chunks(int64_t tokens) const;
    int64_t piece_rows_ = 1;        // rows the dense stages take at a time in a chunk with its own buffers
    int64_t long_piece_rows_ = 1;   // the same in a chunk with borrowed buffers, which hold the stages' buffers too
    int64_t piece_now_ = 1;         // of the buffers in use
    int64_t cap_ = 0;
    int64_t max_blocks_ = 0;
    int64_t select_rows_ = 1;    // rows whose blocks are picked at a time
    int64_t kv_pages_ = 0;
    int n_qsa_ = 0;
    int n_gdn_ = 0;

    // Layer plans
    std::vector<LayerRuntime> layers_;
    HcPlan out_hc_;
    LinearPlan head_plan_;
    PlePlan ple_plan_;
    float* ple_hist_dev_ = nullptr;

    // Allocations to release (device memory; tracked WeightPlans; pinned host; stream)
    std::vector<void*> device_allocs_;
    std::vector<WeightPlan*> resolved_plans_;
    std::vector<void*> host_allocs_;

    // Device buffers
    // What a chunk needs by its rows.  Chunks of up to piece_rows_ have their own; a longer one borrows the last places of
    // the expert tier, which take experts again when a short chunk follows.  The borrowed places hold what the stages take
    // by the piece too, for longer pieces; the own ones of those are allocated one by one (own_).
    struct ChunkBuffers {
        float *R = nullptr, *mixed = nullptr, *block_out = nullptr, *card_slots = nullptr, *inject = nullptr, *inject2 = nullptr, *router_logits = nullptr, *shared_gate = nullptr;
        uint8_t *rounded = nullptr, *stream = nullptr;
        int64_t slots = 0;   // the outputs card_slots has room for
        int parts = 0;
        // what the stages take by the piece
        int64_t piece = 0, select_rows = 0;
        float *ple_emb = nullptr, *hc_lo = nullptr, *hc_rs = nullptr;
        float *q_full = nullptr, *qcur = nullptr, *kcur = nullptr, *vcur = nullptr, *attn = nullptr, *attn_gated = nullptr, *q_idx = nullptr, *idx_raw = nullptr;
        int32_t* ids = nullptr;
        uint8_t* scratch = nullptr;
        uint64_t scratch_bytes = 0;
        uint64_t bytes = 0;
    };
    ChunkBuffers own_;   // the piece's part of a chunk's own buffers
    /// The stages' scratch for pieces of `piece` rows, and the rows whose blocks are picked at a time with it.
    uint64_t piece_scratch(int64_t piece, int64_t& select_rows) const;
    ChunkBuffers chunk_buffers(uint8_t* at, int64_t rows, int parts) const;
    void use_buffers(const ChunkBuffers& b);
    bool ready_buffers(int rows, int64_t pos0);
    bool end_loan();

    // The K/V, int8 scales and pooled index keys, backed as the conversation grows: the tier's last places give their pages,
    // which never go back to the driver, so no other program can take them.
    core::SharedKvPool kv_pool_;
    core::PooledKv kv_;
    int64_t kv_cells_ = 0;   // positions kv_ backs at the full context
    int64_t read_to_ = 0;    // where the prompt being read ends, 0 for generated tokens
    int64_t written_ = 0;    // tokens generated since the last prompt
    int64_t places_ = 0;     // the tier's places that the K/V has not taken
    int64_t kv_floor_ = 0;   // the tier's bytes that no K/V takes: with every conversation's K/V at one context's room together
    bool refused_ = false;   // the last growth failed with the pages back under the experts and the cells as they were
    bool ready_cells(int64_t positions, bool give_back, bool left = false);
    int64_t places_in(int64_t mapped) const { return basalt::oldgpu::places_in(tier_, mapped); }
    bool drain();
    uint8_t* d_own_ = nullptr;
    int lent_rows_ = 0;   // rows the borrowed buffers are laid out for, 0: a chunk's own are in use
    uint64_t chunk_bytes_ = 0;   // of the buffers in use, from d_R_ on
    float* d_R_ = nullptr;
    float* d_mixed_ = nullptr;
    float* d_block_out_ = nullptr;
    float* d_shared_out_ = nullptr;
    float* d_card_slots_ = nullptr;   // [slots_][n_embd]: outputs of the experts run on the card
    int64_t slots_ = 0;
    float* d_host_slots_ = nullptr;   // [rows][top_k][n_embd]: outputs of the experts run on the CPU
    float* d_route_w_ = nullptr;
    int32_t* d_route_src_ = nullptr;
    backend::mx::Item* d_items_ = nullptr;
    float* d_ple_emb_ = nullptr;
    float* d_hc_lo_ = nullptr;
    backend_ext::RowHcReadTurns hc_turns_;   // of stream_
    basalt::oldgpu::OneOnCard hc_alone_;
    float* d_hc_rs_ = nullptr;
    float* d_hc_inject_ = nullptr;
    float* d_hc_inject2_ = nullptr;
    const float* pending_inject_ = nullptr;   // the injection of a layer's last write, left to the next layer's read
    bool sum_to_next_ = false;                // that read takes the layer's last sum of experts along as well, and here it is
    std::optional<backend_ext::RoutedAddArgs> pending_sum_;
    int pending_items_ = 0;                   // the outputs in d_card_slots_ it adds
    float* d_head_mixed_ = nullptr;
    float* d_router_logits_ = nullptr;
    float* d_shared_gate_ = nullptr;   // of a long chunk's rows: its first sum applies the shared expert's gate
    uint8_t* d_rounded_ = nullptr;   // d_mixed_ as the experts' first products take it
    float* d_logits_ = nullptr;
    backend_ext::RowBest *d_best_ = nullptr, *h_best_ = nullptr;
    int logits_from_ = 0, logits_rows_ = 0;   // the last chunk's rows in d_logits_, and whether h_logits_ holds them too
    int logits_under_way_ = 0;                // rows from logits_from_ on that launch_logits started
    bool logits_on_host_ = false;
    basalt::oldgpu::HeadShortlist head_short_;   // open: with --head-shortlist, d_logits_ may hold the likeliest tokens' scores alone
    bool scores_all_ = true;                     // whether it holds every token's
    bool all_wanted_ = false;                    // the last draw took more than those, so the next head is whole at once
    int32_t likeliest_[backend_ext::kRowTokens] = {};      // of those rows
    TopLogit *d_top_ = nullptr, *h_top_ = nullptr;   // their top_logits lists over top_listed_ values, 0: none
    int top_listed_ = 0;
    float top_temperature_ = 0.0f;   // of their sums, 0: without
    // With two cards the head's rows lie on both: the first card's are the lower tokens. The last card owns the results.
    int64_t head_from_ = 0, head_rows_ = 0;   // this card's rows
    OldGpuQwen4Runtime* head_peer_ = nullptr; // on the last card: the card with the rows before
    float* h_head_mixed_ = nullptr;           // the head's input on its way there
    cudaEvent_t head_sent_ = nullptr;
    float* d_cos_ = nullptr;
    float* d_sin_ = nullptr;
    uint8_t* d_scratch_ = nullptr;
    uint64_t scratch_bytes_ = 0;
    int32_t* d_page_table_ = nullptr;
    float* d_gdn_state_all_ = nullptr;

    // A window of drafts writes the GDN states beside those before it and logs what the recurrence took, so that keep()
    // can run it again over fewer tokens.  The indexer's open blocks and the PLE history are copied before the window.
    // A prompt read leaves its state at a checkpoint in the same copies.
    bool windows_ = false;
    bool keeps_before_ = false;          // the copies are there
    bool lookup_measured_ = false;       // this model on this number of cards has a card run of lookup windows
    bool aside_next_ = false;            // the next chunk ends at such a checkpoint
    /// The recurrent state's memory with the PLE history, the GDN states and the indexers' open blocks at these places; no
    /// `index`: the layers' own.
    void state_of(core::RunningState& s, bool aside) const;
    mutable core::LeavingState leaving_;   // its way to the host
    /// Layer `L` is about to write its part of the state of every conversation in the pass, or a window's copy of it.
    void before_state(LayerRuntime& L, bool ple);
    int64_t index_floats() const { return gm_.idx_block * gm_.idx_key_dim; }   // a QSA layer's open block and the dead key
    bool window_open_ = false;           // the chunk under way is such a window
    int window_ = 0;                     // tokens of the last window; 0 when the last chunk was none
    /// A copy window (--copy-window): a decoded feed of more than kRowTokens tokens is read as a prompt is, with its
    /// arithmetic whatever its length, after the state was set aside. keep() puts that back and reads the kept rows again.
    bool keep_copy(int64_t position);
    bool put_back();
    static constexpr int kCopyRows = 256;
    int copy_rows_ = 0;                  // the most rows of such a window; 0 without them
    bool copied_ = false;                // the last feed was one, on every card
    int cut_rows_ = 0;                   // the rows kept of a copy window that was cut, until the next feed; 0: none
    bool cutting_ = false;               // keep_copy() feeds the rows behind the whole blocks, on every card
    bool again_ = false;                 // the feed under way reads a copy window's kept rows again
    int64_t copy_windows_ = 0, copy_tokens_ = 0, copy_broke_ = 0, copy_dropped_ = 0, copy_again_ = 0;   // since the last report
    int64_t copy_checked_ = 0, copy_differ_ = 0;                                       // --diag-copy-check
    bool head_alone_ = false;            // the check's rows go through the head one at a time, as a prompt's do
    bool logits_alone(int row, std::vector<float>& out);
    void told_check(int rows, const std::vector<float>& first, const std::vector<float>& second);
    bool read_whole_again(int n);
    int window_was_ = 0;                 // the rows of the copy window the check reads again
    float* d_gdn_state_before_ = nullptr;
    float* d_gdn_log_ = nullptr;         // [GDN layer]{h, raw, alpha, beta}, each [kRowTokens] rows
    float* d_index_before_ = nullptr;    // [QSA layer][idx_block][idx_key_dim]
    float* d_index_raw_ = nullptr;       // [QSA layer][kRowTokens][idx_key_dim]
    float* d_ple_before_ = nullptr;
    /// Rows whose logits have room at once: a window's, or of a short part of a prompt.
    int logit_room() const { return windows_ ? kRowTokens : kRowTokens / 2; }
    int64_t gdn_log_floats() const { return 2 * kRowTokens * (gm_.ssm_conv_channels + gm_.ssm_v_heads); }
    float* gdn_state(const LayerRuntime& L, float* all) const {
        return all + static_cast<uint64_t>(L.gdn_slot) * (gdn_state_bytes_ / sizeof(float));
    }
    bool keep_rows(int kept);
    uint64_t gdn_state_bytes_ = 0;

    // The rows of the output head a drafter scores: its pack's list (mtp/draft_vocab) and behind it the context's own tokens
    // the list lacks, the newest ones; all of the head without a list.
    struct DraftHead {
        WeightPlan weight;
        std::vector<int32_t> ids;            // the token of each row; empty: `first` and the tokens after it
        int32_t first = 0;
        std::vector<int32_t> row;            // of each token, -1: not among them
        size_t listed = 0, noted = 0;        // the list's rows, and the context's tokens given one after them
        uint8_t *d_rows = nullptr, *h_context = nullptr;
    };
    static constexpr int kContextRows = 4096;   // tokens of the context a draft head holds beside its list
    bool load_draft_head(const core::ModelFile& file, DraftHead& h);
    bool note_tokens(DraftHead& h, const int32_t* tokens, int n);

    // The model's own draft layer (--mtp), on the card with the head. Its cell i pairs the residual stack after token i
    // with token i + 1 and predicts token i + 2; the next cell of a chain takes the layer's own stack instead. It attends to
    // its last cells only, so its K/V is a ring, and a cell that was never computed is left out.
    struct Mtp {
        std::unique_ptr<core::ModelFile> file;
        platform::MappedFile map;
        LinearPlan in;                       // [token | stream] -> the layer's stack
        std::vector<float> token_norm;
        const float* stack_norm = nullptr;
        HcPlan out_hc;
        DraftHead head;
        ExpertLayoutRow experts;
        uint8_t* d_experts = nullptr;
        uint64_t expert_place = 0;
        QsaAttnPlan attn;
        QsaKvPools cells;
        std::vector<int32_t> known;          // the cells computed, ascending
        float *d_tokens = nullptr, *d_stack = nullptr, *d_x = nullptr, *d_R = nullptr, *d_tail = nullptr;
        float *d_logits = nullptr, *h_logits = nullptr;
        float* h_tokens = nullptr;
        int32_t *h_ids = nullptr, *d_ids = nullptr;   // each row's own cell, then the cells the last row attends to
        int64_t window = 0, ring = 0;        // the cells a row attends to, and those the pool holds
        // the main model's rows no cell was made of yet: `rows` of them in `R`, from position `at` on
        const float* R = nullptr;
        int64_t at = 0;
        int rows = 0;
    };
    static constexpr int kMtpRows = 128;     // cells of a prompt computed together
    std::unique_ptr<Mtp> mtp_;
    std::vector<int32_t> chunk_tokens_;      // the tokens of the last chunk
    bool open_mtp();
    bool load_mtp();
    bool mtp_cells(const float* R, const int32_t* next, int64_t cell, int n, int32_t* id, float* chance);
    bool mtp_follow(int64_t pos0, int rows, bool prompt);
    bool mtp_draft(int32_t anchor, int64_t position, int n, const std::function<bool(int, int)>& need, int32_t* ids, float* chance, int& made);
    void forget_cells(int64_t from);
    void forget_rows();
    /// Books the stages marked since `before` as the draft layer's.
    void book_draft(const double (&before)[kStageCount]);

    // A DFlash 2 block drafter (--mtp FILE with a `dflash2` section), on the card with the head. Its context is the input of
    // a few layers, a row a position; a card before this one sends its layers' rows through host memory. A draft is one
    // block of rows after the context.
    struct Block {
        std::unique_ptr<core::ModelFile> file;
        platform::MappedFile map;
        basalt::oldgpu::BlockPack pack;
        basalt::oldgpu::Dflash2 drafter;
        DraftHead head;
        int most = 0;                        // rows of a chunk that join the context, its last ones
        basalt::oldgpu::BlockSpan span;      // the positions the context holds
        bool asked = false;                  // for a draft since the last rows came
        std::vector<int32_t> tokens;         // of the rows of a part of the head that is scored without a list
    };
    std::unique_ptr<Block> block_;
    int tap_slot_ = 0;                       // which of the two sets of rows between the cards this stage fills, or reads
    bool load_block();
    bool tap(int li, const float* mixed, int64_t r0, int n, int rows);
    bool block_follow(int64_t pos0, int rows, bool prompt);
    bool block_draft(int32_t anchor, int64_t position, int n, int32_t* ids, float* chance, int& made);
    void forget_context(int64_t from);

    // QSA per-chunk buffers
    float* d_q_full_ = nullptr;
    float* d_qcur_ = nullptr;
    float* d_kcur_ = nullptr;
    float* d_vcur_ = nullptr;
    float* d_attn_ = nullptr;
    float* d_attn_gated_ = nullptr;
    float* d_q_idx_ = nullptr;
    float* d_idx_raw_ = nullptr;
    int32_t* d_ids_ = nullptr;
    int32_t* d_steps_ = nullptr;
    int32_t* d_pos_input_ = nullptr;
    int32_t* d_pos_k_ = nullptr;
    int32_t* d_pos_q_ = nullptr;
    int32_t* d_pos_idx_ = nullptr;

    // Pinned host staging buffers
    float* h_R_ = nullptr;
    float* h_emb_ = nullptr;
    float* h_ple_emb_ = nullptr;
    float* h_mixed_ = nullptr;
    float* h_host_slots_ = nullptr;
    float* h_route_w_ = nullptr;
    int32_t* h_route_src_ = nullptr;
    backend::mx::Item* h_items_ = nullptr;
    float* h_router_logits_ = nullptr;
    float* h_logits_ = nullptr;
    int32_t* h_steps_ = nullptr;
    int32_t* h_pos_input_ = nullptr;
    int32_t* h_pos_k_ = nullptr;
    int32_t* h_pos_q_ = nullptr;
    int32_t* h_pos_idx_ = nullptr;

    std::vector<int32_t> history_tokens_;   // the conversation so far; the n-gram rows look back in it
    int64_t position_ = 0;
    int last_rows_ = 0;                     // rows of the last chunk, whose residuals d_R_ still holds
    int rows_at_ = 0;                       // from this row of d_R_ on: a feed in pieces sets each piece's behind the piece under way
    uint64_t kv_bytes_ = 0;                 // of it on the card
    // A long context's K/V lies in RAM, and the card keeps the blocks attended to lately
    static constexpr int64_t kHistoryCells = shape::kHistoryCells;   // of a layer on the card, unless --kv-resident says more
    History history_;
    basalt::oldgpu::CellCopies cell_copies_;   // conversations on their way to RAM and back, those of the second card too
    int64_t history_cells_ = 0;             // of a layer on the card; 0: all of the K/V
    bool place_history(OldGpuQwen4Runtime* next, int64_t most);
    uint64_t history_room() const;
    /// This card's K/V over `cells` cells of every layer.
    uint64_t kv_bytes(int64_t cells) const;
    int generate();

    // ---- helpers -----------------------------------------------------------------------------------------------
    void cleanup();
    template <class T>
    T* alloc_dev(size_t count, const char* what);
    template <class T>
    T* alloc_dev_raw(size_t bytes, const char* what);
    template <class T>
    T* alloc_host(size_t count, const char* what);
    template <class T>
    T* alloc_host_raw(size_t bytes, const char* what);
    bool sync_stream(const char* what);
    bool copy_h2d_async(void* dst, const void* src, size_t bytes, const char* what);
    /// A table of a chunk's launches: a long chunk's does not wait behind the experts read ahead.
    bool send_table(void* dst, const void* src, size_t bytes, int rows, const char* what);
    bool copy_d2h_async(void* dst, const void* src, size_t bytes, const char* what);
    bool copy_d2h_sync(void* dst, const void* src, size_t bytes, const char* what);
    /// In the runtime's queue, or in `in`.
    bool copy_dev_to_dev_async(void* dst, const void* src, size_t bytes, const char* what, cudaStream_t in = nullptr);

    bool check_result(const backend::Result& r, const char* what);
    bool parse_pack();
    bool validate_request();
    bool parse_meta_tensor(const std::string& name, const core::Json& t, const uint8_t* section, uint64_t section_bytes, MetaTensor& out);
    bool map_pack(const core::ModelFile& file, platform::MappedFile& map);
    bool read_tensors(const core::ModelFile& file, const platform::MappedFile& map);
    bool read_row_forms(const core::ModelFile& file, const platform::MappedFile& map);
    bool read_dense_index(const core::ModelFile& file, const platform::MappedFile& map, const std::string& pool);
    bool read_expert_layout(const core::ModelFile& file, const std::string& section, int64_t first, std::vector<ExpertLayoutRow>& out);
    bool load_plans();
    bool allocate_runtime();
    bool allocate_host_tables();
    bool upload_f32_vector(const std::string& name, int64_t count, const float*& out_ptr);

    /// `count` > 0: only that many of the rows, from `first` on.
    bool resolve_pack_weight(const std::string& name, int64_t rows, int64_t cols, TensorRole role, WeightPlan& out,
                             bool from_source = false, int64_t first = 0, int64_t count = 0);
    bool has_bf16_source(const std::string& name) const;
    static QuantFormat stored_format(const WeightPlan& p) {
        return p.device_fmt != QuantFormat::Unknown ? p.device_fmt : p.source_fmt;
    }
    bool needs_f32(const WeightPlan& p, const std::string& name) {
        if (stored_format(p) == QuantFormat::F32) return true;
        err_ = name + ": the one-token kernels read it as F32, the pack stores " + backend::quant_format_name(stored_format(p));
        return false;
    }
    bool resolve_hc_plan(const std::string& prefix, bool has_inject, HcPlan& out);
    bool resolve_joined(const std::string& down, const std::string& inject, HcPlan& out, bool& joined);
    bool resolve_linear(const std::string& name, int64_t rows, int64_t cols, TensorRole role, LinearPlan& out,
                        int64_t first = 0, int64_t count = 0);
    QsaShape qsa_shape() const;
    bool resolve_moe(const std::string& prefix, LayerRuntime& L);
    bool setup_global_plans();
    bool setup_layers();
    bool allocate_layer_states();
    bool open_chat_state();
    bool open_ple_history();
    /// What a conversation owns on this card while another one is the current one: where it stands and what it reads, its
    /// tokens, its K/V, its recurrent state with the copies set aside, and each QSA layer's open index block and K/V ranges.
    struct Chat {
        struct Layer {
            QsaIndexerBuffers index;
            QsaKvPools kv;
        };
        int64_t position = 0, reading = 0, read_from = 0, read_to = 0, written = 0;
        bool rounded = false, long_read = false, aside_next = false, copied = false, cutting = false;
        int window = 0, cut_rows = 0;
        core::ChunkPlan plan;
        std::vector<int32_t> tokens;
        core::PooledKv kv;
        float *ple = nullptr, *ple_before = nullptr, *gdn = nullptr, *gdn_before = nullptr, *index_before = nullptr;
        std::vector<Layer> layers;   // by QSA layer
        basalt::oldgpu::BlockSpan span;   // of the block drafter's context
        bool asked = false;
    };
    std::vector<Chat> chats_;   // by slot, with two or more conversations; the current one's entry holds nothing
    int chat_ = 0;              // the current one
    int fed_chat_ = 0;          // whose rows the last feed left on the card; -1: a row each of fed_slots_
    std::vector<int> fed_slots_;
    void swap_chat(Chat& c);
    /// A row of a pass that holds several conversations, on every card of a split; none while a feed is one conversation's.
    struct ChatRow {
        int slot = 0;
        int64_t pos = 0;
    };
    std::vector<ChatRow> together_;
    /// Row r's recurrent state, n-gram history, open index block and K/V: the current conversation's, or its own in a pass of several.
    Chat* chat_of(int r) { return together_.empty() || together_[static_cast<size_t>(r)].slot == chat_ ? nullptr : &chats_[static_cast<size_t>(together_[static_cast<size_t>(r)].slot)]; }
    float* gdn_of(int r) { return chat_of(r) != nullptr ? chat_of(r)->gdn : d_gdn_state_all_; }
    float* ple_of(int r) { return chat_of(r) != nullptr ? chat_of(r)->ple : ple_hist_dev_; }
    QsaIndexerBuffers& index_of(int r, LayerRuntime& L) { return chat_of(r) != nullptr ? chat_of(r)->layers[static_cast<size_t>(L.qsa_slot)].index : L.qsa_ib; }
    const QsaKvPools& kv_of(int r, LayerRuntime& L) { return chat_of(r) != nullptr ? chat_of(r)->layers[static_cast<size_t>(L.qsa_slot)].kv : L.qsa_on_card; }
    /// How many of `rows` rows a launch takes that works on one conversation's memory.
    int of_one_chat(int rows) const { return together_.empty() ? rows : 1; }
    /// The rows of the last feed are the current conversation's: another one's feed since has taken their place. `row`: its row
    /// among those on the card.
    bool rows_here(int& row) {
        if (lo_ > 0 || fed_chat_ == chat_) return true;   // a later card of a split is asked by the first
        if (const auto at = std::find(fed_slots_.begin(), fed_slots_.end(), chat_); fed_chat_ < 0 && row == 0 && at != fed_slots_.end()) {
            row = static_cast<int>(at - fed_slots_.begin());
            return true;
        }
        err_ = "internal: the rows of this conversation's last feed are gone, another conversation was fed since";
        return false;
    }
    bool open_chats();
    bool build_rope_tables();

    bool run_chunk(const std::vector<int32_t>& seq, int rows, int64_t pos0, bool prompt);
    bool embed_row(int32_t token, float* to, std::string& err) const;
    bool run_layer(int li, int rows, bool prompt);
    bool run_qsa_layer(LayerRuntime& L, int64_t r0, int rows, int64_t chunk, bool prompt);
    Unread unread_;   // of the last feed's rows on this card
    LastLayer last_layer() const { return {layers_[static_cast<size_t>(gm_.n_layers) - 1].is_qsa, mtp_ != nullptr, history_.on()}; }
    /// Whether the chunk's rows leave this layer at its keys and values: nobody reads what comes after them.
    bool ends_at_cells(int64_t li) const { return unread_.rows() && li + 1 == gm_.n_layers; }
    bool append_index(LayerRuntime& L, const QsaIndexerBuffers& to, const float* raw, int64_t r0, int rows, bool chunk);
    /// A routed chunk's rows left to the host that come with their logits: a row in 2,000 of real text is left, room for one in 64.
    static int64_t spill_rows(int64_t rows) { return std::max<int64_t>(16, rows / 64); }
    /// What the host takes of a chunk the card routed, in floats: ids, weights, the spill's count, its rows, their logits.
    int64_t routes_floats(int64_t rows) const { return rows * 2 * gm_.n_expert_used + 1 + spill_rows(rows) * (1 + gm_.n_expert); }
    bool route_left(int rows, std::vector<int32_t>& ids, std::vector<float>& weights);
    bool run_moe_layer(LayerRuntime& L, int rows, bool prompt);

    // A few tokens take few launches: a half's residual write waits for the launch that reads the stack next.
    static constexpr int kRowTokens = backend_ext::kRowTokens;
    backend_ext::RowHcOpenArgs row_write_[kRowTokens];
    cudaEvent_t routed_ready_ = nullptr;
    bool upload_part(int64_t li, const std::vector<int32_t>& experts, size_t part);
    bool open_places(int64_t li);
    bool read_ahead(int64_t li, int rows);
    bool read_on();
    uint8_t* stream_place(size_t part, size_t k) const { return d_stream_buf_ + (part * kStreamBlobs + k) * layer_blob_; }
    bool run_row_layer(int li, int rows, bool prompt);
    bool run_row_moe(LayerRuntime& L, int rows, bool prompt);
    void fill_open(float* R, const HcPlan* plan, int rows);
    bool row_open(float* R, int rows);
    bool row_hc_read(float* R, const HcPlan& plan, float* mixed, float* inject, int rows);
    bool row_products(std::initializer_list<backend_ext::RowProduct> p, const char* what) {
        return row_products(p.begin(), static_cast<int>(p.size()), what);
    }
    /// In the runtime's queue, or in `in`.
    bool row_products(const backend_ext::RowProduct* p, int n, const char* what, cudaStream_t in = nullptr);
    basalt::oldgpu::SideUse side_use_;
    basalt::oldgpu::SideQueues side_;   // two for the experts of a few tokens, the last for the shared expert
    static constexpr int kSharedQueue = basalt::oldgpu::SideQueues::kQueues - 1;
    /// A long chunk, which has no other use for them, copies the experts that take a place in the tier there, beside its launches.
    static constexpr int kPlaceQueue = 0;
    /// --row-inputs int16: a product with this many outputs or more reads its inputs in 16 bits, for up to kRowTokens tokens; by its
    /// shape and type alone, never by the number of tokens, so that a token's bits are the same in any window.
    static constexpr int kFineFrom = 2048, kFineCols = 8192;
    bool fine(const backend_ext::RowProduct& p) const {
        return rows_int16_ && p.rows >= kFineFrom && p.cols <= kFineCols && basalt::oldgpu::q16_rows_take(p.fmt, p.cols);
    }
    /// p's product by q16_rows.hpp. `codes_there`: the product before had the same x.
    bool fine_product(const backend_ext::RowProduct& p, const char* what, bool codes_there = false);
    bool head_product(int rows);
    bool rows_int16_ = false;
    void* d_codes_ = nullptr;   // the inputs in 16 bits
    void* d_expert_codes_ = nullptr;   // and the experts'
    /// The layer's experts too, on the cards and on the CPU: by their types.
    bool experts_int16(int64_t li) const;
    /// Over `tokens` packed rows of x into packed rows of out.
    static backend_ext::RowProduct product(const WeightPlan& w, const float* x, float* out, int tokens,
                                           backend_ext::RowPost post = backend_ext::RowPost::Plain);
    /// `tokens` rows of `width` values, packed in x and out_stride apart in out; either may be page-locked host memory.
    static backend_ext::RowProduct row_copy(const float* x, float* out, int width, int out_stride, int tokens) {
        backend_ext::RowProduct p;
        p.post = backend_ext::RowPost::Copy;
        p.rows = p.x_stride = width;
        p.out_stride = out_stride;
        p.x = x;
        p.out = out;
        p.tokens = tokens;
        return p;
    }
    /// `n` indices, which pass as FP32 values do: a copy keeps the bits.
    static backend_ext::RowProduct table_copy(const int32_t* from, int32_t* to, int64_t n) {
        return row_copy(reinterpret_cast<const float*>(from), reinterpret_cast<float*>(to), static_cast<int>(n), 0, 1);
    }
    /// With `write_inject` it first takes along the write of `write` by that injection.
    struct SumWrite {   // of a long chunk's read: the sum its write lacks, or the write the read before it kept (HcReadArgs)
        const backend_ext::RoutedAddArgs* sum = nullptr;
        float* kept = nullptr;
        const float *bo = nullptr, *inject = nullptr;
    };
    bool hc_read(float* R, HcPlan& plan, float* mixed, float* inject, int rows, const char* what, const float* write = nullptr,
                 const float* write_inject = nullptr, const SumWrite* with = nullptr);
    bool norm(const float* x, const float* gamma, float* out, int64_t rows, int64_t cols, const char* what);
    bool norm_rope(std::initializer_list<backend_ext::NormRopeSet> sets, const char* what);
    bool compute_logits(int row);
    bool set_rows_by(int done, int rows);
    bool launch_logits(int from, int rows);
    bool run_head(int rows);
    bool score_all();
    bool take_head(const float* mixed, cudaEvent_t sent, int rows);
    bool fetch_logits(float* host, int rows);
    double head_speed();
    double product_speed();
    double link_speed();
    double layer_speed(double products, double head_rows) const;
    int64_t split_head(OldGpuQwen4Runtime& next, double speed_here, double speed_there);
    bool find_best(const float* logits, int rows, int64_t cols);
    bool best_found(int rows);
    bool find_top(int rows, int n, float temperature);
    PromptRows prompt_rows_;
    void ask_ple_rows(const uint32_t* ids, size_t n) const;
    bool take_ple_rows(const uint32_t* ids, size_t n, uint8_t* to, std::string& err) const;
    bool decode_ple_rows(const uint8_t* rows, int from, int to, std::string& err) const;
    bool fill_chunk_meta(int rows, int64_t pos0);
    bool upload_chunk_meta(int rows);
    bool read_inputs(int rows);

    // In a chunk of few rows the card waits for nothing but the host's next launch.  What the host has to do for it but not
    // at once is done here, while the card runs the launches up to the chunk's first routing.
    std::function<bool()> beside_;
    bool run_beside() { return beside_ == nullptr || std::exchange(beside_, nullptr)(); }
    basalt::oldgpu::ReadStop stop_;
    cudaEvent_t layers_done_ = nullptr;      // the last launch that reads an expert, and the last copy of one into the tier
    bool layers_ended(int rows);
    bool set_aside();
};

void OldGpuQwen4Runtime::cleanup() {
    help_.reset();
    uploads_.close();
    flights_.close();
    head_short_.close();
    host_.close();
    card_clock_.close();
    if (stream_ != nullptr) (void) cudaStreamSynchronize(stream_);
    file_.close();
    if (file_fd_ >= 0) platform::close_fd(file_fd_);
    file_fd_ = -1;
    h_file_ = nullptr;
    history_.close();
    if (prompt_products_) (void) ext_.prompt_products(device_, {});
    prompt_products_ = false;
    if (stream_ != nullptr) {
        (void) drain();
        for (cudaEvent_t* e : {&chunk_sent_, &routed_at_, &head_sent_}) {
            if (*e != nullptr) (void) cudaEventDestroy(*e);
            *e = nullptr;
        }
        side_.close();
        if (up_stream_ != nullptr) (void) cudaStreamDestroy(up_stream_);
        up_stream_ = nullptr;
        for (cudaEvent_t* e : {&routed_ready_, &layers_done_}) {
            if (*e != nullptr) (void) cudaEventDestroy(*e);
            *e = nullptr;
        }
        for (int h = 0; h < kMostParts; ++h) {
            if (up_done_[h] != nullptr) (void) cudaEventDestroy(up_done_[h]);
            if (use_done_[h] != nullptr) (void) cudaEventDestroy(use_done_[h]);
            up_done_[h] = use_done_[h] = nullptr;
        }
        for (cudaEvent_t& e : file_sent_) {
            if (e != nullptr) (void) cudaEventDestroy(e);
            e = nullptr;
        }
        for (WeightPlan* p : resolved_plans_)
            if (p != nullptr) backend::release_weight(device_, *p);
        resolved_plans_.clear();
        for (void* p : device_allocs_)
            if (p != nullptr) backend::WeightMemory::instance().free(p);
        device_allocs_.clear();
        for (void* p : host_allocs_)
            if (p != nullptr) cudaFreeHost(p);
        host_allocs_.clear();
        (void) cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    ram_.close();
    d_own_ = nullptr;
    d_R_ = d_mixed_ = d_block_out_ = d_shared_out_ = d_card_slots_ = d_host_slots_ = d_route_w_ = d_ple_emb_ = nullptr;
    d_route_src_ = nullptr;
    d_items_ = nullptr;
    d_hc_lo_ = d_hc_rs_ = d_hc_inject_ = d_hc_inject2_ = nullptr;
    hc_turns_ = {};
    hc_alone_.leave();
    d_head_mixed_ = d_router_logits_ = d_logits_ = d_cos_ = d_sin_ = nullptr;
    d_scratch_ = nullptr;
    d_page_table_ = nullptr;
    d_gdn_state_all_ = d_gdn_state_before_ = d_gdn_log_ = d_index_before_ = d_index_raw_ = d_ple_before_ = nullptr;
    d_q_full_ = d_qcur_ = d_kcur_ = d_vcur_ = d_attn_ = d_attn_gated_ = d_q_idx_ = d_idx_raw_ = nullptr;
    d_ids_ = d_steps_ = d_pos_input_ = d_pos_k_ = d_pos_q_ = d_pos_idx_ = nullptr;
    h_R_ = h_emb_ = h_ple_emb_ = h_mixed_ = h_host_slots_ = h_route_w_ = h_router_logits_ = h_logits_ = nullptr;
    h_steps_ = h_pos_input_ = h_pos_k_ = h_pos_q_ = h_pos_idx_ = nullptr;
    ple_hist_dev_ = nullptr;
}

template <class T>
T* OldGpuQwen4Runtime::alloc_dev_raw(size_t bytes, const char* what) {
    void* p = nullptr;
    const cudaError_t e = backend::WeightMemory::instance().alloc(&p, bytes);
    if (e != cudaSuccess || p == nullptr) {
        err_ = "device memory: " + std::to_string(bytes) + " bytes failed for " + what + ": " + cuda_text(e);
        return nullptr;
    }
    device_allocs_.push_back(p);
    return static_cast<T*>(p);
}

template <class T>
T* OldGpuQwen4Runtime::alloc_dev(size_t count, const char* what) {
    if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
        err_ = std::string("device allocation overflow for ") + what;
        return nullptr;
    }
    return alloc_dev_raw<T>(count * sizeof(T), what);
}

template <class T>
T* OldGpuQwen4Runtime::alloc_host_raw(size_t bytes, const char* what) {
    void* p = nullptr;
    const cudaError_t e = cudaMallocHost(&p, bytes == 0 ? 1 : bytes);
    if (e != cudaSuccess || p == nullptr) {
        err_ = std::string("cudaMallocHost(") + std::to_string(bytes) + ") failed for " + what + ": " + cuda_text(e);
        return nullptr;
    }
    host_allocs_.push_back(p);
    return static_cast<T*>(p);
}

template <class T>
T* OldGpuQwen4Runtime::alloc_host(size_t count, const char* what) {
    if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
        err_ = std::string("host allocation overflow for ") + what;
        return nullptr;
    }
    return alloc_host_raw<T>(count * sizeof(T), what);
}

bool OldGpuQwen4Runtime::sync_stream(const char* what) {
    const cudaError_t e = cudaStreamSynchronize(stream_);
    if (e != cudaSuccess) {
        err_ = std::string(what) + ": cudaStreamSynchronize failed: " + cuda_text(e);
        return false;
    }
    return true;
}

bool OldGpuQwen4Runtime::mark(Stage stage) {
    if (!timing_) return true;
    if (!sync_stream(kStageNames[stage])) return false;
    const auto now = std::chrono::steady_clock::now();
    stage_ms_[stage] += std::chrono::duration<double, std::milli>(now - stage_t0_).count();
    stage_t0_ = now;
    return true;
}

void OldGpuQwen4Runtime::report_stages(const char* phase, int64_t tokens) {
    if (!timing_ || tokens <= 0) return;
    std::string line;
    double total = 0.0;
    for (int i = 0; i < kStageCount; ++i) {
        char buf[64];
        std::snprintf(buf, sizeof buf, " %s %.3f", kStageNames[i], stage_ms_[i] / static_cast<double>(tokens));
        line += buf;
        total += stage_ms_[i];
        stage_ms_[i] = 0.0;
    }
    basalt::log::info("basalt generate", "stage ms per token, %s (%lld tokens, synced):%s total %.3f", phase,
                      static_cast<long long>(tokens), line.c_str(), total / static_cast<double>(tokens));
    if (history_.on())
        basalt::log::info("basalt generate", "attention history, %s: %.1f blocks a token from RAM", phase, static_cast<double>(history_.fetched()) / static_cast<double>(tokens));
    if (routes_ > 0)
        basalt::log::info("basalt generate", "routes, %s: the card left %lld of %lld rows to the host", phase, static_cast<long long>(routes_left_), static_cast<long long>(routes_));
    routes_ = routes_left_ = 0;
    if (const auto [layers, windows] = share_.left_out(); layers > 0)
        basalt::log::info("basalt generate", "experts missed, %s: the CPU gets none in %d of %lld layers, for up to %lld windows", phase, layers, static_cast<long long>(hi_ - lo_),
                          static_cast<long long>(windows));
    report_host(phase);
}

/// What the CPU took of the experts of the long chunks since the last report.
void OldGpuQwen4Runtime::report_host(const char* phase) {
    if (host_layers_ > 0)
        basalt::log::info("basalt generate", "experts on the CPU, %s: %lld of %lld off the card, %lld of them for the tier afterwards, in %lld layers, %.3f ms a layer for its products, %.3f for the card's steps",
                          phase, static_cast<long long>(host_experts_), static_cast<long long>(host_off_), static_cast<long long>(host_tier_), static_cast<long long>(host_layers_),
                          host_took_.cpu_us / (1e3 * static_cast<double>(host_layers_)), host_took_.card_us / (1e3 * static_cast<double>(host_layers_)));
    host_experts_ = host_off_ = host_tier_ = host_layers_ = 0;
    host_took_ = {};
    if (copy_windows_ > 0)
        basalt::log::info("basalt generate", "copy windows: %lld of %lld tokens, %lld of them accepted; %lld windows broke off and %lld tokens were read again; %lld compared, %lld differ",
                          static_cast<long long>(copy_windows_), static_cast<long long>(copy_tokens_),
                          static_cast<long long>(copy_tokens_ - copy_dropped_), static_cast<long long>(copy_broke_), static_cast<long long>(copy_again_),
                          static_cast<long long>(copy_checked_), static_cast<long long>(copy_differ_));
    copy_windows_ = copy_tokens_ = copy_broke_ = copy_dropped_ = copy_again_ = copy_checked_ = copy_differ_ = 0;
}

bool OldGpuQwen4Runtime::copy_h2d_async(void* dst, const void* src, size_t bytes, const char* what) {
    if (bytes == 0) return true;
    const cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream_);
    if (e != cudaSuccess) {
        err_ = std::string(what) + ": H2D copy failed: " + cuda_text(e);
        return false;
    }
    return true;
}

bool OldGpuQwen4Runtime::send_table(void* dst, const void* src, size_t bytes, int rows, const char* what) {
    return rows < kReadAheadRows ? copy_h2d_async(dst, src, bytes, what)
                                 : check_result(backend_ext::cuda::fetch_table(stream_, dst, src, bytes), what);
}

bool OldGpuQwen4Runtime::copy_d2h_async(void* dst, const void* src, size_t bytes, const char* what) {
    if (bytes == 0) return true;
    const cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream_);
    if (e != cudaSuccess) {
        err_ = std::string(what) + ": D2H copy failed: " + cuda_text(e);
        return false;
    }
    return true;
}
bool OldGpuQwen4Runtime::copy_d2h_sync(void* dst, const void* src, size_t bytes, const char* what) {
    return copy_d2h_async(dst, src, bytes, what) && (bytes == 0 || sync_stream(what));
}

bool OldGpuQwen4Runtime::copy_dev_to_dev_async(void* dst, const void* src, size_t bytes, const char* what, cudaStream_t in) {
    if (bytes == 0) return true;
    const cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, in != nullptr ? in : stream_);
    if (e != cudaSuccess) {
        err_ = std::string(what) + ": D2D copy failed: " + cuda_text(e);
        return false;
    }
    return true;
}

bool OldGpuQwen4Runtime::check_result(const backend::Result& r, const char* what) {
    if (r.ok()) return true;
    err_ = std::string(what) + ": " + r.message;
    return false;
}

bool OldGpuQwen4Runtime::parse_meta_tensor(const std::string& name, const core::Json& t, const uint8_t* section,
                                          uint64_t section_bytes, MetaTensor& out) {
    const core::Json* tid = t.get("type_id");
    const core::Json* sh = t.get("shape");
    const core::Json* off = t.get("offset");
    const core::Json* bytes = t.get("bytes");
    if (tid == nullptr || !tid->is_number() || tid->u64() > 0xFFFF || sh == nullptr || !sh->is_array() ||
        sh->items.empty() || sh->items.size() > 2 || off == nullptr || !off->is_number() || bytes == nullptr ||
        !bytes->is_number()) {
        err_ = "meta.tensors['" + name + "'] is malformed";
        return false;
    }
    if (const core::Json* sec = t.get("section"); sec != nullptr && sec->is_string() && sec->s != "gguf") {
        err_ = "meta.tensors['" + name + "'] names section '" + sec->s + "'; old-GPU Qwen4 v1 reads only gguf";
        return false;
    }
    out.type_id = static_cast<int>(tid->u64());
    out.fmt = backend::quant_format_from_type(static_cast<uint16_t>(out.type_id));
    const uint64_t ne0 = sh->items[0].u64();
    const uint64_t ne1 = sh->items.size() >= 2 ? sh->items[1].u64() : 1;
    if (ne0 == 0 || ne1 == 0 || ne0 > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        ne1 > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        err_ = "meta.tensors['" + name + "'] has an invalid shape";
        return false;
    }
    out.cols = static_cast<int64_t>(ne0);
    out.rows = static_cast<int64_t>(ne1);
    out.bytes = bytes->u64();
    if (out.bytes == 0 || out.bytes % static_cast<uint64_t>(out.rows) != 0) {
        err_ = "meta.tensors['" + name + "'] bytes are not whole rows";
        return false;
    }
    out.row_bytes = static_cast<int64_t>(out.bytes / static_cast<uint64_t>(out.rows));
    const uint64_t rel = off->u64();
    if (rel > section_bytes || out.bytes > section_bytes - rel) {
        err_ = "meta.tensors['" + name + "'] lies outside the gguf section";
        return false;
    }
    out.data = section + rel;
    if (out.fmt == QuantFormat::Unknown) {
        err_ = "meta.tensors['" + name + "'] has unknown type id " + std::to_string(out.type_id);
        return false;
    }
    int elems = 0, bbytes = 0;
    if (!backend::quant_block_geometry(out.fmt, elems, bbytes) || elems <= 0 || bbytes <= 0 ||
        out.cols % elems != 0 || out.row_bytes != (out.cols / elems) * bbytes) {
        err_ = "meta.tensors['" + name + "'] type/bytes disagree with " + backend::quant_format_name(out.fmt) +
               " geometry";
        return false;
    }
    return true;
}

/// Maps a pack for reading; its sections lie inside the file.
bool OldGpuQwen4Runtime::map_pack(const core::ModelFile& file, platform::MappedFile& map) {
    if (file.part_paths().size() != 1) {
        err_ = "multi-part packs are not supported by the old-GPU Qwen4 v1 runtime";
        return false;
    }
    const std::string path = file.part_paths().front();
    std::string why;
    auto mapped = platform::MappedFile::open_ro(path, &why);
    if (!mapped || mapped->data() == nullptr) {
        err_ = "cannot map " + path + ": " + why;
        return false;
    }
    map = std::move(*mapped);
    return true;
}

/// meta.tensors, into meta_tensors_.
bool OldGpuQwen4Runtime::read_tensors(const core::ModelFile& file, const platform::MappedFile& map) {
    const core::ModelFile::Section* section = file.find("gguf");
    const core::Json* tensors = file.meta().get("tensors");
    if (section == nullptr || section->offset > map.size() || section->bytes > map.size() - section->offset || tensors == nullptr ||
        !tensors->is_object()) {
        err_ = file.path() + " has no gguf section inside the file, or meta has no tensors object";
        return false;
    }
    for (const auto& [name, t] : tensors->members) {
        MetaTensor mt;
        if (!parse_meta_tensor(name, t, map.data() + section->offset, section->bytes, mt)) return false;
        meta_tensors_.emplace(name, mt);
    }
    return true;
}

/// The matrices the pack holds only as rows for newer cards, into meta_tensors_: int8 codes with an FP32 scale a row (dense_i8,
/// head_i8), which become Q8_0, and E4M3 codes with a BF16 scale a row (hc_fp8), which become BF16.
bool OldGpuQwen4Runtime::read_row_forms(const core::ModelFile& file, const platform::MappedFile& map) {
    const auto add = [&](const std::string& name, const char* section, const core::Json* rows, const core::Json* cols, uint64_t codes, const core::Json* scales, bool fp8) {
        const core::ModelFile::Section* s = file.find(section);
        const bool sized = s != nullptr && s->offset <= map.size() && s->bytes <= map.size() - s->offset && rows != nullptr && rows->is_number() && cols != nullptr &&
                           cols->is_number() && scales != nullptr && scales->is_number();
        const uint64_t r = sized ? rows->u64() : 0, c = sized ? cols->u64() : 0;
        if (r == 0 || c == 0 || r >> 31 != 0 || c >> 31 != 0 || c % 32 != 0 || codes > s->bytes || r * c > s->bytes - codes || scales->u64() > s->bytes ||
            r * (fp8 ? 2 : 4) > s->bytes - scales->u64()) {
            err_ = std::string("meta.") + section + ": " + name + " is malformed or lies outside the section";
            return false;
        }
        MetaTensor t;
        t.fmt = fp8 ? QuantFormat::BF16 : QuantFormat::Q8_0;
        t.type_id = static_cast<int>(t.fmt);
        t.rows = static_cast<int64_t>(r), t.cols = static_cast<int64_t>(c);
        t.row_bytes = fp8 ? 2 * t.cols : t.cols / 32 * 34;
        t.bytes = r * static_cast<uint64_t>(t.row_bytes);
        t.data = map.data() + s->offset + codes, t.scales = map.data() + s->offset + scales->u64();
        meta_tensors_.emplace(name, t);
        return true;
    };
    const core::Json& meta = file.meta();
    if (const core::Json* head = meta.get("head_i8"); head != nullptr && !add("output.weight", "head_i8", head->get("out"), head->get("in"), 0, head->get("scales_offset"), false)) return false;
    for (const bool fp8 : {false, true}) {
        const char* section = fp8 ? "hc_fp8" : "dense_i8";
        const core::Json* record = meta.get(section);
        const core::Json* tensors = record != nullptr ? record->get("tensors") : nullptr;
        if (tensors == nullptr || !tensors->is_object()) continue;
        for (const auto& [name, t] : tensors->members) {
            const core::Json* codes = t.get(fp8 ? "codes" : "offset");
            if (!add(name, section, t.get(fp8 ? "rows" : "out"), t.get(fp8 ? "cols" : "in"), codes != nullptr && codes->is_number() ? codes->u64() : ~uint64_t{0},
                     t.get(fp8 ? "scales" : "scales_offset"), fp8))
                return false;
        }
    }
    return true;
}

/// `rows` rows of `t` from `first` on, in its format; `made` holds them where the pack has another form. A row's FP32 scale is
/// rounded to FP16, and a product of FP8 code and scale to BF16.
const uint8_t* stored(const MetaTensor& t, int64_t first, int64_t rows, std::vector<uint8_t>& made) {
    if (t.scales == nullptr) return t.data + first * t.row_bytes;
    made.resize(static_cast<size_t>(rows * t.row_bytes));
    const bool fp8 = t.fmt == QuantFormat::BF16;
    if (!fp8) basalt::oldgpu::to_blocks(static_cast<int>(QuantFormat::I8), t.data, t.rows, t.cols, first, rows, made.data());
    std::string err;
    (void) in_parts(static_cast<int>(rows), err, [&](int from, int to, std::string&) {
        for (int64_t r = from; r < to; ++r) {
            uint8_t* row = made.data() + r * t.row_bytes;
            if (fp8) {
                uint16_t scale, value;
                std::memcpy(&scale, t.scales + 2 * (first + r), 2);
                for (int64_t c = 0; c < t.cols; ++c) {
                    value = kernels::bf16_from_f32(backend::lowbit::e4m3_to_f32(t.data[(first + r) * t.cols + c]) * kernels::f32_from_bf16(scale));
                    std::memcpy(row + 2 * c, &value, 2);
                }
            } else {
                float scale;
                std::memcpy(&scale, t.scales + 4 * (first + r), 4);
                const ggml_fp16_t half = ggml_fp32_to_fp16(scale);
                for (int64_t at = 0; at < t.row_bytes; at += 34) std::memcpy(row + at, &half, 2);
            }
        }
        return true;
    });
    return made.data();
}

/// The index of the section `pool`, into dense_rows_.
bool OldGpuQwen4Runtime::read_dense_index(const core::ModelFile& file, const platform::MappedFile& map, const std::string& pool) {
    const core::ModelFile::Section* section = file.find(pool);
    if (section == nullptr || section->bytes == 0 || section->offset > map.size() || section->bytes > map.size() - section->offset) {
        err_ = file.path() + " has no " + pool + " section inside the file";
        return false;
    }
    const uint8_t* base = map.data() + section->offset;
    std::vector<uint8_t> index_bytes;
    if (!file.read(pool + ".index", index_bytes, err_)) return false;
    std::istringstream in(std::string(index_bytes.begin(), index_bytes.end()));
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        char name[256] = {0};
        int part = 0, kind = 0;
        unsigned long long src_off = 0, src_bytes = 0, dst_off = 0, dst_bytes = 0;
        long long ne0 = 0, ne1 = 0;
        const int n = std::sscanf(line.c_str(), "%255s %d %d %llu %llu %llu %llu %lld %lld", name, &part, &kind,
                                  &src_off, &src_bytes, &dst_off, &dst_bytes, &ne0, &ne1);
        if (n != 9) {
            err_ = pool + ".index: malformed row: " + line;
            return false;
        }
        if (part != 0) {
            err_ = pool + ".index: row " + std::string(name) + " names file " + std::to_string(part) +
                   "; this pack reader has one dense file";
            return false;
        }
        DenseRow r;
        r.kind = kind;
        r.src_off = src_off;
        r.src_bytes = src_bytes;
        r.data = dst_bytes > 0 ? base + dst_off : nullptr;
        r.dst_bytes = dst_bytes;
        r.ne0 = ne0;
        r.ne1 = ne1;
        if (r.dst_bytes > 0) {
            if (dst_bytes > section->bytes || dst_off > section->bytes - dst_bytes) {
                err_ = pool + ".index: row " + std::string(name) + " lies outside the dense section";
                return false;
            }
            if (r.kind != 2 && r.kind != 4 && r.kind != 5) {
                err_ = pool + ".index: row " + std::string(name) + " uses dense kind " + std::to_string(r.kind) +
                       " (this runtime supports raw F32 kind 2, BF16 kind 4 and F16 kind 5)";
                return false;
            }
        } else if (r.kind != 0) {
            err_ = pool + ".index: native row " + std::string(name) + " has nonzero kind " +
                   std::to_string(r.kind);
            return false;
        }
        dense_rows_.emplace(name, r);
    }
    return true;
}

/// The layout of an experts section, whose layers are `first` on.
bool OldGpuQwen4Runtime::read_expert_layout(const core::ModelFile& file, const std::string& section, int64_t first,
                                            std::vector<ExpertLayoutRow>& out) {
    const uint64_t bytes = file.find(section) != nullptr ? file.find(section)->bytes : 0;
    std::vector<uint8_t> text;
    if (!file.read(section + ".layout", text, err_)) return false;
    ExpertsLayoutSummary layout;
    const auto refuse = [&](const std::string& why) { return err_ = file.path() + ": " + section + ": " + why, false; };
    if (!parse_experts_layout(std::string(text.begin(), text.end()), layout, err_, first)) return refuse(err_);
    if (layout.n_layers != static_cast<int64_t>(out.size()) || layout.n_expert != gm_.n_expert || layout.total_bytes != bytes)
        return refuse(std::to_string(layout.n_layers) + " layers of " + std::to_string(layout.n_expert) + " experts in " + std::to_string(layout.total_bytes) +
                      " bytes, but the model has " + std::to_string(out.size()) + " of " + std::to_string(gm_.n_expert) + " and the section " + std::to_string(bytes) + " bytes");
    for (size_t l = 0; l < out.size(); ++l) {
        ExpertLayoutRow& row = out[l];
        row.gate_fmt = layout.gate(l), row.up_fmt = layout.gate_up_fmt[l], row.down_fmt = layout.down_fmt[l], row.offset = layout.offsets[l], row.blob_bytes = layout.blob_bytes[l];
        const int up_type = static_cast<int>(row.up_fmt), down_type = static_cast<int>(row.down_fmt);
        if (const std::string why = basalt::oldgpu::experts_refused(up_type, down_type, true, static_cast<int>(row.gate_fmt)); !why.empty()) return refuse(why);
        int64_t gate_row_bytes = 0, up_row_bytes = 0, down_row_bytes = 0;
        if (!row_bytes_for_format(row.gate_fmt, gm_.n_embd, gate_row_bytes, err_) || !row_bytes_for_format(row.up_fmt, gm_.n_embd, up_row_bytes, err_) || !row_bytes_for_format(row.down_fmt, gm_.n_ff, down_row_bytes, err_)) return false;
        row.gate_bytes = static_cast<uint64_t>(gm_.n_ff) * static_cast<uint64_t>(gate_row_bytes);
        row.gu_bytes = row.gate_bytes + static_cast<uint64_t>(gm_.n_ff) * static_cast<uint64_t>(up_row_bytes);
        row.down_bytes = static_cast<uint64_t>(gm_.n_embd) * static_cast<uint64_t>(down_row_bytes);
        row.scale_bytes = basalt::oldgpu::scale_tail(up_type, down_type);
        if (const uint64_t want = row.gu_bytes + row.down_bytes + row.scale_bytes; want != row.blob_bytes)
            return refuse("an expert of layer " + std::to_string(first + static_cast<int64_t>(l)) + " has " + std::to_string(row.blob_bytes) + " bytes, its matrices take " + std::to_string(want));
    }
    return true;
}

bool OldGpuQwen4Runtime::parse_pack() {
    const core::ModelFile::Section* experts = model_file_.find("experts");
    if (experts == nullptr || experts->bytes == 0) {
        err_ = "pack lacks an experts section";
        return false;
    }
    experts_off_ = experts->offset;
    if (!map_pack(model_file_, map_)) return false;
    if (experts_off_ > map_.size() || experts->bytes > map_.size() - experts_off_) {
        err_ = "pack sections run past the mapped file";
        return false;
    }
    try {
        gguf_.reset(new basalt::GgufFile(model_file_.path()));
    } catch (const std::exception& e) {
        err_ = std::string("cannot open the pack's GGUF view: ") + e.what();
        return false;
    }
    expert_layers_.assign(static_cast<size_t>(gm_.n_layers), ExpertLayoutRow{});
    if (!read_tensors(model_file_, map_) || !read_row_forms(model_file_, map_) || !read_dense_index(model_file_, map_, "dense") ||
        !read_expert_layout(model_file_, "experts", 0, expert_layers_))
        return false;
    expert_shape_.n_in = static_cast<int>(gm_.n_embd), expert_shape_.n_ff = static_cast<int>(gm_.n_ff), expert_shape_.gated = true;
    mixed_ = std::any_of(expert_layers_.begin(), expert_layers_.end(), [](const ExpertLayoutRow& ex) { return ex.mixed(); });

    // token_embd and PLE table from meta.tensors
    const auto readable = [&](const char* name, const MetaTensor& t) {   // a row of it, now rather than at the first token
        std::vector<float> probe(static_cast<size_t>(t.cols), 0.0f);
        std::string derr;
        if (dequantize_row_host(t.fmt, t.data, t.cols, t.row_bytes, probe.data(), derr)) return true;
        err_ = std::string(name) + " format " + backend::quant_format_name(t.fmt) + " is not supported by the host row decoder: " + derr;
        return false;
    };
    {
        const auto it = meta_tensors_.find("token_embd.weight");
        if (it == meta_tensors_.end()) {
            err_ = "pack lacks meta.tensors['token_embd.weight']";
            return false;
        }
        const MetaTensor& mt = it->second;
        if (mt.cols != gm_.n_embd || mt.rows != n_vocab_) {
            err_ = "token_embd.weight shape (" + std::to_string(mt.rows) + " x " + std::to_string(mt.cols) +
                   ") disagrees with geometry/vocabulary (" + std::to_string(n_vocab_) + " x " +
                   std::to_string(gm_.n_embd) + ")";
            return false;
        }
        if (!readable("token embedding", mt)) return false;
        embed_fmt_ = mt.fmt;
        embed_rows_ = mt.rows;
        embed_cols_ = mt.cols;
        embed_row_bytes_ = mt.row_bytes;
        embed_base_ = mt.data;
    }
    const auto table_it = meta_tensors_.find("per_layer_token_embd.weight");
    const bool has_ple_weights = dense_rows_.count("blk.1.ple_key.weight") != 0;
    if (table_it != meta_tensors_.end()) {
        if (!has_ple_weights) {
            err_ = "pack has per_layer_token_embd.weight but no blk.1.ple_key.weight (incomplete PLE weights)";
            return false;
        }
        if (gm_.dense() || gm_.ple_layer != 1) {
            err_ = "old-GPU Qwen4 v1 PLE supports only routed packs whose PLE layer is 1";
            return false;
        }
        const MetaTensor& mt = table_it->second;
        if (mt.cols != gm_.ple_dim || gm_.ple_dim <= 0 || gm_.ple_dim % 32 != 0 ||
            gm_.ple_dim * basalt::kernels::PLE_N_HEADS != gm_.n_embd) {
            err_ = "per_layer_token_embd.weight width " + std::to_string(mt.cols) + " disagrees with ple_dim " +
                   std::to_string(gm_.ple_dim) + " / n_embd " + std::to_string(gm_.n_embd);
            return false;
        }
        ple_table_fmt_ = mt.fmt;
        ple_table_rows_ = mt.rows;
        ple_table_cols_ = mt.cols;
        ple_table_row_bytes_ = mt.row_bytes;
        ple_table_base_ = mt.data;
        ple_table_at_ = static_cast<uint64_t>(mt.data - map_.data());
        has_ple_ = true;
        if (!readable("PLE table", mt)) return false;
        const uint64_t table_bytes = static_cast<uint64_t>(ple_table_rows_ * ple_table_row_bytes_);
        platform::advise_random(ple_table_base_, table_bytes);   // a row not asked for in time costs its own page
        if (o_.ple_io == "ram" && lo_ == 0) {   // before the experts and the K/V take their RAM
            core::LoadPlan reads;
            core::Loader loader;
            if (!ple_ram_.open(model_file_.path(), static_cast<uint64_t>(ple_table_base_ - map_.data()), table_bytes, core::RamTable::kNgramPart, reads, err_) ||
                !loader.run(reads, err_)) {
                err_ = "--ple-io ram: " + err_;
                return false;
            }
            ple_table_base_ = ple_ram_.data();
        }
    } else if (has_ple_weights) {
        err_ = "pack has blk.1.ple_key.weight but no per_layer_token_embd.weight PLE table";
        return false;
    }

    // GGUF metadata: context length, rope scaling, PLE hash constants
    const basalt::MetaValue* ctx = gguf_->get("qwen4exp.context_length");
    if (ctx != nullptr && ctx->is_num()) context_length_model_ = static_cast<int64_t>(ctx->num());
    if (context_length_model_ > 0 && o_.max_context > context_length_model_) {
        err_ = "--max-context " + std::to_string(o_.max_context) + " exceeds the model context " +
               std::to_string(context_length_model_);
        return false;
    }
    {
        const basalt::model::RopeKeys keys = basalt::model::rope_keys(*gguf_, "qwen4exp");
        if (!basalt::model::resolve_rope_scaling(o_.rope, keys, o_.max_context, "basalt generate", rope_scaling_,
                                                 err_))
            return false;
    }
    if (has_ple_) {
        basalt::kernels::PleConsts consts;
        const std::string e = basalt::kernels::ple_consts_from_meta(*gguf_, consts);
        if (!e.empty()) {
            err_ = "PLE metadata: " + e;
            return false;
        }
        prompt_rows_.open(consts, static_cast<size_t>(ple_table_row_bytes_), [this](const uint32_t* ids, size_t n) { ask_ple_rows(ids, n); },
                          [this](const uint32_t* ids, size_t n, uint8_t* to, std::string& err) { return take_ple_rows(ids, n, to, err); },
                          [this](const uint8_t* rows, int from, int to, std::string& err) { return decode_ple_rows(rows, from, to, err); }, platform::thread_drive_bytes);
        const auto meta_int = [&](const char* key, int64_t def) -> int64_t {
            const basalt::MetaValue* v = gguf_->get(key);
            return v != nullptr && v->is_num() ? static_cast<int64_t>(v->num()) : def;
        };
        const int64_t ngram_size = meta_int("qwen4exp.ple.ngram_size", 3);
        const int64_t heads_per = meta_int("qwen4exp.ple.heads_per_ngram", 8);
        ple_conv_kernel_ = meta_int("qwen4exp.ple.conv_kernel", 4);
        if (ngram_size != basalt::kernels::NGRAM_SIZE || heads_per != basalt::kernels::HEADS_PER_NGRAM) {
            err_ = "PLE ngram_size/heads_per_ngram are not the supported 3/8";
            return false;
        }
        if (ple_conv_kernel_ < 2 || ple_conv_kernel_ > 16) {
            err_ = "PLE conv_kernel out of supported range";
            return false;
        }
        ple_dilation_ = ngram_size;
        ple_history_rows_ = (ple_conv_kernel_ - 1) * ple_dilation_;
    }
    return true;
}

bool OldGpuQwen4Runtime::validate_request() {
    if (o_.batch > 1) {   // several conversations take turns: what only one can have yet is refused by name
        const char* one = !o_.serve ? "a server (--serve)" : o_.vision ? "no --vision" : o_.copy_window > 0 ? "no --copy-window" : nullptr;
        if (one != nullptr) {
            err_ = "--max-running " + std::to_string(o_.batch) + ": several conversations on this card need " + one + " for now";
            return false;
        }
    }
    if (!o_.images.empty() && !o_.vision_in_engine) {
        err_ = "--image needs --vision";
        return false;
    }
    if (!o_.drafter.empty() || !o_.dflash2.empty() || !o_.dmtp.empty()) {
        err_ = "the old-GPU Qwen4 runtime drafts with the model's own draft layer only: --mtp FILE";
        return false;
    }
    if (o_.spec > 1 && o_.spec_oracle.empty() && o_.mtp.empty() && !lookup_drafts()) {
        err_ = o_.serve && o_.reproducible && o_.suffix_draft > 0
                   ? "--spec needs a drafter: --mtp FILE (a server's lookup in the conversation is off under --reproducible)"
                   : "--spec needs a drafter: --mtp FILE, or a server's lookup in the conversation (--suffix-draft)";
        return false;
    }
    if (o_.copy_window > kCopyRows) {
        err_ = "--copy-window: at most " + std::to_string(kCopyRows) + " tokens";
        return false;
    }
    if (o_.copy_window > 0 && o_.reproducible) {
        err_ = "--copy-window reads copied text in a prompt's arithmetic and sizes its windows by measured times: not with --reproducible";
        return false;
    }
    if (!o_.draft_vocab.empty()) {
        err_ = "draft vocabularies are not implemented in the old-GPU Qwen4 v1 runtime";
        return false;
    }
    if (o_.gpus.cards.size() > 2 || (o_.gpus.cards.size() == 2 && o_.gpus.mode != program::GpuMode::Split)) {
        err_ = "the old-GPU Qwen4 runtime runs one card, or two with --gpu-mode split";
        return false;
    }
    const std::string kv = o_.kv.empty() ? std::string("fp16") : o_.kv;
    if (kv != "fp16" && kv != "int8") {
        err_ = "--kv " + kv + " is not supported by the old-GPU Qwen4 v1 runtime (only fp16 and int8 KV pools)";
        return false;
    }
    if (gm_.dense()) {
        err_ = "dense Qwen4 packs are not implemented in the old-GPU Qwen4 v1 runtime (routed A3B experts only)";
        return false;
    }
    if (!o_.serve) {   // a server's requests bring their own
        if (o_.tokens.empty()) {
            err_ = "--tokens is required (pre-tokenized prompt ids, comma-separated)";
            return false;
        }
        if (o_.max_new <= 0 || o_.max_context <= 0 || o_.max_new > o_.max_context ||
            o_.tokens.size() > static_cast<size_t>(o_.max_context - o_.max_new)) {
            err_ = "positive --max-new and --max-context must fit the prompt and generation";
            return false;
        }
        for (int64_t t : o_.tokens) {
            if (t < 0 || t >= n_vocab_) {
                err_ = "prompt token " + std::to_string(t) + " is outside the vocabulary 0.." + std::to_string(n_vocab_ - 1);
                return false;
            }
        }
    }
    if (o_.max_context > 2147483647LL - 8) {
        err_ = "--max-context must stay below 2^31";
        return false;
    }
    if (!std::isfinite(o_.temperature) || o_.temperature < 0.0f || !std::isfinite(o_.top_p) || o_.top_p <= 0.0f ||
        o_.top_p > 1.0f || o_.top_k < 0 || o_.pool_workers < 0) {
        err_ = "invalid sampling or pool worker option";
        return false;
    }
    if (!basalt::kernels::cpu::cpu_kernels_ok()) {
        err_ = "this CPU lacks AVX2/FMA/F16C, which the host expert engine needs";
        return false;
    }
    if (ext_.linear == nullptr || ext_.rms_norm == nullptr || ext_.add_rows == nullptr || ext_.norm_rope == nullptr ||
        ext_.hc_read == nullptr || ext_.hc_write == nullptr || ext_.gdn_step == nullptr || ext_.gdn_chunk == nullptr ||
        ext_.qsa_index_append == nullptr || ext_.qsa_select == nullptr || ext_.qsa_decode_attn == nullptr ||
        ext_.qsa_prompt_attn == nullptr || ext_.shared_expert_gated == nullptr || ext_.row_products == nullptr ||
        ext_.row_hc_open == nullptr || ext_.row_hc_read == nullptr || ext_.row_gdn == nullptr || ext_.row_gdn_keep == nullptr ||
        ext_.row_history_keep == nullptr || ext_.row_best == nullptr) {
        err_ = "qwen4exp backend extension is missing a required op";
        return false;
    }
    if (!device_.ops().cpu.decode && !device_.ops().cpu.prompt) {
        err_ = "backend has no OpTable::cpu CpuExpertOps stage";
        return false;
    }
    const int64_t head_dim = gm_.head_dim;
    const int64_t n_rot = gm_.n_rot;
    if (gm_.n_layers <= 0 || gm_.qsa_interval < 1 || gm_.n_layers % gm_.qsa_interval != 0 || gm_.n_embd <= 0 ||
        gm_.n_head <= 0 || gm_.n_head_kv <= 0 || gm_.n_head % gm_.n_head_kv != 0 || head_dim <= 0 ||
        n_rot <= 0 || n_rot % 2 != 0 || n_rot > head_dim || n_rot > gm_.idx_key_dim || gm_.idx_key_dim <= 0 ||
        gm_.idx_q_heads <= 0 || gm_.idx_block < 2 || gm_.idx_top_k <= 0 || gm_.n_expert <= 0 ||
        gm_.n_expert_used <= 0 || gm_.n_expert_used > gm_.n_expert || gm_.n_expert_used > 64 || gm_.n_ff <= 0 ||
        gm_.hc <= 0 || gm_.hc_lr <= 0 || gm_.ssm_state_size <= 0 || gm_.ssm_k_heads <= 0 || gm_.ssm_v_heads <= 0 ||
        gm_.ssm_d_conv != 4 || gm_.ssm_state_size != 128 || gm_.hc != 4 || gm_.n_expert_used > backend_ext::kRowSlots) {
        err_ = "model geometry is outside the old-GPU Qwen4 v1 runtime contract";
        return false;
    }
    if (gm_.ssm_conv_channels != (2 * gm_.ssm_k_heads + gm_.ssm_v_heads) * gm_.ssm_state_size ||
        gm_.ssm_value_dim != gm_.ssm_v_heads * gm_.ssm_state_size) {
        err_ = "SSM geometry is inconsistent";
        return false;
    }
    if (o_.prompt_attention == "fast" && !shape::attention_once_offered(gm_.ssm_v_heads)) {
        err_ = "--prompt-attention fast is for Qwen4-35B-A3B: this model's best token did not hold with it at 32,000 tokens";
        return false;
    }
    if (o_.products_fast && !shape::products_fast_offered(gm_.ssm_v_heads)) {
        err_ = "--prompt-products fast is for Qwen3.8-Flash-Next: Qwen4-35B-A3B computes its prompts this way without it";
        return false;
    }
    return true;
}

bool OldGpuQwen4Runtime::upload_f32_vector(const std::string& name, int64_t count, const float*& out_ptr) {
    const auto it = dense_rows_.find(name);
    if (it == dense_rows_.end() || it->second.dst_bytes == 0) {
        err_ = "required dense vector " + name + " is missing";
        return false;
    }
    const DenseRow& r = it->second;
    if (r.kind != 2 || r.ne0 != count || r.dst_bytes != static_cast<uint64_t>(count) * 4) {
        err_ = "dense vector " + name + " is not raw F32[" + std::to_string(count) + "] (kind " +
               std::to_string(r.kind) + ", ne0 " + std::to_string(r.ne0) + ", bytes " +
               std::to_string(r.dst_bytes) + ")";
        return false;
    }
    float* dev = alloc_dev<float>(static_cast<size_t>(count), name.c_str());
    if (dev == nullptr) return false;
    if (!copy_h2d_async(dev, r.data, static_cast<size_t>(r.dst_bytes), name.c_str()))
        return false;
    if (!sync_stream(name.c_str())) return false;
    out_ptr = dev;
    return true;
}

/// Whether the dense section's `name` is the BF16 rounding of a tensor the pack also holds in its smaller source format.
bool OldGpuQwen4Runtime::has_bf16_source(const std::string& name) const {
    const auto dense = dense_rows_.find(name);
    const auto source = meta_tensors_.find(name);
    return dense != dense_rows_.end() && dense->second.dst_bytes > 0 && dense->second.kind == 4 &&
           source != meta_tensors_.end() && backend_ext::rounds_to_bf16(source->second.fmt);
}

bool OldGpuQwen4Runtime::resolve_pack_weight(const std::string& name, int64_t rows, int64_t cols, TensorRole role,
                                            WeightPlan& out, bool from_source, int64_t first, int64_t count) {
    if (rows <= 0 || cols <= 0) {
        err_ = name + ": invalid requested shape";
        return false;
    }
    backend::WeightView view;
    std::vector<uint8_t> made;
    const int64_t from = count > 0 ? first : 0, n = count > 0 ? count : rows;   // the rows to load
    const auto dit = dense_rows_.find(name);
    if (dit == dense_rows_.end() && meta_tensors_.count(name) == 0) {
        err_ = name + " is not listed in dense.index";
        return false;
    }
    const DenseRow dr = dit != dense_rows_.end() ? dit->second : DenseRow{};
    if (dr.dst_bytes > 0 && !from_source) {
        QuantFormat fmt = QuantFormat::Unknown;
        int64_t elem_bytes = 0;
        switch (dr.kind) {
            case 2: fmt = QuantFormat::F32; elem_bytes = 4; break;
            case 4: fmt = QuantFormat::BF16; elem_bytes = 2; break;
            case 5: fmt = QuantFormat::F16; elem_bytes = 2; break;
            default:
                err_ = name + ": unsupported dense index kind " + std::to_string(dr.kind);
                return false;
        }
        const bool shape_ok = dr.ne0 == cols && (dr.ne1 == rows || (dr.ne1 == 0 && rows == 1));
        const uint64_t want = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) *
                              static_cast<uint64_t>(elem_bytes);
        if (!shape_ok || dr.dst_bytes != want) {
            err_ = name + ": dense section shape/bytes disagree with requested (" + std::to_string(rows) + " x " +
                   std::to_string(cols) + ")";
            return false;
        }
        view.fmt = fmt;
        view.row_bytes = static_cast<int64_t>(dr.dst_bytes / static_cast<uint64_t>(rows));
        view.data = dr.data + from * view.row_bytes;
    } else {
        const auto mit = meta_tensors_.find(name);
        if (mit == meta_tensors_.end()) {
            err_ = name + ": dense row is native but meta.tensors has no such tensor";
            return false;
        }
        const MetaTensor& mt = mit->second;
        if (mt.rows != rows || mt.cols != cols) {
            err_ = name + ": meta shape (" + std::to_string(mt.rows) + " x " + std::to_string(mt.cols) +
                   ") disagrees with requested (" + std::to_string(rows) + " x " + std::to_string(cols) + ")";
            return false;
        }
        view.fmt = mt.fmt;
        view.row_bytes = mt.row_bytes;
        view.data = stored(mt, from, n, made);
    }
    rows = view.rows = n;
    view.cols = cols;
    view.bytes = n * view.row_bytes;
    if (!backend_ext::linear_format_supported(view.fmt)) {
        err_ = name + ": format " + backend::quant_format_name(view.fmt) + " is not supported by the Qwen4 extension";
        return false;
    }
    backend::FormRequest req;
    req.source = view;
    req.role = role;
    req.policy = backend::FormPolicy{/*allow_alternative=*/true, /*allow_decode=*/true, /*allow_repack=*/false};
    backend::FormChoice choice;
    const backend::Result r = backend::resolve_weight(device_, req, choice);
    if (!r.ok() || choice.action == backend::FormAction::Refuse || choice.plan.data == nullptr) {
        err_ = name + ": resolve_weight failed (" + backend::quant_format_name(view.fmt) + "): " +
               (choice.reason.empty() ? r.message : choice.reason);
        return false;
    }
    const QuantFormat dev_fmt =
        choice.plan.device_fmt != QuantFormat::Unknown ? choice.plan.device_fmt : choice.plan.source_fmt;
    if (!backend_ext::linear_format_supported(dev_fmt)) {
        backend::release_weight(device_, choice.plan);
        err_ = name + ": resolved device format " + backend::quant_format_name(dev_fmt) +
               " is not supported by the Qwen4 extension";
        return false;
    }
    if (choice.plan.data == nullptr || choice.plan.rows != rows || choice.plan.cols != cols) {
        backend::release_weight(device_, choice.plan);
        err_ = name + ": resolved weight has an invalid shape";
        return false;
    }
    out = choice.plan;
    resolved_plans_.push_back(&out);
    return true;
}

/// The two matrices that read a hyper-connection's normed rows, one after the other in the card's memory: a prompt chunk's
/// products then take them as one (hc_read). Not where the pack has them in different forms; tensor cores have a kernel for both.
bool OldGpuQwen4Runtime::resolve_joined(const std::string& down, const std::string& inject, HcPlan& out, bool& joined) {
    joined = false;
    const auto native = [&](const std::string& name) -> const MetaTensor* {
        const auto d = dense_rows_.find(name);
        const auto m = meta_tensors_.find(name);
        return (d == dense_rows_.end() || d->second.dst_bytes == 0 || out.as_bf16) && m != meta_tensors_.end() ? &m->second : nullptr;
    };
    const MetaTensor *a = native(down), *b = native(inject);
    const int64_t hc = gm_.hc, D = hc * gm_.n_embd;
    if (core::device_tensor_cores() || a == nullptr || b == nullptr || a->fmt != QuantFormat::Q8_0 || b->fmt != a->fmt || a->row_bytes != b->row_bytes ||
        a->rows != gm_.hc_lr || b->rows != hc || a->cols != D || b->cols != D)
        return true;
    std::vector<uint8_t> made, both(static_cast<size_t>((a->rows + hc) * a->row_bytes));
    std::memcpy(both.data(), stored(*a, 0, a->rows, made), static_cast<size_t>(a->rows * a->row_bytes));
    std::memcpy(both.data() + a->rows * a->row_bytes, stored(*b, 0, hc, made), static_cast<size_t>(hc * a->row_bytes));
    backend::FormRequest req;
    req.source.fmt = a->fmt;
    req.source.rows = a->rows + hc;
    req.source.cols = D;
    req.source.row_bytes = a->row_bytes;
    req.source.bytes = both.size();
    req.source.data = both.data();
    req.role = TensorRole::Dense;
    req.policy = backend::FormPolicy{/*allow_alternative=*/true, /*allow_decode=*/true, /*allow_repack=*/false};
    backend::FormChoice choice;
    const backend::Result r = backend::resolve_weight(device_, req, choice);
    if (!r.ok() || choice.action == backend::FormAction::Refuse || choice.plan.data == nullptr) {
        err_ = down + " with " + inject + ": resolve_weight failed: " + (choice.reason.empty() ? r.message : choice.reason);
        return false;
    }
    out.down = out.inject = choice.plan;
    out.down.rows = a->rows;
    out.inject.rows = hc;
    out.inject.data = static_cast<const uint8_t*>(choice.plan.data) + a->rows * a->row_bytes;
    out.inject.repacked = nullptr;   // out.down has the memory
    out.inject.repacked_bytes = 0;
    resolved_plans_.push_back(&out.down);
    resolved_plans_.push_back(&out.inject);
    joined = true;
    return true;
}

bool OldGpuQwen4Runtime::resolve_hc_plan(const std::string& prefix, bool has_inject, HcPlan& out) {
    out = HcPlan{};
    const int64_t hc = gm_.hc;
    const int64_t N = gm_.n_embd;
    const int64_t D = hc * N;
    const std::string nm = prefix + "_norm.weight";
    const std::string dm = prefix + "_down.weight";
    const std::string um = prefix + "_up.weight";
    const std::string im = prefix + "_inject.weight";
    if (!resolve_pack_weight(nm, 1, D, TensorRole::Dense, out.norm) || !needs_f32(out.norm, nm)) return false;
    const bool source = has_bf16_source(dm) && has_bf16_source(um) && (!has_inject || has_bf16_source(im));
    out.as_bf16 = source;
    bool joined = false;
    if (has_inject && !resolve_joined(dm, im, out, joined)) return false;
    if (!joined && !resolve_pack_weight(dm, gm_.hc_lr, D, TensorRole::Dense, out.down, source)) return false;
    if (!resolve_pack_weight(um, D, gm_.hc_lr, TensorRole::Dense, out.up, source)) return false;
    if (joined) {
        // both are there
    } else if (has_inject) {
        if (!resolve_pack_weight(im, hc, D, TensorRole::Dense, out.inject, source)) return false;
    } else {
        out.inject = WeightPlan{};
    }
    out.hc = static_cast<int>(hc);
    out.n_embd = static_cast<int>(N);
    out.hc_lr = static_cast<int>(gm_.hc_lr);
    out.eps = eps_;
    return true;
}

bool OldGpuQwen4Runtime::resolve_linear(const std::string& name, int64_t rows, int64_t cols, TensorRole role,
                                       LinearPlan& out, int64_t first, int64_t count) {
    out = LinearPlan{};
    if (!resolve_pack_weight(name, rows, cols, role, out.weight, false, first, count)) return false;
    out.in_cols = static_cast<int>(cols);
    out.out_rows = static_cast<int>(out.weight.rows);
    return true;
}

bool OldGpuQwen4Runtime::setup_global_plans() {
    const int64_t hc = gm_.hc;
    const int64_t N = gm_.n_embd;
    const int64_t D = hc * N;
    const bool last = hi_ == gm_.n_layers;
    if (last && !resolve_hc_plan("output_hc", false, out_hc_)) return false;

    // Head output weight: logical rows = n_vocab, cols = n_embd.
    if (last && head_peer_ == nullptr) head_rows_ = n_vocab_;
    if (head_rows_ > 0 && !resolve_linear("output.weight", n_vocab_, N, TensorRole::Head, head_plan_, head_from_, head_rows_)) return false;

    if (has_ple_) {
        ple_plan_ = PlePlan{};
        const std::string p = "blk.1.";
        if (!resolve_pack_weight(p + "ple_key.weight", D, N, TensorRole::Dense, ple_plan_.key)) return false;
        if (!resolve_pack_weight(p + "ple_value.weight", N, N, TensorRole::Dense, ple_plan_.value)) return false;
        if (!resolve_pack_weight(p + "ple_conv1d.weight", D, ple_conv_kernel_, TensorRole::Dense, ple_plan_.conv))
            return false;
        const float* nk = nullptr;
        const float* nq = nullptr;
        const float* nc = nullptr;
        if (!upload_f32_vector(p + "ple_norm_key.weight", D, nk)) return false;
        if (!upload_f32_vector(p + "ple_norm_query.weight", D, nq)) return false;
        if (!upload_f32_vector(p + "ple_norm_conv.weight", D, nc)) return false;
        ple_plan_.norm_key = nk;
        ple_plan_.norm_query = nq;
        ple_plan_.norm_conv = nc;
        ple_plan_.hc = static_cast<int>(hc);
        ple_plan_.n_embd = static_cast<int>(N);
        ple_plan_.conv_kernel = static_cast<int>(ple_conv_kernel_);
        ple_plan_.dilation = static_cast<int>(ple_dilation_);
        ple_plan_.history_rows = static_cast<int>(ple_history_rows_);
    }
    return true;
}

QsaShape OldGpuQwen4Runtime::qsa_shape() const {
    QsaShape s;
    s.n_head = gm_.n_head;
    s.n_head_kv = gm_.n_head_kv;
    s.head_dim = gm_.head_dim;
    s.n_rot = gm_.n_rot;
    s.idx_n_head = gm_.idx_q_heads;
    s.idx_dim = gm_.idx_key_dim;
    s.idx_block = gm_.idx_block;
    s.idx_top_k = gm_.idx_top_k;
    s.page_size = kQsaPageSize;
    return s;
}

/// A layer's router and shared expert.
bool OldGpuQwen4Runtime::resolve_moe(const std::string& b, LayerRuntime& L) {
    const int64_t N = gm_.n_embd, sff = gm_.shared_ff > 0 ? gm_.shared_ff : gm_.n_ff;
    // router
    if (!resolve_linear(b + "ffn_gate_inp.weight", gm_.n_expert, N, TensorRole::Router, L.router)) return false;

    // shared expert
    L.shared = SharedExpertGatedPlan{};
    if (!resolve_pack_weight(b + "ffn_gate_shexp.weight", sff, N, TensorRole::Dense, L.shared.gate)) return false;
    if (!resolve_pack_weight(b + "ffn_up_shexp.weight", sff, N, TensorRole::Dense, L.shared.up)) return false;
    if (!resolve_pack_weight(b + "ffn_down_shexp.weight", N, sff, TensorRole::Dense, L.shared.down)) return false;
    if (!resolve_pack_weight(b + "ffn_gate_inp_shexp.weight", 1, N, TensorRole::Dense, L.shared.gate_vec))
        return false;
    L.shared.n_embd = static_cast<int>(N);
    L.shared.n_ff = static_cast<int>(sff);
    return true;
}

bool OldGpuQwen4Runtime::setup_layers() {
    layers_.assign(static_cast<size_t>(gm_.n_layers) + 1, LayerRuntime{});   // the last is the draft layer's
    n_qsa_ = 0;
    n_gdn_ = 0;
    const int64_t hc = gm_.hc;
    const int64_t N = gm_.n_embd;
    const int64_t D = hc * N;
    const int64_t LR = gm_.hc_lr;
    const int64_t n_ff_exp = gm_.n_ff;

    // shared page table for the QSA pools (identity)
    kv_pages_ = (o_.max_context + kQsaPageSize - 1) / kQsaPageSize;
    if (kv_pages_ <= 0) {
        err_ = "max_context yields no KV pages";
        return false;
    }
    d_page_table_ = alloc_dev<int32_t>(static_cast<size_t>(kv_pages_), "QSA page table");
    if (d_page_table_ == nullptr) return false;
    {
        std::vector<int32_t> pt(static_cast<size_t>(kv_pages_));
        for (int64_t i = 0; i < kv_pages_; ++i) pt[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        if (!copy_h2d_async(d_page_table_, pt.data(), pt.size() * sizeof(int32_t), "QSA page table")) return false;
        if (!sync_stream("QSA page table")) return false;
    }

    const QsaShape shape = qsa_shape();

    for (int64_t l = lo_; l < hi_; ++l) {
        LayerRuntime& L = layers_[static_cast<size_t>(l)];
        const std::string b = "blk." + std::to_string(l) + ".";
        if (!resolve_hc_plan(b + "hc_attn", true, L.hc_attn)) return false;
        if (!resolve_hc_plan(b + "hc_ffn", true, L.hc_ffn)) return false;

        if (!resolve_moe(b, L)) return false;

        // routed experts: host pointers (no device copy)
        const ExpertLayoutRow& ex = expert_layers_[static_cast<size_t>(l)];
        L.cpu.n_embd = static_cast<int>(N);
        L.cpu.n_ff = static_cast<int>(n_ff_exp);
        L.cpu.n_expert = static_cast<int>(gm_.n_expert);
        L.cpu.gate_up_fmt = ex.up_fmt;
        L.cpu.gate_fmt = ex.gate_fmt;
        L.cpu.down_fmt = ex.down_fmt;
        L.cpu.blobs = blobs_.data() + expert_key(l, 0);
        L.cpu.gated = true;
        L.cpu.scale_tail = ex.scale_bytes != 0;
        L.cpu.int16_inputs = experts_int16(l);
        L.cpu.flags = 0;  // ActivationKind::SwiGLU == 0

        const bool qsa = (l % gm_.qsa_interval) == (gm_.qsa_interval - 1);
        L.is_qsa = qsa;
        if (qsa) {
            L.qsa_slot = n_qsa_++;
            if (!resolve_linear(b + "attn_q.weight", gm_.n_head * 2 * gm_.head_dim, N, TensorRole::Dense,
                                L.qsa_q_plan))
                return false;
            if (!resolve_linear(b + "attn_k.weight", gm_.n_head_kv * gm_.head_dim, N, TensorRole::Dense,
                                L.qsa_k_plan))
                return false;
            if (!resolve_linear(b + "attn_v.weight", gm_.n_head_kv * gm_.head_dim, N, TensorRole::Dense,
                                L.qsa_v_plan))
                return false;
            if (!resolve_linear(b + "attn_output.weight", N, gm_.n_head * gm_.head_dim, TensorRole::Dense,
                                L.qsa_o_plan))
                return false;
            if (!resolve_linear(b + "indexer.k_proj.weight", gm_.idx_key_dim, N, TensorRole::Dense, L.qsa_idx_k_plan))
                return false;
            if (!resolve_linear(b + "indexer.q_proj.weight", gm_.idx_q_heads * gm_.idx_key_dim, N, TensorRole::Dense,
                                L.qsa_idx_q_plan))
                return false;
            if (!upload_f32_vector(b + "attn_q_norm.weight", gm_.head_dim, L.qsa_q_norm)) return false;
            if (!upload_f32_vector(b + "attn_k_norm.weight", gm_.head_dim, L.qsa_k_norm)) return false;
            if (!upload_f32_vector(b + "indexer.q_norm.weight", gm_.idx_key_dim, L.qsa_iq_norm)) return false;
            if (!upload_f32_vector(b + "indexer.k_norm.weight", gm_.idx_key_dim, L.qsa_ik_norm)) return false;

            L.qsa_idx_plan = QsaIndexPlan{};
            L.qsa_idx_plan.shape = shape;
            L.qsa_idx_plan.idx_k_norm = L.qsa_ik_norm;
            L.qsa_idx_plan.eps = eps_;
            L.qsa_sel_plan = QsaSelectPlan{};
            L.qsa_sel_plan.shape = shape;
            // a pooled key is a row of RMS 1 times these weights, then turned: no longer than their largest times sqrt(dim)
            float most = 0.0f;
            for (int64_t i = 0; i < gm_.idx_key_dim; ++i) {
                float w;
                std::memcpy(&w, dense_rows_.at(b + "indexer.k_norm.weight").data + i * 4, 4);
                most = std::isfinite(w) ? std::max(most, std::fabs(w)) : INFINITY;
            }
            L.qsa_sel_plan.key_norm = std::sqrt(static_cast<float>(gm_.idx_key_dim)) * most * 1.001f;
            L.qsa_attn_plan = QsaAttnPlan{};
            L.qsa_attn_plan.shape = shape;
            L.qsa_attn_plan.kv_mode = o_.kv == "int8" ? QsaKvMode::INT8 : QsaKvMode::F16;
            L.qsa_attn_plan.gated_output = true;
            L.qsa_attn_plan.eps = eps_;
            L.qsa_attn_plan.fp32 = fp32_attention_;
            L.qsa_attn_plan.one_rounding = attention_once();
        } else {
            L.gdn_slot = n_gdn_++;
            GdnPlan& g = L.gdn;
            g = GdnPlan{};
            const int64_t C = gm_.ssm_conv_channels;
            const int64_t V = gm_.ssm_value_dim;
            const int64_t HV = gm_.ssm_v_heads;
            if (!resolve_pack_weight(b + "attn_qkv.weight", C, N, TensorRole::Dense, g.qkv)) return false;
            if (!resolve_pack_weight(b + "attn_gate.weight", V, N, TensorRole::Dense, g.gate)) return false;
            if (!resolve_pack_weight(b + "ssm_out.weight", N, V, TensorRole::Dense, g.out)) return false;
            if (!resolve_pack_weight(b + "ssm_alpha.weight", HV, N, TensorRole::Dense, g.alpha)) return false;
            if (!resolve_pack_weight(b + "ssm_beta.weight", HV, N, TensorRole::Dense, g.beta)) return false;
            if (!resolve_pack_weight(b + "ssm_conv1d.weight", C, gm_.ssm_d_conv, TensorRole::Dense, g.conv) ||
                !needs_f32(g.conv, b + "ssm_conv1d.weight"))
                return false;
            const float* nw = nullptr;
            const float* dt = nullptr;
            const float* sa = nullptr;
            if (!upload_f32_vector(b + "ssm_norm.weight", gm_.ssm_state_size, nw)) return false;
            if (!upload_f32_vector(b + "ssm_dt.bias", gm_.ssm_v_heads, dt)) return false;
            if (!upload_f32_vector(b + "ssm_a", gm_.ssm_v_heads, sa)) return false;
            g.norm_w = nw;
            g.dt_bias = dt;
            g.ssm_a = sa;
            g.n_embd = static_cast<int>(N);
            g.conv_channels = static_cast<int>(C);
            g.k_heads = static_cast<int>(gm_.ssm_k_heads);
            g.v_heads = static_cast<int>(HV);
            g.state_size = static_cast<int>(gm_.ssm_state_size);
            g.conv_kernel = static_cast<int>(gm_.ssm_d_conv);
            g.gate_silu = gm_.gdn_gate_silu;
            g.eps = eps_;
            (void) D;
            (void) LR;
        }
    }
    return true;
}

uint64_t OldGpuQwen4Runtime::kv_bytes(int64_t cells) const {
    const int64_t layers = hi_ / gm_.qsa_interval - lo_ / gm_.qsa_interval;   // the last of every interval attends
    return static_cast<uint64_t>(layers) * History::bytes(qsa_shape(), o_.kv == "int8" ? QsaKvMode::INT8 : QsaKvMode::F16, cells);
}

/// The VRAM that this card's weights and buffers leave to its K/V, before anything is loaded; UINT64_MAX when its memory cannot be read.
uint64_t OldGpuQwen4Runtime::history_room() const {
    constexpr double kBuffers = 1073741824.0;   // about what the chunks' buffers take
    const core::OnDevice on(dev_index_);
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return UINT64_MAX;
    std::vector<double> dense(static_cast<size_t>(gm_.n_layers), 0.0);
    double head = 0.0;
    count_dense(dense, head);
    double room = static_cast<double>(free_b) - static_cast<double>(static_cast<uint64_t>(std::max(0, o_.vram_reserve_mib)) << 20) - kBuffers;
    if (hi_ == gm_.n_layers) room -= head;
    for (int64_t l = lo_; l < hi_; ++l) room -= dense[static_cast<size_t>(l)];
    return static_cast<uint64_t>(std::max(0.0, room));
}

/// Decides for both cards where the K/V lies and takes the RAM for it, before the experts of either card take theirs. RAM where
/// --kv-resident says so, and without it only where a card cannot hold its part; refused RAM ends the start. `most`: the longest
/// context whose K/V one card holds; two cards calculate it here, now that the layers are cut.
bool OldGpuQwen4Runtime::place_history(OldGpuQwen4Runtime* next, int64_t most) {
    int64_t cells = std::max(o_.kv_resident, kHistoryCells);
    cells = (cells + kQsaPageSize - 1) / kQsaPageSize * kQsaPageSize;
    if (cells >= o_.max_context) return true;
    std::vector<OldGpuQwen4Runtime*> cards;   // in the order they load; one may have no layer that attends
    for (OldGpuQwen4Runtime* r : {next, this})
        if (r != nullptr) cards.push_back(r);
    if (o_.kv_resident <= 0) {
        if (next != nullptr) {
            most = o_.max_context;
            for (const OldGpuQwen4Runtime* r : cards) {
                const uint64_t page = r->kv_bytes(kQsaPageSize), room = r->history_room();
                if (r->kv_bytes(o_.max_context) > room) most = std::min(most, static_cast<int64_t>(room / page) * kQsaPageSize);
            }
        }
        if (most >= o_.max_context) return true;
        basalt::log::info("basalt generate", "K/V in RAM: VRAM holds that of about %lld tokens, not of %lld", static_cast<long long>(most), static_cast<long long>(o_.max_context));
    }
    uint64_t ram = 0;
    for (const OldGpuQwen4Runtime* r : cards) ram += r->kv_bytes(o_.max_context);
    const uint64_t room = ram_for_experts(o_, gm_, 0).room;
    std::string why;
    if (ram > room) why = "the K/V of " + std::to_string(o_.max_context) + " tokens takes " + model::gib(ram) + " of RAM, and " + model::gib(room) + " are free beside the reserve";
    for (size_t i = 0; i < cards.size() && why.empty(); ++i) {
        const core::OnDevice on(cards[i]->dev_index_);
        const uint64_t bytes = cards[i]->kv_bytes(o_.max_context);
        if (bytes > 0 && !cards[i]->history_.take_ram(bytes, why)) break;
        cards[i]->history_cells_ = bytes > 0 ? cells : 0;
    }
    if (why.empty()) return true;
    for (OldGpuQwen4Runtime* r : cards) r->history_.close(), r->history_cells_ = 0;
    err_ = why + (o_.kv_resident > 0 || most <= 0 ? ": a lower --max-context or --kv int8 takes less"
                                                  : "; VRAM holds the K/V of about " + std::to_string(most) + " tokens: lower --max-context to that, or --kv int8 takes less");
    return false;
}

bool OldGpuQwen4Runtime::allocate_layer_states() {
    const int64_t S = gm_.ssm_state_size;
    const int64_t HV = gm_.ssm_v_heads;
    const int64_t C = gm_.ssm_conv_channels;
    const int64_t K = gm_.ssm_d_conv;
    gdn_state_bytes_ = (static_cast<uint64_t>(S) * static_cast<uint64_t>(HV) * static_cast<uint64_t>(S) +
                        static_cast<uint64_t>(C) * static_cast<uint64_t>(K - 1)) *
                       4ull;
    if (gdn_state_bytes_ == 0) {
        err_ = "invalid GDN state size";
        return false;
    }
    if (windows_) {
        if (n_gdn_ > 0) d_gdn_log_ = alloc_dev<float>(static_cast<size_t>(n_gdn_ * gdn_log_floats()), "GDN window log");
        if (n_qsa_ > 0) d_index_raw_ = alloc_dev<float>(static_cast<size_t>(n_qsa_ * gm_.idx_key_dim) * kRowTokens, "QSA window keys");
        if ((n_gdn_ > 0 && d_gdn_log_ == nullptr) || (n_qsa_ > 0 && d_index_raw_ == nullptr)) return false;
    }
    if (history_cells_ > 0) {
        History::Shape h;
        h.qsa = qsa_shape();
        h.mode = o_.kv == "int8" ? QsaKvMode::INT8 : QsaKvMode::F16;
        h.cells = o_.max_context;
        h.cap = std::min<int64_t>(o_.max_context, gm_.idx_top_k + gm_.idx_block - 1);
        h.places = history_cells_ / kQsaPageSize;
        h.layers = n_qsa_;
        if (!history_.open(h, d_page_table_, stream_, err_)) return false;
        kv_bytes_ = history_.card_bytes();
        basalt::log::info("basalt generate", "CUDA%d: attention history in RAM (%.2f GiB), %lld of %lld cells of %d layers on the card (%.2f GiB)",
                          dev_index_, static_cast<double>(history_.ram_bytes()) / 1073741824.0, static_cast<long long>(history_cells_),
                          static_cast<long long>(o_.max_context), n_qsa_, static_cast<double>(kv_bytes_) / 1073741824.0);
    }
    return open_chat_state() && sync_stream("layer states memset");
}

/// What one conversation owns of the layers on this card, into the members: the GDN states and the copies set aside, each
/// QSA layer's open index block and its K/V, backed for its first positions. Each conversation has its own.
bool OldGpuQwen4Runtime::open_chat_state() {
    if (n_gdn_ > 0) {
        d_gdn_state_all_ = alloc_dev_raw<float>(gdn_state_bytes_ * static_cast<uint64_t>(n_gdn_), "GDN states");
        if (d_gdn_state_all_ == nullptr) return false;
        if (cudaMemsetAsync(d_gdn_state_all_, 0, static_cast<size_t>(gdn_state_bytes_ * static_cast<uint64_t>(n_gdn_)),
                            stream_) != cudaSuccess) {
            err_ = std::string("cudaMemset GDN states failed: ") + cuda_text(cudaGetLastError());
            return false;
        }
    }
    const size_t index = static_cast<size_t>(n_qsa_ * gm_.idx_key_dim);
    if (keeps_before_) {
        if (n_gdn_ > 0) d_gdn_state_before_ = alloc_dev_raw<float>(gdn_state_bytes_ * static_cast<uint64_t>(n_gdn_), "GDN states copy");
        if (n_qsa_ > 0) d_index_before_ = alloc_dev<float>(index * static_cast<size_t>(gm_.idx_block), "QSA indexer state copy");
        if ((n_gdn_ > 0 && d_gdn_state_before_ == nullptr) || (n_qsa_ > 0 && d_index_before_ == nullptr)) return false;
    }

    const int64_t idx_block = gm_.idx_block;
    const int64_t idx_dim = gm_.idx_key_dim;
    const int64_t tail_floats = (idx_block - 1) * idx_dim;
    const int64_t pooled_rows = static_cast<int64_t>(o_.max_context / idx_block) + 2;
    const uint64_t pooled_bytes = (static_cast<uint64_t>(idx_dim) * sizeof(float) + static_cast<uint64_t>(idx_block) - 1) / static_cast<uint64_t>(idx_block);   // a position's
    const size_t state_floats = static_cast<size_t>(tail_floats + idx_dim) + 1;   // the last is block_pos (int32)
    const size_t state_bytes = state_floats * sizeof(float);
    for (LayerRuntime& L : layers_) {
        if (!L.is_qsa) continue;
        L.qsa_ib = QsaIndexerBuffers{};
        float* st = alloc_dev<float>(state_floats, "QSA indexer state");
        if (st == nullptr) return false;
        if (cudaMemsetAsync(st, 0, state_bytes, stream_) != cudaSuccess) {
            err_ = std::string("cudaMemset QSA indexer state failed: ") + cuda_text(cudaGetLastError());
            return false;
        }
        float* p = st;
        L.qsa_ib.tail = p;
        p += tail_floats;
        L.qsa_ib.dead = p;
        p += idx_dim;
        L.qsa_ib.pooled = static_cast<float*>(kv_.add(pooled_bytes, pooled_rows * idx_block, err_));
        if (L.qsa_ib.pooled == nullptr) return false;
        L.qsa_ib.pooled_stride = idx_dim;
        L.qsa_ib.block_pos = reinterpret_cast<int32_t*>(p);
        L.qsa_ib.max_cells = o_.max_context;
        if (history_.on()) continue;

        // the layer's K/V: a range of the whole context each
        const uint64_t values = static_cast<uint64_t>(gm_.n_head_kv * gm_.head_dim), scales = values / 64;
        const auto range = [&](uint64_t cell_bytes) { return kv_.add(cell_bytes, kv_pages_ * kQsaPageSize, err_); };
        QsaKvPools& pools = L.qsa_on_card = QsaKvPools{};
        pools.mode = L.qsa_attn_plan.kv_mode;
        pools.page_table = d_page_table_;
        if (pools.mode == QsaKvMode::F16) {
            pools.k_pool = static_cast<uint16_t*>(range(values * sizeof(uint16_t)));
            pools.v_pool = static_cast<uint16_t*>(range(values * sizeof(uint16_t)));
            if (pools.k_pool == nullptr || pools.v_pool == nullptr) return false;
        } else {
            pools.k_q = static_cast<int8_t*>(range(values));
            pools.v_q = static_cast<int8_t*>(range(values));
            pools.k_scale = static_cast<uint16_t*>(range(scales * sizeof(uint16_t)));
            pools.v_scale = static_cast<uint16_t*>(range(scales * sizeof(uint16_t)));
            if (pools.k_q == nullptr || pools.v_q == nullptr || pools.k_scale == nullptr || pools.v_scale == nullptr) return false;
        }
    }
    if (!kv_.empty()) {
        bool refused = false;
        if (kv_cells_ == 0) {   // the pool is all the conversations'
            kv_pool_.pool.set_budget(UINT64_MAX);
            kv_cells_ = o_.max_context + basalt::oldgpu::kKvPast;
            std::string none;
            (void) kv_pool_.open_reservoir(none);   // without virtual memory the arrays are whole from the start
        }
        if (!kv_.back(history_.on() ? kv_cells_ : std::min(basalt::oldgpu::kKvStep, kv_cells_), kv_pool_, stream_, refused, err_)) return false;
    }
    return true;
}

/// A conversation's PLE history on this card, and its copy set aside.
bool OldGpuQwen4Runtime::open_ple_history() {
    const size_t floats = static_cast<size_t>(gm_.hc * gm_.n_embd) * static_cast<size_t>(ple_history_rows_);
    ple_hist_dev_ = alloc_dev<float>(floats, "PLE history");
    if (!ple_hist_dev_) return false;
    if (keeps_before_) {
        d_ple_before_ = alloc_dev<float>(floats, "PLE history copy");
        if (!d_ple_before_) return false;
    }
    if (cudaMemsetAsync(ple_hist_dev_, 0, floats * sizeof(float), stream_) != cudaSuccess) {
        err_ = std::string("cudaMemset PLE history failed: ") + cuda_text(cudaGetLastError());
        return false;
    }
    return true;
}

/// A conversation that is not the current one and the members change places.
void OldGpuQwen4Runtime::swap_chat(Chat& c) {
    c.layers.resize(static_cast<size_t>(n_qsa_));
    std::swap(c.position, position_), std::swap(c.reading, reading_), std::swap(c.read_from, read_from_), std::swap(c.read_to, read_to_);
    std::swap(c.written, written_), std::swap(c.rounded, rounded_), std::swap(c.long_read, long_), std::swap(c.plan, plan_);
    std::swap(c.aside_next, aside_next_), std::swap(c.window, window_), std::swap(c.copied, copied_), std::swap(c.cut_rows, cut_rows_);
    std::swap(c.cutting, cutting_), std::swap(c.tokens, history_tokens_), std::swap(c.kv, kv_);
    if (block_ != nullptr) std::swap(c.span, block_->span), std::swap(c.asked, block_->asked);
    std::swap(c.ple, ple_hist_dev_), std::swap(c.ple_before, d_ple_before_), std::swap(c.gdn, d_gdn_state_all_);
    std::swap(c.gdn_before, d_gdn_state_before_), std::swap(c.index_before, d_index_before_);
    for (LayerRuntime& L : layers_)
        if (L.is_qsa) std::swap(c.layers[static_cast<size_t>(L.qsa_slot)].index, L.qsa_ib), std::swap(c.layers[static_cast<size_t>(L.qsa_slot)].kv, L.qsa_on_card);
}

/// The states of the conversations beside the first, each as open_chat_state() and open_ple_history() make one.
bool OldGpuQwen4Runtime::open_chats() {
    const int n = std::max(1, o_.batch);
    if (n == 1) return true;
    chats_.resize(static_cast<size_t>(n));
    for (int k = 1; k < n; ++k) {
        Chat first;
        swap_chat(first);
        const bool ok = open_chat_state() && (!has_ple_ || open_ple_history());
        swap_chat(first);   // `first` is conversation k now
        chats_[static_cast<size_t>(k)] = std::move(first);
        if (!ok) return false;
    }
    return sync_stream("the conversations' states");
}

bool OldGpuQwen4Runtime::select(int slot) {
    if (slot == chat_) return true;
    if (slot < 0 || slot >= static_cast<int>(chats_.size())) {
        err_ = "no such conversation";
        return false;
    }
    if (!settle()) return false;   // a second card runs a chunk behind
    for (OldGpuQwen4Runtime* r = this; r != nullptr; r = r->next_.get()) {
        r->swap_chat(r->chats_[static_cast<size_t>(r->chat_)]);
        r->swap_chat(r->chats_[static_cast<size_t>(slot)]);
        r->chat_ = slot;
        if (r->block_ != nullptr) r->block_->drafter.select(slot);
    }
    return true;
}

bool OldGpuQwen4Runtime::build_rope_tables() {
    max_pos_ = o_.max_context + 4;
    const int half = static_cast<int>(gm_.n_rot / 2);
    std::vector<float> cos_built, sin_built;
    std::vector<float>& cos_host = o_.vision ? h_cos_ : cos_built;
    std::vector<float>& sin_host = o_.vision ? h_sin_ : sin_built;
    cos_host.resize(static_cast<size_t>(max_pos_) * half);
    sin_host.resize(static_cast<size_t>(max_pos_) * half);
    good_to_ = max_pos_;
    basalt::kernels::build_rope_table(static_cast<int>(gm_.n_rot), rope_scaling_, static_cast<int>(max_pos_),
                                      cos_host.data(), sin_host.data());
    d_cos_ = alloc_dev<float>(cos_host.size(), "rope cos table");
    if (d_cos_ == nullptr) return false;
    d_sin_ = alloc_dev<float>(sin_host.size(), "rope sin table");
    if (d_sin_ == nullptr) return false;
    if (!copy_h2d_async(d_cos_, cos_host.data(), cos_host.size() * sizeof(float), "rope cos table")) return false;
    if (!copy_h2d_async(d_sin_, sin_host.data(), sin_host.size() * sizeof(float), "rope sin table")) return false;
    if (!sync_stream("rope tables")) return false;
    return true;
}

/// The buffers of chunks of up to `rows` rows from `at` on, and the bytes they take.
OldGpuQwen4Runtime::ChunkBuffers OldGpuQwen4Runtime::chunk_buffers(uint8_t* at, int64_t rows, int parts) const {
    ChunkBuffers b;
    const auto part = [&](auto*& p, int64_t bytes) {
        p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(reinterpret_cast<uintptr_t>(at) + b.bytes);
        b.bytes += (static_cast<uint64_t>(bytes) + 255) / 256 * 256;
    };
    const auto floats = [&](float*& p, int64_t n) { part(p, n * static_cast<int64_t>(sizeof(float))); };
    floats(b.R, rows * gm_.hc * gm_.n_embd);
    floats(b.mixed, rows * gm_.n_embd);
    floats(b.block_out, rows * gm_.n_embd);
    // in a long chunk of one sum an output a row more, where a layer's first read leaves its write: run_layer()
    b.slots = std::min<int64_t>(rows * (gm_.n_expert_used + (rows > piece_rows_ ? 1 : 0)), kItemsPerLongSum);
    floats(b.card_slots, b.slots * gm_.n_embd);
    floats(b.inject, rows * gm_.hc);
    floats(b.inject2, rows * gm_.hc);
    floats(b.router_logits, rows * gm_.n_expert + routes_floats(rows));   // behind the logits what the host takes of a routed chunk
    floats(b.shared_gate, rows);
    part(b.rounded, static_cast<int64_t>(prefill::mmq::q8_bytes(rows, gm_.n_embd)));
    b.parts = parts;
    part(b.stream, static_cast<int64_t>(static_cast<uint64_t>(parts * kStreamBlobs) * stream_blob_ + core::ExpertCache::kReadPast));
    if (rows <= piece_rows_) {   // with the stages' own buffers
        b.piece = own_.piece, b.select_rows = own_.select_rows;
        b.ple_emb = own_.ple_emb, b.hc_lo = own_.hc_lo, b.hc_rs = own_.hc_rs;
        b.q_full = own_.q_full, b.qcur = own_.qcur, b.kcur = own_.kcur, b.vcur = own_.vcur, b.attn = own_.attn, b.attn_gated = own_.attn_gated;
        b.q_idx = own_.q_idx, b.idx_raw = own_.idx_raw, b.ids = own_.ids;
        b.scratch = own_.scratch, b.scratch_bytes = own_.scratch_bytes;
        return b;
    }
    const int64_t P = b.piece = std::min(rows, long_piece_rows_);
    if (has_ple_) floats(b.ple_emb, P * gm_.n_embd);
    floats(b.hc_lo, P * gm_.hc_lr);
    floats(b.hc_rs, P * gm_.hc);
    if (n_qsa_ > 0) {
        floats(b.q_full, P * gm_.n_head * 2 * gm_.head_dim);
        floats(b.qcur, P * gm_.n_head * gm_.head_dim);
        floats(b.kcur, P * gm_.n_head_kv * gm_.head_dim);
        floats(b.vcur, P * gm_.n_head_kv * gm_.head_dim);
        floats(b.attn, P * gm_.n_head * gm_.head_dim);
        floats(b.attn_gated, P * gm_.n_head * gm_.head_dim);
        floats(b.q_idx, P * gm_.idx_q_heads * gm_.idx_key_dim);
        floats(b.idx_raw, P * gm_.idx_key_dim);
        part(b.ids, P * cap_ * static_cast<int64_t>(sizeof(int32_t)));
    }
    b.scratch_bytes = piece_scratch(P, b.select_rows);
    part(b.scratch, static_cast<int64_t>(b.scratch_bytes));
    return b;
}

uint64_t OldGpuQwen4Runtime::piece_scratch(int64_t piece, int64_t& select_rows) const {
    uint64_t scratch = backend_ext::gdn_scratch_bytes(piece, gm_.ssm_conv_channels, gm_.ssm_v_heads, gm_.ssm_state_size);
    scratch = std::max(scratch, backend_ext::hc_scratch_bytes(piece, gm_.hc, gm_.n_embd));
    if (has_ple_) scratch = std::max(scratch, backend_ext::ple_scratch_bytes(piece, gm_.hc, gm_.n_embd));
    scratch = std::max(scratch, backend_ext::shared_expert_scratch_bytes(piece, gm_.shared_ff > 0 ? gm_.shared_ff : gm_.n_ff));
    scratch = std::max(scratch, backend_ext::prompt_experts_scratch_bytes(kItemsPerCall, gm_.n_ff));
    scratch = std::max<uint64_t>(scratch, kRowTokens * basalt::oldgpu::kTopScratch * sizeof(float));
    select_rows = piece;
    if (n_qsa_ > 0) {
        for (const LayerRuntime& L : layers_)
            if (L.is_qsa) scratch = std::max(scratch, backend_ext::qsa_attn_scratch_bytes(piece, L.qsa_attn_plan.shape, cap_));
        // in a long context the block scores of a whole piece would be the largest part
        select_rows = std::clamp<int64_t>(static_cast<int64_t>(scratch / backend_ext::qsa_select_scratch_bytes(1, max_blocks_)), std::min<int64_t>(kCpuRows, piece), piece);
        scratch = std::max(scratch, backend_ext::qsa_select_scratch_bytes(select_rows, max_blocks_));
    }
    return std::max<uint64_t>((scratch + 255ull) & ~255ull, 256);
}

void OldGpuQwen4Runtime::use_buffers(const ChunkBuffers& b) {
    d_R_ = b.R, d_mixed_ = b.mixed, d_block_out_ = b.block_out, d_card_slots_ = b.card_slots, slots_ = b.slots;
    d_hc_inject_ = b.inject, d_hc_inject2_ = b.inject2, d_router_logits_ = b.router_logits, d_shared_gate_ = b.shared_gate, d_rounded_ = b.rounded;
    d_stream_buf_ = b.stream, stream_parts_ = b.parts;
    piece_now_ = b.piece, select_rows_ = b.select_rows;
    d_ple_emb_ = b.ple_emb, d_hc_lo_ = b.hc_lo, d_hc_rs_ = b.hc_rs;
    d_q_full_ = b.q_full, d_qcur_ = b.qcur, d_kcur_ = b.kcur, d_vcur_ = b.vcur, d_attn_ = b.attn, d_attn_gated_ = b.attn_gated;
    d_q_idx_ = b.q_idx, d_idx_raw_ = b.idx_raw, d_ids_ = b.ids;
    d_scratch_ = b.scratch, scratch_bytes_ = b.scratch_bytes;
    chunk_bytes_ = b.bytes;
}

/// Waits for everything on its way on the card: the last chunk may have read ahead for experts no row used, or have failed.
bool OldGpuQwen4Runtime::drain() {
    cudaError_t e = up_stream_ != nullptr ? cudaStreamSynchronize(up_stream_) : cudaSuccess;
    if (e == cudaSuccess) e = cudaStreamSynchronize(stream_);
    if (e == cudaSuccess) e = side_.wait();
    if (e != cudaSuccess) err_ = std::string("work on the card: ") + cuda_text(e);
    return e == cudaSuccess;
}

/// The places of a long chunk's buffers go back to the experts, empty until one misses.
bool OldGpuQwen4Runtime::end_loan() {
    if (lent_rows_ == 0) return true;
    if (!drain()) return false;
    lent_rows_ = 0;
    use_buffers(chunk_buffers(d_own_, piece_rows_, kOwnParts));
    heat_.reclaim(0, places_);
    return true;
}

/// Room in the K/V for the first `positions` positions.  The tier's last places give way for it; `give_back`: they return
/// where a conversation before was far longer; `left`: and all of them past its step, for the conversation has left the card
/// and they are another one's room.
bool OldGpuQwen4Runtime::ready_cells(int64_t positions, bool give_back, bool left) {
    end_region();
    basalt::oldgpu::KvMove m;
    m.want = basalt::oldgpu::kv_step(positions, kv_cells_);
    if (!chats_.empty()) m.floor = kv_floor_;
    refused_ = false;
    if (!basalt::oldgpu::kv_moves(kv_, tier_, m.want, give_back) && !(left && tier_.segmented() && kv_.backed() > m.want)) return true;
    if (!end_loan() || !drain() || (tier_.valid() && !uploads_.collect(true, err_))) return false;
    m.lend = [&](int64_t places) { heat_.lend(places); };
    m.stream = stream_, m.log = "basalt generate";
    // --diag-kv-fail N: the Nth growth of the run fails here, once, where a card that cannot map the pages would
    m.fail = m.want > kv_.backed() && o_.diag_kv_fail > 0 && --o_.diag_kv_fail == 0;
    const bool ok = basalt::oldgpu::move_kv(kv_, kv_pool_, tier_, m, err_);
    // the cells are as they were and the pages are the experts' again, so the request can be refused
    if ((refused_ = m.refused))
        err_ = "the K/V could not grow to " + std::to_string(positions) + " tokens on CUDA" + std::to_string(dev_index_) + ": " + err_;
    places_ = places_in(tier_.mapped_bytes());
    heat_.reclaim(0, places_);
    return ok;
}

/// The first of the last of `places` places that hold the buffers of a chunk of `rows` rows, -1: all are too small.
int64_t OldGpuQwen4Runtime::loan_from(int64_t places, int64_t rows) const {
    const int64_t need = static_cast<int64_t>(chunk_buffers(nullptr, rows, stream_parts(rows)).bytes);
    int64_t from = places;
    while (from >= 0 && tier_.bytes_of(places) - tier_.bytes_of(from) < need) --from;
    return from;
}

/// The tier's first places that neither the K/V of the full context nor a chunk's buffers ever take.
int64_t OldGpuQwen4Runtime::steady_places() const {
    if (!tier_.valid()) return 0;
    // with several conversations the tier has given what all of them took: its floor is the one fill_expert_tier() left
    const int64_t stay = places_in(chats_.empty() ? tier_.mapped_bytes() - static_cast<int64_t>(kv_.growth(kv_cells_)) : kv_floor_);
    return chunk_rows_ <= piece_rows_ ? stay : std::max<int64_t>(0, loan_from(stay, chunk_rows_));
}

/// Buffers for a chunk of `rows` rows from `pos0` on, and the K/V it writes.
bool OldGpuQwen4Runtime::ready_buffers(int rows, int64_t pos0) {
    if (!ready_cells(std::max(pos0 + rows, read_to_), written_ >= kLongAnswer)) return false;
    if (rows <= piece_rows_) return end_loan();
    if (rows <= lent_rows_) return true;
    if (!drain() || !uploads_.collect(true, err_)) return false;
    const int64_t from = loan_from(places_, rows);
    if (from < 0) {
        err_ = "internal: a chunk larger than the expert tier";
        return false;
    }
    heat_.lend(from);
    use_buffers(chunk_buffers(tier_.device_slot(static_cast<int32_t>(from)), rows, stream_parts(rows)));
    lent_rows_ = rows;
    return true;
}

bool OldGpuQwen4Runtime::allocate_runtime() {
    chunk_rows_ = std::min(most_rows_ + kPieceRows, std::max<int64_t>(1, o_.max_context));
    piece_rows_ = std::min(kPieceRows, chunk_rows_);
    long_piece_rows_ = std::min(shape::kLongPieceRows, chunk_rows_);
    cap_ = std::min<int64_t>(o_.max_context, gm_.idx_top_k + gm_.idx_block - 1);
    max_blocks_ = static_cast<int64_t>(o_.max_context / gm_.idx_block) + 2;
    if (cap_ <= 0 || max_blocks_ <= 0) {
        err_ = "invalid QSA selection capacity";
        return false;
    }
    const size_t R = static_cast<size_t>(chunk_rows_), P = static_cast<size_t>(piece_rows_);
    own_ = {};
    own_.piece = piece_rows_;
    const size_t C = std::min<size_t>(R, kCpuRows);
    const size_t N = static_cast<size_t>(gm_.n_embd);
    if (!build_rope_tables()) return false;
    if (o_.vision_in_engine && lo_ == 0 && !open_pictures()) return false;

    d_shared_out_ = alloc_dev<float>(C * N, "shared_out");
    const size_t K = static_cast<size_t>(gm_.n_expert_used);
    d_host_slots_ = alloc_dev<float>(C * K * N, "host expert outputs");
    d_route_w_ = alloc_dev<float>(R * K, "routing weights");
    d_route_src_ = alloc_dev<int32_t>(R * K, "routing sources");
    d_items_ = alloc_dev<backend::mx::Item>(R * K, "expert items");
    max_spans_ = static_cast<size_t>(gm_.n_expert) + 2 * (R * K / kItemsPerCall + static_cast<size_t>(gm_.n_expert) / kStreamBlobs + 2);
    d_item_rows_ = alloc_dev<int32_t>(R * K, "expert item rows");
    d_bounds_ = alloc_dev<int32_t>(2 * max_spans_, "expert bounds");
    d_matrices_ = alloc_dev<const void*>((mixed_ ? 3 : 2) * max_spans_, "expert matrices");
    d_sum_rows_ = alloc_dev<int32_t>(R * (K + 1), "rows with expert outputs");
    d_sum_bounds_ = alloc_dev<int32_t>(R * (K + 1) + max_spans_, "outputs of each row");
    if (!d_sum_rows_ || !d_sum_bounds_ || !d_item_rows_ || !d_bounds_ || !d_matrices_) return false;
    if (chunk_rows_ > kCpuRows && ext_.prompt_products != nullptr) {
        backend_ext::PromptProductsArgs pa;
        pa.rows = long_piece_rows_;
        pa.items = kItemsPerCall;
        pa.cols = std::max<int64_t>({gm_.n_embd, gm_.n_ff, gm_.shared_ff, gm_.n_head * gm_.head_dim, gm_.ssm_value_dim});
        for (const WeightPlan* w : resolved_plans_) pa.matrices.emplace_back(stored_format(*w), w->rows);
        const bool all = helper_ != nullptr && helper_->help_ != nullptr;   // it computes experts of the other card's layers too
        for (int64_t l = all ? 0 : lo_; l < (all ? gm_.n_layers : hi_); ++l) {
            const ExpertLayoutRow& ex = expert_layers_[static_cast<size_t>(l)];
            pa.experts.push_back(experts_plan(ex));
        }
        pa.kv_mode = o_.kv == "int8" ? QsaKvMode::INT8 : QsaKvMode::F16;
        pa.fp32 = fp32_attention_;
        pa.one_rounding = attention_once();
        pa.dense8 = pa.hc_cores = pa.bf16_cores = shape::rounded_products(gm_.ssm_v_heads, products_fast());
        pa.gdn_chunks = shape::gdn_in_chunks(gm_.ssm_v_heads);
        const backend::Result r = ext_.prompt_products(device_, pa);
        if (!r.ok() && r.status != backend::Status::Refused) return check_result(r, "prompt products");
        prompt_products_ = r.ok();
    }
    if (std::any_of(expert_layers_.begin() + lo_, expert_layers_.begin() + hi_, [](const ExpertLayoutRow& ex) { return ex.up_fmt == QuantFormat::MXFP8 || ex.down_fmt == QuantFormat::MXFP8; })) {
        max_parts_ = R * K / backend::mx::Part::kMostRows + max_spans_;
        d_parts_ = alloc_dev<backend::mx::Part>(2 * max_parts_, "expert parts");
        if (d_parts_ == nullptr) return false;
    }
    if (!d_shared_out_ || !d_host_slots_ || !d_route_w_ ||
        !d_route_src_ || !d_items_)
        return false;
    if (has_ple_) {
        own_.ple_emb = alloc_dev<float>(P * N, "PLE emb");
        if (!own_.ple_emb) return false;
        if (!open_ple_history()) return false;
    }
    own_.hc_lo = alloc_dev<float>(P * static_cast<size_t>(gm_.hc_lr), "hc lo");
    own_.hc_rs = alloc_dev<float>(P * static_cast<size_t>(gm_.hc), "hc rs");
    hc_turns_.card = alloc_dev<backend_ext::RowHcReadCounts>(2, "hc read counts");
    if (rows_int16_) {
        d_codes_ = alloc_dev<uint8_t>(basalt::oldgpu::q16_codes_bytes(kRowTokens, kFineCols), "inputs in 16 bits");
        d_expert_codes_ = alloc_dev<uint8_t>(basalt::oldgpu::experts_int16_bytes(expert_shape_, static_cast<int>(C), std::max(static_cast<int>(C * K), basalt::oldgpu::kItemsInLaunch)), "experts' inputs in 16 bits");
        if (d_codes_ == nullptr || d_expert_codes_ == nullptr) return false;
    }
    if (hc_turns_.card == nullptr) return false;
    hc_turns_.alone = hc_alone_.take(dev_index_);
    if (const cudaError_t e = cudaMemsetAsync(hc_turns_.card, 0, 2 * sizeof(backend_ext::RowHcReadCounts), stream_); e != cudaSuccess) {
        err_ = std::string("hc read counts: ") + cuda_text(e);
        return false;
    }
    d_head_mixed_ = alloc_dev<float>((kRowTokens + 1) * N, "head mixed");   // the last row is the draft layer's
    d_logits_ = alloc_dev<float>(logit_room() * static_cast<size_t>(std::max<int64_t>(head_rows_, 1)), "logits");
    d_best_ = alloc_dev<backend_ext::RowBest>(kRowTokens, "likeliest tokens");
    d_top_ = alloc_dev<TopLogit>(kRowTokens * top_room(kMostTop), "highest logits");
    if (!own_.hc_lo || !own_.hc_rs || !d_head_mixed_ || !d_logits_ || !d_best_ || !d_top_)
        return false;
    if (o_.head_shortlist > 0.0f && head_rows_ > 0) {
        const QuantFormat fmt = product(head_plan_.weight, d_head_mixed_, d_logits_, 1).fmt;
        if (!basalt::oldgpu::HeadShortlist::takes(static_cast<int>(fmt), head_rows_, gm_.n_embd)) {
            basalt::log::info("basalt generate", "head-shortlist is off: it takes an output matrix in Q6_K, this one is in %s", backend::quant_format_name(fmt));
        } else if (const cudaError_t e = head_short_.open(gm_.n_embd); e != cudaSuccess) {
            err_ = std::string("head shortlist: ") + cuda_text(e);
            return false;
        }
    }

    if (n_qsa_ > 0) {
        const size_t NH = static_cast<size_t>(gm_.n_head);
        const size_t NKV = static_cast<size_t>(gm_.n_head_kv);
        const size_t HD = static_cast<size_t>(gm_.head_dim);
        const size_t IQH = static_cast<size_t>(gm_.idx_q_heads);
        const size_t ID = static_cast<size_t>(gm_.idx_key_dim);
        own_.q_full = alloc_dev<float>(P * NH * 2 * HD, "q_full");
        own_.qcur = alloc_dev<float>(P * NH * HD, "qcur");
        own_.kcur = alloc_dev<float>(P * NKV * HD, "kcur");
        own_.vcur = alloc_dev<float>(P * NKV * HD, "vcur");
        own_.attn = alloc_dev<float>(P * NH * HD, "attn");
        own_.attn_gated = alloc_dev<float>(P * NH * HD, "attn_gated");
        own_.q_idx = alloc_dev<float>(P * IQH * ID, "q_idx");
        own_.idx_raw = alloc_dev<float>(P * ID, "idx_raw");
        own_.ids = alloc_dev<int32_t>(P * static_cast<size_t>(cap_), "QSA ids");
        d_steps_ = alloc_dev<int32_t>(R * static_cast<size_t>(basalt::models::qwen4exp::backend_ext::kQsaStepCount),
                                      "QSA steps");
        d_pos_input_ = alloc_dev<int32_t>(R, "pos input");
        d_pos_k_ = alloc_dev<int32_t>(R * NKV, "pos k");
        d_pos_q_ = alloc_dev<int32_t>(R * NH, "pos q");
        d_pos_idx_ = alloc_dev<int32_t>(R * IQH, "pos idx");
        if (!own_.q_full || !own_.qcur || !own_.kcur || !own_.vcur || !own_.attn || !own_.attn_gated || !own_.q_idx || !own_.idx_raw || !own_.ids ||
            !d_steps_ || !d_pos_input_ || !d_pos_k_ || !d_pos_q_ || !d_pos_idx_)
            return false;
    }

    for (int64_t l = lo_; l < hi_; ++l)
        stream_blob_ = std::max(stream_blob_, expert_place(l));
    d_own_ = alloc_dev_raw<uint8_t>(chunk_buffers(nullptr, piece_rows_, kOwnParts).bytes, "chunk buffers");
    if (d_own_ == nullptr) return false;
    use_buffers(chunk_buffers(d_own_, piece_rows_, kOwnParts));
    cudaError_t made = cudaStreamCreateWithFlags(&up_stream_, cudaStreamNonBlocking);
    if (!ram_whole_) {
        for (cudaEvent_t& e : file_sent_)
            if (made == cudaSuccess) made = cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
        if (made == cudaSuccess && !open_file()) return false;
    }
    if (made == cudaSuccess) made = cudaEventCreateWithFlags(&chunk_sent_, cudaEventDisableTiming);
    if (made == cudaSuccess) made = cudaEventCreateWithFlags(&routed_at_, cudaEventDisableTiming);
    for (int h = 0; h < kMostParts; ++h) {
        if (made == cudaSuccess) made = cudaEventCreateWithFlags(&up_done_[h], cudaEventDisableTiming);
        if (made == cudaSuccess) made = cudaEventCreateWithFlags(&use_done_[h], cudaEventDisableTiming);
    }
    if (made != cudaSuccess) {
        err_ = std::string("expert upload stream: ") + cuda_text(made);
        return false;
    }
    own_.scratch_bytes = piece_scratch(piece_rows_, own_.select_rows);
    own_.scratch = alloc_dev_raw<uint8_t>(static_cast<size_t>(own_.scratch_bytes), "extension scratch");
    if (own_.scratch == nullptr) return false;
    use_buffers(chunk_buffers(d_own_, piece_rows_, kOwnParts));
    return true;
}

/// The pinned tables, for chunks of the rows the cards agreed on.
bool OldGpuQwen4Runtime::allocate_host_tables() {
    const core::OnDevice on(dev_index_);
    const size_t R = static_cast<size_t>(chunk_rows_), C = std::min<size_t>(R, kCpuRows), N = static_cast<size_t>(gm_.n_embd);
    const size_t K = static_cast<size_t>(gm_.n_expert_used);
    h_item_rows_ = alloc_host<int32_t>(R * K, "pinned expert item rows");
    h_bounds_ = alloc_host<int32_t>(2 * max_spans_, "pinned expert bounds");
    h_matrices_ = alloc_host<const void*>((mixed_ ? 3 : 2) * max_spans_, "pinned expert matrices");
    h_sum_rows_ = alloc_host<int32_t>(R * (K + 1), "pinned rows with expert outputs");
    h_sum_bounds_ = alloc_host<int32_t>(R * (K + 1) + max_spans_, "pinned outputs of each row");
    if (!h_item_rows_ || !h_bounds_ || !h_matrices_ || !h_sum_rows_ || !h_sum_bounds_) return false;
    if (max_parts_ > 0 && (h_parts_ = alloc_host<backend::mx::Part>(2 * max_parts_, "pinned expert parts")) == nullptr) return false;
    if (lo_ > 0) {
        h_R_ = alloc_host<float>(R * static_cast<size_t>(gm_.hc) * N, "pinned R");
        if (!h_R_) return false;
    } else {
        h_emb_ = alloc_host<float>(R * N, "pinned embedding");
        if (!h_emb_) return false;
    }
    h_mixed_ = alloc_host<float>(C * N, "pinned mixed");
    h_host_slots_ = alloc_host<float>(C * K * N, "pinned expert outputs");
    h_route_w_ = alloc_host<float>(R * K, "pinned routing weights");
    h_route_src_ = alloc_host<int32_t>(R * K, "pinned routing sources");
    h_items_ = alloc_host<backend::mx::Item>(R * K, "pinned expert items");
    h_router_logits_ = alloc_host<float>(R * static_cast<size_t>(gm_.n_expert) + static_cast<size_t>(routes_floats(chunk_rows_)), "pinned router logits");   // and routes, as on the card
    h_logits_ = alloc_host<float>(logit_room() * static_cast<size_t>(n_vocab_), "pinned logits");
    h_best_ = alloc_host<backend_ext::RowBest>(kRowTokens, "pinned likeliest tokens");
    h_top_ = alloc_host<TopLogit>(kRowTokens * top_room(kMostTop), "pinned highest logits");
    if (head_peer_ != nullptr) {
        h_head_mixed_ = alloc_host<float>(kRowTokens * N, "pinned head input");
        if (h_head_mixed_ == nullptr) return false;
        if (const cudaError_t e = cudaEventCreateWithFlags(&head_sent_, cudaEventDisableTiming); e != cudaSuccess) {
            err_ = std::string("cannot create event: ") + cuda_text(e);
            return false;
        }
    }
    if (!h_best_ || !h_top_ || !h_mixed_ || !h_host_slots_ || !h_route_w_ || !h_route_src_ || !h_items_ ||
        !h_router_logits_ || !h_logits_)
        return false;
    // a long chunk has no rows of the CPU's own arithmetic, so its outputs' room is free for the experts the CPU computes
    if (const cudaError_t e = R > C ? host_.open(static_cast<int>(C * K), gm_.n_embd, gm_.n_ff, h_host_slots_) : cudaSuccess; e != cudaSuccess) {
        err_ = std::string("experts on the CPU: ") + cuda_text(e);
        return false;
    }
    host_share_.open(backend::common::cpu_task_threads(o_.pool_workers), o_.prefill_cpu_share_given ? o_.prefill_cpu_share : -1.0);
    if (has_ple_) {
        h_ple_emb_ = alloc_host<float>(R * N, "pinned PLE emb");
        if (!h_ple_emb_) return false;
    }
    if (n_qsa_ > 0) {
        h_steps_ = alloc_host<int32_t>(R * static_cast<size_t>(basalt::models::qwen4exp::backend_ext::kQsaStepCount),
                                       "pinned steps");
        h_pos_input_ = alloc_host<int32_t>(R, "pinned pos input");
        h_pos_k_ = alloc_host<int32_t>(R * static_cast<size_t>(gm_.n_head_kv), "pinned pos k");
        h_pos_q_ = alloc_host<int32_t>(R * static_cast<size_t>(gm_.n_head), "pinned pos q");
        h_pos_idx_ = alloc_host<int32_t>(R * static_cast<size_t>(gm_.idx_q_heads), "pinned pos idx");
        if (!h_steps_ || !h_pos_input_ || !h_pos_k_ || !h_pos_q_ || !h_pos_idx_) return false;
    }
    return true;
}

/// Every expert of this card's layers, the profile's order first.
bool OldGpuQwen4Runtime::rank_experts() {
    std::vector<std::pair<int32_t, int32_t>> listed;
    int64_t slots = 0;
    if (!o_.expert_profile.empty() && !core::read_expert_profile(core::FileRange(o_.expert_profile), gm_.n_layers, gm_.n_expert, listed, slots, err_)) return false;
    std::vector<uint8_t> seen(expert_key(gm_.n_layers, 0), 0);
    const auto add = [&](int32_t l, int32_t e) {
        if (l >= lo_ && l < hi_ && std::exchange(seen[expert_key(l, e)], uint8_t{1}) == 0) ranked_.emplace_back(l, e);
    };
    for (const auto& [l, e] : listed) add(l, e);
    for (int32_t e = 0; e < gm_.n_expert; ++e)
        for (int32_t l = 0; l < gm_.n_layers; ++l) add(l, e);
    blobs_.resize(seen.size());
    for (int64_t l = 0; l < gm_.n_layers; ++l)
        for (int64_t e = 0; e < gm_.n_expert; ++e) blobs_[expert_key(l, e)] = in_file(l, e);
    return true;
}

uint64_t OldGpuQwen4Runtime::experts_bytes() const {
    uint64_t n = 0;
    for (int64_t l = lo_; l < hi_; ++l) n += static_cast<uint64_t>(gm_.n_expert) * expert_layers_[static_cast<size_t>(l)].blob_bytes;
    return n;
}

basalt::oldgpu::RamExperts::Setup OldGpuQwen4Runtime::ram_setup() const {
    basalt::oldgpu::RamExperts::Setup s;
    s.file = model_file_.range("experts");
    for (const ExpertLayoutRow& ex : expert_layers_) s.at.push_back(ex.offset), s.bytes.push_back(ex.blob_bytes);
    s.n_expert = gm_.n_expert;
    return s;
}

/// A pin takes VRAM, so this comes before anything is sized from what is free.
bool OldGpuQwen4Runtime::hold_all() {
    basalt::oldgpu::RamExperts::Setup s = ram_setup();
    s.order = ranked_;
    s.room = experts_bytes();
    s.whole = true;
    if (!ram_.open(s, err_)) return false;
    ram_whole_ = ram_.bytes() > 0;
    if (!ram_whole_)
        basalt::log::warn("basalt generate", "layers %lld-%lld: the %.2f GiB of experts are not held in RAM: %s", static_cast<long long>(lo_),
                          static_cast<long long>(hi_ - 1), static_cast<double>(s.room) / 1073741824.0, ram_.refused().c_str());
    for (const auto& [l, e] : ranked_)
        if (const uint8_t* at = ram_.find(l, e)) blobs_[expert_key(l, e)] = at;
    return true;
}

/// After the cards have theirs: what the RAM has room for of the experts off them, divided as the cards need it.
bool OldGpuQwen4Runtime::hold_rest(OldGpuQwen4Runtime* next) {
    std::vector<std::pair<OldGpuQwen4Runtime*, uint64_t>> cards;   // with the bytes that must be in RAM or are the file's
    uint64_t want = 0, all = 0;
    for (OldGpuQwen4Runtime* c : {this, next}) {
        if (c == nullptr || c->ram_whole_) continue;
        all += c->experts_bytes();
        uint64_t off = c->experts_bytes();
        const int64_t stay = c->steady_places();
        for (int64_t i = 0; i < stay; ++i) off -= c->expert_layers_[static_cast<size_t>(c->ranked_[static_cast<size_t>(i)].first)].blob_bytes;
        cards.emplace_back(c, off);
        want += cards.back().second;
    }
    const RamRoom ram = ram_for_experts(o_, gm_, all);
    const uint64_t room = std::min(ram.experts, all);
    for (const auto& [c, off] : cards) {
        const core::OnDevice on(c->dev_index_);
        // where the cards' first places cover what RAM lacks, the same part of each card's does
        const uint64_t own = c->experts_bytes(), spare = room > want && all > want ? room - want : 0;
        const uint64_t share = spare > 0   ? off + static_cast<uint64_t>(static_cast<double>(spare) * (static_cast<double>(own - off) / static_cast<double>(all - want)))
                               : want == 0 ? room
                                           : static_cast<uint64_t>(static_cast<double>(room) * (static_cast<double>(off) / static_cast<double>(want)));
        if (c->hold_part(share, ram, ram.caches(want))) continue;
        if (c != this) err_ = c->err_;
        return false;
    }
    if (!cards.empty() && ram_held_) say_shortage(ram, all, next);
    return true;
}

/// Where the experts lie that RAM has no room for, and how much more of it would hold them.
void OldGpuQwen4Runtime::say_shortage(const RamRoom& ram, uint64_t all, const OldGpuQwen4Runtime* next) const {
    uint64_t held = 0, file = 0;
    for (const OldGpuQwen4Runtime* c : {this, next})
        if (c != nullptr && !c->ram_whole_) held += c->ram_.bytes(), file += c->experts_in_file_;
    const uint64_t cards = all - held - file;
    const auto gib = [](uint64_t bytes) { return static_cast<double>(bytes) / 1073741824.0; };
    std::ostringstream s;
    s << std::fixed << std::setprecision(1) << "RAM holds " << gib(held) << " of the " << gib(all) << " GiB of experts";
    if (cards > 0) s << ", the " << gib(cards) << " GiB used most stay in VRAM";
    if (file > 0) s << ", " << gib(file) << " GiB are read from the drive, which slows prompts and writing";
    else if (cards > 0) s << ", nothing is read from the drive";
    // the budget the user set, a refusal of the driver, or what was free
    const bool limited = ram.experts < ram.room, refused = !ram_.refused().empty() || (next != nullptr && !next->ram_.refused().empty());
    if (const uint64_t more = file > 0 ? file : cards; more > 0 && !refused) {
        s << ": " << gib(more) << " GiB more ";
        if (limited) s << "than --resident-budget-gib allows";
        else if (ram.known) s << "free RAM at the start (" << gib(ram.available + more) << " GiB available, not " << gib(ram.available) << ")";
        else s << "free RAM at the start";
        s << (file > 0 ? " would end that" : " would hold all");
        if (!limited) s << "; closing programs" << (file > 0 ? " or a lower --max-context" : "") << " frees some";
    }
    basalt::log::info("basalt generate", "%s", s.str().c_str());
}

/// The experts that no place of the card is sure to keep, then with room to spare those of the others that rank last. `cached`: the page cache keeps those
/// that are not held.
bool OldGpuQwen4Runtime::hold_part(uint64_t room, const RamRoom& ram, bool cached) {
    basalt::oldgpu::RamExperts::Setup s = ram_setup();
    const size_t stay = static_cast<size_t>(steady_places());   // of the first places' experts no other copy is needed
    const auto on_it = ranked_.begin() + static_cast<std::ptrdiff_t>(stay);
    s.order.assign(on_it, ranked_.end());
    s.order.insert(s.order.end(), std::make_reverse_iterator(on_it), ranked_.rend());
    s.room = room;
    if (!ram_.open(s, err_)) return false;
    size_t held = 0, kept = 0;
    for (size_t i = 0; i < ranked_.size(); ++i) {
        const auto [l, e] = ranked_[i];
        if (const uint8_t* at = ram_.find(l, e)) blobs_[expert_key(l, e)] = at, ++held;
        else if (i < stay) kept = i + 1;
        else experts_in_file_ += expert_layers_[static_cast<size_t>(l)].blob_bytes;
    }
    if (ram_.bytes() == 0) kept = 0;   // the file has them all
    if (kept > 0) heat_.keep(static_cast<int64_t>(kept));
    std::ostringstream rest;
    rest << std::fixed << std::setprecision(2);
    if (kept > 0) rest << ", " << kept << " others stay in VRAM";
    if (experts_in_file_ > 0) rest << "; " << static_cast<double>(experts_in_file_) / 1073741824.0 << " GiB ";
    if (experts_in_file_ > 0 && cached) {
        cached_ = true;
        file_.reads().through_cache(true);
        rest << "are read through the page cache" << (ram.mapped ? ", as --mmap-experts asks" : ram.known ? ", which has room for them" : ": the free RAM cannot be read");
    } else if (experts_in_file_ > 0) {
        const double share = static_cast<double>(experts_in_file_) / static_cast<double>(experts_bytes());
        const uint64_t token = file_bytes_per_token(hi_ - lo_, gm_.n_expert, gm_.n_expert_used, stream_blob_, share);
        rest << "come from the SSD for every prompt or turn longer than " << kCpuRows << " tokens, again after each " << usual_rows_ << " of them, and about "
             << (token + 500000) / 1000000 << " MB for a generated token";
    }
    if (!ram_.refused().empty()) rest << "; page-locking more was refused: " << ram_.refused();
    basalt::log::info("basalt generate", "layers %lld-%lld: %zu experts held in RAM (%.2f GiB)%s", static_cast<long long>(lo_), static_cast<long long>(hi_ - 1), held,
                      static_cast<double>(ram_.bytes()) / 1073741824.0, rest.str().c_str());
    return true;
}

bool OldGpuQwen4Runtime::load_plans() {
    has_ple_ = has_ple_ && lo_ <= gm_.ple_layer && gm_.ple_layer < hi_;
    if (has_ple_ && ext_.ple_block == nullptr) {
        err_ = "qwen4exp backend extension is missing ple_block";
        return false;
    }
    if (!o_.mtp.empty() && hi_ == gm_.n_layers && !open_mtp()) return false;   // refuses a file before the experts take their minutes
    if (!rank_experts() || (ram_whole_ && !hold_all())) return false;
    if (!setup_global_plans()) return false;
    if (!setup_layers()) return false;
    if (!allocate_layer_states()) return false;
    if (!allocate_runtime() || !open_chats()) return false;
    if (mtp_ != nullptr && !load_mtp()) return false;
    if (block_ != nullptr && !load_block()) return false;
    return fill_expert_tier();
}

/// Whether the experts will have the room that a chunk with pieces of twice the usual rows borrows, when `taken` bytes of the free
/// VRAM go to others; else fill_expert_tier() shortens its pieces to the usual.
bool OldGpuQwen4Runtime::long_pieces_fit(uint64_t taken) {
    size_t free_b = 0, total_b = 0;
    if (chunk_rows_ <= piece_rows_ || core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return true;
    const int64_t longest = std::exchange(long_piece_rows_, std::min(2 * piece_rows_, long_piece_rows_));
    const uint64_t need = chunk_buffers(nullptr, chunk_rows_, stream_parts(chunk_rows_)).bytes;
    long_piece_rows_ = longest;
    return free_b >= taken + need;
}

/// Fills the VRAM left after every other allocation and the reserve with the experts the profile ranks first; use moves
/// them from there.
bool OldGpuQwen4Runtime::fill_expert_tier() {
    if (ram_held_ && !ram_whole_ && link_rate_ == 0.0) (void) link_speed();
    // what a later pin of the experts off the card takes here
    const uint64_t pin = ram_whole_ ? 0 : core::pin_mapping_bytes(model_file_.range("experts").bytes);
    const uint64_t reserve = (static_cast<uint64_t>(std::max(0, o_.vram_reserve_mib)) << 20) + pin + core::ExpertCache::kReadPast;
    std::vector<int64_t> slot_bytes;
    uint64_t used = 0, later = kv_.growth(kv_cells_);   // of the K/V, at the full context
    uint64_t every = later;   // and of every conversation's
    for (size_t k = 1; k < chats_.size(); ++k) every += chats_[k].kv.growth(kv_cells_);
    if (prompt_products_ && !long_pieces_fit(reserve + every)) backend_ext::cuda::prompt_drop_hc_half();   // the experts' then
    for (;;) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err_ = "cannot read the card's free memory";
            return false;
        }
        const uint64_t budget = free_b > reserve ? free_b - reserve : 0;
        slot_bytes.clear(), used = 0;
        for (const auto& [l, e] : ranked_) {
            const uint64_t bytes = expert_place(l);
            if (used + bytes > budget) break;
            used += bytes;
            slot_bytes.push_back(static_cast<int64_t>(bytes));
        }
        if (later > 0 && later < used && used + every > budget) break;
        if (later > 0 && !chats_.empty() && every > budget) {   // one conversation's may take of the reserve
            err_ = "the K/V of " + std::to_string(chats_.size()) + " conversations of " + std::to_string(o_.max_context) + " tokens takes " + model::gib(every) +
                   " more of CUDA" + std::to_string(dev_index_) + "'s VRAM, and " + model::gib(budget) +
                   " are free beside the reserve: fewer conversations, a lower --max-context or --kv int8 takes less";
            return false;
        }
        // or nothing is left to map, every K/V has room beside every expert, or one needs more than the experts have: all of it now
        bool refused = false, whole = kv_.back(kv_cells_, kv_pool_, stream_, refused, err_);
        for (size_t k = 1; whole && k < chats_.size(); ++k) whole = chats_[k].kv.back(kv_cells_, kv_pool_, stream_, refused, err_);   // each conversation's
        if (!whole) {
            err_ = "the K/V of " + std::to_string(o_.max_context) + " tokens takes " + model::gib(later + kv_.backing()) +
                   " of VRAM" + (chats_.empty() ? "" : " for each of the " + std::to_string(chats_.size()) + " conversations") +
                   ", more than the weights leave: a lower --max-context or --kv int8 takes less";
            return false;
        }
        if (later == 0) break;
        later = 0;
    }
    const size_t slots = slot_bytes.size();
    for (size_t i = 0; i < slots; ++i) experts_on_card_ += expert_layers_[static_cast<size_t>(ranked_[i].first)].blob_bytes;
    if (later > 0) {
        tier_.set_elastic_tail(static_cast<int64_t>(later));
        if (!kv_pool_.hold_floor(kv_pool_.reservoir.owned_bytes(), err_)) return false;   // what the K/V has stays the program's
    }
    if (slots > 0) {
        if (!tier_.open_sized(slot_bytes, gm_.n_layers, gm_.n_expert, err_, stream_)) return false;
        std::vector<uint64_t> sizes;
        for (const ExpertLayoutRow& ex : expert_layers_) sizes.push_back(ex.blob_bytes);
        std::sort(sizes.begin(), sizes.end());
        sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
        std::vector<int32_t> layer_size;
        for (const ExpertLayoutRow& ex : expert_layers_)
            layer_size.push_back(static_cast<int32_t>(std::lower_bound(sizes.begin(), sizes.end(), ex.blob_bytes) - sizes.begin()));
        heat_.open(gm_.n_layers, gm_.n_expert, static_cast<int64_t>(slots), ranked_, std::move(layer_size), ram_held_ ? kHeatHalfLife : kHeatHalfLifeFile);
        core::LoadPlan reads;   // of those not in RAM, in the order of the file
        const core::FileRange file = model_file_.range("experts");
        if (!sync_stream("expert tier")) return false;   // its clearing is not the link's time
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < slots; ++i) {
            const auto [l, e] = ranked_[i];
            const ExpertLayoutRow& ex = expert_layers_[static_cast<size_t>(l)];
            if (ram_whole_ && !tier_.fill_slot(static_cast<int32_t>(i), expert_blob(l, e), stream_, err_, static_cast<int64_t>(ex.blob_bytes))) return false;
        }
        std::vector<size_t> order(ram_whole_ ? 0 : slots);
        std::iota(order.begin(), order.end(), size_t{0});
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return ranked_[a] < ranked_[b]; });
        for (const size_t i : order) {
            const auto [l, e] = ranked_[i];
            const ExpertLayoutRow& ex = expert_layers_[static_cast<size_t>(l)];
            core::LoadItem item;
            item.file = reads.file(file.path);
            item.off = file.offset + ex.offset + static_cast<uint64_t>(e) * ex.blob_bytes;
            item.bytes = ex.blob_bytes;
            item.dev = tier_.device_slot(static_cast<int32_t>(i));
            item.device = dev_index_;
            reads.add(item);
        }
        if (!sync_stream("expert tier fill")) return false;
        const double filled = static_cast<double>(used) / std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        if (!open_flights(ram_whole_ ? filled : link_rate_)) return false;
        if (!reads.empty() && !core::Loader().run(reads, err_)) return false;
        if (!uploads_.open(dev_index_, stream_blob_, kUploads, static_cast<int64_t>(slots), err_)) return false;
    }
    places_ = tier_.valid() ? places_in(tier_.mapped_bytes()) : 0;
    const int64_t least = tier_.valid() ? tier_.bytes_of(places_in(tier_.mapped_bytes() - static_cast<int64_t>(later))) : 0;   // at the full context
    const auto too_large = [&] { return chunk_rows_ > piece_rows_ && static_cast<int64_t>(chunk_buffers(nullptr, chunk_rows_, stream_parts(chunk_rows_)).bytes) > least; };
    // a small tier keeps the chunk's rows and gives up the longer pieces first
    while (long_piece_rows_ > piece_rows_ && too_large()) long_piece_rows_ = std::max(piece_rows_, long_piece_rows_ / 2);
    while (too_large()) chunk_rows_ = (chunk_rows_ - 1) / kPieceRows * kPieceRows;
    int slow = 0;
    for (int64_t l = lo_; l < hi_; ++l) {
        const ExpertLayoutRow& ex = expert_layers_[static_cast<size_t>(l)];
        backend::common::cpu_rows_fast(ex.gate_fmt, static_cast<int>(gm_.n_embd)), backend::common::cpu_rows_fast(ex.up_fmt, static_cast<int>(gm_.n_embd)), backend::common::cpu_rows_fast(ex.down_fmt, static_cast<int>(gm_.n_ff));   // each says what is slow
        slow += !prompt_covers(l);
    }
    if (prompt_products_ && slow > 0)
        basalt::log::warn("basalt generate", "CUDA%d has no quick product for the experts' types in %d of its %lld layers: a prompt of more than %d tokens computes them in FP32, which is slow",
                          dev_index_, slow, static_cast<long long>(hi_ - lo_), static_cast<int>(kCpuRows));
    basalt::log::info("basalt generate", "layers %lld-%lld on CUDA%d, experts: %zu of %zu in VRAM (%.2f GiB, %s)",
                      static_cast<long long>(lo_), static_cast<long long>(hi_ - 1), dev_index_, slots, ranked_.size(), static_cast<double>(used) / 1073741824.0,
                      o_.expert_profile.empty() ? "no profile" : "ranked by the profile");
    if (later > 0)
        basalt::log::info("basalt generate", "CUDA%d: the K/V grows with the chat, %.2f GiB now, %.2f GiB at %lld tokens, where %lld experts stay", dev_index_,
                          static_cast<double>(kv_.backing()) / 1073741824.0, static_cast<double>(later + kv_.backing()) / 1073741824.0,
                          static_cast<long long>(o_.max_context), static_cast<long long>(places_in(tier_.mapped_bytes() - static_cast<int64_t>(later))));
    kv_floor_ = tier_.valid() ? tier_.mapped_bytes() - static_cast<int64_t>(later) : 0;
    if (!chats_.empty()) {
        core::RunningState state;
        running_state(state);
        basalt::log::info("basalt generate", "CUDA%d: %zu conversations, a recurrent state of %.0f MiB each%s", dev_index_, chats_.size(), static_cast<double>(state.regions_bytes()) / 1048576.0,
                          later > 0 ? "; their K/V together grows into one context's room" : ", and each one's K/V whole");
    }
    return true;
}

void OldGpuQwen4Runtime::coming(std::span<const int32_t> tokens) {
    const PromptRows::Tally t = prompt_rows_.tally();
    const uint64_t page = platform::system_page_size();
    if (const uint64_t bytes = t.asked + t.missed; bytes > 0)
        basalt::log::info("basalt generate", "n-gram rows of the prompt: %.1f MB read from the drive, %.2f of a %d-byte page for each of %llu rows; %.1f MB of it not until they were needed",
                          static_cast<double>(bytes) / 1e6, static_cast<double>(bytes) / static_cast<double>(std::max<uint64_t>(t.rows, 1) * page),
                          static_cast<int>(page), static_cast<unsigned long long>(t.rows), static_cast<double>(t.missed) / 1e6);
    prompt_rows_.coming(tokens);
}

void OldGpuQwen4Runtime::ask_ple_rows(const uint32_t* ids, size_t n) const {
    if (ple_ram_.data() == nullptr) ngram::prefetch_mapped_rows(ple_table_base_, static_cast<uint64_t>(ple_table_rows_), static_cast<uint32_t>(ple_table_row_bytes_), ids, n);
}

bool OldGpuQwen4Runtime::take_ple_rows(const uint32_t* ids, size_t n, uint8_t* to, std::string& err) const {
    const size_t bytes = static_cast<size_t>(ple_table_row_bytes_);
    for (size_t i = 0; i < n; ++i) {
        if (static_cast<int64_t>(ids[i]) >= ple_table_rows_) {
            err = "PLE n-gram row id " + std::to_string(ids[i]) + " is outside the table (" + std::to_string(ple_table_rows_) + " rows)";
            return false;
        }
        std::memcpy(to + i * bytes, ple_table_base_ + static_cast<uint64_t>(ids[i]) * bytes, bytes);
        if (const auto odd = oldgpu::odd_table_scale(ple_table_fmt_, to + i * bytes, ple_table_row_bytes_)) {
            err = oldgpu::table_row_error(model_file_.path(), ids[i], ple_table_at_ + static_cast<uint64_t>(ids[i]) * bytes, ple_table_fmt_, *odd);
            return false;
        }
    }
    return true;
}

bool OldGpuQwen4Runtime::decode_ple_rows(const uint8_t* rows, int from, int to, std::string& err) const {
    const int64_t pdim = ple_table_cols_;   // a token's rows lie side by side in its n_embd values
    std::string derr;
    for (int64_t r = int64_t{from} * basalt::kernels::PLE_N_HEADS; r < int64_t{to} * basalt::kernels::PLE_N_HEADS; ++r)
        if (!dequantize_row_host(ple_table_fmt_, rows + r * ple_table_row_bytes_, pdim, ple_table_row_bytes_, h_ple_emb_ + r * pdim, derr)) {
            err = "PLE table row decode: " + derr;
            return false;
        }
    return true;
}

bool OldGpuQwen4Runtime::fill_chunk_meta(int rows, int64_t pos0) {
    if (n_qsa_ <= 0) return true;
    if (together_.empty() && !place_rows(pos0 + rows)) return false;   // several conversations have no pictures
    const int64_t idx_block = gm_.idx_block;
    const int64_t topk_w = gm_.idx_top_k + gm_.idx_block - 1;
    for (int i = 0; i < rows; ++i) {
        const int64_t pos = together_.empty() ? pos0 + i : together_[static_cast<size_t>(i)].pos;
        if (pos < 0 || pos >= o_.max_context) {
            err_ = "QSA position " + std::to_string(pos) + " is outside max_context " + std::to_string(o_.max_context);
            return false;
        }
        const int64_t n_kv = pos + 1;
        const int64_t n_bid = n_kv / idx_block;
        const int64_t width = std::min(n_kv, topk_w);
        int32_t* st = h_steps_ + static_cast<size_t>(i) * 4;
        st[0] = static_cast<int32_t>(pos);
        st[1] = static_cast<int32_t>(n_kv);
        st[2] = static_cast<int32_t>(n_bid);
        st[3] = static_cast<int32_t>(width);
        h_pos_input_[i] = static_cast<int32_t>(pos);
        for (int64_t h = 0; h < gm_.n_head; ++h)
            h_pos_q_[static_cast<size_t>(i) * static_cast<size_t>(gm_.n_head) + static_cast<size_t>(h)] =
                static_cast<int32_t>(pos);
        for (int64_t h = 0; h < gm_.n_head_kv; ++h)
            h_pos_k_[static_cast<size_t>(i) * static_cast<size_t>(gm_.n_head_kv) + static_cast<size_t>(h)] =
                static_cast<int32_t>(pos);
        for (int64_t h = 0; h < gm_.idx_q_heads; ++h)
            h_pos_idx_[static_cast<size_t>(i) * static_cast<size_t>(gm_.idx_q_heads) + static_cast<size_t>(h)] =
                static_cast<int32_t>(pos);
    }
    return true;
}

bool OldGpuQwen4Runtime::upload_chunk_meta(int rows) {
    if (n_qsa_ <= 0) return true;
    const size_t R = static_cast<size_t>(rows);
    if (!copy_h2d_async(d_steps_, h_steps_, R * 4 * sizeof(int32_t), "steps")) return false;
    if (!copy_h2d_async(d_pos_input_, h_pos_input_, R * sizeof(int32_t), "pos input")) return false;
    if (!copy_h2d_async(d_pos_k_, h_pos_k_, R * static_cast<size_t>(gm_.n_head_kv) * sizeof(int32_t), "pos k"))
        return false;
    if (!copy_h2d_async(d_pos_q_, h_pos_q_, R * static_cast<size_t>(gm_.n_head) * sizeof(int32_t), "pos q"))
        return false;
    if (!copy_h2d_async(d_pos_idx_, h_pos_idx_, R * static_cast<size_t>(gm_.idx_q_heads) * sizeof(int32_t),
                        "pos idx"))
        return false;
    return true;
}

bool OldGpuQwen4Runtime::embed_row(int32_t token, float* to, std::string& err) const {
    if (token < 0 || token >= n_vocab_) {
        err = "token " + std::to_string(token) + " is outside the vocabulary";
        return false;
    }
    std::string why;
    if (dequantize_row_host(embed_fmt_, embed_base_ + static_cast<uint64_t>(token) * static_cast<uint64_t>(embed_row_bytes_), embed_cols_, embed_row_bytes_, to, why)) return true;
    err = "token embedding row decode: " + why;
    return false;
}

bool OldGpuQwen4Runtime::run_chunk(const std::vector<int32_t>& seq, int rows, int64_t pos0, bool prompt) {
    if (rows <= 0 || rows > static_cast<int>(chunk_rows_)) {
        err_ = "internal: chunk rows out of range";
        return false;
    }
    if (static_cast<int64_t>(seq.size()) < pos0 + rows) {
        err_ = "internal: token sequence shorter than chunk";
        return false;
    }
    chunk_tokens_.assign(seq.begin() + pos0, seq.begin() + pos0 + rows);
    beside_ = nullptr;
    const int64_t N = gm_.n_embd;
    const int64_t hc = gm_.hc;
    const int64_t D = hc * N;
    if (!ready_buffers(rows, pos0)) return false;
    const bool few = rows <= kRowTokens && !long_;
    if (has_ple_ && !few) prompt_rows_.begin(seq, pos0, rows);
    // token embedding rows, broadcast over the HC streams on the card
    const auto embed = [&](int from, int to, std::string& e) {
        for (int i = from; i < to; ++i) {
            float* const to_row = h_emb_ + static_cast<size_t>(i) * static_cast<size_t>(N);
            if (const float* seen = picture_row(pos0 + i)) std::memcpy(to_row, seen, static_cast<size_t>(N) * sizeof(float));
            else if (!embed_row(seq[static_cast<size_t>(pos0 + i)], to_row, e)) return false;
        }
        return true;
    };
    if (!in_parts(rows, err_, embed)) return false;
    if (few) {   // read_inputs() takes the embeddings
        if (has_ple_) beside_ = [this, &seq, rows, pos0] { return prompt_rows_.name(seq, pos0, rows), true; };
        return run_stage(rows, pos0, prompt);
    }
    const size_t row = static_cast<size_t>(N) * sizeof(float);
    if (!copy_h2d_async(d_block_out_, h_emb_, static_cast<size_t>(rows) * row, "token embeddings")) return false;
    for (int64_t c = 0; c < hc; ++c)
        if (const cudaError_t e = cudaMemcpy2DAsync(d_R_ + c * N, static_cast<size_t>(D) * sizeof(float), d_block_out_, row, row,
                                                    static_cast<size_t>(rows), cudaMemcpyDeviceToDevice, stream_);
            e != cudaSuccess) {
            err_ = std::string("token embeddings to the streams: ") + cuda_text(e);
            return false;
        }
    return run_stage(rows, pos0, prompt);
}

/// This card's layers over its input rows, in d_R_ or for few rows in page-locked memory, then the next card's.
bool OldGpuQwen4Runtime::run_stage(int rows, int64_t pos0, bool prompt) {
    ahead_layer_ = -1;   // a chunk that failed may have left them
    ahead_.clear();
    wanted_.clear();
    wanted_sent_ = 0;
    help_ahead_.clear();
    if (!ram_whole_) {   // it may have left reads, too
        const std::string was = err_;
        file_.restart();   // the reading thread stands still before its reader is asked
        (void) fetched();
        end_visits();
        err_ = was;
    }
    announced_ = -1;
    // experts the last chunk sent ahead in vain, or left behind when it failed
    if (const cudaError_t e = flights_.settle(); e != cudaSuccess) {
        err_ = std::string("experts sent ahead: ") + cuda_text(e);
        return false;
    }
    stage_end_layer_ = -1;
    if (!uploads_.collect(false, err_)) return false;
    const bool few = rows <= kRowTokens && !long_;
    if (!fill_chunk_meta(rows, pos0) || !(few ? read_inputs(rows) : upload_chunk_meta(rows))) return false;
    if (rows >= kReadAheadRows) {
        cudaError_t e = cudaEventRecord(chunk_sent_, stream_);
        if (e == cudaSuccess) e = cudaStreamWaitEvent(up_stream_, chunk_sent_, 0);
        if (e != cudaSuccess) {
            err_ = std::string("chunk before the experts: ") + cuda_text(e);
            return false;
        }
    }
    if (!mark(kStageHost)) return false;
    backend_ext::cuda::prompt_arithmetic(long_);
    window_open_ = windows_ && !prompt && few && rows > 1 && !cutting_ && together_.empty();   // a cut keeps the state before its copy window
    window_ = window_open_ ? rows : 0;
    std::fill(std::begin(row_write_), std::end(row_write_), backend_ext::RowHcOpenArgs{});
    logits_rows_ = logits_under_way_ = 0;
    pending_inject_ = nullptr;
    pending_sum_.reset();
    // experts the helper read ahead in vain may still arrive in the memory it lends
    if (helped_ && !helper_->drain()) {
        err_ = helper_->err_;
        return false;
    }
    std::string no_help;
    if (helped_ && !help_->lend(helper_->d_R_, helper_->chunk_bytes_, no_help)) {
        helped_ = false;
        if (!std::exchange(no_help_told_, true))
            basalt::log::warn("basalt generate", "CUDA%d reads a short prompt without CUDA%d: %s", dev_index_, helper_->dev_index_, no_help.c_str());
    }
    help_pays_ = true;
    help_rate_ = helped_ ? helper_->link_rate_ : 0.0;
    if (next_ != nullptr) tap_slot_ ^= 1;
    bool ok = block_ == nullptr || block_->drafter.begin(std::min(rows, block_->most), half_cores_, nullptr, d_mixed_, tap_slot_, err_);
    for (int64_t l = lo_; ok && l < hi_; ++l) {
        const int li = static_cast<int>(l);
        before_state(layers_[static_cast<size_t>(li)], has_ple_ && li == gm_.ple_layer);
        ok = few ? run_row_layer(li, rows, prompt) : stop_.go_on(stream_, err_) && run_layer(li, rows, prompt);
    }
    if (helped_) ok = help_->settle(err_) && ok;   // after a failure too: the memory is the other card's again
    if (!ok) {   // a stopped read, too: its copies from this card's host buffers end before the next chunk fills them
        (void) cudaStreamSynchronize(stream_);
        (void) side_.wait();   // the experts on their way to their places count as there
        cold_.clear(), cpu_misses_.clear();
        aside_next_ = false;   // a later window keeps its state before in the same place
        return false;
    }
    if (window_open_) std::swap(d_gdn_state_all_, d_gdn_state_before_);
    if (few && next_ != nullptr) return row_open(d_R_, rows) && hand_on(rows, pos0, prompt, std::exchange(aside_next_, false));
    cudaError_t e = long_ ? side_.join(stream_, kPlaceQueue) : cudaSuccess;   // launch_calls(): what comes next reads those places
    if (e == cudaSuccess) e = cudaEventRecord(layers_done_, stream_);
    if (e != cudaSuccess) {
        err_ = std::string("chunk end: ") + cuda_text(e);
        return false;
    }
    // a decoded chunk's logits are always drawn from, and the launch that opens the head takes the last write along
    if (few && !(prompt || rows > logit_room() ? row_open(d_R_, rows) : launch_logits(0, rows))) return false;
    if (!layers_ended(rows)) return false;
    if (mtp_ != nullptr && !mtp_follow(pos0, rows, prompt)) return false;
    if (block_ != nullptr && !block_follow(pos0, rows, prompt)) return false;
    const bool aside = std::exchange(aside_next_, false);
    return (!aside || set_aside()) && (next_ == nullptr || hand_over(rows, pos0, prompt, aside));
}

void OldGpuQwen4Runtime::before_state(LayerRuntime& L, bool ple) {
    const size_t history = static_cast<size_t>(gm_.hc * gm_.n_embd * ple_history_rows_) * sizeof(float), index = static_cast<size_t>(index_floats()) * sizeof(float);
    const size_t gdn = static_cast<size_t>(gdn_state_bytes_);
    for (int r = 0; r < std::max(1, static_cast<int>(together_.size())); ++r) {
        if (ple) leaving_.before_write(ple_of(r), history);
        if (L.gdn_slot >= 0) leaving_.before_write(gdn_state(L, gdn_of(r)), gdn);
        if (L.is_qsa) leaving_.before_write(index_of(r, L).tail, index);
    }
    if (!window_open_) return;   // one conversation's
    if (ple) leaving_.before_write(d_ple_before_, history);
    if (L.gdn_slot >= 0) leaving_.before_write(gdn_state(L, d_gdn_state_before_), gdn);
    if (L.is_qsa) leaving_.before_write(d_index_before_ + L.qsa_slot * index_floats(), index);
}

/// Waits for the chunk's layers on this card, then starts the experts they missed on their way into the tier.
bool OldGpuQwen4Runtime::layers_ended(int rows) {
    if (const cudaError_t e = cudaEventSynchronize(layers_done_); e != cudaSuccess) {
        err_ = std::string("chunk end: ") + cuda_text(e);
        return false;
    }
    if (tier_.valid()) {
        heat_.advance(rows);
        if (!admit_misses()) return false;
    }
    return true;
}

bool OldGpuQwen4Runtime::set_aside() {
    core::RunningState now, before;
    running_state(now);
    aside_state(before);
    leaving_.before_write(before.regions);
    for (size_t i = 0; i < now.regions.size(); ++i)
        if (before.regions[i].dev != now.regions[i].dev && !copy_dev_to_dev_async(before.regions[i].dev, now.regions[i].dev, now.regions[i].bytes, "state set aside")) return false;
    return true;
}

/// A few rows' positions and residuals, from page-locked memory in one launch: the token embeddings, broadcast over the HC
/// streams, or what the card before left.
bool OldGpuQwen4Runtime::read_inputs(int rows) {
    const int N = static_cast<int>(gm_.n_embd), hc = static_cast<int>(gm_.hc);
    backend_ext::RowProduct p[backend_ext::kRowProducts];
    int n = 0;
    if (n_qsa_ > 0) {
        p[n++] = table_copy(h_steps_, d_steps_, rows * backend_ext::kQsaStepCount);
        p[n++] = table_copy(h_pos_input_, d_pos_input_, rows);
        p[n++] = table_copy(h_pos_k_, d_pos_k_, rows * gm_.n_head_kv);
        p[n++] = table_copy(h_pos_q_, d_pos_q_, rows * gm_.n_head);
        p[n++] = table_copy(h_pos_idx_, d_pos_idx_, rows * gm_.idx_q_heads);
    }
    if (lo_ > 0) p[n++] = row_copy(h_R_, d_R_, hc * N, hc * N, rows);
    for (int c = 0; lo_ == 0 && c < hc; ++c) p[n++] = row_copy(h_emb_, d_R_ + c * N, N, hc * N, rows);
    return row_products(p, n, "chunk inputs");
}

/// hand_over() for a few rows: the next card's first launches wait for this card's last one, not for the host.
bool OldGpuQwen4Runtime::hand_on(int rows, int64_t pos0, bool prompt, bool aside) {
    OldGpuQwen4Runtime& n = *next_;
    const int D = static_cast<int>(gm_.hc * gm_.n_embd);
    if (aside && !set_aside()) return false;
    if (!row_products({row_copy(d_R_, n.h_R_, D, D, rows)}, "R to the next card") || !mark(kStageHost)) return false;
    cudaError_t e = cudaEventRecord(layers_done_, stream_);
    n.last_rows_ = rows;
    n.read_to_ = read_to_, n.written_ = written_;
    n.aside_next_ = aside;
    n.chunk_tokens_ = chunk_tokens_;
    n.pics_ = pics_;
    n.tap_slot_ = tap_slot_;
    n.long_ = false;
    n.unread_.from(unread_);
    n.beside_ = [this, rows] {
        const core::OnDevice on(dev_index_);
        if (layers_ended(rows)) return true;
        next_->err_ = err_;
        return false;
    };
    const core::OnDevice there(n.dev_index_);
    n.stage_t0_ = std::chrono::steady_clock::now();
    if (together_.empty() && !n.ready_buffers(rows, pos0)) {   // feed_slots() has done it
        err_ = n.err_;
        return false;
    }
    if (e == cudaSuccess) e = cudaStreamWaitEvent(n.stream_, layers_done_, 0);
    if (e != cudaSuccess) {
        err_ = std::string("R to the next card: ") + cuda_text(e);
        return false;
    }
    const bool ok = n.run_stage(rows, pos0, prompt);
    n.beside_ = nullptr;   // a stage that failed early may have left it
    if (!ok) err_ = n.err_;
    return ok;
}

bool OldGpuQwen4Runtime::hand_over(int rows, int64_t pos0, bool prompt, bool aside) {
    OldGpuQwen4Runtime& n = *next_;
    if (!settle()) return false;
    if (!copy_d2h_sync(n.h_R_, d_R_, static_cast<size_t>(rows * gm_.hc * gm_.n_embd) * sizeof(float), "R to the next card"))
        return false;
    if (!mark(kStageHost)) return false;
    n.last_rows_ = rows;
    n.read_to_ = read_to_, n.written_ = written_;
    n.aside_next_ = aside;
    n.chunk_tokens_ = chunk_tokens_;
    n.pics_ = pics_;
    n.tap_slot_ = tap_slot_;
    n.long_ = long_;
    n.unread_.from(unread_);
    if (!long_ || n.helped_) {   // the CPU experts serve one card at a time, and a chunk that is helped has both
        if (n.take_over(rows, pos0, prompt)) return true;
        err_ = n.err_;
        return false;
    }
    on_thread(n.behind_, [&n, rows, pos0, prompt] { n.behind_ok_ = n.take_over(rows, pos0, prompt); });
    return true;
}

bool OldGpuQwen4Runtime::take_over(int rows, int64_t pos0, bool prompt) {
    const core::OnDevice on(dev_index_);
    stage_t0_ = std::chrono::steady_clock::now();
    return ready_buffers(rows, pos0) && copy_h2d_async(d_R_, h_R_, static_cast<size_t>(rows * gm_.hc * gm_.n_embd) * sizeof(float), "R from the card before") &&
           run_stage(rows, pos0, prompt);
}

bool OldGpuQwen4Runtime::join() {
    if (behind_.joinable()) behind_.join();
    return std::exchange(behind_ok_, true);
}

bool OldGpuQwen4Runtime::settle() {
    if (next_ == nullptr || next_->join()) return true;
    err_ = next_->err_;
    return false;
}

bool OldGpuQwen4Runtime::logits(int row, std::vector<float>& out) {
    if (!rows_here(row)) return false;
    if (next_ != nullptr) {
        if (!settle()) return false;
        next_->stage_t0_ = std::chrono::steady_clock::now();
        if (next_->logits(row, out)) return true;
        err_ = next_->err_;
        return false;
    }
    const core::OnDevice on(dev_index_);
    if (!compute_logits(row)) return false;
    all_wanted_ = true;
    if (!logits_on_host_) {
        if (!score_all()) return false;
        if (!fetch_logits(h_logits_, logits_rows_)) return false;
        if (head_peer_ != nullptr) {
            const core::OnDevice there(head_peer_->dev_index_);
            if (!head_peer_->fetch_logits(h_logits_, logits_rows_) || !head_peer_->sync_stream("logits D2H")) {
                err_ = head_peer_->err_;
                return false;
            }
        }
        if (!sync_stream("logits D2H")) return false;
        logits_on_host_ = true;
    }
    const float* l = h_logits_ + (row - logits_from_) * n_vocab_;
    out.assign(l, l + n_vocab_);
    return true;
}

bool OldGpuQwen4Runtime::likeliest(int row, int32_t& token) {
    if (!rows_here(row)) return false;
    if (next_ != nullptr) {
        if (!settle()) return false;
        next_->stage_t0_ = std::chrono::steady_clock::now();
        if (next_->likeliest(row, token)) return true;
        err_ = next_->err_;
        return false;
    }
    const core::OnDevice on(dev_index_);
    if (!compute_logits(row)) return false;
    all_wanted_ = false;
    token = likeliest_[row - logits_from_];
    return true;
}

bool OldGpuQwen4Runtime::shortlist(int row, int n, float temperature, model::ShortList& out) {
    if (!rows_here(row)) return false;
    if (next_ != nullptr) {
        if (!settle()) return false;
        next_->stage_t0_ = std::chrono::steady_clock::now();
        if (next_->shortlist(row, n, temperature, out)) return true;
        err_ = next_->err_;
        return false;
    }
    out = {};
    const core::OnDevice on(dev_index_);
    if (!compute_logits(row)) return false;
    int most = basalt::oldgpu::most_top(static_cast<int>(head_rows_));
    if (head_peer_ != nullptr) most = std::min(most, basalt::oldgpu::most_top(static_cast<int>(head_peer_->head_rows_)));
    if (n > most) return true;
    all_wanted_ = n > basalt::oldgpu::HeadShortlist::kListed || temperature > 0.0f;   // the sums are over all tokens
    if (all_wanted_ && !scores_all_) {
        if (!score_all()) return false;
        top_listed_ = 0;
    }
    if (top_listed_ < n || (temperature > 0.0f && top_temperature_ != temperature)) {
        top_listed_ = 0;
        if (!find_top(logits_rows_, n, temperature)) return false;
        if (head_peer_ != nullptr) {
            const core::OnDevice there(head_peer_->dev_index_);
            if (!head_peer_->find_top(logits_rows_, n, temperature) || !head_peer_->sync_stream("highest logits")) {
                err_ = head_peer_->err_;
                return false;
            }
        }
        if (!sync_stream("highest logits")) return false;
        top_listed_ = n, top_temperature_ = temperature;
    }
    model::ShortList all;
    for (const OldGpuQwen4Runtime* card : {static_cast<const OldGpuQwen4Runtime*>(head_peer_), static_cast<const OldGpuQwen4Runtime*>(this)})
        if (card != nullptr && !basalt::oldgpu::add_listed(card->h_top_ + (row - logits_from_) * top_room(top_listed_), top_listed_,
                                                           static_cast<int32_t>(card->head_from_), all))
            return true;   // cut short: the whole row is needed
    out = std::move(all);
    return true;
}

bool OldGpuQwen4Runtime::hc_read(float* R, HcPlan& plan, float* mixed, float* inject, int rows, const char* what,
                                 const float* write, const float* write_inject, const SumWrite* with) {
    backend_ext::HcReadArgs ha;
    if (with != nullptr) ha.sum = with->sum, ha.kept = with->kept, ha.bo_kept = with->bo, ha.inj_kept = with->inject;
    ha.R = R;
    ha.apply = write_inject != nullptr;
    if (ha.apply) ha.bo_prev = write, ha.inj_prev = write_inject;
    ha.mixed = mixed;
    ha.lo = d_hc_lo_;
    ha.rs = d_hc_rs_;
    ha.inject_out = inject;
    ha.rows = rows;
    ha.scratch = backend::Scratch{d_scratch_, scratch_bytes_};
    ha.stream = backend::Stream::from_native(reinterpret_cast<void*>(stream_));
    return check_result(ext_.hc_read(device_, plan, ha), what) && mark(kStageHc);
}

bool OldGpuQwen4Runtime::norm(const float* x, const float* gamma, float* out, int64_t rows, int64_t cols, const char* what) {
    backend_ext::RmsNormArgs na;
    na.x = x;
    na.gamma = gamma;
    na.out = out;
    na.rows = static_cast<int>(rows);
    na.cols = static_cast<int>(cols);
    na.eps = eps_;
    na.stream = backend::Stream::from_native(reinterpret_cast<void*>(stream_));
    return check_result(ext_.rms_norm(device_, na), what);
}

/// The heads of a sparse-attention layer, normed and rotated. A query is the first half of its row, the gate the second.
bool OldGpuQwen4Runtime::norm_rope(std::initializer_list<backend_ext::NormRopeSet> sets, const char* what) {
    backend_ext::NormRopeArgs a;
    for (const backend_ext::NormRopeSet& s : sets) a.sets[a.n_sets++] = s;
    a.cos_tab = d_cos_;
    a.sin_tab = d_sin_;
    a.n_rot = static_cast<int>(gm_.n_rot);
    a.eps = eps_;
    a.stream = backend::Stream::from_native(reinterpret_cast<void*>(stream_));
    return check_result(ext_.norm_rope(device_, a), what);
}

bool OldGpuQwen4Runtime::run_layer(int li, int rows, bool prompt) {
    core::progress_beat();   // a long chunk whose experts come from slow RAM or a slow drive is no stall
    LayerRuntime& L = layers_[static_cast<size_t>(li)];
    const auto stream = backend::Stream::from_native(reinterpret_cast<void*>(stream_));
    const backend::Scratch scratch{d_scratch_, scratch_bytes_};
    const bool ends = ends_at_cells(li);   // then nothing behind the keys and values runs, and none of its experts is sent

    const int64_t N = gm_.n_embd, hc = gm_.hc, D = hc * N;
    const auto hc_write = [&](const float* inject, int64_t r0, int n, const char* what) {
        backend_ext::HcWriteArgs wa;
        wa.R = d_R_ + r0 * D;
        wa.bo = d_block_out_ + r0 * N;
        wa.inj = inject + r0 * hc;
        wa.rows = n;
        wa.hc = static_cast<int>(hc);
        wa.n_embd = static_cast<int>(N);
        wa.stream = stream;
        return check_result(ext_.hc_write(device_, wa), what) && mark(kStageHc);
    };

    if (!ends && rows >= kReadAheadRows && !read_ahead(li, rows)) return false;
    // The experts' outputs behind the last sum's keep that sum: the residual, four times as large, is then written by the second read alone.
    float* const kept = pending_sum_ && !ends && pending_items_ + rows <= slots_ && backend_ext::cuda::prompt_hc_sums(L.hc_ffn) ? d_card_slots_ + pending_items_ * N : nullptr;
    // the attention half, a piece of the chunk at a time
    for (int64_t r0 = 0; r0 < rows; r0 += piece_now_) {
        if (!ends && !read_on()) return false;
        const int n = static_cast<int>(std::min(piece_now_, rows - r0));
        // PLE updates the residual stack in place before its layer's HC read
        if (has_ple_ && li == gm_.ple_layer) {
            if (r0 == 0) {
                if (!prompt_rows_.land(err_)) return false;
                prompt_rows_.ahead(next_rows(prompt_rows_.left()));
            }
            if (!send_table(d_ple_emb_, h_ple_emb_ + r0 * N, static_cast<size_t>(n * N) * sizeof(float), rows, "PLE emb")) return false;
            backend_ext::PleArgs pa;
            pa.emb = d_ple_emb_;
            pa.R = d_R_ + r0 * D;
            pa.hist_rows = ple_hist_dev_;
            pa.rows = n;
            pa.scratch = scratch;
            pa.stream = stream;
            if (!check_result(ext_.ple_block(device_, ple_plan_, pa), "ple_block")) return false;
            if (!mark(kStagePle)) return false;
        }
        SumWrite with;
        backend_ext::RoutedAddArgs sum;
        if (pending_sum_) {
            sum = *pending_sum_;
            sum.bounds += r0;
            if (sum.gate != nullptr) sum.gate += r0;
            with.sum = &sum, with.kept = kept == nullptr ? nullptr : kept + r0 * N;
        }
        if (!hc_read(d_R_ + r0 * D, L.hc_attn, d_mixed_ + r0 * N, d_hc_inject_ + r0 * hc, n, "hc_read attn", d_block_out_ + r0 * N,
                     pending_inject_ == nullptr ? nullptr : pending_inject_ + r0 * hc, &with) ||
            !tap(li, d_mixed_ + r0 * N, r0, n, rows))
            return false;
        if (L.is_qsa) {
            if (!run_qsa_layer(L, r0, n, rows, prompt)) return false;
            if (!mark(kStageQsa)) return false;
        } else {
            backend_ext::GdnArgs ga;
            ga.x = d_mixed_ + r0 * N;
            ga.out = d_block_out_ + r0 * N;
            ga.state = gdn_state(L, d_gdn_state_all_);
            ga.rows = n;
            ga.scratch = scratch;
            ga.stream = stream;
            const backend::Result r = prompt ? ext_.gdn_chunk(device_, L.gdn, ga) : ext_.gdn_step(device_, L.gdn, ga);
            if (!check_result(r, "gdn")) return false;
            if (!mark(kStageGdn)) return false;
        }
        if (ends) continue;
        if (kept != nullptr) with = {nullptr, nullptr, kept + r0 * N, pending_inject_ + r0 * hc};
        else with = {};
        if (!hc_read(d_R_ + r0 * D, L.hc_ffn, d_mixed_ + r0 * N, d_hc_inject2_ + r0 * hc, n, "hc_read ffn", d_block_out_ + r0 * N,
                     d_hc_inject_ + r0 * hc, &with))
            return false;
    }

    pending_sum_.reset();
    if (ends) return pending_inject_ = nullptr, true;
    // the next read takes this write along, unless something else reads the residual first
    const bool read_next = li + 1 < hi_ && !(has_ple_ && li + 1 == gm_.ple_layer);
    sum_to_next_ = read_next && long_ && backend_ext::cuda::prompt_hc_sums(layers_[static_cast<size_t>(li) + 1].hc_attn);
    if (!run_moe_layer(L, rows, prompt)) return false;
    pending_inject_ = read_next ? d_hc_inject2_ : nullptr;
    return read_next || hc_write(d_hc_inject2_, 0, rows, "hc_write ffn");
}

/// The indexer keys of `rows` rows from r0 on; `chunk`: they are a prompt chunk's, whose cells the host table holds.
bool OldGpuQwen4Runtime::append_index(LayerRuntime& L, const QsaIndexerBuffers& to, const float* raw, int64_t r0, int rows, bool chunk) {
    backend_ext::QsaIndexArgs ia;
    ia.raw_k = raw;
    ia.pos_dev = d_pos_input_ + r0;
    ia.pos_base = 0;
    ia.cos_tab = d_cos_;
    ia.sin_tab = d_sin_;
    ia.buffers = to;
    ia.rows = rows;
    bool in_order = chunk;
    for (int i = 1; in_order && i < rows; ++i) in_order = h_pos_input_[r0 + i] == h_pos_input_[r0] + i;
    if (in_order) ia.first_cell = h_pos_input_[r0];
    ia.stream = backend::Stream::from_native(reinterpret_cast<void*>(stream_));
    return check_result(ext_.qsa_index_append(device_, L.qsa_idx_plan, ia), "qsa index append");
}

/// The attention of the `rows` rows from r0 on of a chunk that has `chunk` rows, or where they end at the cells the keys and values
/// alone, which later tokens read.
bool OldGpuQwen4Runtime::run_qsa_layer(LayerRuntime& L, int64_t r0, int rows, int64_t chunk, bool prompt) {
    const auto stream = backend::Stream::from_native(reinterpret_cast<void*>(stream_));
    const backend::Scratch scratch{d_scratch_, scratch_bytes_};
    const int64_t n_head = gm_.n_head;
    const int64_t n_kv = gm_.n_head_kv;
    const int64_t hd = gm_.head_dim;
    const int64_t idim = gm_.idx_key_dim;
    const int64_t idx_heads = gm_.idx_q_heads;
    const LinearPlan* before = nullptr;   // the last product over the rows of x
    auto linear = [&](LinearPlan& plan, const float* x, float* out, const char* what) -> bool {
        backend_ext::LinearArgs la;
        la.x = x;
        la.before = std::exchange(before, &plan);
        la.out = out;
        la.rows = rows;
        la.scratch = scratch;
        la.stream = stream;
        return check_result(ext_.linear(device_, plan, la), what);
    };
    const bool ends = ends_at_cells(&L - layers_.data());
    const float* x = d_mixed_ + r0 * gm_.n_embd;
    float* idx_raw = d_idx_raw_;
    if (window_open_) {
        const int64_t keys = L.qsa_slot * gm_.idx_key_dim;
        idx_raw = d_index_raw_ + keys * kRowTokens;
        if (!copy_dev_to_dev_async(d_index_before_ + keys * gm_.idx_block, L.qsa_ib.tail,
                                   static_cast<size_t>(gm_.idx_block * gm_.idx_key_dim) * sizeof(float), "indexer state"))
            return false;
    }
    if (rows <= kRowTokens && !long_) {
        const backend_ext::RowProduct p[] = {product(L.qsa_q_plan.weight, x, d_q_full_, rows), product(L.qsa_k_plan.weight, x, d_kcur_, rows),
                                             product(L.qsa_v_plan.weight, x, d_vcur_, rows), product(L.qsa_idx_k_plan.weight, x, idx_raw, rows),
                                             product(L.qsa_idx_q_plan.weight, x, d_q_idx_, rows)};
        const int first = fine(p[0]);
        if ((first != 0 && !fine_product(p[0], "qsa attn_q")) || !row_products(p + first, static_cast<int>(std::size(p)) - first, "qsa inputs")) return false;
    } else if ((!ends && !linear(L.qsa_q_plan, x, d_q_full_, "qsa attn_q")) || !linear(L.qsa_k_plan, x, d_kcur_, "qsa attn_k") ||
               !linear(L.qsa_v_plan, x, d_vcur_, "qsa attn_v") || !linear(L.qsa_idx_k_plan, x, d_idx_raw_, "qsa indexer.k_proj") ||
               (!ends && !linear(L.qsa_idx_q_plan, x, d_q_idx_, "qsa indexer.q_proj"))) {
        return false;
    }

    const backend_ext::NormRopeSet keys{d_kcur_, hd, L.qsa_k_norm, d_pos_k_ + r0 * n_kv, d_kcur_, static_cast<int>(rows * n_kv), static_cast<int>(hd)};
    if (!(ends ? norm_rope({keys}, "qsa keys")
               : norm_rope({keys,
                            {d_q_full_, 2 * hd, L.qsa_q_norm, d_pos_q_ + r0 * n_head, d_qcur_, static_cast<int>(rows * n_head), static_cast<int>(hd)},
                            {d_q_idx_, idim, L.qsa_iq_norm, d_pos_idx_ + r0 * idx_heads, d_q_idx_, static_cast<int>(rows * idx_heads), static_cast<int>(idim)}},
                           "qsa heads")))
        return false;

    // indexer key append/pooling
    for (int r = 0; r < rows; r += of_one_chat(rows))
        if (!append_index(L, index_of(r, L), idx_raw + r * idim, r0 + r, of_one_chat(rows), prompt)) return false;
    if (ends) {
        backend_ext::QsaAttnArgs aa;
        aa.new_k = d_kcur_;
        aa.new_v = d_vcur_;
        aa.pools = kv_of(0, L);
        aa.steps = d_steps_ + r0 * backend_ext::kQsaStepCount;
        aa.rows = rows;
        aa.stream = stream;
        return check_result(ext_.qsa_prompt_attn(device_, L.qsa_attn_plan, aa), "qsa keys and values");
    }
    // block selection
    const int64_t most = std::min<int64_t>(select_rows_, of_one_chat(rows));
    for (int64_t from = 0; from < rows; from += most) {
        const QsaIndexerBuffers& index = index_of(static_cast<int>(from), L);
        backend_ext::QsaSelectArgs sa;
        sa.q_idx = d_q_idx_ + from * idx_heads * idim;
        sa.pooled = index.pooled;
        sa.pooled_stride = index.pooled_stride;
        sa.dead = index.dead;
        sa.steps = d_steps_ + (r0 + from) * backend_ext::kQsaStepCount;
        sa.scores = nullptr;
        sa.ids = d_ids_ + from * cap_;
        sa.cap = cap_;
        sa.max_blocks = max_blocks_;
        sa.rows = static_cast<int>(std::min(most, rows - from));
        sa.cells = h_steps_[(r0 + from + sa.rows - 1) * backend_ext::kQsaStepCount + backend_ext::kQsaStepNKv];   // positions rise
        sa.scratch = scratch;
        sa.stream = stream;
        if (!check_result(ext_.qsa_select(device_, L.qsa_sel_plan, sa), "qsa select")) return false;
    }
    // attention (append new K/V + selected-cell GQA + output gate), for the rows whose cells the card can hold together
    for (int from = 0, to = of_one_chat(rows); from < rows; from = to, to = together_.empty() ? rows : from + 1) {
        const int32_t* steps = d_steps_ + r0 * backend_ext::kQsaStepCount;
        backend_ext::QsaAttnArgs aa;
        if (history_.on()) {
            const int64_t cells = h_steps_[(r0 + rows - 1) * backend_ext::kQsaStepCount + backend_ext::kQsaStepNKv];
            if (!history_.fetch(L.qsa_slot, d_ids_, steps, cells, from, rows, chunk > piece_rows_, to, err_)) return false;
            aa.history = history_.history(L.qsa_slot);
        }
        aa.q = d_qcur_ + from * n_head * hd;
        aa.q_full = d_q_full_ + from * n_head * 2 * hd;
        aa.new_k = d_kcur_ + from * n_kv * hd;
        aa.new_v = d_vcur_ + from * n_kv * hd;
        aa.pools = history_.on() ? history_.card(L.qsa_slot) : kv_of(from, L);
        aa.ids = d_ids_ + from * cap_;
        aa.steps = steps + from * backend_ext::kQsaStepCount;
        aa.cap = cap_;
        aa.cells = h_steps_[(r0 + to - 1) * backend_ext::kQsaStepCount + backend_ext::kQsaStepWidth];   // covers every row: positions rise, so the last selects the most
        aa.attn = d_attn_ + from * n_head * hd;
        aa.attn_gated = d_attn_gated_ + from * n_head * hd;
        aa.rows = to - from;
        aa.scratch = scratch;
        aa.stream = stream;
        const backend::Result r = prompt ? ext_.qsa_prompt_attn(device_, L.qsa_attn_plan, aa)
                                         : ext_.qsa_decode_attn(device_, L.qsa_attn_plan, aa);
        if (!check_result(r, "qsa attention")) return false;
    }
    // output projection from the gated attention rows
    before = nullptr;
    float* out = d_block_out_ + r0 * gm_.n_embd;
    if (rows <= kRowTokens && !long_) {
        const backend_ext::RowProduct p = product(L.qsa_o_plan.weight, d_attn_gated_, out, rows);
        return fine(p) ? fine_product(p, "qsa attn_output") : row_products({p}, "qsa attn_output");
    }
    return linear(L.qsa_o_plan, d_attn_gated_, out, "qsa attn_output");
}

backend_ext::RowProduct OldGpuQwen4Runtime::product(const WeightPlan& w, const float* x, float* out, int tokens,
                                                     backend_ext::RowPost post) {
    backend_ext::RowProduct p;
    p.data = w.data;
    p.fmt = stored_format(w);
    p.row_bytes = w.row_bytes;
    p.rows = static_cast<int>(w.rows);
    p.cols = static_cast<int>(w.cols);
    p.x = x;
    p.out = out;
    p.post = post;
    p.tokens = tokens;
    p.x_stride = p.cols;
    p.out_stride = post == backend_ext::RowPost::HcMix ? p.rows / 4 : p.rows;
    p.aux_stride = p.rows;
    return p;
}

bool OldGpuQwen4Runtime::fine_product(const backend_ext::RowProduct& p, const char* what, bool codes_there) {
    namespace og = basalt::oldgpu;
    const og::Q16Codes codes = og::q16_codes_at(d_codes_, p.tokens, p.cols);
    cudaError_t e = codes_there ? cudaSuccess : og::q16_codes(stream_, p.x, p.tokens, p.cols, codes);
    if (e == cudaSuccess) e = og::q16_product(stream_, p.fmt, static_cast<const uint8_t*>(p.data), p.rows, p.cols, codes, p.tokens, p.out, p.out_stride);
    if (e != cudaSuccess) err_ = std::string(what) + ", inputs in 16 bits: " + cuda_text(e);
    return e == cudaSuccess;
}

bool OldGpuQwen4Runtime::head_product(int rows) {
    const backend_ext::RowProduct p = product(head_plan_.weight, d_head_mixed_, d_logits_, rows);
    return fine(p) ? fine_product(p, "head") : row_products({p}, "head");
}

bool OldGpuQwen4Runtime::row_products(const backend_ext::RowProduct* p, int n, const char* what, cudaStream_t in) {
    return check_result(ext_.row_products(device_, {p, n, backend::Stream::from_native(reinterpret_cast<void*>(in != nullptr ? in : stream_))}), what);
}

/// row_write_ completed: the residual, and with `plan` the normed stack at the head of the scratch.
void OldGpuQwen4Runtime::fill_open(float* R, const HcPlan* plan, int rows) {
    const int64_t D = gm_.hc * gm_.n_embd;
    for (int r = 0; r < rows; ++r) {
        backend_ext::RowHcOpenArgs& a = row_write_[r];
        a.R = R + r * D;
        a.hc = static_cast<int>(gm_.hc);
        a.n_embd = static_cast<int>(gm_.n_embd);
        a.stream = backend::Stream::from_native(reinterpret_cast<void*>(stream_));
        if (plan == nullptr) continue;
        a.norm = static_cast<const float*>(plan->norm.data);
        a.xn = reinterpret_cast<float*>(d_scratch_) + r * D;
        a.eps = plan->eps;
    }
}

/// The residual write that waits, if any.
bool OldGpuQwen4Runtime::row_open(float* R, int rows) {
    if (row_write_[0].inj == nullptr) return true;
    fill_open(R, nullptr, rows);
    const bool ok = check_result(ext_.row_hc_open(device_, row_write_, rows), "row_hc_open");
    std::fill_n(row_write_, rows, backend_ext::RowHcOpenArgs{});
    return ok;
}

bool OldGpuQwen4Runtime::row_hc_read(float* R, const HcPlan& plan, float* mixed, float* inject, int rows) {
    fill_open(R, &plan, rows);
    const float* xn = reinterpret_cast<const float*>(d_scratch_);
    backend_ext::RowHcReadArgs a;
    a.open = row_write_;
    a.tokens = rows;
    a.turns = &hc_turns_;
    a.down = product(plan.down, xn, d_hc_lo_, rows, backend_ext::RowPost::ScaledSilu);
    if (inject != nullptr) a.inject = product(plan.inject, xn, inject, rows);
    a.up = product(plan.up, d_hc_lo_, mixed, rows, backend_ext::RowPost::HcMix);
    a.up.aux = xn;
    a.down.scale = a.up.scale = 1.0f / static_cast<float>(gm_.hc);
    a.down.as_bf16 = a.inject.as_bf16 = a.up.as_bf16 = plan.as_bf16;
    const bool ok = check_result(ext_.row_hc_read(device_, a), "row_hc_read");
    std::fill_n(row_write_, rows, backend_ext::RowHcOpenArgs{});
    return ok && mark(kStageHc);
}

/// run_layer for up to kRowTokens tokens.
bool OldGpuQwen4Runtime::run_row_layer(int li, int rows, bool prompt) {
    if (!uploads_.collect(false, err_)) return false;   // experts that landed since the last layer serve this one
    LayerRuntime& L = layers_[static_cast<size_t>(li)];
    const auto stream = backend::Stream::from_native(reinterpret_cast<void*>(stream_));
    if (has_ple_ && li == gm_.ple_layer) {
        if (!row_open(d_R_, rows)) return false;
        if (window_open_ && !copy_dev_to_dev_async(d_ple_before_, ple_hist_dev_,
                                                   static_cast<size_t>(gm_.hc * gm_.n_embd * ple_history_rows_) * sizeof(float), "PLE history"))
            return false;
        if (!run_beside() || !prompt_rows_.read(err_) ||
            !row_products({row_copy(h_ple_emb_, d_ple_emb_, rows * static_cast<int>(gm_.n_embd), 0, 1)}, "PLE emb"))   // by a launch, as the CPU's outputs
            return false;
        backend_ext::PleArgs pa;
        pa.rows = of_one_chat(rows);
        pa.scratch = backend::Scratch{d_scratch_, scratch_bytes_};
        pa.stream = stream;
        for (int r = 0; r < rows; r += pa.rows) {
            pa.emb = d_ple_emb_ + r * gm_.n_embd;
            pa.R = d_R_ + r * gm_.hc * gm_.n_embd;
            pa.hist_rows = ple_of(r);
            if (!check_result(ext_.ple_block(device_, ple_plan_, pa), "ple_block")) return false;
        }
        if (!mark(kStagePle)) return false;
    }
    if (!row_hc_read(d_R_, L.hc_attn, d_mixed_, d_hc_inject_, rows) || !tap(li, d_mixed_, 0, rows, rows)) return false;
    if (L.is_qsa) {
        if (!run_qsa_layer(L, 0, rows, rows, prompt) || !mark(kStageQsa)) return false;
    } else {
        const GdnPlan& g = L.gdn;
        const int64_t V = gm_.ssm_value_dim, HV = gm_.ssm_v_heads, S = gm_.ssm_state_size;
        const int64_t C = gm_.ssm_conv_channels;
        float* y = reinterpret_cast<float*>(d_scratch_);
        float* z = y + rows * V;
        float* h = z + rows * V;   // then alpha and beta; a window logs them
        float* alpha = h + rows * C;
        float* beta = alpha + rows * HV;
        float *state = gdn_state(L, d_gdn_state_all_), *state_out = nullptr, *raw = nullptr;
        if (window_open_) {
            h = d_gdn_log_ + L.gdn_slot * gdn_log_floats();
            raw = h + kRowTokens * C;
            alpha = raw + kRowTokens * C;
            beta = alpha + kRowTokens * HV;
            state_out = gdn_state(L, d_gdn_state_before_);
        }
        backend_ext::RowProduct in = product(g.qkv, d_mixed_, h, rows, backend_ext::RowPost::GdnConv);
        in.aux = static_cast<const float*>(g.conv.data);
        in.state = state + S * HV * S;
        in.state_out = state_out != nullptr ? state_out + S * HV * S : nullptr;
        in.raw = raw;
        const bool in_too = fine(in);
        if (in_too || !together_.empty()) {   // its sums first, then the convolution alone
            backend_ext::RowProduct sums = in;
            sums.out = raw != nullptr ? raw : h;
            if (!in_too) sums = product(g.qkv, d_mixed_, h, rows);
            if (!(in_too ? fine_product(sums, "gdn inputs") : row_products({sums}, "gdn inputs"))) return false;
            in.data = nullptr, in.x = sums.out, in.x_stride = in.out_stride;
        }
        const backend_ext::RowProduct last = product(g.out, y, d_block_out_, rows), gate = product(g.gate, d_mixed_, z, rows);
        const bool gate_too = fine(gate);
        if (gate_too && !fine_product(gate, "gdn gate", in_too)) return false;
        backend_ext::RowProduct p[kRowTokens + 3];
        int n = 0;
        const int each = of_one_chat(rows);
        in.tokens = each;
        for (int r = 0; r < rows; r += each) {   // a conversation's convolution goes on from its own history
            p[n] = in;
            if (!together_.empty()) p[n].x = in.x + r * in.x_stride, p[n].out = in.out + r * in.out_stride, p[n].state = gdn_state(L, gdn_of(r)) + S * HV * S;
            ++n;
        }
        p[n++] = product(g.alpha, d_mixed_, alpha, rows), p[n++] = product(g.beta, d_mixed_, beta, rows);
        if (!gate_too) p[n++] = gate;
        if (!row_products(p, n, "gdn inputs")) return false;
        for (int r = 0; r < rows; r += each)
            if (!check_result(ext_.row_gdn(device_, g, {h + r * C, z + r * V, alpha + r * HV, beta + r * HV, together_.empty() ? state : gdn_state(L, gdn_of(r)), y + r * V, stream, each, state_out}), "row_gdn"))
                return false;
        if (!(fine(last) ? fine_product(last, "gdn output") : row_products({last}, "gdn output")) || !mark(kStageGdn))
            return false;
    }
    for (int r = 0; r < rows; ++r) {
        row_write_[r].bo = d_block_out_ + r * gm_.n_embd;
        row_write_[r].inj = d_hc_inject_ + r * gm_.hc;
    }
    return row_hc_read(d_R_, L.hc_ffn, d_mixed_, d_hc_inject2_, rows) && run_row_moe(L, rows, prompt);
}

/// An expert's matrices for row_experts.
basalt::oldgpu::ExpertLayer in_rows(const ExpertLayoutRow& ex) {
    basalt::oldgpu::ExpertLayer l;
    l.gate_type = static_cast<int>(ex.gate_fmt), l.up_type = static_cast<int>(ex.up_fmt), l.down_type = static_cast<int>(ex.down_fmt);
    l.up_at = ex.gate_bytes, l.down_at = ex.gu_bytes;
    return l;
}

/// run_moe_layer for up to kRowTokens tokens.  The shared expert's inputs run while the host routes.
bool OldGpuQwen4Runtime::run_row_moe(LayerRuntime& L, int rows, bool prompt) {
    using Clock = std::chrono::steady_clock;
    const auto micros = [](Clock::time_point from) { return std::chrono::duration<double, std::micro>(Clock::now() - from).count(); };
    const int64_t N = gm_.n_embd, F = gm_.n_ff, li = &L - layers_.data(), E = gm_.n_expert;
    const int top_k = static_cast<int>(gm_.n_expert_used), n_slots = rows * top_k;
    const bool own = li == gm_.n_layers;   // the draft layer, whose experts are all on the card
    const bool guess = !own && li + 1 < hi_ && share_.guess_pays(li + 1) && share_.ahead(li, 0, 0.0, 0.0) > 0;
    const auto queued = [&](cudaError_t e, const char* what) {
        if (e != cudaSuccess) err_ = std::string(what) + ": " + cuda_text(e);
        return e == cudaSuccess;
    };
    // the experts' activations, then the shared expert's gate, up and activation
    float* h = reinterpret_cast<float*>(d_scratch_);
    float* gate = h + n_slots * F;
    float* up = gate + rows * L.shared.n_ff;
    float* act = up + rows * L.shared.n_ff;
    float* shared_gate = d_hc_rs_;   // outlives the scratch: the residual write reads it
    backend_ext::RowProduct glu;
    glu.post = backend_ext::RowPost::SwiGlu;
    glu.rows = glu.x_stride = glu.aux_stride = glu.out_stride = L.shared.n_ff;
    glu.tokens = rows;
    glu.x = gate;
    glu.aux = up;
    glu.out = act;
    const backend_ext::RowProduct shared_in[3] = {product(L.shared.gate, d_mixed_, gate, rows), product(L.shared.up, d_mixed_, up, rows),
                                                  product(L.shared.gate_vec, d_mixed_, shared_gate, rows)};
    const backend_ext::RowProduct shared_down = product(L.shared.down, act, d_shared_out_, rows);
    // beside the experts, but not beside a single token's of IQ1 to IQ3
    const ExpertLayoutRow& types = own ? mtp_->experts : expert_layers_[static_cast<size_t>(li)];
    const bool beside = rows > 1 ? side_use_.shared_few : side_use_.shared && !basalt::oldgpu::runs_share_launch(in_rows(types));
    const cudaStream_t shared_queue = beside ? side_[kSharedQueue] : stream_;
    // straight to the host: the scores, the activations for the experts the CPU may run, and what the next layer's router says
    // of this layer's input
    backend_ext::RowProduct to_host[3] = {product(L.router.weight, d_mixed_, h_router_logits_, rows),
                                          row_copy(d_mixed_, h_mixed_, static_cast<int>(N), static_cast<int>(N), rows)};
    if (guess) to_host[2] = product(layers_[static_cast<size_t>(li + 1)].router.weight, d_mixed_, h_router_logits_ + rows * E, rows);
    if (!row_products(to_host, own ? 1 : guess ? 3 : 2, "router") ||
        !queued(cudaEventRecord(routed_ready_, stream_), "router event") ||
        !queued(beside ? side_.after(kSharedQueue, routed_ready_) : cudaSuccess, "shared expert's queue") ||
        !row_products(shared_in, 3, "shared expert inputs", shared_queue) || !row_products(&glu, 1, "shared expert activation", shared_queue) ||
        !row_products(&shared_down, 1, "shared expert", shared_queue) || !run_beside() || !queued(cudaEventSynchronize(routed_ready_), "router"))
        return false;
    if (share_.link() && !own && stage_end_layer_ == li - 1) share_.stages_took(li, micros(stage_end_));
    std::vector<int32_t> ids;
    std::vector<float> weights;
    if (!router_topk_host(h_router_logits_, rows, static_cast<int>(E), top_k, gm_.norm_topk, ids, weights, err_) ||
        !mark(kStageRouter))
        return false;

    for (int r = 0; r < rows; ++r) {
        row_write_[r].inj = d_hc_inject2_ + r * gm_.hc;
        row_write_[r].n_slots = top_k;
        row_write_[r].shared = d_shared_out_ + r * N;
        row_write_[r].shared_gate = shared_gate + r;
        const double heat = heat_.use_weight(r, rows);
        for (int k = 0; k < top_k; ++k) {
            row_write_[r].weights[k] = weights[static_cast<size_t>(r * top_k + k)];
            if (tier_.valid() && !own) heat_.use(li, ids[static_cast<size_t>(r * top_k + k)], heat);
        }
    }
    if (!own && !send_misses(li, ids)) return false;
    for (Launch* l : {&here_, &landing_})
        for (auto& r : l->runs) r.clear();
    std::vector<ExpertFlights::Flight> flown;
    int n_card = 0, n_link = 0, n_cpu = 0;   // slots of the tier's experts and of those sent, and the CPU's experts
    int first_miss = n_slots, last_miss = -1;
    std::vector<int32_t> from_file;
    for (int i = 0; i < n_slots; ++i) {
        const int32_t e = ids[static_cast<size_t>(i)];
        if (e < 0) continue;   // an earlier token's expert
        const bool held = own || on_card(li, e);
        const ExpertFlights::Flight* flight = held ? nullptr : flights_.find(li, e);
        if (!held && flight == nullptr) {
            row_write_[i / top_k].slots[i % top_k] = d_host_slots_ + i * N;
            first_miss = std::min(first_miss, i);
            last_miss = i;
            if (std::find(ids.begin(), ids.begin() + i, e) != ids.begin() + i) continue;
            ++n_cpu;
            if (!in_ram(li, e)) from_file.push_back(e);
            if (tier_.valid()) cpu_misses_.emplace_back(static_cast<int32_t>(li), e);
            continue;
        }
        if (flight != nullptr) flown.push_back(*flight);
        const uint8_t* blob = own                 ? mtp_->d_experts + static_cast<uint64_t>(e) * mtp_->expert_place
                              : flight != nullptr ? flight->blob
                                                  : tier_.device_slot(heat_.slot_of(li, e));
        backend::mx::Item sharing[kRowTokens];   // the tokens that share it
        int n = 0;
        for (int j = i; j < n_slots; ++j) {
            if (ids[static_cast<size_t>(j)] != e) continue;
            ids[static_cast<size_t>(j)] = -1;
            row_write_[j / top_k].slots[j % top_k] = d_card_slots_ + j * N;
            sharing[n++] = {blob, j / top_k, j};
        }
        (flight != nullptr ? n_link : n_card) += n;
        Launch& to = flight != nullptr && !flights_.landed(*flight) ? landing_ : here_;
        for (int k = 0, len = 4; len > 0; len /= 2)
            for (; n - k >= len; k += len) {
                auto& run = to.runs[len == 4 ? 0 : len == 2 ? 1 : 2];
                run.insert(run.end(), sharing + k, sharing + k + len);
            }
    }
    if (!from_file.empty()) fetch(li, from_file);
    if (!own) {
        routed_ += n_slots - n_link;
        routed_card_ += n_card;
        routed_link_ += n_link;
    }
    bool ok = true;
    const std::function<void()> card_part = [&] {   // while the CPU computes, if it does
        ok = launch_experts(li, here_, rows, h);
        double holds = 0.0;
        for (const ExpertFlights::Flight& f : flown) holds = std::max(holds, flights_.rest_us(f));
        for (const ExpertFlights::Flight& f : flown)
            if (ok && landing_.items() > 0) ok = queued(flights_.before(stream_, f), "experts on their way");
        ok = ok && launch_experts(li, landing_, rows, h + here_.items() * F) && (!guess || send_ahead(li, h_router_logits_ + rows * E, rows, n_cpu, holds)) && keep_flights(li, flown);
    };
    if (n_cpu == 0) {
        card_part();
        if (!ok) return false;
    } else {
        backend::CpuExpertArgs ca;
        ca.plan = &L.cpu;
        ca.x = h_mixed_;
        ca.slot_out = h_host_slots_;
        ca.rows = rows;
        ca.ids = ids.data();
        ca.top_k = top_k;
        ca.n_threads = o_.pool_workers > 0 ? o_.pool_workers : 0;
        ca.beside = &card_part;
        ca.stream = backend::Stream::from_native(reinterpret_cast<void*>(stream_));
        const backend::CpuExpertOps& cops = device_.ops().cpu;
        const auto run = (prompt && cops.prompt != nullptr) || cops.decode == nullptr ? cops.prompt : cops.decode;
        if (!fetched()) return false;
        const auto t0 = Clock::now();
        if (!check_result(run(device_, ca), "cpu_expert") || !ok) return false;
        if (share_.link()) share_.cpu_took(li, n_cpu, micros(t0));
        // by a launch: a copy would wait behind the experts on the link
        if (!row_products({row_copy(h_host_slots_ + first_miss * N, d_host_slots_ + first_miss * N, (last_miss - first_miss + 1) * static_cast<int>(N), 0, 1)},
                          "the CPU's expert outputs"))
            return false;
        end_visits();
    }
    if (beside && !queued(side_.join(stream_, kSharedQueue), "shared expert's queue")) return false;
    flights_.forget(li);
    stage_end_ = Clock::now();
    stage_end_layer_ = li;
    return mark(kStageExperts);
}

/// Nothing reads the expert's place in RAM any more, and another expert is to have it.
void OldGpuQwen4Runtime::leave_ram(size_t expert) {
    const int64_t l = static_cast<int64_t>(expert) / gm_.n_expert, e = static_cast<int64_t>(expert) % gm_.n_expert;
    ram_.leave(l, e);
    blobs_[expert] = in_file(l, e);
}

/// The expert's place in RAM from now on, for its bytes to be copied to; nullptr when there is none for it.
uint8_t* OldGpuQwen4Runtime::enter_ram(size_t expert) {
    uint8_t* const to = ram_.enter(static_cast<int64_t>(expert) / gm_.n_expert, static_cast<int64_t>(expert) % gm_.n_expert);
    if (to != nullptr) blobs_[expert] = to;
    return to;
}

/// The `n` least used experts in RAM; one on its way to the card is read there.
std::vector<size_t> OldGpuQwen4Runtime::coldest_in_ram(size_t n) const {
    std::vector<std::pair<double, size_t>> held;
    for (const auto& [l, e] : ranked_) {
        const int32_t slot = heat_.slot_of(l, e);
        if (ram_.find(l, e) != nullptr && (slot == core::ExpertHeat::kNone || uploads_.holds(slot))) held.emplace_back(heat_.heat(l, e), expert_key(l, e));
    }
    n = std::min(n, held.size());
    std::partial_sort(held.begin(), held.begin() + static_cast<std::ptrdiff_t>(n), held.end());
    std::vector<size_t> v;
    for (size_t i = 0; i < n; ++i) v.push_back(held[i].second);
    return v;
}

bool OldGpuQwen4Runtime::own_experts(int64_t li, const ExpertLayoutRow& ex, const backend::mx::Item* items, backend::mx::Item* on_card, const backend::mx::Runs& runs, int rows, float* h,
                                     float* out) {
    const basalt::oldgpu::ExpertLayer l = in_rows(ex);
    if (li < gm_.n_layers && rows <= kCpuRows && layers_[static_cast<size_t>(li)].cpu.int16_inputs)
        return basalt::oldgpu::row_experts_int16(stream_, expert_shape_, l, {}, items, on_card, runs, d_mixed_, rows, h, out, d_expert_codes_, err_);
    return basalt::oldgpu::row_experts(stream_, expert_shape_, l, {}, items, on_card, runs, d_mixed_, h, out, err_,
                                       on_card == nullptr && side_use_.runs ? &side_ : nullptr);
}

bool OldGpuQwen4Runtime::experts_int16(int64_t li) const {
    const ExpertLayoutRow& ex = expert_layers_[static_cast<size_t>(li)];
    return rows_int16_ && ex.scale_bytes == 0 && basalt::oldgpu::experts_int16_take(expert_shape_, in_rows(ex));
}

bool OldGpuQwen4Runtime::launch_experts(int64_t li, const Launch& l, int rows, float* h) {
    constexpr int kMost = basalt::oldgpu::kItemsInLaunch;
    const ExpertLayoutRow& ex = li == gm_.n_layers ? mtp_->experts : expert_layers_[static_cast<size_t>(li)];
    // as many whole runs a launch as travel in its arguments
    size_t at[3] = {};
    do {
        backend::mx::Item items[kMost];
        int n = 0, count[3] = {};
        for (int k = 0; k < 3; ++k) {
            const size_t run = size_t{4} >> k, take = std::min((l.runs[k].size() - at[k]) / run, static_cast<size_t>(kMost - n) / run);
            std::copy_n(l.runs[k].begin() + static_cast<std::ptrdiff_t>(at[k]), take * run, items + n);
            count[k] = static_cast<int>(take), at[k] += take * run, n += static_cast<int>(take * run);
        }
        backend::mx::Runs runs;
        runs.n4 = count[0], runs.n2 = count[1], runs.n1 = count[2];
        if (!own_experts(li, ex, items, nullptr, runs, rows, h, d_card_slots_)) return false;
        h += n * gm_.n_ff;
    } while (at[0] < l.runs[0].size() || at[1] < l.runs[1].size() || at[2] < l.runs[2].size());
    return true;
}

/// `link_rate`: bytes a microsecond, as the tier's fill had it or the start measured it.
bool OldGpuQwen4Runtime::open_flights(double link_rate) {
    std::vector<uint64_t> layer_bytes;
    for (const ExpertLayoutRow& ex : expert_layers_) layer_bytes.push_back(ex.blob_bytes);
    // The next layer's guesses share the buffer of router logits.
    const bool can = ram_held_ && chunk_rows_ >= 2 * kRowTokens;
    share_.open(layer_bytes, can ? link_rate : 0.0);
    if (!share_.link()) return true;
    const cudaError_t e = flights_.open(up_stream_, share_.link_us());
    if (e != cudaSuccess) err_ = std::string("experts beside the CPU's: ") + cuda_text(e);
    return e == cudaSuccess;
}

bool OldGpuQwen4Runtime::send_expert(int64_t layer, int32_t expert) {
    const cudaError_t e = flights_.send(layer, expert, flight_place(flights_.next()), expert_blob(layer, expert),
                                        expert_layers_[static_cast<size_t>(layer)].blob_bytes, expert_tail(layer), uploads_us(layer));
    if (e != cudaSuccess) err_ = std::string("expert to the card: ") + cuda_text(e);
    return e == cudaSuccess;
}

/// Sends those of the layer's misses that the card is to compute, the hottest first: they are the likeliest to stay.  Of the
/// experts sent ahead the CPU gets back those it has done sooner than the link, the last ones first.
bool OldGpuQwen4Runtime::send_misses(int64_t li, const std::vector<int32_t>& ids) {
    if (!share_.link()) return true;
    std::vector<int32_t> experts = ids, misses;
    std::sort(experts.begin(), experts.end());
    experts.erase(std::unique(experts.begin(), experts.end()), experts.end());
    std::vector<std::pair<double, int32_t>> late;
    int held = 0, guessed = 0, m = 0;
    for (const int32_t e : experts) {
        const ExpertFlights::Flight* f = nullptr;
        if (on_card(li, e)) {
            ++held;
        } else if ((f = flights_.find(li, e)) == nullptr) {
            ++m;
            if (in_ram(li, e)) misses.push_back(e);
        }
        else if (++guessed; flights_.landed(*f)) ++held;
        else late.emplace_back(flights_.rest_us(*f), e);
    }
    share_.missed(li, static_cast<int>(experts.size()), m + guessed, flights_.sent_for(li), guessed);
    int n = std::min({share_.to_card(li, m, link_busy_us(li), held), ExpertFlights::kMost - 2 * MissShare::kMostAhead, static_cast<int>(misses.size())});
    if (n == m && share_.again(li, m, link_busy_us(li), held)) --n;
    std::partial_sort(misses.begin(), misses.begin() + n, misses.end(), [&](int32_t a, int32_t b) {
        const double x = heat_.heat(li, a), y = heat_.heat(li, b);
        return x != y ? x > y : a < b;
    });
    for (int i = 0; i < n; ++i)
        if (!send_expert(li, misses[static_cast<size_t>(i)])) return false;
    std::sort(late.begin(), late.end(), std::greater<>());
    int on_cpu = m - n;
    for (const auto& [rest, e] : late)
        if (share_.sooner_on_cpu(li, on_cpu, held, rest)) flights_.drop(li, e), ++on_cpu;
    return true;
}

/// Sends what the next layer is likely to miss: `logits` are its router's over this layer's input, which differs little from
/// its own.
bool OldGpuQwen4Runtime::send_ahead(int64_t li, const float* logits, int rows, int on_cpu, double holds) {
    int n = share_.ahead(li, on_cpu, holds, link_busy_us(li + 1));
    if (n == 0) return true;
    const int E = static_cast<int>(gm_.n_expert), top_k = static_cast<int>(gm_.n_expert_used);
    std::vector<std::pair<float, int32_t>> best(static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) {
        float most = logits[e];
        for (int r = 1; r < rows; ++r) most = std::max(most, logits[r * E + e]);
        best[static_cast<size_t>(e)] = {-most, e};
    }
    std::partial_sort(best.begin(), best.begin() + top_k, best.end());
    for (int k = 0; k < top_k && n > 0; ++k) {
        const int32_t e = best[static_cast<size_t>(k)].second;
        if (on_card(li + 1, e) || !in_ram(li + 1, e)) continue;
        if (!send_expert(li + 1, e)) return false;
        --n;
    }
    return true;
}

/// Moves the hot ones of the experts just launched from where they landed into the tier, behind every launch that reads there.
bool OldGpuQwen4Runtime::keep_flights(int64_t li, const std::vector<ExpertFlights::Flight>& used) {
    if (used.empty()) return true;   // the draft layer has no entry in expert_layers_
    const size_t bytes = expert_layers_[static_cast<size_t>(li)].blob_bytes + expert_tail(li);
    for (const ExpertFlights::Flight& f : used) {
        const int32_t slot = heat_.take(li, f.expert);
        if (slot == core::ExpertHeat::kNone) continue;
        if (!uploads_.holds(slot) && !uploads_.collect(true, err_)) return false;
        if (!copy_dev_to_dev_async(tier_.device_slot(slot), f.blob, bytes, "expert into the tier")) return false;
    }
    return true;
}

/// Starts the hottest of the last chunk's CPU misses on their way into the tier. The chunk's device work has ended.
bool OldGpuQwen4Runtime::admit_misses() {
    const auto hotter = [&](const auto& a, const auto& b) {
        const double x = heat_.heat(a.first, a.second), y = heat_.heat(b.first, b.second);
        return x != y ? x > y : a < b;
    };
    const size_t n = std::min(static_cast<size_t>(uploads_.room()), cpu_misses_.size());
    std::partial_sort(cpu_misses_.begin(), cpu_misses_.begin() + static_cast<std::ptrdiff_t>(n), cpu_misses_.end(), hotter);
    std::vector<std::pair<int32_t, std::pair<int32_t, int32_t>>> starts;
    for (size_t i = 0; i < n; ++i) {
        const auto [l, e] = cpu_misses_[i];
        const int32_t slot = heat_.take(l, e);
        if (slot == core::ExpertHeat::kNone) continue;
        starts.emplace_back(slot, cpu_misses_[i]);
    }
    for (const auto& [slot, x] : starts) {
        const auto [l, e] = x;
        uploads_.start(slot, tier_.device_slot(slot), expert_blob(l, e), {expert_layers_[static_cast<size_t>(l)].blob_bytes, expert_tail(l)}, {}, false, in_ram(l, e));
    }
    cold_.clear();
    cpu_misses_.clear();
    return true;
}

/// The page-locked parts for experts of the file, and the thread that fills them.
bool OldGpuQwen4Runtime::open_file() {
    constexpr uint64_t kPage = platform::DirectFile::alignment();
    file_place_ = (stream_blob_ + kPage - 1) / kPage * kPage;
    h_file_ = alloc_host<uint8_t>(kFileParts * kStreamBlobs * file_place_, "pinned expert read buffer");
    if (h_file_ == nullptr) return false;
    const std::string path = model_file_.part_paths().front();
    file_fd_ = platform::open_fd_utf8(path);
    const auto sent = [this](int part) {
        const core::OnDevice on(dev_index_);
        return cudaEventSynchronize(file_sent_[part]) == cudaSuccess;
    };
    if (!file_.open(path, file_fd_, {h_file_, file_place_, kFileParts, kStreamBlobs, sent}, err_)) return false;
    if (!file_.reads().unbuffered())
        basalt::log::warn("basalt generate", "this file system reads the pack through the page cache only: experts that are not in RAM come slower");
    return true;
}

/// `file_` reads these experts of a layer next, those that only the file has.
void OldGpuQwen4Runtime::announce(int64_t li, const std::vector<int32_t>& experts) {
    if (ram_whole_ || li <= announced_ || li >= hi_ || ends_at_cells(li)) return;
    announced_ = li;
    std::vector<basalt::oldgpu::FileStream::Want> wants;
    for (const int32_t e : experts)
        if (!on_card(li, e) && !in_ram(li, e)) wants.push_back({expert_key(li, e), file_offset(li, e), expert_layers_[static_cast<size_t>(li)].blob_bytes});
    file_.add(wants);
}

void OldGpuQwen4Runtime::announce(int64_t li) {
    std::vector<int32_t> all(static_cast<size_t>(gm_.n_expert));
    std::iota(all.begin(), all.end(), 0);
    announce(li, all);
}

/// One of the least used experts in RAM, none of layer `li`, leaves a place that is large enough for that layer's.
bool OldGpuQwen4Runtime::make_room(int64_t li) {
    if (!tier_.valid()) return false;   // no heat is kept
    const uint64_t bytes = expert_layers_[static_cast<size_t>(li)].blob_bytes;
    for (int tries = 0; tries < 2; ++tries) {
        while (!cold_.empty()) {
            const size_t k = cold_.back();
            cold_.pop_back();
            const int64_t l = static_cast<int64_t>(k) / gm_.n_expert;
            if (l == li || ram_.room_of(l, static_cast<int64_t>(k) % gm_.n_expert) < bytes) continue;
            leave_ram(k);
            return true;
        }
        cold_ = coldest_in_ram(kCold);
        std::reverse(cold_.begin(), cold_.end());
    }
    return false;
}

/// Starts to read these experts of a layer, which only the file has, for the CPU. Those beyond all places it reads where they are.
void OldGpuQwen4Runtime::fetch(int64_t li, const std::vector<int32_t>& experts) {
    std::vector<core::FileReads::Blob> blobs;
    const uint64_t bytes = expert_layers_[static_cast<size_t>(li)].blob_bytes;
    for (const int32_t e : experts) {
        if (cached_) {
            platform::advise_willneed(in_file(li, e), bytes);
            continue;
        }
        const size_t k = expert_key(li, e);
        uint8_t* to = ram_.empty() > 0 || make_room(li) ? enter_ram(k) : nullptr;
        if (to != nullptr) entering_.push_back(k);
        if (to == nullptr && visiting_.size() < static_cast<size_t>(kFileParts * kStreamBlobs)) {
            to = h_file_ + visiting_.size() * file_place_;
            blobs_[k] = to;
            visiting_.push_back(k);
        }
        if (to != nullptr) blobs.push_back({file_offset(li, e), bytes, to});
    }
    if (!blobs.empty()) file_.reads().start(blobs);
}

/// Their bytes are there; false when a read failed, and then nobody has a place without them.
bool OldGpuQwen4Runtime::fetched() {
    if (ram_whole_) return true;
    const bool ok = file_.reads().wait(err_);
    if (!ok) {
        for (const size_t k : entering_) leave_ram(k);
        end_visits();
    }
    entering_.clear();
    return ok;
}

/// The CPU has run the layer.
void OldGpuQwen4Runtime::end_visits() {
    for (const size_t k : visiting_) blobs_[k] = in_file(static_cast<int64_t>(k) / gm_.n_expert, static_cast<int64_t>(k) % gm_.n_expert);
    visiting_.clear();
}

/// Sends a layer's experts to one part of the upload buffer, after the last launch that reads the part.
bool OldGpuQwen4Runtime::upload_part(int64_t li, const std::vector<int32_t>& experts, size_t part) {
    const auto queued = [&](cudaError_t e, const char* what) {
        if (e != cudaSuccess) err_ = std::string(what) + ": " + cuda_text(e);
        return e == cudaSuccess;
    };
    const size_t blob_bytes = expert_layers_[static_cast<size_t>(li)].blob_bytes;
    if (!queued(cudaStreamWaitEvent(up_stream_, use_done_[part], 0), "expert stream wait")) return false;
    std::vector<void*> to;
    std::vector<const void*> from;
    bool sent = true;
    const auto send = [&](int file_part) {
        if (!to.empty() && !core::memcpy_batch_async(to, from, std::vector<size_t>(to.size(), blob_bytes), up_stream_))
            for (size_t k = 0; k < to.size(); ++k)
                sent = sent && queued(cudaMemcpyAsync(to[k], from[k], blob_bytes, cudaMemcpyHostToDevice, up_stream_), "expert upload");
        if (file_part >= 0) sent = sent && queued(cudaEventRecord(file_sent_[file_part], up_stream_), "expert read buffer event");
        to.clear();
        from.clear();
    };
    int file_part = -1;
    for (size_t k = 0; k < experts.size(); ++k) {
        const uint8_t* at = expert_blob(li, experts[k]);
        if (!in_ram(li, experts[k])) {
            const uint8_t* const read = file_.take(expert_key(li, experts[k]), send, err_);
            if (read == nullptr && !err_.empty()) return false;
            if (read == nullptr) {   // it lost its place after the chunk began: the driver copies it from the mapped file
                if (!queued(cudaMemcpyAsync(stream_place(part, k), at, blob_bytes, cudaMemcpyHostToDevice, up_stream_), "expert upload")) return false;
                continue;
            }
            at = read;
            file_part = file_.part();
        }
        to.push_back(stream_place(part, k));
        from.push_back(at);
    }
    send(file_part);
    if (!sent) return false;
    const uint64_t tail = prompt_products_ ? expert_tail(li) : 0;
    for (size_t k = 0; tail > 0 && k < experts.size(); ++k)
        if (!queued(cudaMemsetAsync(stream_place(part, k) + blob_bytes, 0, tail, up_stream_), "expert tail")) return false;
    return queued(cudaEventRecord(up_done_[part], up_stream_), "expert upload event");
}

/// Divides the upload buffer into places of the layer's size, behind the last launch that reads those of another layer.
bool OldGpuQwen4Runtime::open_places(int64_t li) {
    layer_blob_ = expert_place(li);
    layer_parts_ = static_cast<int>(std::min<uint64_t>(kMostParts, static_cast<uint64_t>(stream_parts_) * stream_blob_ / layer_blob_));
    ahead_.clear();
    wanted_.clear();
    wanted_sent_ = 0;
    const cudaError_t e = last_use_ < 0 ? cudaSuccess : cudaStreamWaitEvent(up_stream_, use_done_[std::exchange(last_use_, -1)], 0);
    if (e != cudaSuccess) err_ = std::string("expert places: ") + cuda_text(e);
    return e == cudaSuccess;
}

/// The hottest experts a layer has off the card start up while its other stages run: most of them will be routed to.
bool OldGpuQwen4Runtime::read_ahead(int64_t li, int rows) {
    ahead_layer_ = -1;
    if (!open_places(li)) return false;
    for (int32_t e = 0; e < static_cast<int32_t>(gm_.n_expert); ++e) {
        if (on_card(li, e)) continue;
        if (in_ram(li, e)) wanted_.push_back(e);
        else if (!one_sum(rows)) break;   // one of the file may come later than the stages this is to run beside, and those after it with it
    }
    if (tier_.valid() && one_sum(rows))   // else the experts run in ascending order
        std::stable_sort(wanted_.begin(), wanted_.end(), [&](int32_t a, int32_t b) { return heat_.heat(li, a) > heat_.heat(li, b); });
    const size_t room = static_cast<size_t>(layer_parts_ * kStreamBlobs) + (helps(li) && help_pays_ ? static_cast<size_t>(help_->stage_capacity()) : 0);
    wanted_.resize(std::min(wanted_.size(), room));
    if (!wanted_.empty()) ahead_layer_ = li;
    announce(li);
    announce(li + 1);
    return read_on();
}

/// Sends the next parts of what is read ahead, no more than the links need to go on: the routes may name others.
bool OldGpuQwen4Runtime::read_on() {
    const auto next = [&](int most) {
        const auto from = wanted_.begin() + static_cast<std::ptrdiff_t>(wanted_sent_);
        std::vector<int32_t> part(from, from + std::min<std::ptrdiff_t>(most, wanted_.end() - from));
        wanted_sent_ += part.size();
        return part;
    };
    for (bool sent = true; sent && more_ahead();) {
        sent = false;
        if (static_cast<int>(ahead_.size()) < layer_parts_ && (ahead_.size() < kAheadParts || cudaEventQuery(up_done_[ahead_.size() - kAheadParts]) == cudaSuccess)) {
            std::vector<int32_t> part = next(kStreamBlobs);
            if (!upload_part(ahead_layer_, part, ahead_.size())) return false;
            ahead_.push_back(std::move(part));
            sent = true;
        }
        if (more_ahead() && helps(ahead_layer_) && help_pays_ && static_cast<int>(help_ahead_.size()) < help_->stage_capacity() && help_->preparing() < kAheadParts) {
            std::vector<prefill::PeerShare::Expert> group;
            for (const int32_t e : next(kHelpPart)) {
                group.push_back({.blob = expert_blob(ahead_layer_, e)});
                help_ahead_.push_back(e);
            }
            sent = help_->prepare_group(help_layer(ahead_layer_), group) || sent;
        }
    }
    return true;
}

/// Runs the resident experts and with `stream_misses` the others too.  A short feed's chunk keeps every output,
/// named by its routed slot in h_route_src_; a long one's adds the outputs to d_block_out_, a row's in its experts'
/// ascending order, so the sums do not depend on which are resident.  When d_card_slots_ holds all of a chunk's outputs the
/// residents run first, beside the uploads, then the experts read ahead; else all run in ascending order and add whenever it is full.
bool OldGpuQwen4Runtime::run_card_experts(LayerRuntime& L, const std::vector<std::vector<int32_t>>& by_expert, const int32_t* uses,
                                          const float* weights, int rows, int top_k, bool stream_misses, int& n_items) {
    const int64_t li = &L - layers_.data();
    CardItems c;
    c.uses_due = uses;
    const bool help = helps(li) && (stream_misses || !help_ahead_.empty());   // what was sent ahead is taken back even when every expert is resident
    if (help) choose_help(li, by_expert, rows, c);
    if (!plan_calls(li, by_expert, rows, stream_misses, c)) return false;
    n_items = c.n_items + c.help_items;
    if (n_items + c.host_items == 0) return !help || launch_help(li, by_expert, rows, top_k, c);
    c.prompt = long_ && prompt_covers(li);
    c.fp8 = c.prompt && (L.cpu.gate_up_fmt == QuantFormat::MXFP8 || L.cpu.down_fmt == QuantFormat::MXFP8);
    c.item_of.resize(static_cast<size_t>(rows * top_k));
    fill_items(li, top_k, c);
    if (help && !launch_help(li, by_expert, rows, top_k, c)) return false;
    add_host(li, by_expert, top_k, c);
    if (uses != nullptr) {
        c.sums_due = weights;
    } else if (long_) {
        fill_sums(weights, rows, top_k, c);
        if (!send_sums(rows, c)) return false;
    }
    return send_items(li, rows, c) && launch_calls(L, rows, c);
}

uint64_t OldGpuQwen4Runtime::help_stride(int64_t li) const {
    const ExpertLayoutRow& ex = expert_layers_[static_cast<size_t>(li)];
    const auto block = [](QuantFormat f) { return prefill::mmq::matrix_bytes(static_cast<int>(f), 1, 256); };
    const uint64_t step = std::lcm(std::lcm(block(ex.gate_fmt), block(ex.up_fmt)), block(ex.down_fmt));
    return (ex.blob_bytes + expert_tail(li) + step - 1) / step * step;
}

/// Readies the other card's help with this card's layers.  Without the page-locked memory for it the cards work in turns.
void OldGpuQwen4Runtime::open_help(OldGpuQwen4Runtime& other) {
    prefill::PeerShare::Dims d;
    d.n_embd = gm_.n_embd;
    d.n_ff = gm_.n_ff;
    for (int64_t l = 0; l < gm_.n_layers; ++l) d.group_bytes = std::max<size_t>(d.group_bytes, kHelpPart * help_stride(l));
    d.max_tokens = static_cast<int>(kItemsPerSum / gm_.n_expert_used);
    d.act_bytes = prefill::mmq::q8_bytes(d.max_tokens, gm_.n_embd);
    d.max_rows = kItemsPerSum;
    d.n_expert = static_cast<int>(gm_.n_expert);
    d.launch_experts = kHelpPart;
    d.launch_rows = kHelpRows;
    d.stage_bufs = prefill::PeerShare::kMaxStageBufs;
    d.lent = d.inputs_by_kernel = true;
    helper_ = &other;
    help_ = std::make_unique<prefill::PeerShare>();
    std::string why;
    if (help_->open(dev_index_, other.dev_index_, d, why)) return;
    basalt::log::warn("basalt generate", "CUDA%d cannot help CUDA%d: %s", other.dev_index_, dev_index_, why.c_str());
    help_.reset();
}

/// With both cards' memory laid out: whether they help each other, and a line that says so.
void OldGpuQwen4Runtime::settle_help(OldGpuQwen4Runtime& other) {
    bool formats = false;
    for (int64_t l = 0; l < gm_.n_layers; ++l) formats = formats || help_covers(l);
    const char* why = works_in_turns(half_cores_, formats && prompt_products_ && other.prompt_products_, ram_held_ && other.ram_held_,
                                     link_rate_ > 0.0 && other.link_rate_ > 0.0);
    if (why == nullptr && (help_ == nullptr || other.help_ == nullptr)) why = "the memory they share was refused";
    if (why != nullptr) {
        help_.reset();
        other.help_.reset();
        basalt::log::info("basalt generate", "short prompts: the cards work in turns, %s", why);
    } else {
        basalt::log::info("basalt generate", "short prompts, %d to %lld tokens: each card sends and computes a part of the experts for the other", kReadAheadRows,
                          static_cast<long long>(kItemsPerSum / gm_.n_expert_used));
    }
}

/// A layer as the helper's share of it sees it.
prefill::PeerShare::Layer OldGpuQwen4Runtime::help_layer(int64_t li) const {
    const ExpertLayoutRow& ex = expert_layers_[static_cast<size_t>(li)];
    const size_t bytes = ex.blob_bytes, stride = help_stride(li);
    prefill::PeerShare::Layer l;
    l.gu_type = static_cast<int>(ex.gate_fmt);
    l.up_type = static_cast<int>(ex.up_fmt);
    l.up_at = ex.gate_bytes;
    l.d_type = static_cast<int>(ex.down_fmt);
    l.blob_bytes = bytes;
    l.stride = l.gu_stride = l.d_stride = stride;
    l.down_off = ex.gu_bytes;
    l.stage = [bytes, stride](const std::vector<std::pair<const uint8_t*, bool>>& blobs, uint8_t* to, void* stream) {
        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        std::vector<void*> places;
        std::vector<const void*> from;
        for (size_t i = 0; i < blobs.size(); ++i) places.push_back(to + i * stride), from.push_back(blobs[i].first);
        if (!core::memcpy_batch_async(places, from, std::vector<size_t>(places.size(), bytes), s))
            for (size_t i = 0; i < places.size(); ++i) (void) cudaMemcpyAsync(places[i], from[i], bytes, cudaMemcpyHostToDevice, s);
        for (void* p : places) (void) cudaMemsetAsync(static_cast<uint8_t*>(p) + bytes, 0, stride - bytes, s);
    };
    l.act_quant = [down = l.d_type, n_ff = gm_.n_ff](const float* gu, void* hq, const prefill::PeerShare::Launch& run, void* stream) {
        prefill::mmq::swiglu_clamped_quantize(gu, nullptr, hq, down, run.rows, n_ff, 0.0f, stream, nullptr, true);
    };
    return l;
}

/// Which experts the helper runs, now that the routes are known: c.help, c.there.
void OldGpuQwen4Runtime::choose_help(int64_t li, const std::vector<std::vector<int32_t>>& by_expert, int rows, CardItems& c) {
    const auto rows_of = [&](int32_t e) { return static_cast<int>(by_expert[static_cast<size_t>(e)].size()); };
    std::vector<uint8_t> sent(by_expert.size(), 0);
    int under_way = 0;
    for (size_t p = 0; p < ahead_.size(); ++p) {
        under_way += cudaEventQuery(up_done_[p]) == cudaErrorNotReady;
        for (const int32_t e : ahead_[p]) sent[static_cast<size_t>(e)] = 1;
    }
    c.help = std::exchange(help_ahead_, {});
    c.help_sent = c.help.size();
    std::vector<std::vector<int>> ahead((c.help.size() + kHelpPart - 1) / kHelpPart);
    for (size_t k = 0; k < c.help.size(); ++k) {
        sent[static_cast<size_t>(c.help[k])] = 1;
        if (rows_of(c.help[k]) > 0) ahead[k / kHelpPart].push_back(rows_of(c.help[k]));
    }
    int read = 0;                // experts of the file: they pass through this card's own read buffer
    std::vector<int32_t> rest;   // the experts most rows need first: those are the ones for this card's tier, the last ones for the CPU
    for (int32_t e = 0; e < static_cast<int32_t>(by_expert.size()); ++e)
        if (rows_of(e) > 0 && !on_card(li, e) && sent[static_cast<size_t>(e)] == 0) {
            if (in_ram(li, e)) rest.push_back(e);
            else ++read;
        }
    std::stable_sort(rest.begin(), rest.end(), [&](int32_t a, int32_t b) { return rows_of(a) > rows_of(b); });
    const int on_way = help_->preparing();
    const double bytes = static_cast<double>(expert_layers_[static_cast<size_t>(li)].blob_bytes), row = static_cast<double>(gm_.n_embd) * sizeof(float);
    if (const double us = help_->staged_us(); us > 0.0) help_rate_ = std::min(helper_->link_rate_, bytes / us);
    const HelpLink here{(under_way * kStreamBlobs + read) * bytes / link_rate_, bytes / link_rate_};
    const HelpLink there{on_way * kHelpPart * bytes / help_rate_, bytes / help_rate_};
    const auto divide = [&] {
        std::vector<int> rest_rows;
        for (const int32_t e : rest) rest_rows.push_back(rows_of(e));
        return share_experts(here, there, ahead, on_way, kHelpPart, rest_rows, row / link_rate_ + row / helper_->link_rate_, kHelpFixedUs, kHelpGainUs);
    };
    Help h = divide();
    if ((!c.help.empty() || h.from < rest.size()) && host_covers(li)) {   // else choose_host() shares with this card's link alone
        // the CPU's part by what both links bring together, and the links divide what it leaves
        std::optional<core::ExpertHeat> tier;
        if (host_share_.measured() && tier_.valid()) tier = heat_;
        std::vector<int32_t> bound;   // the tier takes them once they are on the card
        for (const int32_t e : rest) {
            if (tier && tier->take(li, e, {li, gm_.n_expert}) != core::ExpertHeat::kNone) bound.push_back(e);
            c.host.push_back(e);
        }
        const double both_us = 1.0 / (1.0 / here.expert + 1.0 / there.expert), other = both_us / there.expert;
        int64_t routed = 0, routed_rows = 0, off_rows = 0;
        for (const auto& at : by_expert) routed += !at.empty(), routed_rows += std::ssize(at);
        for (const int32_t e : rest) off_rows += rows_of(e);
        const int before = under_way * kStreamBlobs + read + on_way * kHelpPart + static_cast<int>(rest.size() - c.host.size());
        // of the experts off the card this one computes what its link brings
        share_host(by_expert, {expert_layers_[static_cast<size_t>(li)].blob_bytes, both_us, before * both_us, routed - static_cast<int64_t>(other * static_cast<double>(rest.size())),
                               routed_rows - static_cast<int64_t>(other * static_cast<double>(off_rows)), host_rows(), static_cast<int>(rest.size())}, rows, c);
        admit_later(li, bound, c);
        for (const int32_t e : c.host) sent[static_cast<size_t>(e)] = 1;
        std::erase_if(rest, [&](int32_t e) { return sent[static_cast<size_t>(e)] != 0; });
        if (!c.host.empty()) h = divide();
    }
    c.help_kept = std::min(c.help.size(), static_cast<size_t>(h.parts) * kHelpPart);
    c.there.assign(by_expert.size(), 0);
    for (size_t k = 0; k < c.help_kept; ++k) c.there[static_cast<size_t>(c.help[k])] = 1;
    c.help.insert(c.help.end(), rest.begin() + static_cast<std::ptrdiff_t>(h.from), rest.end());
    for (size_t k = h.from; k < rest.size(); ++k) c.there[static_cast<size_t>(rest[k])] = 1;
    for (size_t e = 0; e < by_expert.size(); ++e)
        if (c.there[e] != 0) c.help_items += static_cast<int>(by_expert[e].size());
    if (c.help_sent > 0 || !rest.empty()) help_pays_ = c.help_items > 0;
}

/// Starts the helper on its experts; its items take the places behind the card's own and join its one sum.
bool OldGpuQwen4Runtime::launch_help(int64_t li, const std::vector<std::vector<int32_t>>& by_expert, int rows, int top_k, CardItems& c) {
    if (c.help.empty()) return true;
    std::vector<int32_t> tokens;
    tokens.reserve(static_cast<size_t>(c.help_items));
    std::vector<prefill::PeerShare::Expert> experts;
    if (c.help_items > 0 && c.sums.empty()) c.sums.emplace_back();
    int item = c.n_items;
    for (size_t k = 0; k < c.help.size(); ++k) {
        const int32_t e = c.help[k];
        const std::vector<int32_t>& at = by_expert[static_cast<size_t>(e)];
        const bool runs = c.there[static_cast<size_t>(e)] != 0 && !at.empty();
        prefill::PeerShare::Expert x{.blob = expert_blob(li, e), .tok = tokens.data() + tokens.size(), .n = runs ? static_cast<int>(at.size()) : 0};
        x.group = (k < c.help_sent ? k : k - c.help_sent) % kHelpPart == 0;
        experts.push_back(x);
        if (!runs) continue;
        for (const int32_t slot : at) {
            tokens.push_back(slot / top_k);
            c.item_of[static_cast<size_t>(slot)] = item++;
        }
        c.spans.push_back({e, nullptr, at.data(), static_cast<int>(at.size())});
        c.sums.back().count += static_cast<int>(at.size());
        ++c.sums.back().n_spans;
    }
    return help_->run(help_layer(li), d_mixed_, rows, experts, d_card_slots_ + static_cast<int64_t>(c.n_items) * gm_.n_embd, stream_, err_, nullptr, routed_at_);
}

/// Of a long chunk's experts that are neither on the card nor on their way the CPU computes those with the fewest rows, with
/// the card's integers, while the link brings the others.  One that enters the tier behind its upload goes by the link: a
/// copy of the tier takes the uploads in their order, and without the experts it refuses the others go as they would.
void OldGpuQwen4Runtime::choose_host(int64_t li, const std::vector<std::vector<int32_t>>& by_expert, const std::vector<int32_t>& order, const std::vector<int32_t>& sent,
                                     int rows, CardItems& c) {
    if (!host_covers(li)) return;
    const bool measured = host_share_.measured();
    if (timed_rows_ > 0) (void) card_clock_.read([&](int64_t experts, int64_t items, double us) { host_share_.of(timed_rows_).card_took(experts, items, us); });
    timed_rows_ = measured && clocked_++ % basalt::oldgpu::CardClock::kEvery == 0 ? rows : 0;
    int before = 0;   // experts the link has first
    for (size_t p = 0; p + 1 < c.first_upload; ++p) before += cudaEventQuery(up_done_[p]) == cudaSuccess ? 0 : kStreamBlobs;
    std::optional<core::ExpertHeat> tier;
    if (measured && tier_.valid()) tier = heat_;
    std::vector<int32_t> bound;   // the tier takes them once they are on the card
    for (const int32_t e : order) {
        if (on_card(li, e)) continue;
        const bool takes = tier && tier->take(li, e, {li, gm_.n_expert}) != core::ExpertHeat::kNone;
        if (!sent.empty() && sent[static_cast<size_t>(e)] >= 0) continue;
        if (!in_ram(li, e)) {
            ++before;
            continue;
        }
        c.host.push_back(e);
        if (takes) bound.push_back(e);
    }
    const double link_us = share_.link_us()[static_cast<size_t>(li)];
    share_host(by_expert, {expert_layers_[static_cast<size_t>(li)].blob_bytes, link_us, before * link_us, std::ssize(order), int64_t{rows} * gm_.n_expert_used, host_rows()}, rows, c);
    admit_later(li, bound, c);
}

/// Of the experts the tier would take, `bound`, those the CPU computes go there after the chunk: the layer does not wait
/// for their upload.
void OldGpuQwen4Runtime::admit_later(int64_t li, const std::vector<int32_t>& bound, const CardItems& c) {
    for (const int32_t e : bound)
        if (std::find(c.host.begin(), c.host.end(), e) != c.host.end()) {
            cpu_misses_.emplace_back(static_cast<int32_t>(li), e);
            ++host_tier_;
        }
}

bool OldGpuQwen4Runtime::host_covers(int64_t li) const {
    namespace host = basalt::oldgpu::prompt_host;
    const ExpertLayoutRow& ex = expert_layers_[static_cast<size_t>(li)];
    return long_ && prompt_covers(li) && host_.items() > 0 && share_.link() && rounded_alike(ex) && host::covers(ex.gate_fmt) && host::covers(ex.up_fmt) && host::covers(ex.down_fmt);
}

/// The rows the CPU takes at a time; a share the user set may take several rounds of its buffers.
int64_t OldGpuQwen4Runtime::host_rows() const { return host_share_.measured() ? host_.items() : std::numeric_limits<int64_t>::max(); }

/// Of the experts in c.host the CPU keeps those with the fewest rows, as many as HostShare gives it.
void OldGpuQwen4Runtime::share_host(const std::vector<std::vector<int32_t>>& by_expert, const basalt::oldgpu::HostShare::Layer& l, int rows, CardItems& c) {
    const auto n_rows = [&](int32_t e) { return static_cast<int32_t>(by_expert[static_cast<size_t>(e)].size()); };
    std::stable_sort(c.host.begin(), c.host.end(), [&](int32_t a, int32_t b) { return n_rows(a) > n_rows(b); });
    std::vector<int32_t> counts;
    for (const int32_t e : c.host) counts.push_back(n_rows(e));
    const int n = static_cast<int>(c.host.size());
    basalt::oldgpu::HostShare& share = host_share_.of(rows);
    int to_link = share.to_link(counts.data(), n, l);
    if (to_link == n && share.due(counts.data(), n, l)) to_link -= share.again(counts.data(), n, l);
    while (to_link < n && counts[static_cast<size_t>(to_link)] > host_.items()) ++to_link;
    host_off_ += n;
    host_experts_ += n - to_link;
    ++host_layers_;
    c.host.erase(c.host.begin(), c.host.begin() + to_link);
    for (const int32_t e : c.host) c.host_items += n_rows(e);
}

/// The CPU's items take the places behind the card's own and the helper's and join the one sum.
void OldGpuQwen4Runtime::add_host(int64_t li, const std::vector<std::vector<int32_t>>& by_expert, int top_k, CardItems& c) {
    if (c.host.empty()) return;
    if (c.sums.empty()) c.sums.emplace_back();
    int item = c.n_items + c.help_items;
    for (const int32_t e : c.host) {
        const std::vector<int32_t>& at = by_expert[static_cast<size_t>(e)];
        c.host_experts.push_back({expert_blob(li, e), item, static_cast<int>(at.size())});
        for (const int32_t slot : at) {
            h_item_rows_[item] = slot / top_k;
            c.item_of[static_cast<size_t>(slot)] = item++;
        }
        c.spans.push_back({e, nullptr, at.data(), static_cast<int>(at.size())});
    }
    c.sums.back().count += c.host_items;
    c.sums.back().n_spans += static_cast<int>(c.host.size());
}

/// The card's experts in the order they run, cut into uploads, launches and sums.
bool OldGpuQwen4Runtime::plan_calls(int64_t li, const std::vector<std::vector<int32_t>>& by_expert, int rows, bool stream_misses, CardItems& c) {
    const bool ahead = std::exchange(ahead_layer_, -1) == li && stream_misses;
    if (stream_misses && !ahead && !open_places(li)) return false;
    const size_t parts = static_cast<size_t>(layer_parts_);
    c.first_upload = 1 + (ahead ? ahead_.size() : 0);
    c.uploads.resize(c.first_upload);
    std::vector<int32_t> sent(ahead ? by_expert.size() : 0, -1);
    // parts that have landed share a launch with what runs before them; one still on its way begins another
    std::vector<uint8_t> landed(c.first_upload, 0);
    for (size_t p = 0; p + 1 < c.first_upload; ++p) {
        landed[p + 1] = cudaEventQuery(up_done_[p]) == cudaSuccess;
        for (size_t k = 0; k < ahead_[p].size(); ++k) sent[static_cast<size_t>(ahead_[p][k])] = static_cast<int32_t>(p * kStreamBlobs + k);
    }
    ahead_.clear();
    size_t batch = 0;
    std::vector<int32_t> order;
    for (int32_t e = 0; e < static_cast<int32_t>(by_expert.size()); ++e)
        if (!by_expert[static_cast<size_t>(e)].empty() && (c.there.empty() || c.there[static_cast<size_t>(e)] == 0)) order.push_back(e);
    if (one_sum(rows)) {
        const auto turn = [&](int32_t e) {
            if (on_card(li, e)) return -1;
            return ahead && sent[static_cast<size_t>(e)] >= 0 ? sent[static_cast<size_t>(e)] : std::numeric_limits<int32_t>::max();
        };
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return turn(a) < turn(b); });
        if (stream_misses && c.help.empty() && c.host.empty()) choose_host(li, by_expert, order, sent, rows, c);
    }
    std::vector<uint8_t> on_host(c.host.empty() ? 0 : by_expert.size(), 0);
    for (const int32_t e : c.host) on_host[static_cast<size_t>(e)] = 1;
    const int few = items_per_call(li, 1), many = items_per_call(li, std::numeric_limits<int>::max());
    int to_sum = kItemsPerLongSum;   // a call ends where a sum is full
    for (const int32_t e : order) {
        const std::vector<int32_t>& at = by_expert[static_cast<size_t>(e)];
        const uint8_t* blob = nullptr;
        if (!on_host.empty() && on_host[static_cast<size_t>(e)] != 0) continue;
        if (on_card(li, e)) {
            blob = tier_.device_slot(heat_.slot_of(li, e));
        } else if (stream_misses) {
            int32_t place = 0;
            if (ahead && sent[static_cast<size_t>(e)] >= 0) {
                batch = static_cast<size_t>(1 + sent[static_cast<size_t>(e)] / kStreamBlobs);
                place = sent[static_cast<size_t>(e)] % kStreamBlobs;
            } else {
                if (c.uploads.size() == c.first_upload || c.uploads.back().experts.size() == kStreamBlobs) c.uploads.emplace_back();
                batch = c.uploads.size() - 1;
                place = static_cast<int32_t>(c.uploads.back().experts.size());
            }
            c.uploads[batch].experts.push_back(e);
            c.uploads[batch].places.push_back(place);
            blob = stream_place((batch - 1) % parts, static_cast<size_t>(place));
        } else {
            continue;
        }
        for (size_t i = 0; i < at.size();) {
            const auto room = [&](const CardItems::Call& call) { return (call.n_spans < prefill::mmq::kPairExperts ? few : many) - call.count; };
            const bool apart = c.calls.empty() || (c.calls.back().batch != batch && (batch >= c.first_upload || !landed[batch]));
            if (apart || room(c.calls.back()) <= 0 || to_sum == 0) {
                if (to_sum == 0) to_sum = kItemsPerLongSum;
                c.calls.emplace_back();
                c.calls.back().first_batch = batch;
                c.calls.back().from = c.n_items;
                c.calls.back().span = static_cast<int>(c.spans.size());
            }
            CardItems::Call& call = c.calls.back();
            const int take = std::min({static_cast<int>(at.size() - i), room(call), to_sum});
            to_sum -= take;
            call.batch = batch;
            c.spans.push_back({e, blob, at.data() + i, take});
            ++call.n_spans;
            call.count += take;
            call.max_rows = std::max(call.max_rows, take);
            c.n_items += take;
            i += static_cast<size_t>(take);
        }
    }
    if (stream_misses && c.n_items > 0) {
        std::sort(order.begin(), order.end());
        announce(li, order);
    }
    for (size_t ci = 0; long_ && ci < c.calls.size(); ++ci) {
        const CardItems::Call& call = c.calls[ci];
        if (c.sums.empty() || c.sums.back().count + call.count > kItemsPerLongSum) {
            c.sums.emplace_back();
            c.sums.back().from = call.from;
            c.sums.back().span = call.span;
        }
        c.sums.back().last_call = ci;
        c.sums.back().count += call.count;
        c.sums.back().n_spans += call.n_spans;
    }
    return true;
}

/// The launches' tables: each item's row and matrices.
void OldGpuQwen4Runtime::fill_items(int64_t li, int top_k, CardItems& c) {
    for (CardItems::Call& call : c.calls) {
        const CardItems::Span *first = c.spans.data() + call.span, *last = first + call.n_spans;
        int item = call.from;
        if (c.prompt) {
            call.bounds = c.n_bounds;
            h_bounds_[c.n_bounds++] = 0;
            for (const CardItems::Span* s = first; s < last; ++s) {
                const size_t k = static_cast<size_t>(s - c.spans.data());
                h_matrices_[k] = s->blob;
                h_matrices_[max_spans_ + k] = s->blob + expert_layers_[static_cast<size_t>(li)].gu_bytes;
                if (mixed_) h_matrices_[2 * max_spans_ + k] = s->blob + expert_layers_[static_cast<size_t>(li)].gate_bytes;
                for (int i = 0; i < s->count; ++i) {
                    h_item_rows_[item] = s->slots[i] / top_k;
                    c.item_of[static_cast<size_t>(s->slots[i])] = item++;
                }
                h_bounds_[c.n_bounds++] = item - call.from;
            }
            if (c.fp8) {
                call.part = c.n_parts;
                call.parts = backend::mx::order_parts(h_matrices_ + call.span, h_bounds_ + call.bounds, call.n_spans, h_parts_ + c.n_parts);
                backend::mx::order_parts(h_matrices_ + max_spans_ + call.span, h_bounds_ + call.bounds, call.n_spans, h_parts_ + max_parts_ + c.n_parts);
                c.n_parts += call.parts[0] + call.parts[1] + call.parts[2];
            }
        } else {
            for (int len = 4; len > 0; len /= 2)   // the experts' runs of 4 and 2 rows, then the rest
                for (const CardItems::Span* s = first; s < last; ++s) {
                    const int done = len == 4 ? 0 : s->count & ~(2 * len - 1);
                    const int end = s->count & ~(len - 1);
                    for (int i = done; i < end; ++i) {
                        h_items_[item] = {s->blob, s->slots[i] / top_k, item - call.from};
                        c.item_of[static_cast<size_t>(s->slots[i])] = item++;
                    }
                    (len == 4 ? call.runs.n4 : len == 2 ? call.runs.n2 : call.runs.n1) += (end - done) / len;
                }
        }
    }
}

/// The tables of the sums: each one's items by row, a row's experts ascending.
void OldGpuQwen4Runtime::fill_sums(const float* weights, int rows, int top_k, CardItems& c) {
    std::vector<int32_t> row_end(static_cast<size_t>(rows));
    for (size_t k = 0; k < c.sums.size(); ++k) {
        CardItems::Sum& m = c.sums[k];
        std::vector<CardItems::Span> all(c.spans.begin() + m.span, c.spans.begin() + m.span + m.n_spans);
        std::stable_sort(all.begin(), all.end(), [](const CardItems::Span& a, const CardItems::Span& b) { return a.expert < b.expert; });
        std::fill(row_end.begin(), row_end.end(), 0);
        for (const CardItems::Span& s : all)
            for (int i = 0; i < s.count; ++i) ++row_end[static_cast<size_t>(s.slots[i] / top_k)];
        m.rows = c.n_sums;
        int at = m.from;
        for (int r = 0; r < rows; ++r) {
            const int n = row_end[static_cast<size_t>(r)];
            if (n == 0 && k > 0 && !(sum_to_next_ && k + 1 == c.sums.size())) continue;   // the first sum has every row: it applies the shared expert's gate
            h_sum_rows_[c.n_sums] = r;
            h_sum_bounds_[c.n_sums++ + static_cast<int>(k)] = at;   // a sum has one bound more than rows
            row_end[static_cast<size_t>(r)] = at;
            at += n;
        }
        h_sum_bounds_[c.n_sums + static_cast<int>(k)] = at;
        m.n_rows = c.n_sums - m.rows;
        for (const CardItems::Span& s : all)
            for (int i = 0; i < s.count; ++i) {
                const size_t slot = static_cast<size_t>(s.slots[i]);
                const int to = row_end[slot / static_cast<size_t>(top_k)]++;
                h_route_src_[to] = c.item_of[slot] - m.from;
                h_route_w_[to] = weights[slot];
            }
    }
}

bool OldGpuQwen4Runtime::send_sums(int rows, const CardItems& c) {
    const size_t items = static_cast<size_t>(c.n_items + c.help_items + c.host_items);
    return send_table(d_route_src_, h_route_src_, items * sizeof(int32_t), rows, "expert outputs by row") &&
           send_table(d_route_w_, h_route_w_, items * sizeof(float), rows, "routing weights by row") &&
           send_table(d_sum_rows_, h_sum_rows_, static_cast<size_t>(c.n_sums) * sizeof(int32_t), rows, "rows with expert outputs") &&
           send_table(d_sum_bounds_, h_sum_bounds_, (static_cast<size_t>(c.n_sums) + c.sums.size()) * sizeof(int32_t), rows, "outputs of each row");
}

/// The launches' tables on their way to the card; a short feed's rows name their items in the routing's order.
bool OldGpuQwen4Runtime::send_items(int64_t li, int rows, const CardItems& c) {
    if (!long_)
        for (const CardItems::Span& s : c.spans)
            for (int i = 0; i < s.count; ++i) h_route_src_[s.slots[i]] = c.item_of[static_cast<size_t>(s.slots[i])];
    if (c.prompt && c.n_items > 0) {
        const size_t bytes = static_cast<size_t>(c.calls.back().span + c.calls.back().n_spans) * sizeof(void*);
        if (!send_table(d_item_rows_, h_item_rows_, static_cast<size_t>(c.n_items) * sizeof(int32_t), rows, "expert item rows") ||
            !send_table(d_bounds_, h_bounds_, static_cast<size_t>(c.n_bounds) * sizeof(int32_t), rows, "expert bounds") ||
            !send_table(d_matrices_, h_matrices_, bytes, rows, "expert gate/up") ||
            !send_table(d_matrices_ + max_spans_, h_matrices_ + max_spans_, bytes, rows, "expert down") ||
            (expert_layers_[static_cast<size_t>(li)].mixed() && !send_table(d_matrices_ + 2 * max_spans_, h_matrices_ + 2 * max_spans_, bytes, rows, "expert up")))
            return false;
        const size_t cut = static_cast<size_t>(c.n_parts) * sizeof(backend::mx::Part);
        if (c.fp8 && (!send_table(d_parts_, h_parts_, cut, rows, "expert gate/up parts") || !send_table(d_parts_ + max_parts_, h_parts_ + max_parts_, cut, rows, "expert down parts")))
            return false;
    }
    return true;
}

/// The chunk's uses of a layer's experts, a row at a time as heat adds up.
void OldGpuQwen4Runtime::count_uses(int64_t li, const int32_t* ids, int rows) {
    const int top_k = static_cast<int>(gm_.n_expert_used);
    for (int r = 0; tier_.valid() && r < rows; ++r) {
        const double w = heat_.use_weight(r, rows) * (long_ ? kPromptHeat : 1.0);
        for (int k = 0; k < top_k; ++k) heat_.use(li, ids[r * top_k + k], w);
    }
}

/// Uploads what is not on the card and runs the launches; each sum follows its last one.
bool OldGpuQwen4Runtime::launch_calls(LayerRuntime& L, int rows, CardItems& c) {
    const int64_t li = &L - layers_.data();
    const bool add = long_;
    const size_t parts = static_cast<size_t>(layer_parts_);
    const backend_ext::RoutedExpertsPlan rp = experts_plan(expert_layers_[static_cast<size_t>(li)]);
    const auto queued = [&](cudaError_t e, const char* what) {
        if (e != cudaSuccess) err_ = std::string(what) + ": " + cuda_text(e);
        return e == cudaSuccess;
    };
    const size_t blob_bytes = expert_layers_[static_cast<size_t>(li)].blob_bytes;
    const backend::Scratch scratch{d_scratch_, scratch_bytes_};
    const auto stream = backend::Stream::from_native(reinterpret_cast<void*>(stream_));
    size_t sum = 0;
    const bool timed = timed_rows_ > 0 && c.prompt && c.help.empty();
    int64_t timed_items = 0, timed_experts = 0;
    // the uploads and the card's launches are under way when a sum is added up: the CPU's experts beside them
    const auto host_joins = [&] {
        HostExperts::Took took;
        if (!check_result(host_.run(rp, expert_layers_[static_cast<size_t>(li)].gu_bytes, d_mixed_, h_item_rows_, d_item_rows_, c.host_experts, d_card_slots_,
                                    o_.pool_workers, took),
                          "experts on the CPU"))
            return false;
        host_share_.of(rows).took(static_cast<int>(c.host.size()), c.host_items, c.host_experts.front().count, blob_bytes, took.cpu_us, took.card_us);
        host_took_.cpu_us += took.cpu_us;
        host_took_.card_us += took.card_us;
        return queued(cudaStreamWaitEvent(stream_, host_.done(), 0), "experts on the CPU");
    };
    const auto uses_counted = [&] {
        if (const int32_t* const ids = std::exchange(c.uses_due, nullptr); ids != nullptr) count_uses(li, ids, rows);
    };
    const auto add_up = [&] {
        if (const float* const weights = std::exchange(c.sums_due, nullptr); weights != nullptr) {
            fill_sums(weights, rows, static_cast<int>(gm_.n_expert_used), c);
            if (!send_sums(rows, c)) return false;
        }
        if (c.host_items > 0 && !host_joins()) return false;
        if (c.help_items > 0 && !help_->join(stream_, err_)) return false;
        backend_ext::RoutedAddArgs aa;
        aa.v = d_card_slots_;
        aa.rows = d_sum_rows_ + c.sums[sum].rows;
        aa.bounds = d_sum_bounds_ + c.sums[sum].rows + static_cast<int64_t>(sum);
        aa.items = d_route_src_;
        aa.weights = d_route_w_;
        aa.acc = d_block_out_;
        if (sum == 0) aa.gate = d_shared_gate_;
        aa.n_rows = c.sums[sum].n_rows;
        aa.n_embd = static_cast<int>(gm_.n_embd);
        aa.stream = stream;
        if (++sum == c.sums.size() && sum_to_next_) return pending_sum_ = aa, pending_items_ = c.sums.back().count, true;
        return check_result(ext_.routed_add(device_, aa), "routed_add");
    };
    if (c.host_items > 0 && !check_result(host_.start(rp, d_mixed_, h_item_rows_, d_item_rows_, c.host_experts), "experts on the CPU")) return false;
    for (size_t ci = 0; ci < c.calls.size(); ++ci) {
        const CardItems::Call& call = c.calls[ci];
        const size_t behind = ci + 1 < c.calls.size() ? c.calls[ci + 1].first_batch : c.uploads.size();   // the next call's first upload
        for (size_t b = std::max<size_t>(call.first_batch, 1); b <= call.batch; ++b) {
            const CardItems::Upload& t = c.uploads[b];
            const size_t part = (b - 1) % parts;
            if (t.experts.empty() || (ci > 0 && c.calls[ci - 1].batch == b)) continue;
            if (b >= c.first_upload && !upload_part(li, t.experts, part)) return false;
            if (!queued(cudaStreamWaitEvent(stream_, up_done_[part], 0), "expert upload wait")) return false;
        }
        if (timed && !card_clock_.open() && !queued(card_clock_.begin(stream_), "the experts' time")) return false;
        timed_items += call.count, timed_experts += call.n_spans;
        float* const out = d_card_slots_ + static_cast<int64_t>(call.from - (add ? c.sums[sum].from : 0)) * gm_.n_embd;
        if (c.prompt) {
            backend_ext::PromptExpertsArgs pa;
            pa.x = d_mixed_;
            if (rounds_once(li)) pa.rounded = d_rounded_, pa.x_rows = rows;
            pa.rows = d_item_rows_ + call.from;
            pa.bounds = d_bounds_ + call.bounds;
            pa.gate_up = d_matrices_ + call.span;
            pa.down = d_matrices_ + max_spans_ + call.span;
            if (rp.mixed()) pa.up = d_matrices_ + 2 * max_spans_ + call.span;
            pa.out = out;
            pa.n_experts = call.n_spans;
            pa.n_items = call.count;
            pa.max_rows = call.max_rows;
            if (c.fp8) {
                pa.gate_up_parts = d_parts_ + call.part, pa.down_parts = d_parts_ + max_parts_ + call.part;
                std::copy(call.parts.begin(), call.parts.end(), pa.parts);
            }
            pa.scratch = scratch;
            pa.stream = stream;
            if (!check_result(ext_.prompt_experts(device_, rp, pa), "prompt_experts")) return false;
        } else {
            if (!own_experts(li, expert_layers_[static_cast<size_t>(li)], h_items_ + call.from, d_items_ + call.from, call.runs, rows, reinterpret_cast<float*>(d_scratch_), out)) return false;
        }
        const bool summed = add && ci == c.sums[sum].last_call;
        if (timed && (summed || behind != call.batch) &&
            !queued(card_clock_.end(stream_, std::exchange(timed_experts, 0), std::exchange(timed_items, 0)), "the experts' time"))
            return false;
        if (summed && !add_up()) return false;
        const size_t done = behind == call.batch ? call.batch : call.batch + 1;   // the uploads before this one were read for the last time
        if (std::max<size_t>(call.first_batch, 1) >= done) continue;
        uses_counted();
        // An uploaded expert hot enough for the tier moves there from the buffer, its zeros too: the place may be larger. A long
        // chunk's go behind the launches so far, which may read the place given up, and the later ones run beside them: none reads
        // the new expert there before the chunk ends, where the runtime's queue waits for them (run_stage). The part is free after
        // its copies, and every part's event is in that one queue, so the last part's stands for all.
        const cudaStream_t moves = add ? side_[kPlaceQueue] : stream_;
        if (add && !queued(side_.fork(stream_, kPlaceQueue + 1), "expert admission")) return false;
        for (size_t b = std::max<size_t>(call.first_batch, 1); b < done; ++b) {
            const CardItems::Upload& t = c.uploads[b];
            const size_t part = (b - 1) % parts;
            if (t.experts.empty()) continue;
            for (size_t k = 0; tier_.valid() && k < t.experts.size(); ++k) {
                const int32_t slot = heat_.take(li, t.experts[k], {li, one_sum(rows) ? gm_.n_expert : t.experts.back()});
                if (slot == core::ExpertHeat::kNone) continue;
                if (!copy_dev_to_dev_async(tier_.device_slot(slot), stream_place(part, static_cast<size_t>(t.places[k])),
                                           blob_bytes + expert_tail(li), "expert admission", moves))
                    return false;
            }
            if (!queued(cudaEventRecord(use_done_[part], moves), "expert use event")) return false;
            last_use_ = static_cast<int>(part);
        }
    }
    uses_counted();
    return !add || sum == c.sums.size() || add_up();   // every expert of the layer may have been the helper's
}

/// The rows the card left to the host are routed from their logits, which came with the routes: about one row in 2,000 of real text.
bool OldGpuQwen4Runtime::route_left(int rows, std::vector<int32_t>& ids, std::vector<float>& weights) {
    const int n_expert = static_cast<int>(gm_.n_expert), top_k = static_cast<int>(gm_.n_expert_used);
    const int32_t* const spill = reinterpret_cast<const int32_t*>(h_router_logits_ + static_cast<int64_t>(rows) * n_expert + static_cast<int64_t>(rows) * 2 * top_k);
    const int left = spill[0], held = static_cast<int>(spill_rows(rows));
    routes_ += rows, routes_left_ += left;
    if (left == 0) return true;
    std::vector<int32_t> id(static_cast<size_t>(top_k));
    std::vector<float> w(static_cast<size_t>(top_k));
    const auto route = [&](int r, const float* logits) {
        if (r < 0 || r >= rows || ids[static_cast<size_t>(r) * top_k] != backend_ext::kRouteOnHost) {
            err_ = "internal: the card's routes name a row it did not leave to the host";
            return false;
        }
        if (!router_topk_rows(logits, 0, 1, n_expert, top_k, gm_.norm_topk, id, w, err_)) {
            err_ += " (row " + std::to_string(r) + " of the chunk)";
            return false;
        }
        std::copy(id.begin(), id.end(), ids.begin() + static_cast<std::ptrdiff_t>(r) * top_k);
        std::copy(w.begin(), w.end(), weights.begin() + static_cast<std::ptrdiff_t>(r) * top_k);
        return true;
    };
    if (left <= held) {
        const float* const logits = reinterpret_cast<const float*>(spill + 1 + held);
        for (int s = 0; s < left; ++s)
            if (!route(spill[1 + s], logits + static_cast<int64_t>(s) * n_expert)) return false;
        for (int r = 0; r < rows; ++r)
            if (ids[static_cast<size_t>(r) * top_k] == backend_ext::kRouteOnHost) {
                err_ = "internal: a row the card left to the host came without its logits";
                return false;
            }
        return true;
    }
    // more than came with the routes: all logits in one copy
    if (!copy_d2h_sync(h_router_logits_, d_router_logits_, static_cast<size_t>(rows) * static_cast<size_t>(n_expert) * sizeof(float), "router logits D2H")) return false;
    for (int r = 0; r < rows; ++r)
        if (ids[static_cast<size_t>(r) * top_k] == backend_ext::kRouteOnHost && !route(r, h_router_logits_ + static_cast<int64_t>(r) * n_expert)) return false;
    return true;
}

bool OldGpuQwen4Runtime::run_moe_layer(LayerRuntime& L, int rows, bool prompt) {
    const auto stream = backend::Stream::from_native(reinterpret_cast<void*>(stream_));
    const backend::Scratch scratch{d_scratch_, scratch_bytes_};
    const int64_t N = gm_.n_embd;
    const int64_t n_expert = gm_.n_expert;
    const int top_k = static_cast<int>(gm_.n_expert_used);

    // router logits on GPU; mixed rows and logits read back for host routing + CPU experts
    for (int64_t r0 = 0; r0 < rows; r0 += piece_now_) {
        backend_ext::LinearArgs la;
        la.x = d_mixed_ + r0 * N;
        la.out = d_router_logits_ + r0 * n_expert;
        la.rows = static_cast<int>(std::min(piece_now_, rows - r0));
        la.scratch = scratch;
        la.stream = stream;
        if (!check_result(ext_.linear(device_, L.router, la), "router linear")) return false;
    }
    const bool cpu_rows = !long_;
    // a long chunk's rows are routed on the card, and the host takes the routes; else it takes the logits
    const size_t n_slots = static_cast<size_t>(rows) * static_cast<size_t>(top_k);
    float* const d_routes = d_router_logits_ + rows * n_expert;
    bool card_routes = long_ && card_routes_;
    if (card_routes) {
        backend_ext::RouteRowsArgs ra;
        ra.logits = d_router_logits_;
        ra.ids = reinterpret_cast<int32_t*>(d_routes);
        ra.weights = d_routes + n_slots;
        ra.rows = rows;
        ra.n_expert = static_cast<int>(n_expert);
        ra.top_k = top_k;
        ra.renorm = gm_.norm_topk;
        ra.spill.count = reinterpret_cast<int32_t*>(d_routes + 2 * n_slots);
        ra.spill.row = ra.spill.count + 1;
        ra.spill.rows = static_cast<int>(spill_rows(rows));
        ra.spill.logits = d_routes + 2 * n_slots + 1 + ra.spill.rows;
        ra.stream = stream;
        if (const cudaError_t e = cudaMemsetAsync(ra.spill.count, 0, sizeof(int32_t), stream_); e != cudaSuccess) {
            err_ = std::string("routes: ") + cuda_text(e);
            return false;
        }
        const backend::Result routed = ext_.route_rows(device_, ra);
        card_routes = card_routes_ = routed.status != backend::Status::NotImplemented;
        if (card_routes && !check_result(routed, "route_rows")) return false;
    }
    if ((cpu_rows && !copy_d2h_async(h_mixed_, d_mixed_, static_cast<size_t>(rows) * static_cast<size_t>(N) * sizeof(float),
                                     "mixed D2H")) ||
        !(card_routes ? copy_d2h_async(h_router_logits_ + rows * n_expert, d_routes, static_cast<size_t>(routes_floats(rows)) * sizeof(float), "routes D2H")
                      : copy_d2h_async(h_router_logits_, d_router_logits_, static_cast<size_t>(rows) * static_cast<size_t>(n_expert) * sizeof(float),
                                       "router logits D2H")))
        return false;
    cudaError_t e = cudaEventRecord(routed_at_, stream_);
    if (!mark(kStageRouter)) return false;
    // the card has the shared expert to run while the host routes; a long chunk's sums start from it
    float* const shared = cpu_rows ? d_shared_out_ : d_block_out_;
    for (int64_t r0 = 0; r0 < rows; r0 += piece_now_) {
        backend_ext::SharedExpertGatedArgs sa;
        sa.x = d_mixed_ + r0 * N;
        sa.out = shared + r0 * N;
        if (!cpu_rows) sa.gate = d_shared_gate_ + r0;
        sa.rows = static_cast<int>(std::min(piece_now_, rows - r0));
        sa.scratch = scratch;
        sa.stream = stream;
        if (!check_result(ext_.shared_expert_gated(device_, L.shared, sa), "shared_expert_gated")) return false;
    }
    // each of a long chunk's rows goes to several experts: rounded once, here, where the card would wait for the routes
    if (const int64_t li = &L - layers_.data(); rounds_once(li))
        prefill::mmq::quantize(d_mixed_, nullptr, d_rounded_, static_cast<int>(expert_layers_[static_cast<size_t>(li)].gate_fmt), N, N, rows, stream_);
    if (!mark(kStageShared)) return false;
    while (e == cudaSuccess && more_ahead() && cudaEventQuery(routed_at_) == cudaErrorNotReady) {
        if (!read_on()) return false;
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    if (e == cudaSuccess) e = cudaEventSynchronize(routed_at_);
    if (e != cudaSuccess) {
        err_ = std::string("router logits: ") + cuda_text(e);
        return false;
    }

    std::vector<int32_t> ids;
    std::vector<float> weights;
    if (card_routes) {
        const float* const routes = h_router_logits_ + rows * n_expert;
        const int32_t* const routed = reinterpret_cast<const int32_t*>(routes);
        ids.assign(routed, routed + n_slots);
        weights.assign(routes + n_slots, routes + 2 * n_slots);
        if (!route_left(rows, ids, weights)) return false;
    } else if (!router_topk_host(h_router_logits_, rows, static_cast<int>(n_expert), top_k, gm_.norm_topk, ids, weights, err_)) {
        return false;
    }

    // The card runs the experts it holds and, when enough rows share the others, those too; the CPU runs the rest at
    // the same time.
    const int64_t li = &L - layers_.data();
    std::vector<std::vector<int32_t>> by_expert(static_cast<size_t>(n_expert));
    for (size_t i = 0; i < n_slots; ++i) by_expert[static_cast<size_t>(ids[i])].push_back(static_cast<int32_t>(i));
    size_t miss_slots = 0, misses = 0;
    std::vector<int32_t> from_file;
    for (int32_t x = 0; x < static_cast<int32_t>(n_expert); ++x) {
        const size_t n = by_expert[static_cast<size_t>(x)].size();
        if (n == 0 || on_card(li, x)) continue;
        miss_slots += n;
        ++misses;
        if (!in_ram(li, x)) from_file.push_back(x);
        if (tier_.valid()) cpu_misses_.emplace_back(static_cast<int32_t>(li), x);
    }
    const bool stream_misses = misses > 0 && (!cpu_rows || miss_slots >= kStreamRows * misses);
    if (stream_misses && tier_.valid()) cpu_misses_.resize(cpu_misses_.size() - misses);
    if (!stream_misses && !from_file.empty()) fetch(li, from_file);
    if (stream_misses && !ram_whole_) {   // the drive reads no more that no row needs
        std::vector<size_t> needed;
        for (const int32_t x : from_file) needed.push_back(expert_key(li, x));
        file_.only(expert_key(li, 0), expert_key(li + 1, 0), needed);
    }
    // where a helper or the CPU computes some of a long chunk's experts, the tier's next residents have a say in whose they are
    const bool later = !cpu_rows && !helps(li) && !(one_sum(rows) && host_covers(li));
    if (!later) count_uses(li, ids.data(), rows);
    // streamed experts enter the tier by copies on the card, so the places on their way are settled first
    if (stream_misses && !uploads_.collect(true, err_)) return false;
    int n_items = 0;
    if (cpu_rows) {
        std::copy(weights.begin(), weights.end(), h_route_w_);
        std::fill_n(h_route_src_, n_slots, -1);
    }
    if (!run_card_experts(L, by_expert, later ? ids.data() : nullptr, weights.data(), rows, top_k, stream_misses, n_items)) return false;
    routed_ += static_cast<int64_t>(n_slots);
    routed_card_ += n_items;
    if (!cpu_rows) return mark(kStageExperts);
    for (size_t i = 0; i < n_slots; ++i)
        if (h_route_src_[i] >= 0) ids[i] = -1;
    if (!send_table(d_route_w_, h_route_w_, n_slots * sizeof(float), rows, "routing weights") ||
        !send_table(d_route_src_, h_route_src_, n_slots * sizeof(int32_t), rows, "routing sources"))
        return false;
    if (static_cast<size_t>(n_items) < n_slots) {
        backend::CpuExpertArgs ca;
        ca.plan = &L.cpu;
        ca.x = h_mixed_;
        ca.slot_out = h_host_slots_;
        ca.rows = rows;
        ca.ids = ids.data();
        ca.top_k = top_k;
        ca.n_threads = o_.pool_workers > 0 ? o_.pool_workers : 0;
        ca.stream = stream;
        const backend::CpuExpertOps& cops = device_.ops().cpu;
        const auto run = (prompt && cops.prompt != nullptr) || cops.decode == nullptr ? cops.prompt : cops.decode;
        if (!fetched() || !check_result(run(device_, ca), "cpu_expert")) return false;
        end_visits();
        if (!copy_h2d_async(d_host_slots_, h_host_slots_, n_slots * static_cast<size_t>(N) * sizeof(float), "expert outputs H2D"))
            return false;
    }
    {
        backend_ext::RoutedSumArgs sa;
        sa.card = d_card_slots_;
        sa.host = d_host_slots_;
        sa.weights = d_route_w_;
        sa.src = d_route_src_;
        sa.out = d_block_out_;
        sa.rows = rows;
        sa.top_k = top_k;
        sa.n_embd = static_cast<int>(N);
        sa.stream = stream;
        if (!check_result(ext_.routed_sum(device_, sa), "routed_sum")) return false;
    }
    // Upstream adds the shared expert plain to the routed sum.
    {
        backend_ext::AddRowsArgs aa;
        aa.src = d_shared_out_;
        aa.acc = d_block_out_;
        aa.count = static_cast<int64_t>(rows) * N;
        aa.stream = stream;
        if (!check_result(ext_.add_rows(device_, aa), "moe add_rows")) return false;
    }
    if (!mark(kStageExperts)) return false;
    return true;
}

/// Starts the logits of rows [from, from + rows) of the last chunk and the search for their likeliest tokens.
bool OldGpuQwen4Runtime::launch_logits(int from, int rows) {
    logits_rows_ = logits_under_way_ = top_listed_ = 0;
    logits_on_host_ = false;
    if (!row_hc_read(d_R_ + static_cast<int64_t>(rows_at_ + from) * gm_.hc * gm_.n_embd, out_hc_, d_head_mixed_, nullptr, rows)) return false;
    if (OldGpuQwen4Runtime* const peer = head_peer_; peer != nullptr) {
        if (!copy_d2h_async(h_head_mixed_, d_head_mixed_, static_cast<size_t>(rows * gm_.n_embd) * sizeof(float), "head input")) return false;
        if (const cudaError_t e = cudaEventRecord(head_sent_, stream_); e != cudaSuccess) {
            err_ = std::string("head input: ") + cuda_text(e);
            return false;
        }
        const core::OnDevice there(peer->dev_index_);
        peer->all_wanted_ = all_wanted_;
        if (!peer->take_head(h_head_mixed_, head_sent_, rows)) {
            err_ = peer->err_;
            return false;
        }
    }
    if (!run_head(rows)) return false;
    logits_from_ = from;
    logits_under_way_ = rows;
    return true;
}

/// The residuals of a piece of `rows` rows that begins at row `done` of its feed go behind the rows a piece works in, so
/// that every row of the feed has its logits afterwards.
bool OldGpuQwen4Runtime::set_rows_by(int done, int rows) {
    const core::OnDevice on(dev_index_);
    const size_t D = static_cast<size_t>(gm_.hc * gm_.n_embd);
    return copy_dev_to_dev_async(d_R_ + (kRowTokens + done) * D, d_R_, static_cast<size_t>(rows) * D * sizeof(float), "a piece's residuals");
}

/// The logits after row `row` of the last chunk, and its likeliest token: a decoded window's rows all at once.
bool OldGpuQwen4Runtime::compute_logits(int row) {
    if (unread_.rows()) return err_ = "logits of a prompt's rows that were read without them", false;
    if (row >= logits_from_ && row < logits_from_ + logits_rows_) return true;
    if (row < 0 || row >= last_rows_) {
        err_ = "internal: no such row for the head";
        return false;
    }
    if (row < logits_from_ || row >= logits_from_ + logits_under_way_) {
        const bool few = last_rows_ <= logit_room() && !copied_;
        const bool many = (copied_ && !head_alone_) || !fed_slots_.empty();   // the rows after it are asked for next
        if (!launch_logits(few ? 0 : row, few ? last_rows_ : many ? std::min(logit_room(), last_rows_ - row) : 1)) return false;
    }
    const int rows = std::exchange(logits_under_way_, 0);
    if (!best_found(rows)) return false;
    OldGpuQwen4Runtime* const peer = head_peer_;
    if (peer != nullptr) {
        const core::OnDevice there(peer->dev_index_);
        if (!peer->best_found(rows)) {
            err_ = peer->err_;
            return false;
        }
    }
    for (int r = 0; r < rows; ++r) {
        const bool lower = peer != nullptr && peer->h_best_[r].value >= h_best_[r].value;   // a tie is the lower token's
        likeliest_[r] = lower ? peer->h_best_[r].index : static_cast<int32_t>(head_from_) + h_best_[r].index;
    }
    logits_rows_ = rows;
    return mark(kStageHead);
}

/// This card's rows of the head over d_head_mixed_, and the likeliest of them on its way to h_best_.
bool OldGpuQwen4Runtime::run_head(int rows) {
    scores_all_ = !head_short_.is_open() || all_wanted_;
    if (scores_all_) {
        if (!head_product(rows)) return false;
    } else {
        const WeightPlan& w = head_plan_.weight;
        constexpr int kMost = basalt::oldgpu::HeadShortlist::kMostRows;
        for (int r = 0; r < rows; r += kMost) {
            const cudaError_t e = head_short_.run(stream_, static_cast<const uint8_t*>(w.data), product(w, d_head_mixed_, d_logits_, rows).as_bf16, static_cast<int>(head_rows_),
                                                  static_cast<int>(gm_.n_embd), d_head_mixed_ + r * gm_.n_embd, std::min(kMost, rows - r), o_.head_shortlist, d_logits_ + r * head_rows_);
            if (e != cudaSuccess) return err_ = std::string("head shortlist: ") + cuda_text(e), false;
        }
    }
    return find_best(d_logits_, rows, head_rows_);
}

/// Every token's score where the last head left some out: d_head_mixed_ still holds its input, on each card of the head.
bool OldGpuQwen4Runtime::score_all() {
    if (scores_all_) return true;
    if (head_peer_ != nullptr) {
        const core::OnDevice there(head_peer_->dev_index_);
        if (!head_peer_->head_product(logits_rows_))
            return err_ = head_peer_->err_, false;
        head_peer_->scores_all_ = true;
    }
    if (!head_product(logits_rows_)) return false;
    return scores_all_ = true;
}

bool OldGpuQwen4Runtime::take_head(const float* mixed, cudaEvent_t sent, int rows) {
    if (const cudaError_t e = cudaStreamWaitEvent(stream_, sent, 0); e != cudaSuccess) {
        err_ = std::string("head input: ") + cuda_text(e);
        return false;
    }
    return row_products({row_copy(mixed, d_head_mixed_, rows * static_cast<int>(gm_.n_embd), 0, 1)}, "head input") && run_head(rows);
}

/// Starts this card's part of the logits on its way into `host`, [rows][n_vocab].
bool OldGpuQwen4Runtime::fetch_logits(float* host, int rows) {
    const size_t part = static_cast<size_t>(head_rows_) * sizeof(float);
    const cudaError_t e = cudaMemcpy2DAsync(host + head_from_, static_cast<size_t>(n_vocab_) * sizeof(float), d_logits_, part, part, static_cast<size_t>(rows),
                                            cudaMemcpyDeviceToHost, stream_);
    if (e != cudaSuccess) err_ = std::string("logits D2H: ") + cuda_text(e);
    return e == cudaSuccess;
}

/// The likeliest token of each row, on its way to h_best_; best_found() waits for it.
bool OldGpuQwen4Runtime::find_best(const float* logits, int rows, int64_t cols) {
    const backend_ext::RowBestArgs a{logits, d_best_, rows, static_cast<int>(cols), backend::Stream::from_native(reinterpret_cast<void*>(stream_))};
    return check_result(ext_.row_best(device_, a), "row_best") &&
           copy_d2h_async(h_best_, d_best_, static_cast<size_t>(rows) * sizeof(backend_ext::RowBest), "likeliest tokens D2H");
}

bool OldGpuQwen4Runtime::best_found(int rows) {
    if (!sync_stream("likeliest tokens")) return false;
    for (int r = 0; r < rows; ++r)
        if (h_best_[r].index < 0) {
            err_ = core::invalid_number("the logits, row " + std::to_string(r) + " of " + std::to_string(rows));
            return false;
        }
    return true;
}

/// The highest `n` of this card's logits of each row, with a `temperature` above 0 the sums too, on their way to h_top_.
bool OldGpuQwen4Runtime::find_top(int rows, int n, float temperature) {
    const cudaError_t e = basalt::oldgpu::top_logits(d_logits_, rows, static_cast<int>(head_rows_), n, temperature, d_top_, reinterpret_cast<float*>(d_scratch_), stream_);
    if (e != cudaSuccess) err_ = std::string("highest logits: ") + cuda_text(e);
    return e == cudaSuccess && copy_d2h_async(h_top_, d_top_, static_cast<size_t>(rows * top_room(n)) * sizeof(TopLogit),
                                              "highest logits D2H");
}

/// Rows of the head this card multiplies in a microsecond; 0 where it cannot tell.
double OldGpuQwen4Runtime::head_speed() {
    const core::OnDevice on(dev_index_);
    const auto source = meta_tensors_.find("output.weight");
    if (source == meta_tensors_.end()) return 0.0;
    const MetaTensor& w = source->second;
    constexpr int64_t kProbeRows = 16384;
    backend_ext::RowProduct p;
    p.fmt = w.fmt;
    p.row_bytes = w.row_bytes;
    p.rows = static_cast<int>(std::min(kProbeRows, w.rows));
    p.cols = static_cast<int>(w.cols);
    const size_t weights = static_cast<size_t>(p.rows * w.row_bytes + 255) / 256 * 256, x = static_cast<size_t>(p.cols) * sizeof(float);
    uint8_t* d = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d), weights + x + static_cast<size_t>(p.rows) * sizeof(float)) != cudaSuccess) return 0.0;
    p.data = d;
    p.x = reinterpret_cast<const float*>(d + weights);
    p.out = reinterpret_cast<float*>(d + weights + x);
    constexpr int kRounds = 12, kTimes = 16;
    std::vector<uint8_t> made;
    double best = 0.0;
    if (cudaMemcpy(d, stored(w, 0, p.rows, made), static_cast<size_t>(p.rows * w.row_bytes), cudaMemcpyHostToDevice) == cudaSuccess && cudaMemset(d + weights, 0, x) == cudaSuccess)
        best = 1e-6 * basalt::oldgpu::best_rate(stream_, static_cast<double>(p.rows) * kTimes, kRounds, [&] {
            for (int i = 0; i < kTimes; ++i)
                if (!ext_.row_products(device_, {&p, 1, backend::Stream::from_native(reinterpret_cast<void*>(stream_))}).ok()) return false;
            return true;
        });
    (void) cudaFree(d);
    return best;
}

/// Weights times prompt rows this card multiplies in a microsecond; 0 where it cannot tell.
double OldGpuQwen4Runtime::product_speed() {
    const core::OnDevice on(dev_index_);
    const auto source = std::find_if(meta_tensors_.begin(), meta_tensors_.end(), [](const auto& t) { return t.first.ends_with(".attn_qkv.weight"); });
    if (source == meta_tensors_.end() || ext_.prompt_products == nullptr) return 0.0;
    const MetaTensor& w = source->second;
    backend_ext::PromptProductsArgs pa;
    pa.rows = pa.items = kPieceRows;
    pa.cols = w.cols;
    pa.dense8 = pa.hc_cores = pa.bf16_cores = shape::rounded_products(gm_.ssm_v_heads, products_fast());
    pa.one_rounding = attention_once();
    pa.gdn_chunks = shape::gdn_in_chunks(gm_.ssm_v_heads);
    backend_ext::LinearPlan plan;
    plan.weight.source_fmt = plan.weight.device_fmt = w.fmt;
    plan.weight.rows = plan.out_rows = static_cast<int>(w.rows);
    plan.weight.cols = plan.in_cols = static_cast<int>(w.cols);
    plan.weight.row_bytes = w.row_bytes;
    const size_t weights = (static_cast<size_t>(w.bytes) + 511) / 256 * 256, x = static_cast<size_t>(kPieceRows * w.cols) * sizeof(float);
    uint8_t* d = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d), weights + x + static_cast<size_t>(kPieceRows * w.rows) * sizeof(float)) != cudaSuccess) return 0.0;
    plan.weight.data = d;
    backend_ext::LinearArgs la;
    la.x = reinterpret_cast<const float*>(d + weights);
    la.out = reinterpret_cast<float*>(d + weights + x);
    la.rows = static_cast<int>(kPieceRows);
    la.stream = backend::Stream::from_native(reinterpret_cast<void*>(stream_));
    constexpr int kRounds = 12, kTimes = 8;
    std::vector<uint8_t> made;
    const bool ok = ext_.prompt_products(device_, pa).ok() && cudaMemset(d, 0, weights + x) == cudaSuccess &&
                    cudaMemcpy(d, stored(w, 0, w.rows, made), static_cast<size_t>(w.bytes), cudaMemcpyHostToDevice) == cudaSuccess;
    backend_ext::cuda::prompt_arithmetic(true);
    double best = 0.0;
    const auto group = [&] {
        for (int i = 0; i < kTimes; ++i)
            if (!ext_.linear(device_, plan, la).ok()) return false;
        return true;
    };
    if (ok && basalt::oldgpu::warm_up(stream_, basalt::oldgpu::kClockWait, group))
        best = 1e-6 * basalt::oldgpu::best_rate(stream_, static_cast<double>(kTimes * kPieceRows * w.rows * w.cols), kRounds, group);
    backend_ext::cuda::prompt_arithmetic(false);
    (void) ext_.prompt_products(device_, {});
    (void) cudaFree(d);
    return best;
}

/// Bytes this card takes from page-locked memory in a microsecond; 0 where it cannot tell.
double OldGpuQwen4Runtime::link_speed() {
    const core::OnDevice on(dev_index_);
    return link_rate_ = 1e-6 * basalt::oldgpu::link_rate(stream_);
}

/// Layers this card computes for a prompt's rows in a microsecond, at the speeds of its products and of its memory, which
/// the head's rows go by; 0 where it cannot tell.
double OldGpuQwen4Runtime::layer_speed(double products, double head_rows) const {
    const auto w = meta_tensors_.find("output.weight");
    if (!(products > 0.0) || !(head_rows > 0.0) || w == meta_tensors_.end()) return 0.0;
    double weights = 0.0;   // that a row meets
    for (const auto& [name, t] : meta_tensors_)
        if (name.rfind("blk.", 0) == 0) weights += static_cast<double>(t.rows * t.cols) / static_cast<double>(gm_.n_layers);
    weights += static_cast<double>(gm_.n_expert_used * 3 * gm_.n_ff * gm_.n_embd);
    constexpr double kPasses = 64.0;   // about as often do the other stages read or write a row's stack
    const double bytes = kPasses * static_cast<double>(gm_.hc * gm_.n_embd) * sizeof(float);
    return 1.0 / (weights / products + bytes / (head_rows * static_cast<double>(w->second.row_bytes)));
}

/// Gives the head's first rows to this card and the others to the last one, `next`, by the cards' gpu-share or their
/// speed at them (head_speed()), so that both end together.  Returns this card's rows; 0 leaves the head whole.
int64_t OldGpuQwen4Runtime::split_head(OldGpuQwen4Runtime& next, double speed_here, double speed_there) {
    if (!o_.mtp.empty()) {   // without a list of its own the draft layer reads the whole head
        core::ModelFile draft;
        std::string err;
        if (!draft.open(o_.mtp, err) || !draft.load_meta(err) || draft.find("mtp/draft_vocab") == nullptr) return 0;
    }
    double share = 0.0;
    if (!o_.gpus.given.empty()) share = o_.gpus.given.front();
    else if (speed_here > 0.0 && speed_there > 0.0) share = speed_here / (speed_here + speed_there);
    constexpr int64_t kParts = 16;   // coarse, so that timing noise does not move it
    const int64_t mine = n_vocab_ * std::clamp<int64_t>(std::llround(share * kParts), 0, kParts - 1) / kParts;
    if (mine == 0) return 0;
    head_rows_ = next.head_from_ = mine;
    next.head_rows_ = n_vocab_ - mine;
    next.head_peer_ = this;
    return mine;
}

/// Opens --mtp FILE, a pack of its own: a block drafter's section, or the index of the draft layer, whose block follows the
/// model's last; refuses types without a product.
bool OldGpuQwen4Runtime::open_mtp() {
    auto file = std::make_unique<core::ModelFile>();
    if (!file->open(o_.mtp, err_) || !file->load_meta(err_)) return false;
    if (const core::ModelFile::Section* section = file->find("dflash2"); section != nullptr) {
        block_ = std::make_unique<Block>();
        Block& b = *block_;
        b.file = std::move(file);
        std::string why;
        if (!map_pack(*b.file, b.map)) return false;
        if (section->offset > b.map.size() || section->bytes > b.map.size() - section->offset) why = "its dflash2 section lies outside the file";
        else if (b.pack.open(b.file->meta(), b.map.data() + section->offset, section->bytes, gm_.n_layers, gm_.n_embd, n_vocab_, why)) return true;
        err_ = o_.mtp + ": " + why;
        return false;
    }
    if (o_.batch > 1) return err_ = o_.mtp + ": a draft layer keeps one conversation; several (--max-running " + std::to_string(o_.batch) + ") take a block drafter", false;
    mtp_ = std::make_unique<Mtp>();
    Mtp& m = *mtp_;
    m.file = std::move(file);
    std::vector<ExpertLayoutRow> experts(1);
    if (!map_pack(*m.file, m.map) || !read_tensors(*m.file, m.map) ||
        !read_dense_index(*m.file, m.map, "mtp/dense") || !read_expert_layout(*m.file, "mtp/experts", gm_.n_layers, experts))
        return false;
    m.experts = experts.front();
    for (const auto& [name, row] : dense_rows_) {
        const auto native = meta_tensors_.find(name);
        if (name.rfind("blk." + std::to_string(gm_.n_layers) + ".", 0) != 0 || row.dst_bytes > 0 || native == meta_tensors_.end() || backend_ext::linear_format_supported(native->second.fmt)) continue;
        return err_ = o_.mtp + ": " + name + ": a dense matrix in " + backend::quant_format_name(native->second.fmt) + " is not supported", false;
    }
    return true;
}

/// Loads the draft layer.
bool OldGpuQwen4Runtime::load_mtp() {
    Mtp& m = *mtp_;
    const int64_t N = gm_.n_embd, D = gm_.hc * N, HD = gm_.head_dim;
    const std::string b = "blk." + std::to_string(gm_.n_layers) + ".";
    LayerRuntime& L = layers_.back();
    if (!resolve_hc_plan(b + "hc_attn", true, L.hc_attn) || !resolve_hc_plan(b + "hc_ffn", true, L.hc_ffn) || !resolve_moe(b, L) ||
        !resolve_linear(b + "attn_q.weight", gm_.n_head * 2 * HD, N, TensorRole::Dense, L.qsa_q_plan) ||
        !resolve_linear(b + "attn_k.weight", gm_.n_head_kv * HD, N, TensorRole::Dense, L.qsa_k_plan) ||
        !resolve_linear(b + "attn_v.weight", gm_.n_head_kv * HD, N, TensorRole::Dense, L.qsa_v_plan) ||
        !resolve_linear(b + "attn_output.weight", N, gm_.n_head * HD, TensorRole::Dense, L.qsa_o_plan) ||
        !upload_f32_vector(b + "attn_q_norm.weight", HD, L.qsa_q_norm) || !upload_f32_vector(b + "attn_k_norm.weight", HD, L.qsa_k_norm) ||
        !resolve_linear(b + "nextn.eh_proj.weight", N, 2 * N, TensorRole::Dense, m.in) ||
        !upload_f32_vector(b + "nextn.hnorm.weight", D, m.stack_norm) || !resolve_hc_plan(b + "nextn.hc_head", false, m.out_hc))
        return false;
    const auto token_norm = dense_rows_.find(b + "nextn.enorm.weight");
    if (token_norm == dense_rows_.end() || token_norm->second.kind != 2 || token_norm->second.ne0 != N) {
        err_ = b + "nextn.enorm.weight is not raw F32[" + std::to_string(N) + "]";
        return false;
    }
    m.token_norm.resize(static_cast<size_t>(N));
    std::memcpy(m.token_norm.data(), token_norm->second.data, static_cast<size_t>(N) * sizeof(float));
    if (!load_draft_head(*m.file, m.head)) return false;

    const core::ModelFile::Section* section = m.file->find("mtp/experts");
    if (section->offset > m.map.size() || section->bytes > m.map.size() - section->offset) {
        err_ = o_.mtp + ": mtp/experts runs past the file";
        return false;
    }
    m.expert_place = (m.experts.blob_bytes + 255) / 256 * 256;
    const uint64_t n_expert = static_cast<uint64_t>(gm_.n_expert);
    m.d_experts = alloc_dev_raw<uint8_t>(n_expert * m.expert_place + core::ExpertCache::kReadPast, "draft layer experts");
    if (m.d_experts == nullptr) return false;
    for (uint64_t e = 0; e < n_expert; ++e)
        if (!copy_h2d_async(m.d_experts + e * m.expert_place, m.map.data() + section->offset + e * m.experts.blob_bytes, m.experts.blob_bytes,
                            "draft layer experts"))
            return false;

    // the ring keeps the cells one token attends to and those of the chains after it
    m.window = o_.mtp_window > 0 ? std::min(o_.mtp_window, o_.max_context) : o_.max_context;
    const int64_t pages = std::min(kv_pages_, (m.window + 2 * kRowTokens + kQsaPageSize - 1) / kQsaPageSize + 1);
    m.ring = pages * kQsaPageSize;
    std::vector<int32_t> page_of(static_cast<size_t>(kv_pages_));
    for (int64_t p = 0; p < kv_pages_; ++p) page_of[static_cast<size_t>(p)] = static_cast<int32_t>(p % pages);
    int32_t* d_pages = alloc_dev<int32_t>(page_of.size(), "draft layer page table");
    const size_t pool = static_cast<size_t>(pages * gm_.n_head_kv * kQsaPageSize * HD), T = kMtpRows;
    m.attn.shape = qsa_shape();
    m.attn.eps = eps_;
    m.cells.k_pool = alloc_dev<uint16_t>(2 * pool, "draft layer K/V");
    m.cells.v_pool = m.cells.k_pool + pool;
    m.cells.page_table = d_pages;
    m.d_tokens = alloc_dev<float>(T * static_cast<size_t>(N), "draft layer tokens");
    m.d_stack = alloc_dev<float>(T * static_cast<size_t>(D), "draft layer stack");
    m.d_x = alloc_dev<float>(T * static_cast<size_t>(2 * D), "draft layer input");
    m.d_R = alloc_dev<float>(T * static_cast<size_t>(D), "draft layer residual");
    m.d_tail = alloc_dev<float>(static_cast<size_t>(D), "last row");
    const size_t head_rows = m.head.ids.empty() ? static_cast<size_t>(n_vocab_) : m.head.listed + kContextRows;
    m.d_logits = alloc_dev<float>(head_rows, "draft logits");
    m.h_logits = alloc_host<float>(head_rows, "pinned draft logits");
    m.h_tokens = alloc_host<float>(T * static_cast<size_t>(N), "pinned draft layer tokens");
    m.h_ids = alloc_host<int32_t>(static_cast<size_t>(m.window) + T, "pinned draft layer cells");
    m.d_ids = alloc_dev<int32_t>(static_cast<size_t>(m.window) + T, "draft layer cells");
    if (d_pages == nullptr || m.cells.k_pool == nullptr || !m.d_tokens || !m.d_stack || !m.d_x || !m.d_R || !m.d_tail || !m.d_logits || !m.h_logits || !m.h_tokens || !m.h_ids || !m.d_ids ||
        !copy_h2d_async(d_pages, page_of.data(), page_of.size() * sizeof(int32_t), "draft layer page table") || !sync_stream("draft layer"))
        return false;
    basalt::log::info("basalt generate", "draft layer on CUDA%d: %zu head rows, %s", dev_index_,
                      m.head.ids.empty() ? static_cast<size_t>(n_vocab_) : m.head.listed, o_.mtp.c_str());
    return true;
}

/// The rows of the main head for the tokens the pack lists, so that a draft reads a part of it, and room for the context's.
bool OldGpuQwen4Runtime::load_draft_head(const core::ModelFile& file, DraftHead& h) {
    h.weight = head_plan_.weight;
    h.first = static_cast<int32_t>(head_from_);
    const auto source = meta_tensors_.find("output.weight");
    if (file.find("mtp/draft_vocab") == nullptr || source == meta_tensors_.end() || source->second.fmt != stored_format(h.weight)) return true;
    std::vector<uint8_t> list;
    if (!file.read("mtp/draft_vocab", list, err_)) return false;
    h.ids.resize(list.size() / sizeof(int32_t));
    std::memcpy(h.ids.data(), list.data(), h.ids.size() * sizeof(int32_t));
    h.listed = h.ids.size();
    h.row.assign(static_cast<size_t>(n_vocab_), -1);
    const size_t row = static_cast<size_t>(source->second.row_bytes);
    std::vector<uint8_t> rows(h.listed * row), made;
    for (size_t i = 0; i < h.listed; ++i) {
        const int32_t t = h.ids[i];
        if (t < 0 || t >= n_vocab_) {
            err_ = o_.mtp + ": mtp/draft_vocab names token " + std::to_string(t);
            return false;
        }
        h.row[static_cast<size_t>(t)] = static_cast<int32_t>(i);
        std::memcpy(rows.data() + i * row, stored(source->second, t, 1, made), row);
    }
    h.d_rows = alloc_dev_raw<uint8_t>(rows.size() + kContextRows * row + core::ExpertCache::kReadPast, "draft head");
    h.h_context = alloc_host<uint8_t>(kContextRows * row, "pinned draft head rows");
    if (h.d_rows == nullptr || h.h_context == nullptr || !copy_h2d_async(h.d_rows, rows.data(), rows.size(), "draft head") ||
        !sync_stream("draft head"))
        return false;
    h.weight.data = h.d_rows;
    h.weight.rows = static_cast<int64_t>(h.listed);
    h.weight.row_bytes = static_cast<int64_t>(row);
    return true;
}

/// A text repeats its own rare tokens, so the draft head takes those of the context its list lacks.
bool OldGpuQwen4Runtime::note_tokens(DraftHead& h, const int32_t* tokens, int n) {
    if (h.ids.empty()) return true;
    const size_t row = static_cast<size_t>(h.weight.row_bytes);
    const MetaTensor& source = meta_tensors_.at("output.weight");
    std::vector<uint8_t> made;
    for (int i = 0; i < n; ++i) {
        const int32_t t = tokens[i];
        if (t < 0 || t >= n_vocab_ || h.row[static_cast<size_t>(t)] >= 0) continue;
        const size_t k = h.noted++ % kContextRows, at = h.listed + k;
        if (at < h.ids.size()) h.row[static_cast<size_t>(h.ids[at])] = -1;
        else h.ids.push_back(t);
        h.ids[at] = t;
        h.row[static_cast<size_t>(t)] = static_cast<int32_t>(at);
        // The row lies on this card with the output matrix: from there by a launch. A copy from the file would wait for
        // the drive where RAM is short, and one from host memory behind the experts on their way to the card.
        const bool here = row % 4 == 0 && t >= head_from_ && t < head_from_ + head_rows_;
        const uint8_t* from = here ? static_cast<const uint8_t*>(head_plan_.weight.data) + static_cast<size_t>(t - head_from_) * row : h.h_context + k * row;
        if (!here) std::memcpy(h.h_context + k * row, stored(source, t, 1, made), row);
        if (here || (n <= kRowTokens && row % 4 == 0)
                ? !row_products({table_copy(reinterpret_cast<const int32_t*>(from), reinterpret_cast<int32_t*>(h.d_rows + at * row), static_cast<int64_t>(row / 4))}, "draft head row")
                : !copy_h2d_async(h.d_rows + at * row, from, row, "draft head row"))
            return false;
    }
    h.weight.rows = static_cast<int64_t>(h.ids.size());
    return true;
}

/// The draft layer's `n` cells from `cell` on: R holds the stack each starts from, `next` the token each pairs it with. With
/// `id`, also the last one's draft and its chance; its stack is then the last row of d_R.  Drafts never change the output, so
/// a cell's arithmetic may go by the rows computed with it.
bool OldGpuQwen4Runtime::mtp_cells(const float* R, const int32_t* next, int64_t cell, int n, int32_t* id, float* chance) {
    Mtp& m = *mtp_;
    LayerRuntime& L = layers_.back();
    const auto stream = backend::Stream::from_native(reinterpret_cast<void*>(stream_));
    const backend::Scratch scratch{d_scratch_, scratch_bytes_};
    const int64_t N = gm_.n_embd, hc = gm_.hc, D = hc * N, NH = gm_.n_head, NKV = gm_.n_head_kv, HD = gm_.head_dim;
    const bool few = n <= kRowTokens;
    const int last = n - 1;
    for (int i = 0; i < n; ++i) {
        float* e = m.h_tokens + i * N;
        if (next[i] < 0 || next[i] >= n_vocab_ ||
            !dequantize_row_host(embed_fmt_, embed_base_ + static_cast<uint64_t>(next[i]) * static_cast<uint64_t>(embed_row_bytes_), embed_cols_,
                                 embed_row_bytes_, e, err_)) {
            err_ = "draft layer: token " + std::to_string(next[i]) + ": " + err_;
            return false;
        }
        double sum = 0.0;
        for (int64_t d = 0; d < N; ++d) sum += static_cast<double>(e[d]) * e[d];
        const float scale = static_cast<float>(1.0 / std::sqrt(sum / static_cast<double>(N) + eps_));
        for (int64_t d = 0; d < N; ++d) e[d] *= scale * m.token_norm[static_cast<size_t>(d)];
        int32_t* step = h_steps_ + i * backend_ext::kQsaStepCount;
        step[backend_ext::kQsaStepPos] = h_pos_input_[i] = static_cast<int32_t>(cell + i);
        step[backend_ext::kQsaStepWidth] = 1;   // a row that only leaves its cell attends to itself
        std::fill_n(h_pos_q_ + i * NH, NH, static_cast<int32_t>(cell + i));
        std::fill_n(h_pos_k_ + i * NKV, NKV, static_cast<int32_t>(cell + i));
        m.h_ids[i] = static_cast<int32_t>(cell + i);
    }
    forget_cells(cell);
    m.known.insert(m.known.end(), m.h_ids, m.h_ids + n);
    const size_t f = sizeof(float), rows = static_cast<size_t>(n);
    const auto copy2d = [&](void* to, size_t to_pitch, const void* from, size_t from_pitch, size_t width, size_t height, cudaMemcpyKind kind) {
        const cudaError_t e = cudaMemcpy2DAsync(to, to_pitch, from, from_pitch, width, height, kind, stream_);
        if (e != cudaSuccess) err_ = std::string("draft layer input: ") + cuda_text(e);
        return e == cudaSuccess;
    };
    size_t n_ids = rows;
    if (id != nullptr) {
        const auto from = std::upper_bound(m.known.begin(), m.known.end(), static_cast<int32_t>(cell + last - m.window));
        std::copy(from, m.known.end(), m.h_ids + kMtpRows);
        const size_t width = static_cast<size_t>(m.known.end() - from);
        h_steps_[last * backend_ext::kQsaStepCount + backend_ext::kQsaStepWidth] = static_cast<int32_t>(width);
        n_ids = kMtpRows + width;
    }
    if (!row_products({table_copy(m.h_ids, m.d_ids, static_cast<int64_t>(n_ids)), table_copy(h_steps_, d_steps_, n * backend_ext::kQsaStepCount),
                       table_copy(h_pos_k_, d_pos_k_, n * NKV), table_copy(h_pos_q_, d_pos_q_, n * NH),
                       row_copy(m.h_tokens, m.d_tokens, static_cast<int>(n * N), 0, 1)},
                      "draft layer inputs") ||
        !norm(R, m.stack_norm, m.d_stack, n, D, "draft layer stack norm") ||
        !copy2d(m.d_x + N, static_cast<size_t>(2 * N) * f, m.d_stack, static_cast<size_t>(N) * f, static_cast<size_t>(N) * f, rows * static_cast<size_t>(hc),
                cudaMemcpyDeviceToDevice))
        return false;
    for (int64_t s = 0; s < hc; ++s)
        if (!copy2d(m.d_x + s * 2 * N, static_cast<size_t>(2 * D) * f, m.d_tokens, static_cast<size_t>(N) * f, static_cast<size_t>(N) * f, rows,
                    cudaMemcpyDeviceToDevice))
            return false;
    const auto linear = [&](LinearPlan& plan, const float* x, float* out, int64_t count) {
        backend_ext::LinearArgs la;
        la.x = x;
        la.out = out;
        la.rows = static_cast<int>(count);
        la.scratch = scratch;
        la.stream = stream;
        return check_result(ext_.linear(device_, plan, la), "draft layer linear");
    };
    if (few) {
        backend_ext::RowProduct in[kRowTokens];
        for (int i = 0; i < n; ++i) in[i] = product(m.in.weight, m.d_x + i * 2 * D, m.d_R + i * D, static_cast<int>(hc));
        if (!row_products(in, n, "draft layer input") || !row_hc_read(m.d_R, L.hc_attn, d_mixed_, d_hc_inject_, n) ||
            !row_products({product(L.qsa_k_plan.weight, d_mixed_, d_kcur_, n), product(L.qsa_v_plan.weight, d_mixed_, d_vcur_, n),
                           product(L.qsa_q_plan.weight, d_mixed_ + last * N, d_q_full_ + last * 2 * NH * HD, 1)},
                          "draft layer attention inputs"))
            return false;
    } else if (!linear(m.in, m.d_x, m.d_R, n * hc) || !hc_read(m.d_R, L.hc_attn, d_mixed_, d_hc_inject_, n, "draft layer hc_read") ||
               !linear(L.qsa_k_plan, d_mixed_, d_kcur_, n) || !linear(L.qsa_v_plan, d_mixed_, d_vcur_, n)) {
        return false;
    }
    if (!norm_rope({{d_kcur_, HD, L.qsa_k_norm, d_pos_k_, d_kcur_, static_cast<int>(n * NKV), static_cast<int>(HD)},
                    {d_q_full_, 2 * HD, L.qsa_q_norm, d_pos_q_, d_qcur_, static_cast<int>(n * NH), static_cast<int>(HD)}},
                   "draft layer heads"))
        return false;
    const auto attend = [&](int r0, int count, const int32_t* ids, int64_t cap) {
        backend_ext::QsaAttnArgs aa;
        aa.q = d_qcur_ + r0 * NH * HD;
        aa.q_full = d_q_full_ + r0 * 2 * NH * HD;
        aa.new_k = d_kcur_ + r0 * NKV * HD;
        aa.new_v = d_vcur_ + r0 * NKV * HD;
        aa.pools = m.cells;
        aa.ids = ids;
        aa.steps = d_steps_ + r0 * backend_ext::kQsaStepCount;
        aa.cap = cap;
        aa.attn = d_attn_ + r0 * NH * HD;
        aa.attn_gated = d_attn_gated_ + r0 * NH * HD;
        aa.rows = count;
        aa.scratch = scratch;
        aa.stream = stream;
        return check_result((few ? ext_.qsa_decode_attn : ext_.qsa_prompt_attn)(device_, m.attn, aa), "draft layer attention");
    };
    const int alone = id != nullptr ? last : n;
    if ((alone > 0 && !attend(0, alone, m.d_ids, 1)) || (id != nullptr && !attend(last, 1, m.d_ids + kMtpRows, static_cast<int64_t>(n_ids) - kMtpRows))) return false;
    if (id == nullptr) return sync_stream("draft layer cells");

    row_write_[0].bo = d_block_out_;
    row_write_[0].inj = d_hc_inject_ + last * hc;
    float* R1 = m.d_R + last * D;
    if (!row_products({product(L.qsa_o_plan.weight, d_attn_gated_ + last * NH * HD, d_block_out_, 1)}, "draft layer attention output") ||
        !row_hc_read(R1, L.hc_ffn, d_mixed_, d_hc_inject2_, 1) || !run_row_moe(L, 1, false) ||
        !row_hc_read(R1, m.out_hc, d_head_mixed_ + kRowTokens * gm_.n_embd, nullptr, 1) ||
        !row_products({product(m.head.weight, d_head_mixed_ + kRowTokens * gm_.n_embd, m.d_logits, 1)}, "draft head") ||
        !copy_d2h_sync(m.h_logits, m.d_logits, static_cast<size_t>(m.head.weight.rows) * f, "draft logits D2H"))
        return false;
    const float* best = std::max_element(m.h_logits, m.h_logits + m.head.weight.rows);
    double sum = 0.0;
    for (int64_t i = 0; i < m.head.weight.rows; ++i)
        if (m.h_logits[i] > *best - 16.0f) sum += std::exp(m.h_logits[i] - *best);
    *id = static_cast<int32_t>(best - m.h_logits);
    *id = m.head.ids.empty() ? m.head.first + *id : m.head.ids[static_cast<size_t>(*id)];
    *chance = static_cast<float>(1.0 / sum);
    return true;
}

void OldGpuQwen4Runtime::book_draft(const double (&before)[kStageCount]) {
    double spent = 0.0;
    for (int s = 0; s < kStageCount; ++s) spent += stage_ms_[s] - before[s];
    std::copy(std::begin(before), std::end(before), std::begin(stage_ms_));
    stage_ms_[kStageDraft] += spent;
}

/// After a chunk: a prompt's rows become cells, but the last, which waits for its next token; a decoded window's all wait,
/// since some may be dropped.
bool OldGpuQwen4Runtime::mtp_follow(int64_t pos0, int rows, bool prompt) {
    Mtp& m = *mtp_;
    if (!prompt) {
        m.R = d_R_, m.at = pos0, m.rows = rows;
        return true;
    }
    double before[kStageCount];
    std::copy(std::begin(stage_ms_), std::end(stage_ms_), before);
    const int64_t D = gm_.hc * gm_.n_embd;
    if (!note_tokens(m.head, chunk_tokens_.data(), rows)) return false;
    if (m.R == m.d_tail && m.rows == 1 && m.at == pos0 - 1 && !mtp_cells(m.d_tail, chunk_tokens_.data(), m.at, 1, nullptr, nullptr)) return false;
    for (int r = 0; r < rows - 1; r += kMtpRows)
        if (!mtp_cells(d_R_ + r * D, chunk_tokens_.data() + r + 1, pos0 + r, std::min(kMtpRows, rows - 1 - r), nullptr, nullptr)) return false;
    if (!copy_dev_to_dev_async(m.d_tail, d_R_ + (rows - 1) * D, static_cast<size_t>(D) * sizeof(float), "last row") || !sync_stream("last row") ||
        !mark(kStageHost))
        return false;
    m.R = m.d_tail, m.at = pos0 + rows - 1, m.rows = 1;
    book_draft(before);
    return true;
}

bool OldGpuQwen4Runtime::mtp_draft(int32_t anchor, int64_t position, int n, const std::function<bool(int, int)>& need, int32_t* ids, float* chance,
                                   int& made) {
    Mtp& m = *mtp_;
    made = 0;
    const int rows = static_cast<int>(position - m.at);
    if (n < 1 || rows < 1 || rows > m.rows) return true;
    stage_t0_ = std::chrono::steady_clock::now();
    double before[kStageCount];
    std::copy(std::begin(stage_ms_), std::end(stage_ms_), before);
    int32_t next[kRowTokens];
    for (int r = 0; r + 1 < rows; ++r) next[r] = chunk_tokens_[static_cast<size_t>(r) + 1];
    next[rows - 1] = anchor;
    if (!note_tokens(m.head, next, rows) || !mtp_cells(m.R, next, m.at, rows, ids, chance)) return false;
    const float* R = m.d_R + (rows - 1) * gm_.hc * gm_.n_embd;
    for (made = 1; made < n && position - 1 + made < o_.max_context && need(made, n); ++made) {
        if (!mtp_cells(R, ids + made - 1, position - 1 + made, 1, ids + made, chance + made)) return false;
        R = m.d_R;
    }
    forget_cells(position);   // the chain's cells stand on drafts
    if (!mark(kStageHost)) return false;
    book_draft(before);
    return true;
}

bool OldGpuQwen4Runtime::draft(int32_t anchor, int n, const std::function<bool(int, int)>& need, int32_t* ids, float* chance, int& made) {
    const core::OnDevice here(dev_index_);
    OldGpuQwen4Runtime& last = next_ != nullptr ? *next_ : *this;
    if (!settle()) return false;
    const core::OnDevice on(last.dev_index_);
    if (last.block_ != nullptr ? last.block_draft(anchor, position_, n, ids, chance, made) : last.mtp_draft(anchor, position_, n, need, ids, chance, made)) return true;
    if (&last != this) err_ = last.err_;
    return false;
}

/// Opens the block drafter on this card, beside the head it scores its rows with.
bool OldGpuQwen4Runtime::load_block() {
    Block& b = *block_;
    const basalt::oldgpu::Dflash2Shape& shape = b.pack.shape();
    b.most = static_cast<int>(std::min<int64_t>(chunk_rows_, shape.window));
    basalt::oldgpu::Dflash2::Setup s;
    s.shape = shape, s.pack = b.pack.tensors(), s.context = o_.max_context, s.chats = std::max(1, o_.batch), s.chunk = b.most, s.piece = static_cast<int>(std::min<int64_t>(piece_rows_, b.most));
    s.hold = std::min(s.piece, 8 * shape.block);   // while the policy asks for no drafts, the context is brought up to date once in so many rows
    if (!load_draft_head(*b.file, b.head)) return false;
    if (b.head.ids.empty() && b.head.first > 0) {
        b.tokens.resize(static_cast<size_t>(head_rows_));
        std::iota(b.tokens.begin(), b.tokens.end(), b.head.first);
    }
    s.half_cores = half_cores_, s.device = dev_index_, s.stream = stream_, s.leaving = &leaving_, s.head_rows = b.head.ids.empty() ? head_rows_ : static_cast<int64_t>(b.head.listed) + kContextRows;
    for (const int layer : b.pack.layers()) s.crossing += layer < lo_;
    s.score = [this, &b](const float* x, int rows, float* logits, int64_t& n, const int32_t*& ids, std::string& err) {
        n = b.head.weight.rows, ids = !b.head.ids.empty() ? b.head.ids.data() : b.head.first > 0 ? b.tokens.data() : nullptr;
        for (int r = 0; r < rows; r += kRowTokens)
            if (!row_products({product(b.head.weight, x + r * gm_.n_embd, logits + r * n, std::min(kRowTokens, rows - r))}, "draft head")) return err = err_, false;
        return true;
    };
    s.embed = [this](const int32_t* tokens, int rows, float* out, std::string& err) {
        for (int r = 0; r < rows; ++r)
            if (std::string why; !dequantize_row_host(embed_fmt_, embed_base_ + static_cast<uint64_t>(tokens[r]) * static_cast<uint64_t>(embed_row_bytes_), embed_cols_, embed_row_bytes_,
                                                      out + static_cast<int64_t>(r) * gm_.n_embd, why))
                return err = "token embedding row decode: " + why, false;
        return true;
    };
    if (std::string why; !b.drafter.open(s, why)) {
        err_ = o_.mtp + ": " + why;
        return false;
    }
    b.span.open(shape.block, b.drafter.cells());
    for (Chat& c : chats_) c.span = b.span;
    basalt::log::info("basalt generate", "block drafter on CUDA%d: %d drafts a block from the last %d tokens, %zu head rows, %.0f MiB (%s)", dev_index_, b.drafter.drafts(), shape.window,
                      b.head.ids.empty() ? static_cast<size_t>(n_vocab_) : b.head.listed, static_cast<double>(b.drafter.bytes()) / 1048576.0, o_.mtp.c_str());
    return true;
}

/// The block drafter's context takes the input of layer `li`: rows [r0, r0 + n) of the stage's `rows`.
bool OldGpuQwen4Runtime::tap(int li, const float* mixed, int64_t r0, int n, int rows) {
    OldGpuQwen4Runtime& last = next_ != nullptr ? *next_ : *this;
    if (last.block_ == nullptr) return true;
    Block& b = *last.block_;
    const std::vector<int>& layers = b.pack.layers();
    const auto layer = std::find(layers.begin(), layers.end(), li);
    const int64_t skip = std::max(0, rows - b.most), from = std::max(r0, skip);   // a long chunk's first rows lie before the drafter's window
    if (layer == layers.end() || from >= r0 + n) return true;
    return b.drafter.tap(static_cast<int>(layer - layers.begin()), mixed + (from - r0) * gm_.n_embd, static_cast<int>(from - skip), static_cast<int>(r0 + n - from),
                         half_cores_, &last != this ? stream_ : nullptr, tap_slot_, err_);
}

/// After a chunk: its rows join the block drafter's context. A window's rows all do: those that are dropped are written
/// again before a draft reads them.
bool OldGpuQwen4Runtime::block_follow(int64_t pos0, int rows, bool prompt) {
    Block& b = *block_;
    double before[kStageCount];
    std::copy(std::begin(stage_ms_), std::end(stage_ms_), before);
    if (!together_.empty()) {   // a row of each of several conversations; no draft of theirs waits for them
        std::vector<basalt::oldgpu::Dflash2::Place> places;
        for (int r = 0; r < rows; ++r) {
            const ChatRow& row = together_[static_cast<size_t>(r)];
            basalt::oldgpu::BlockSpan& span = chat_of(r) != nullptr ? chat_of(r)->span : b.span;
            span.follow(row.pos, 1);
            b.drafter.select(row.slot);
            b.drafter.forget(span.from());
            places.push_back({row.slot, row.pos});
        }
        b.drafter.select(chat_);
        if (!b.drafter.commit(places, half_cores_, err_) || !mark(kStageHost)) return false;
        book_draft(before);
        return true;
    }
    const int n = std::min(rows, b.most);
    const int64_t first = pos0 + rows - n;
    b.span.follow(first, n);
    b.drafter.forget(b.span.from());
    if (prompt && !note_tokens(b.head, chunk_tokens_.data(), rows)) return false;
    // while drafts are asked for, the rows join behind the head at work on them, before the next draft is asked for
    if (!b.drafter.commit(n, first, half_cores_, err_) || (std::exchange(b.asked, false) && !prompt && !b.drafter.settle(err_)) || !mark(kStageHost)) return false;
    book_draft(before);
    return true;
}

bool OldGpuQwen4Runtime::block_draft(int32_t anchor, int64_t position, int n, int32_t* ids, float* chance, int& made) {
    Block& b = *block_;
    made = 0;
    n = static_cast<int>(std::min<int64_t>(n, o_.max_context - 1 - position));
    if (n < 1 || !b.span.drafts_at(position)) return true;
    b.asked = true;
    stage_t0_ = std::chrono::steady_clock::now();
    double before[kStageCount];
    std::copy(std::begin(stage_ms_), std::end(stage_ms_), before);
    if (!note_tokens(b.head, &anchor, 1) || !b.drafter.draft(anchor, position, n, ids, chance, made, err_) || !mark(kStageHost)) return false;
    book_draft(before);
    return true;
}

/// The block drafter's context from `from` on is another text's.
void OldGpuQwen4Runtime::forget_context(int64_t from) {
    if (next_ != nullptr) return next_->forget_context(from);
    if (block_ == nullptr) return;
    Block& b = *block_;
    b.span.forget(from);
    b.drafter.drop(b.span.at());
}

/// Drops the draft layer's cells from `from` on, and with them those whose places in the ring they took.
void OldGpuQwen4Runtime::forget_cells(int64_t from) {
    if (next_ != nullptr) return next_->forget_cells(from);
    if (mtp_ == nullptr) return;
    std::vector<int32_t>& known = mtp_->known;
    const auto end = std::lower_bound(known.begin(), known.end(), static_cast<int32_t>(std::max<int64_t>(from, 0)));
    if (end == known.end()) return;
    const auto taken = std::upper_bound(known.begin(), end, static_cast<int32_t>(known.back() - mtp_->ring));
    known.erase(end, known.end());
    known.erase(known.begin(), taken);
}

/// The rows no cell was made of yet are another conversation's, or another position's.
void OldGpuQwen4Runtime::forget_rows() {
    if (next_ != nullptr) return next_->forget_rows();
    if (mtp_ != nullptr) mtp_->R = nullptr, mtp_->at = mtp_->rows = 0;
}

/// The draft layer's cells below the first token that differs stay valid; its head takes this conversation's own tokens.
void OldGpuQwen4Runtime::set_history(const int32_t* tokens, int64_t n) {
    const auto [mine, theirs] = std::mismatch(history_tokens_.begin(), history_tokens_.end(), tokens, tokens + n);
    forget_cells((mine - history_tokens_.begin()) - 1);
    OldGpuQwen4Runtime& last = next_ != nullptr ? *next_ : *this;
    if (last.block_ != nullptr && !last.block_->span.brought()) forget_context(mine - history_tokens_.begin());   // else it is these tokens' own
    history_tokens_.assign(tokens, tokens + n);
    DraftHead* const head = last.mtp_ != nullptr ? &last.mtp_->head : last.block_ != nullptr ? &last.block_->head : nullptr;
    if (head == nullptr || n == 0) return;
    const core::OnDevice on(last.dev_index_);
    const int64_t from = std::max<int64_t>(0, n - kContextRows);
    if (!last.note_tokens(*head, tokens + from, static_cast<int>(n - from)) || !last.sync_stream("draft head rows"))
        basalt::log::warn("basalt generate", "drafts without this conversation's own tokens: %s", last.err_.c_str());
}

bool OldGpuQwen4Runtime::keep(int64_t position) {
    if (position == position_) return true;
    const int64_t kept = window_ - (position_ - position);
    if (position > position_ || kept < 1) {
        err_ = "position " + std::to_string(position) + " is not in the last window, which ends at " + std::to_string(position_);
        return false;
    }
    const core::OnDevice here(dev_index_);
    if (copied_ || cut_rows_ > 0) return keep_copy(position);
    if (!keep_rows(static_cast<int>(kept))) return false;
    if (next_ != nullptr) {
        const core::OnDevice on(next_->dev_index_);
        if (!next_->keep_rows(static_cast<int>(kept))) {
            err_ = next_->err_;
            return false;
        }
    }
    position_ = position;
    return true;
}

bool OldGpuQwen4Runtime::keep_copy(int64_t position) {
    const int64_t from = position_ - (copied_ ? window_ : cut_rows_);
    const std::vector<int32_t> kept(history_tokens_.begin() + from, history_tokens_.begin() + position);
    // The stages that take rows together give a row the bits of its block: the kept rows' whole blocks are read as
    // they were, and the rows behind them in the exact arithmetic, as the tail of a prompt is. The last kCopyExactRows
    // kept rows are always among those, and the last one is fed alone: the token behind it is not a copy, it is where
    // the model is least sure, and it is chosen from single rows' bits over a state that single rows left.
    const int all = static_cast<int>(kept.size()), whole = std::max(0, all - kCopyExactRows) / block_rows() * block_rows();
    const bool check = o_.diag_copy_check && copied_ && whole > 0;   // a window cut a second time has its rows no more
    if (copied_) window_was_ = window_, ++copy_broke_;
    copy_dropped_ += position_ - position;
    copy_again_ += all - whole;
    std::vector<float> first, second;
    if (check && !logits_alone(whole - 1, first)) return false;
    if (!settle() || !put_back()) return false;
    if (next_ != nullptr) {
        const core::OnDevice on(next_->dev_index_);
        if (!next_->put_back()) {
            err_ = next_->err_;
            return false;
        }
    }
    restored(from);
    if (whole > 0) {
        again_ = true;
        const bool ok = feed(kept.data(), whole, false);
        again_ = false;
        if (!ok) return false;
        if (check) {
            if (!logits_alone(whole - 1, second)) return false;
            told_check(whole, first, second);
        }
    }
    OldGpuQwen4Runtime& last = next_ != nullptr ? *next_ : *this;
    cutting_ = last.cutting_ = true;
    bool ok = true;
    for (int done = whole; ok && done < all - 1; done += kRowTokens) ok = feed(kept.data() + done, std::min(kRowTokens, all - 1 - done), false);
    ok = ok && feed(kept.data() + all - 1, 1, false);
    cutting_ = last.cutting_ = false;
    window_ = cut_rows_ = all;
    return ok;
}

bool OldGpuQwen4Runtime::keep_exact(int64_t position) {
    if (!copied_ && cut_rows_ == 0) return keep(position);
    if (position > position_ || position <= position_ - (copied_ ? window_ : cut_rows_)) {
        err_ = "position " + std::to_string(position) + " is not in the last window, which ends at " + std::to_string(position_);
        return false;
    }
    const core::OnDevice here(dev_index_);
    return keep_copy(position);
}

/// --diag-copy-check: what a second read of `rows` rows changed in their last row's logits.
void OldGpuQwen4Runtime::told_check(int rows, const std::vector<float>& first, const std::vector<float>& second) {
    float most = 0.0f;
    for (size_t i = 0; i < first.size(); ++i) most = std::max(most, std::abs(first[i] - second[i]));
    const bool same = std::memcmp(first.data(), second.data(), first.size() * sizeof(float)) == 0;
    ++copy_checked_;
    if (!same) ++copy_differ_;
    basalt::log::info("basalt generate", "copy check: %d rows read again of a window of %d: %s, logits apart by at most %g, the likeliest token %s",
                      rows, window_was_, same ? "the same bits" : "other bits", static_cast<double>(most),
                      std::max_element(first.begin(), first.end()) - first.begin() == std::max_element(second.begin(), second.end()) - second.begin() ? "the same" : "another");
}

bool OldGpuQwen4Runtime::logits_alone(int row, std::vector<float>& out) {
    OldGpuQwen4Runtime& last = next_ != nullptr ? *next_ : *this;
    if (!settle()) return false;
    last.logits_rows_ = last.logits_under_way_ = 0;
    last.head_alone_ = true;
    const bool ok = logits(row, out);
    last.head_alone_ = false;
    last.logits_rows_ = last.logits_under_way_ = 0;
    return ok;
}

/// The state set aside becomes the running one again.
bool OldGpuQwen4Runtime::put_back() {
    core::RunningState now, before;
    running_state(now);
    aside_state(before);
    leaving_.before_write(now.regions);
    for (size_t i = 0; i < now.regions.size(); ++i)
        if (!copy_dev_to_dev_async(now.regions[i].dev, before.regions[i].dev, now.regions[i].bytes, "state put back")) return false;
    return true;
}

/// This card's recurrent state after the first `kept` tokens of the last window.
bool OldGpuQwen4Runtime::keep_rows(int kept) {
    for (size_t i = 0; i < layers_.size(); ++i) before_state(layers_[i], has_ple_ && static_cast<int64_t>(i) == gm_.ple_layer);
    const auto stream = backend::Stream::from_native(reinterpret_cast<void*>(stream_));
    if (n_gdn_ > 0) {
        std::vector<const GdnPlan*> plans;
        for (const LayerRuntime& L : layers_)
            if (L.gdn_slot >= 0) plans.push_back(&L.gdn);
        const int64_t C = kRowTokens * gm_.ssm_conv_channels, HV = kRowTokens * gm_.ssm_v_heads;
        backend_ext::RowGdnKeepArgs a;
        a.plans = plans.data();
        a.layers = static_cast<int>(plans.size());
        a.before = d_gdn_state_before_;
        a.state = d_gdn_state_all_;
        a.state_stride = static_cast<int64_t>(gdn_state_bytes_ / sizeof(float));
        a.h = d_gdn_log_;
        a.raw = a.h + C;
        a.alpha = a.raw + C;
        a.beta = a.alpha + HV;
        a.log_stride = gdn_log_floats();
        a.kept = kept;
        a.stream = stream;
        if (!check_result(ext_.row_gdn_keep(device_, a), "row_gdn_keep")) return false;
    }
    for (LayerRuntime& L : layers_) {
        if (!L.is_qsa) continue;
        const int64_t keys = L.qsa_slot * gm_.idx_key_dim;
        if (!copy_dev_to_dev_async(L.qsa_ib.tail, d_index_before_ + keys * gm_.idx_block,
                                   static_cast<size_t>(gm_.idx_block * gm_.idx_key_dim) * sizeof(float), "indexer state") ||
            !append_index(L, L.qsa_ib, d_index_raw_ + keys * kRowTokens, 0, kept, false))
            return false;
    }
    if (has_ple_) {
        const backend_ext::RowHistoryKeepArgs a{d_ple_before_, ple_hist_dev_, static_cast<int>(gm_.hc * gm_.n_embd),
                                                static_cast<int>(ple_history_rows_), window_, kept, stream};
        if (!check_result(ext_.row_history_keep(device_, a), "row_history_keep")) return false;
    }
    window_ = 0;
    return true;
}

/// The recurrent state in device memory, layer by layer: its bytes are the same wherever the cards divide the layers, so
/// a stored conversation outlives another division. The K/V cells and the indexer's complete blocks go by position, so they stay valid
/// below any position the state is taken back to.
void OldGpuQwen4Runtime::running_state(core::RunningState& s) const { state_of(s, false); }

/// The block drafter's waiting rows join its context, which is a part of the state.
bool OldGpuQwen4Runtime::saving() {
    OldGpuQwen4Runtime& last = next_ != nullptr ? *next_ : *this;
    if (last.block_ == nullptr) return true;
    if (!settle()) return false;
    if (last.block_->drafter.settle(last.err_)) return true;
    if (&last != this) err_ = last.err_;
    return false;
}

/// `aside`: as the copies set aside hold it, on every card; a card may have no copy of a kind. The block drafter's context has
/// none: the next chunk's rows take its cells, so such a state says that it holds no row of it.
void OldGpuQwen4Runtime::state_of(core::RunningState& s, bool aside) const {
    float* const ple = aside ? d_ple_before_ : ple_hist_dev_;
    float* const gdn = aside ? d_gdn_state_before_ : d_gdn_state_all_;
    s = core::RunningState{};
    s.stream = stream_;
    s.leaving = &leaving_;
    if (has_ple_) s.regions.push_back({ple, static_cast<size_t>(gm_.hc * gm_.n_embd * ple_history_rows_) * sizeof(float)});
    for (const LayerRuntime& L : layers_) {
        if (L.gdn_slot >= 0) s.regions.push_back({gdn_state(L, gdn), static_cast<size_t>(gdn_state_bytes_)});
        if (!L.is_qsa) continue;   // the open block's keys, then the dead key
        const int64_t floats = index_floats();
        s.regions.push_back({aside ? d_index_before_ + L.qsa_slot * floats : L.qsa_ib.tail, static_cast<size_t>(floats) * sizeof(float)});
    }
    if (block_ != nullptr) {
        const int64_t from = aside ? std::numeric_limits<int64_t>::max() : block_->span.saved_from(position_);
        s.head.resize(sizeof from);
        std::memcpy(s.head.data(), &from, sizeof from);
        block_->drafter.rings(s.regions);
    }
    if (next_ != nullptr) {
        core::RunningState there;
        if (aside) next_->aside_state(there);
        else next_->running_state(there);
        s.head = std::move(there.head);
        s.peer_regions = std::move(there.regions);
        s.peer_stream = there.stream;
        s.peer_leaving = there.leaving;
        s.peer_device = next_->dev_index_;
    }
    if (lo_ != 0 || pictures_head() == 0) return;
    // the pictures, after what the last card gave: a state's positions follow from them
    std::vector<int32_t> named(pictures_head() / sizeof(int32_t), 0);
    named[0] = static_cast<int32_t>(pics_.size());
    for (size_t i = 0; i < pics_.size(); ++i) std::memcpy(&named[1 + 4 * i], &pics_[i], sizeof(Picture));
    const size_t before = s.head.size();
    s.head.resize(before + pictures_head());
    std::memcpy(s.head.data() + before, named.data(), pictures_head());
}

/// The QSA layers' K/V pages, which lie in the order of their positions, and the indexer's rows.
std::vector<model::ConversationCells> OldGpuQwen4Runtime::cells(int64_t positions) const {
    std::vector<model::ConversationCells> all;
    const size_t cells = static_cast<size_t>((positions + kQsaPageSize - 1) / kQsaPageSize * kQsaPageSize);
    const size_t rows = static_cast<size_t>(positions / gm_.idx_block + 1), heads = static_cast<size_t>(gm_.n_head_kv);
    for (const LayerRuntime& L : layers_) {
        if (!L.is_qsa) continue;
        const QsaKvPools& pools = history_.on() ? history_.history(L.qsa_slot) : L.qsa_on_card;
        model::ConversationCells& c = all.emplace_back();
        c.device = dev_index_;
        c.shape.format = static_cast<int>(pools.mode);
        c.shape.cells = static_cast<int64_t>(cells);
        c.shape.heads = gm_.n_head_kv;
        c.shape.head_dim = gm_.head_dim;
        c.shape.page_size = kQsaPageSize;
        c.shape.pooled_rows = static_cast<int64_t>(rows);
        c.shape.idx_dim = gm_.idx_key_dim;
        const auto part = [](const auto* at, size_t n) {
            return model::ConversationCells::Part{reinterpret_cast<uint8_t*>(const_cast<std::remove_cv_t<std::remove_pointer_t<decltype(at)>>*>(at)), n * sizeof *at};
        };
        const size_t values = cells * heads * static_cast<size_t>(gm_.head_dim), scales = cells * heads * static_cast<size_t>(gm_.head_dim / 64);
        if (pools.mode == QsaKvMode::F16) {
            c.parts[0] = part(pools.k_pool, values);
            c.parts[1] = part(pools.v_pool, values);
        } else {
            c.parts[0] = part(pools.k_q, values);
            c.parts[1] = part(pools.v_q, values);
            c.parts[2] = part(pools.k_scale, scales);
            c.parts[3] = part(pools.v_scale, scales);
        }
        c.parts[4] = part(L.qsa_ib.pooled, rows * static_cast<size_t>(gm_.idx_key_dim));
    }
    if (next_ == nullptr) return all;
    std::vector<model::ConversationCells> there = next_->cells(positions);
    std::move(there.begin(), there.end(), std::back_inserter(all));
    return all;
}

bool OldGpuQwen4Runtime::hold(int64_t positions) {
    refused_ = false;
    if (!settle()) return false;
    for (OldGpuQwen4Runtime* r = this; r != nullptr; r = r->next_.get()) {
        const core::OnDevice on(r->dev_index_);
        if (r->ready_cells(positions, false)) continue;
        err_ = r->err_, refused_ = r->refused_;   // a card before it may keep the cells it has grown: no position has moved
        return false;
    }
    return true;
}

/// One conversation keeps its room until a shorter one has written kLongAnswer tokens (ready_buffers): nobody else wants
/// it. With several, what this one has past `positions` is another's room at once.
void OldGpuQwen4Runtime::trim(int64_t positions) {
    if (chats_.empty() || !settle()) return;
    for (OldGpuQwen4Runtime* r = this; r != nullptr; r = r->next_.get()) {
        const core::OnDevice on(r->dev_index_);
        (void) r->ready_cells(std::max<int64_t>(positions, 1), true, true);
    }
}

void OldGpuQwen4Runtime::restored(int64_t position) {
    position_ = position;
    drop_pictures(position);
    forget_cells(position - 1);
    forget_context(position);
    forget_rows();
    for (OldGpuQwen4Runtime* r = this; r != nullptr; r = r->next_.get()) {
        const core::OnDevice on(r->dev_index_);
        (void) r->history_.forget(err_);
    }
}

void OldGpuQwen4Runtime::restored_head(const uint8_t* head) {
    OldGpuQwen4Runtime& last = next_ != nullptr ? *next_ : *this;
    if (pictures_head() != 0) {   // the state's own pictures, those that start below it
        const uint8_t* at = head + (last.block_ != nullptr ? sizeof(int64_t) : 0);
        int32_t n = 0;
        std::memcpy(&n, at, sizeof n);
        pics_.assign(static_cast<size_t>(std::clamp(n, 0, kMostPictures)), Picture{});
        if (!pics_.empty()) std::memcpy(pics_.data(), at + sizeof n, pics_.size() * sizeof(Picture));
        drop_pictures(position_);
    }
    if (last.block_ == nullptr) return;
    Block& b = *last.block_;
    int64_t from = 0;
    std::memcpy(&from, head, sizeof from);
    b.span.restored(position_, from);
    b.drafter.drop(0);
    b.drafter.forget(b.span.from());
}

/// The block drafter's context is made with its own weights: another file of the same shape cannot go on with it.
/// A state of an engine without --vision has no pictures in its head.
std::string OldGpuQwen4Runtime::state_form() const {
    const OldGpuQwen4Runtime& last = next_ != nullptr ? *next_ : *this;
    std::string form = last.block_ != nullptr ? "drafter " + std::to_string(core::conversation_store_hash_file(o_.mtp, 1)) : std::string();
    if (pictures_head() != 0) form += form.empty() ? "pictures" : " pictures";   // its head names the conversation's pictures
    if (attention_once()) form += form.empty() ? "attention-once" : " attention-once";   // its prompt rows are other bits
    if (products_fast()) form += form.empty() ? "products-fast" : " products-fast";
    if (rows_int16_) form += form.empty() ? "rows-int16" : " rows-int16";
    return form;
}

bool OldGpuQwen4Runtime::copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) {
    if (device != dev_index_) return next_ != nullptr && next_->copy_cells(device, to, from, bytes, to_host);
    const core::OnDevice on(dev_index_);
    if (history_.in_ram(to_host ? from : to)) {
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
        std::memcpy(to, from, bytes);
        return true;
    }
    return cudaMemcpyAsync(to, from, bytes, to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, stream_) == cudaSuccess &&
           cudaStreamSynchronize(stream_) == cudaSuccess;
}

bool OldGpuQwen4Runtime::move_cells(std::span<const model::CellPiece> pieces, bool to_host) {
    std::vector<model::CellPiece> all(pieces.begin(), pieces.end());
    for (model::CellPiece& p : all)
        for (const OldGpuQwen4Runtime* r = this; r != nullptr; r = r->next_.get())
            if (r->dev_index_ == p.device && r->history_.in_ram(p.card)) {   // a history in RAM: no card has a part in it
                p.device = -1;
                break;
            }
    for (OldGpuQwen4Runtime* r = this; r != nullptr; r = r->next_.get()) {
        const core::OnDevice on(r->dev_index_);
        if (cudaStreamSynchronize(r->stream_) != cudaSuccess) return false;
    }
    return cell_copies_.run(all, to_host);
}

bool OldGpuQwen4Runtime::reset() {
    if (next_ != nullptr) {
        const core::OnDevice on(next_->dev_index_);
        if (!settle()) return false;
        if (!next_->reset()) {
            err_ = next_->err_;
            return false;
        }
    }
    const core::OnDevice on(dev_index_);
    core::RunningState s;
    running_state(s);
    leaving_.before_write(s.regions);
    for (const core::DeviceRegion& r : s.regions)
        if (const cudaError_t e = cudaMemsetAsync(r.dev, 0, r.bytes, stream_); e != cudaSuccess) {
            err_ = std::string("clearing the conversation state failed: ") + cuda_text(e);
            return false;
        }
    history_tokens_.clear();
    position_ = 0;
    pics_.clear();
    forget_cells(0);
    forget_context(0);
    forget_rows();
    return true;
}

/// The chunks a prompt of `tokens` is read in, by the times taken at the start; none (chunks of usual_rows_) for a prompt
/// that is a chunk or less, where longer ones save nothing, and where a card's speed is not known.
core::ChunkPlan OldGpuQwen4Runtime::plan_chunks(int64_t tokens) const {
    const core::CutPart &a = cut_.here, &b = cut_.there;
    const int64_t most = std::min(most_rows_, chunk_rows_ / kPieceRows * kPieceRows);
    if (tokens <= usual_rows_ + kPieceRows || most <= usual_rows_ || !(a.computing > 0.0) || (next_ != nullptr && !(b.computing > 0.0))) return {};
    // a chunk computes by its rows; its experts, nearly all of them from usual_rows_ on, come once
    const auto seconds = [](const core::CutPart& part) {
        return [part](int64_t rows) { return 1e-6 * std::max(part.computing * static_cast<double>(rows) / static_cast<double>(kSplitChunkRows), part.uploading); };
    };
    return core::chunk_plan(tokens, kPieceRows, usual_rows_, most, seconds(a), seconds(b));
}

/// All that is left when it fits: a few rows in a chunk of their own would have their experts uploaded again.
int OldGpuQwen4Runtime::next_rows(int64_t left) const {
    if (plan_.rows > 0) return static_cast<int>(plan_.next(left));
    const int64_t rows = feed_rows();
    return static_cast<int>(left <= std::min(chunk_rows_, rows + kPieceRows) ? left : rows);
}

bool OldGpuQwen4Runtime::feed(const int32_t* tokens, int n, bool prompt) {
    const core::OnDevice on(dev_index_);
    const bool unasked = unread_.take();
    const bool copy = !prompt && (again_ || n > kRowTokens);
    if (!cutting_ && !again_) cut_rows_ = 0;
    if (copy) {
        reading(n, true);
        if (!again_ && !(settle() && set_aside())) return false;
        if (!again_ && next_ != nullptr) {
            const core::OnDevice there(next_->dev_index_);
            if (!next_->set_aside()) {
                err_ = next_->err_;
                return false;
            }
        }
    }
    const bool read = prompt || copy;
    long_ = read && (rounded_ || n > kCpuRows);
    unread_.begin(unasked, prompt && long_, (next_ != nullptr ? *next_ : *this).last_layer());
    if (read_from_ < 0) read_from_ = position_;
    read_to_ = read ? std::max(position_ + n, std::min<int64_t>(read_from_ + reading_, o_.max_context)) : 0;
    written_ = prompt ? 0 : written_ + n;
    // a copy window is one of many in a row: the other card's help costs it more to set up than it saves
    helped_ = help_ != nullptr && next_ != nullptr && long_ && !copy && std::max<int64_t>(n, reading_) == n && n >= kReadAheadRows && one_sum(n);
    if ((!long_ || helped_) && !settle()) return false;
    if (next_ != nullptr && !next_->behind_.joinable()) next_->helped_ = helped_;
    if (helped_) {   // both cards' buffers at once: each lends its own while the other's layers run
        const core::OnDevice there(helper_->dev_index_);
        helper_->read_to_ = read_to_, helper_->written_ = written_;
        if (!helper_->ready_buffers(n, position_)) {
            err_ = helper_->err_;
            return false;
        }
    }
    for (OldGpuQwen4Runtime* r = this; r != nullptr; r = r->next_.get()) r->fed_chat_ = chat_, r->fed_slots_.clear();
    if (static_cast<int64_t>(history_tokens_.size()) < position_) {
        err_ = "internal: the conversation's tokens end before its position";
        return false;
    }
    history_tokens_.resize(static_cast<size_t>(position_));
    history_tokens_.insert(history_tokens_.end(), tokens, tokens + n);
    if (!note_pictures(position_, n, prompt)) return false;
    // A short part goes through the rows' path a few tokens at a time: one read of the weights serves them, where the
    // chunk's exact products take a token's time for each.
    OldGpuQwen4Runtime& last = next_ != nullptr ? *next_ : *this;
    const int piece = long_ || n + kRowTokens > std::min(piece_rows_, last.piece_rows_) ? n : std::min(n, kRowTokens);
    const int64_t from = position_;
    last.rows_at_ = 0;
    for (int done = 0; done < n; done += last_rows_) {
        last_rows_ = std::min(piece, n - done);
        // a failed feed leaves the position where it was
        bool ok = run_chunk(history_tokens_, last_rows_, position_, read);
        if (ok && piece < n && !(ok = last.set_rows_by(done, last_rows_))) err_ = last.err_;
        if (!ok) {
            position_ = from;
            return false;
        }
        position_ += last_rows_;
    }
    if (piece < n) last_rows_ = last.last_rows_ = n, last.rows_at_ = kRowTokens;
    copied_ = last.copied_ = copy;
    if (copy) {
        window_ = again_ ? 0 : n;
        if (again_) copy_again_ += n;
        else ++copy_windows_, copy_tokens_ += n;
    }
    if (!timing_ && prompt) report_host("prompt chunk");   // a reply's copy windows are told with the next prompt
    return !(copy && !again_ && o_.diag_copy_check) || read_whole_again(n);
}

/// A written token of each of several conversations in one pass: the products, the experts and the head take their rows together,
/// what works on a conversation's own memory takes them one after the other. A row's bits are those of its conversation's own feed.
bool OldGpuQwen4Runtime::feed_slots(std::span<const model::SlotRows> rows) {
    const core::OnDevice on(dev_index_);
    const int n = static_cast<int>(rows.size());
    bool fits = n >= 1 && n <= slots_rows();
    for (int i = 0; fits && i < n; ++i) {
        fits = rows[i].n == 1 && rows[i].slot >= 0 && rows[i].slot < static_cast<int>(chats_.size());
        for (int k = 0; fits && k < i; ++k) fits = rows[k].slot != rows[i].slot;
    }
    if (!fits) {
        err_ = "internal: a pass takes one token of each of up to " + std::to_string(slots_rows()) + " conversations";
        return false;
    }
    std::vector<ChatRow> pass;
    std::vector<std::array<int32_t, 3>> grams;
    std::vector<bool> asides;
    std::vector<int32_t> tokens;
    // each conversation as feed() leaves it before its chunk; its K/V first, for that may move the experts
    for (const model::SlotRows& row : rows) {
        if (!select(row.slot) || !settle()) return false;
        const size_t p = static_cast<size_t>(position_);
        if (history_tokens_.size() < p) {
            err_ = "internal: the conversation's tokens end before its position";
            return false;
        }
        cut_rows_ = window_ = 0;
        long_ = copied_ = false;
        if (read_from_ < 0) read_from_ = position_;
        read_to_ = 0;
        ++written_;
        history_tokens_.resize(p);
        history_tokens_.push_back(row.tokens[0]);
        for (OldGpuQwen4Runtime* r = this; r != nullptr; r = r->next_.get()) {
            const core::OnDevice there(r->dev_index_);
            r->read_to_ = read_to_, r->written_ = written_, r->long_ = r->copied_ = false;
            if (r->ready_buffers(1, position_)) continue;
            if (r != this) err_ = r->err_;
            return false;
        }
        pass.push_back({row.slot, position_});
        grams.push_back({p >= 2 ? history_tokens_[p - 2] : -1, p >= 1 ? history_tokens_[p - 1] : -1, row.tokens[0]});
        asides.push_back(std::exchange(aside_next_, false));
        tokens.push_back(row.tokens[0]);
    }
    for (OldGpuQwen4Runtime* r = this; r != nullptr; r = r->next_.get()) {
        r->together_ = pass, r->fed_chat_ = -1, r->fed_slots_.clear(), (void) r->unread_.take();
        for (const ChatRow& row : pass) r->fed_slots_.push_back(row.slot);
        r->last_rows_ = n, r->rows_at_ = 0, r->helped_ = false;
    }
    const auto run = [&] {
        for (int i = 0; i < n; ++i)
            if (!embed_row(tokens[static_cast<size_t>(i)], h_emb_ + i * gm_.n_embd, err_)) return false;
        chunk_tokens_ = tokens;
        beside_ = nullptr;
        if (has_ple_) beside_ = [this, &grams] { return prompt_rows_.name(grams), true; };
        return run_stage(n, pass.back().pos, false);
    };
    const bool ok = run() && settle();
    beside_ = nullptr;
    for (OldGpuQwen4Runtime* r = this; r != nullptr; r = r->next_.get()) r->together_.clear();
    for (int i = 0; ok && i < n; ++i) {
        if (!select(rows[i].slot)) return false;
        ++position_;
        for (OldGpuQwen4Runtime* r = this; asides[static_cast<size_t>(i)] && r != nullptr; r = r->next_.get()) {
            const core::OnDevice there(r->dev_index_);
            if (r->set_aside()) continue;
            if (r != this) err_ = r->err_;
            return false;
        }
    }
    return ok;
}

/// --diag-copy-check: the whole window is put back and read again, which must give the same bits.
bool OldGpuQwen4Runtime::read_whole_again(int n) {
    std::vector<float> first, second;
    const int64_t from = position_ - n;
    const std::vector<int32_t> all(history_tokens_.begin() + from, history_tokens_.begin() + position_);
    if (!logits_alone(n - 1, first) || !settle() || !put_back()) return false;
    if (next_ != nullptr) {
        const core::OnDevice on(next_->dev_index_);
        if (!next_->put_back()) {
            err_ = next_->err_;
            return false;
        }
    }
    restored(from);
    again_ = true;
    const bool ok = feed(all.data(), n, false);
    again_ = false;
    if (!ok || !logits_alone(n - 1, second)) return false;
    copy_again_ -= n;
    window_was_ = window_ = n;
    told_check(n, first, second);
    return true;
}

model::ModelSession::ExpertCounts OldGpuQwen4Runtime::expert_counts() const {
    model::ModelSession::ExpertCounts c;
    c.hits = routed_card_;
    c.lookups = routed_;
    c.offloaded = routed_link_;
    if (next_ == nullptr) return c;
    const auto there = next_->expert_counts();
    c.hits += there.hits;
    c.lookups += there.lookups;
    c.offloaded += there.offloaded;
    return c;
}

std::vector<model::ModelSession::CardExperts> OldGpuQwen4Runtime::card_experts() const {
    std::vector<model::ModelSession::CardExperts> all = {{.device = dev_index_}};
    for (int64_t s = 0; s < tier_.slots(); ++s) {   // places lent to a long chunk, or empty after it, hold none
        if (!heat_.taken(s)) continue;
        ++all[0].slots;
        all[0].bytes += static_cast<uint64_t>(tier_.bytes_of(s + 1) - tier_.bytes_of(s));
    }
    if (next_ != nullptr) all.push_back(next_->card_experts().front());
    return all;
}

/// The block drafter's context is kept up only while it drafts.
double OldGpuQwen4Runtime::draft_gain() const {
    const OldGpuQwen4Runtime* last = this;
    while (last->next_ != nullptr) last = last->next_.get();
    return last->block_ != nullptr ? kDraftGain : 0.0;
}

double OldGpuQwen4Runtime::off_card_expert_share() const {
    int64_t all = 0, placed = 0;
    for (const OldGpuQwen4Runtime* r = this; r != nullptr; r = r->next_.get()) {
        all += (r->hi_ - r->lo_) * r->gm_.n_expert;
        placed += r->places_;
    }
    return all > 0 ? std::clamp(static_cast<double>(all - placed) / static_cast<double>(all), 0.0, 1.0) : 0.0;
}

std::vector<model::ModelSession::CardKv> OldGpuQwen4Runtime::card_kv() const {
    std::vector<model::ModelSession::CardKv> all = {{dev_index_, kv_bytes_ + kv_.backing()}};
    for (size_t k = 0; k < chats_.size(); ++k)
        if (static_cast<int>(k) != chat_) all[0].bytes += chats_[k].kv.backing();
    if (next_ != nullptr) all.push_back(next_->card_kv().front());
    return all;
}

model::WeightPlaces OldGpuQwen4Runtime::weight_places() const {
    model::WeightPlaces w;
    w.experts_vram = experts_on_card_;
    w.experts_ram = ram_.bytes();
    w.experts_file = experts_in_file_;
    w.trunk_host = static_cast<uint64_t>(embed_rows_) * static_cast<uint64_t>(embed_row_bytes_);
    if (next_ == nullptr) return w;
    const model::WeightPlaces there = next_->weight_places();
    w.experts_vram += there.experts_vram;
    w.experts_ram += there.experts_ram;
    w.experts_file += there.experts_file;
    return w;
}

/// Opens the card's stream, checks the request and reads the pack's tables.
bool OldGpuQwen4Runtime::start() {
    dev_index_ = device_.caps().device_index;
    const core::OnDevice on(dev_index_);
    if (const cudaError_t e = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking); e != cudaSuccess) {
        stream_ = nullptr;
        err_ = std::string("cannot create stream: ") + cuda_text(e);
        return false;
    }
    for (cudaEvent_t* event : {&routed_ready_, &layers_done_})
        if (const cudaError_t e = cudaEventCreateWithFlags(event, cudaEventDisableTiming); e != cudaSuccess) {
            err_ = std::string("cannot create event: ") + cuda_text(e);
            return false;
        }
    if (const cudaError_t e = side_.open(); e != cudaSuccess) return err_ = std::string("cannot create the side queues: ") + cuda_text(e), false;
    timing_ = basalt::core::diagnostics().decode_timing;
    half_cores_ = core::device_tensor_cores();
    side_use_ = basalt::oldgpu::side_use(o_.side_queues, device_.caps().cc_major, half_cores_);
    return parse_pack();
}

/// The bytes of every layer's weights beside its experts, and of the output's with the draft layer's.
void OldGpuQwen4Runtime::count_dense(std::vector<double>& layers, double& head) const {
    for (const auto& [name, row] : dense_rows_) {
        const auto native = meta_tensors_.find(name);
        const double bytes = static_cast<double>(row.dst_bytes > 0 ? row.dst_bytes : native != meta_tensors_.end() ? native->second.bytes : 0);
        int layer = -1;
        if (std::sscanf(name.c_str(), "blk.%d.", &layer) == 1 && layer >= 0 && layer < gm_.n_layers) layers[static_cast<size_t>(layer)] += bytes;
        else if (name.rfind("output", 0) == 0) head += bytes;
    }
    if (uint64_t bytes = 0; !o_.mtp.empty() && platform::file_size(o_.mtp, bytes)) head += static_cast<double>(bytes - basalt::oldgpu::BlockPack::host_bytes(o_.mtp));
}

/// Every layer as a cut counts it, and in `head` the output head's bytes with the drafter's.
std::vector<core::CutLayer> OldGpuQwen4Runtime::cut_layers(double& head) const {
    std::vector<core::CutLayer> layers(static_cast<size_t>(gm_.n_layers));
    std::vector<double> dense(layers.size(), 0.0);
    count_dense(dense, head);
    for (size_t l = 0; l < layers.size(); ++l)
        layers[l] = {dense[l], static_cast<double>(expert_layers_[l].blob_bytes) * static_cast<double>(gm_.n_expert)};
    return layers;
}

/// One card's times for a chunk of kSplitChunkRows rows, taken only where a prompt could have a longer chunk than the usual
/// ones and the card does not hold every expert; else without times.
core::CutPart OldGpuQwen4Runtime::one_card() {
    size_t free = 0, total = 0;
    double need = 0.0;
    const std::vector<core::CutLayer> layers = cut_layers(need);
    if (core::gpu_mem_info(&free, &total) != cudaSuccess) return {};
    const double room = static_cast<double>(free) - need;   // beside the head
    for (const core::CutLayer& l : layers) need += l.dense + l.experts;
    if (o_.max_context <= kChunkRows + kPieceRows || static_cast<double>(free) >= need) return {};
    const double speed = layer_speed(product_speed(), head_speed()) / static_cast<double>(kSplitChunkRows), link = link_speed();
    if (!(speed > 0.0) || !(link > 0.0)) return {};
    return core::cut_part(layers, 0, static_cast<int>(layers.size()), {room, speed, link});
}

/// The most rows a chunk may have: from as many on as a card computes while the experts it lacks arrive, longer chunks save
/// nothing, and by the same times one of so many takes no longer than one of kChunkRows, which waits for those experts too.
/// Beyond kChunkRows only with RAM to spare, since a row's tables are page-locked.
int64_t OldGpuQwen4Runtime::longest_chunk(const RamRoom& ram, uint64_t experts) const {
    double rows = 0.0;
    for (const core::CutPart& part : {cut_.here, cut_.there})
        if (part.computing > 0.0) rows = std::max(rows, static_cast<double>(kSplitChunkRows) * part.uploading / part.computing);
    const int64_t hidden = std::min(static_cast<int64_t>(std::ceil(rows / static_cast<double>(kPieceRows))) * kPieceRows, o_.max_context);
    if (hidden <= kChunkRows || !ram.known || ram.room < experts) return kChunkRows;
    const uint64_t row = host_row_bytes(gm_.n_embd, gm_.n_expert, gm_.n_expert_used, has_ple_);
    return std::min<int64_t>(hidden, kChunkRows + static_cast<int64_t>((ram.room - experts) / row) / kPieceRows * kPieceRows);
}

/// Where a split cuts the layers: gpu-share's part of them, or where core::layer_cut() puts it.
core::LayerCut OldGpuQwen4Runtime::split_layer(core::CutCard here, core::CutCard there) const {
    int64_t from = gm_.ple_layer + 1, to = gm_.n_layers;   // the n-gram rows are gathered on the first card
    const model::GpuCards& g = o_.gpus;
    if (g.diag_cut > 0 || !g.given.empty()) {
        const int64_t cut = g.diag_cut > 0 ? g.diag_cut : std::llround(g.given.front() * static_cast<double>(gm_.n_layers));
        from = std::clamp<int64_t>(cut, from, to - 1), to = from + 1;
    }
    double head = 0.0, head_here = 0.0;
    std::vector<core::CutLayer> layers = cut_layers(head);
    // the K/V of the whole context, unless --kv-resident keeps it in RAM: it takes experts' places as a chat grows
    const QsaKvMode kv = o_.kv == "int8" ? QsaKvMode::INT8 : QsaKvMode::F16;
    for (int64_t l = gm_.qsa_interval - 1; o_.kv_resident <= 0 && l < gm_.n_layers; l += gm_.qsa_interval)
        layers[static_cast<size_t>(l)].grows = static_cast<double>(History::bytes(qsa_shape(), kv, o_.max_context));
    constexpr double kOwn = 1073741824.0;   // about what a card takes beside all that: the kernels, the stages' buffers, the recurrent states and their copy
    uint64_t largest = 0;
    for (const ExpertLayoutRow& ex : expert_layers_) largest = std::max(largest, ex.blob_bytes);
    here.keeps = there.keeps = static_cast<double>(static_cast<uint64_t>(std::max(0, o_.vram_reserve_mib)) << 20) + kOwn +
                               static_cast<double>(chunk_buffers(nullptr, kSplitChunkRows + kPieceRows, kStreamParts).bytes + static_cast<uint64_t>(kStreamParts * kStreamBlobs) * largest);
    if (const auto w = meta_tensors_.find("output.weight"); w != meta_tensors_.end())
        head_here = static_cast<double>(head_rows_ * w->second.row_bytes);
    here.room -= head_here;
    there.room -= head - head_here;
    return core::layer_cut(layers, here, there, static_cast<int>(from), static_cast<int>(to), core::kCutNear);
}

int OldGpuQwen4Runtime::run(std::unique_ptr<OldGpuQwen4Runtime> next, int64_t vram_context) {
    const auto fail = [&](int code, const std::string& why) {
        basalt::log::error("basalt generate", "old-GPU Qwen4 runtime: %s", why.c_str());
        return code;
    };
    // Lookup windows are the default where a card run gave plain decode's text, a gain on repeated text and no loss beyond
    // 1 % on new text: Qwen4-35B-A3B on one card (RTX 3070, RTX 2070, GTX 1080, RTX 2080 Ti) and on two, and Flash-Next on
    // two (both RTX 3070 + RTX 2070 SUPER). Flash-Next on one card stays plain until it has such a run of its own
    const int shape = shape_of(gm_);
    lookup_measured_ = shape == kA3bShape || (shape == kFlashShape && next != nullptr);
    if (!validate_request()) return fail(2, err_);
    if (o_.spec_oracle.empty() && o_.spec == 0 && (!o_.mtp.empty() || (lookup_drafts() && !o_.spec_given))) o_.spec = kRowTokens;
    windows_ = o_.spec > 1;
    keeps_before_ = windows_ || (o_.serve && o_.prompt_cache > 0 && o_.prompt_cache_every > 0);
    if (next != nullptr) next->windows_ = windows_, next->keeps_before_ = keeps_before_;
    if (!start()) return fail(1, err_);
    if (next != nullptr) {
        if (!next->start()) return fail(1, next->err_);
        size_t here = 0, there = 0, total = 0;
        cudaError_t e = core::gpu_mem_info(&here, &total);
        const core::OnDevice on(next->dev_index_);
        if (e == cudaSuccess) e = core::gpu_mem_info(&there, &total);
        if (e != cudaSuccess) return fail(1, "cannot read the cards' free memory");
        fp32_attention_ = next->fp32_attention_ = !core::devices_tensor_cores({dev_index_, next->dev_index_});   // the layers' bits do not go by the cut
        half_cores_ = next->half_cores_ = !fp32_attention_;
        const double head_here = head_speed(), head_there = next->head_speed();
        const int64_t head_rows = split_head(*next, head_here, head_there);
        const core::CutCard first{static_cast<double>(here), layer_speed(product_speed(), head_here), link_speed()};
        const core::CutCard second{static_cast<double>(there), next->layer_speed(next->product_speed(), head_there), next->link_speed()};
        constexpr double kRows = static_cast<double>(kSplitChunkRows);
        cut_ = split_layer({first.room, first.speed / kRows, first.link}, {second.room, second.speed / kRows, second.link});
        hi_ = next->lo_ = cut_.first;
        two_cards_ = "split:" + std::to_string(cut_.first) + "/" + std::to_string(gm_.n_layers);
        basalt::log::info("basalt generate", "layers below %lld on CUDA%d, the others on CUDA%d (a layer and prompt token takes %.1f and %.1f us, links %.2f and %.2f GB/s)", static_cast<long long>(hi_), dev_index_, next->dev_index_,
                          1.0 / first.speed, 1.0 / second.speed, 1e-3 * first.link, 1e-3 * second.link);
        if (cut_.other > 0)
            basalt::log::info("basalt generate", "the cut below layer %d takes %.1f ms and the one below %d %.1f ms, with %.0f and %.0f MiB free", cut_.first, 1e-3 * cut_.pace, cut_.other, 1e-3 * cut_.other_pace,
                              first.room / 1048576.0, second.room / 1048576.0);
        if (head_rows > 0) basalt::log::info("basalt generate", "output head: tokens below %lld on CUDA%d, the others on CUDA%d", static_cast<long long>(head_rows), dev_index_, next->dev_index_);
    } else {
        cut_.here = one_card();
    }
    if (o_.prompt_attention == "fast" && !half_cores_)
        basalt::log::info("basalt generate", "--prompt-attention fast changes nothing in this run: a GTX card computes the prompt's attention in FP32, and so does an RTX card beside one");
    if (attention_once()) {
        rounding_ = "prompt-attention";
        basalt::log::info("basalt generate", "--prompt-attention %s: a long prompt's attention rounds queries and softmax weights to FP16 once; accurate keeps two halves of each", o_.prompt_attention.c_str());
    }
    if (o_.products_fast && !half_cores_) basalt::log::info("basalt generate", "--prompt-products fast changes nothing in this run: it is for runs whose cards are all RTX");
    if (products_fast()) rounding_ = "prompt-products";
    // one arithmetic for the run: every card and the CPU have the same bits
    rows_int16_ = shape::rows_in_int16(o_.row_inputs, gm_.ssm_v_heads, next != nullptr ? std::min(device_.caps().cc_major, next->device_.caps().cc_major) : device_.caps().cc_major);
    if (next != nullptr) next->rows_int16_ = rows_int16_;
    if (rows_int16_) {
        rounding_ += rounding_.empty() ? "row-inputs" : ",row-inputs";
        int64_t n = 0;
        for (int64_t l = 0; l < gm_.n_layers; ++l) n += experts_int16(l);
        basalt::log::info("basalt generate", "--row-inputs %s: a few tokens' large products read their inputs in 16 bits, and the experts' of %lld of %lld layers%s",
                          o_.row_inputs.c_str(), static_cast<long long>(n), static_cast<long long>(gm_.n_layers),
                          n == gm_.n_layers ? "" : !basalt::platform::cpu_has_avx2() ? " (this CPU lacks AVX2, so they stay in FP32)" : " (the others are of a type without such a product)");
    } else if (o_.row_inputs == "auto") {
        basalt::log::info("basalt generate", "--row-inputs auto: this run keeps FP32 inputs, for %s", shape::rows_in_int16("auto", gm_.ssm_v_heads, 8)
                              ? "16 bits were measured faster only with RTX 30 cards alone" : "the accuracy of 16 bits is not measured for this model");
    }
    if (!place_history(next.get(), vram_context)) return fail(2, err_);
    if (o_.batch > 1 && (history_cells_ > 0 || (next != nullptr && next->history_cells_ > 0)))
        return fail(2, "--max-running " + std::to_string(o_.batch) + ": the K/V of " + std::to_string(o_.max_context) +
                           " tokens does not fit the cards, and only one conversation can keep it in RAM: a lower --max-context or --kv int8 takes less");
    // a K/V in RAM is locked by now, so what is free from here on is the experts' and the conversations'
    const uint64_t all = experts_bytes() + (next != nullptr ? next->experts_bytes() : 0);
    // with --vision the tower's weights are page-locked after the experts (open_pictures): counted here as the start's plan counts them
    const RamRoom ram = ram_for_experts(o_, gm_, all, o_.vision_in_engine ? model_file_.range("vision/mmproj").bytes : 0);
    ram_whole_ = ram.experts >= all;
    ram_held_ = ram.experts > 0;
    if (ram.known && (ram_whole_ || !ram_held_))   // else hold_rest() says what the shortage comes to
        basalt::log::info("basalt generate", "RAM has room for %.2f GiB of the %.2f GiB of experts%s: %s", static_cast<double>(ram.room) / 1073741824.0,
                          static_cast<double>(all) / 1073741824.0, ram.experts < ram.room && !ram.mapped ? ", --resident-budget-gib allows less" : "",
                          ram_whole_ ? "all are held there" : ram.mapped ? "--mmap-experts leaves them in the file" : "those that no card has come first");
    most_rows_ = longest_chunk(ram, all);
    if (next != nullptr) {
        next->ram_whole_ = ram_whole_, next->ram_held_ = ram_held_, next->most_rows_ = most_rows_;
        if (ram_held_ && gm_.n_expert >= kHelpedExperts && half_cores_) open_help(*next), next->open_help(*this);   // a helper copies from RAM alone
        const core::OnDevice on(next->dev_index_);
        if (!next->load_plans()) return fail(1, next->err_);
    }
    if (!load_plans()) return fail(1, err_);
    if (head_short_.is_open() || (next != nullptr && next->head_short_.is_open())) rounding_ += rounding_.empty() ? "head-shortlist" : ",head-shortlist";
    usual_rows_ = std::min(kChunkRows, chunk_rows_);
    // the copies come from the server's lookup in the conversation: without it nothing proposes one, and nothing rounds more
    if (windows_ && o_.serve && o_.suffix_draft > 0) copy_rows_ = static_cast<int>(std::min<int64_t>(o_.copy_window, usual_rows_));
    if (o_.copy_window > 0 && o_.serve && o_.suffix_draft <= 0)
        basalt::log::info("basalt generate", "--copy-window does nothing here: the lookup in the conversation is off (--suffix-draft 0)");
    if (lookup_held()) rounding_ += rounding_.empty() ? "copy-window" : ",copy-window";
    if (next != nullptr) {
        chunk_rows_ = next->chunk_rows_ = std::min(chunk_rows_, next->chunk_rows_);
        usual_rows_ = std::min(kSplitChunkRows, chunk_rows_);
        if (!next->allocate_host_tables()) return fail(1, next->err_);
    }
    if (!allocate_host_tables() || !hold_rest(next.get())) return fail(1, err_);
    std::string longer;
    if (const int64_t most = std::min(most_rows_, chunk_rows_ / kPieceRows * kPieceRows); cut_.here.computing > 0.0 && most > usual_rows_) {
        char text[200];
        std::snprintf(text, sizeof text, ", up to %lld where longer ones are sooner done (%lld rows take CUDA%d %.2f s, its experts %.2f s to arrive", static_cast<long long>(most),
                      static_cast<long long>(kSplitChunkRows), dev_index_, 1e-6 * cut_.here.computing, 1e-6 * cut_.here.uploading);
        longer = text;
        if (next != nullptr) std::snprintf(text, sizeof text, "; CUDA%d %.2f and %.2f s", next->dev_index_, 1e-6 * cut_.there.computing, 1e-6 * cut_.there.uploading), longer += text;
        longer += ")";
    }
    basalt::log::info("basalt generate", "prompt chunks of %lld rows%s", static_cast<long long>(usual_rows_), longer.c_str());
    if (next != nullptr && gm_.n_expert >= kHelpedExperts) settle_help(*next);
    next_ = std::move(next);
    if (o_.serve) return serve(o_, model_file_, gm_, *this, *this, static_cast<int>(chats_.size()));
    return generate();
}

// ---- pictures

bool OldGpuQwen4Runtime::open_pictures() {
    const unsigned cores = std::thread::hardware_concurrency();
    std::string why;
    if (!pictures_.open(model_file_.range("vision/mmproj"), "qwen3vl_merger", static_cast<int>(gm_.n_embd), true,
                        static_cast<int>(std::max(1u, cores / 2)), why)) {
        err_ = "--vision: " + why;
        return false;
    }
    basalt::log::info("basalt generate", "pictures: the vision tower waits in RAM (%.2f GiB page-locked), a picture borrows its room from the experts",
                      static_cast<double>(pictures_.host_bytes()) / 1073741824.0);
    return true;
}

/// The tier's last places for the encoder, their experts off the card; null when they are too few.
uint8_t* OldGpuQwen4Runtime::lend_region(uint64_t bytes) {
    end_region();
    if (!tier_.valid() || !end_loan() || !drain() || !uploads_.collect(true, err_)) return nullptr;
    if (const cudaError_t e = flights_.settle(); e != cudaSuccess) return nullptr;
    int64_t from = places_;
    while (from >= 0 && static_cast<uint64_t>(tier_.bytes_of(places_) - tier_.bytes_of(from)) < bytes) --from;
    if (from < 0) return nullptr;
    heat_.lend(from);
    region_lent_ = true;
    return tier_.device_slot(static_cast<int32_t>(from));
}

/// The places are the experts' again, empty until one misses.
void OldGpuQwen4Runtime::end_region() {
    if (!region_lent_) return;
    pictures_.done();
    region_lent_ = false;
    heat_.reclaim(0, places_);
}

void OldGpuQwen4Runtime::pictures_done() {
    const core::OnDevice on(dev_index_);
    end_region();
}

bool OldGpuQwen4Runtime::encode_canvas(const std::vector<float>& patches, basalt::vision::Size canvas, std::vector<float>& rows) {
    if (!pictures_.opened()) {
        err_ = "this engine encodes no pictures itself: start it with --vision dynamic";
        return false;
    }
    const core::OnDevice on(dev_index_);
    if (!settle()) return false;
    std::string why;
    if (pictures_.encode(patches, canvas, [this](uint64_t bytes) { return lend_region(bytes); }, rows, why)) return true;
    end_region();
    err_ = why;
    return false;
}

bool OldGpuQwen4Runtime::encode_picture(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    namespace vision = basalt::vision;
    vision::Image img;
    std::vector<uint8_t> alpha;
    if (!vision::decode_image(data, bytes, img, err_, vision::kMaxImagePixels, &alpha)) return false;
    vision::over_white(img, alpha);
    const vision::Geometry geo = vision_geometry();
    const vision::Size sz = vision::fit_size(img.w, img.h, geo);
    std::vector<float> planar, patches;
    vision::normalize_planar(vision::to_canvas(img, sz), planar);
    vision::patchify(planar, sz, geo, patches);
    if (!encode_canvas(patches, sz, rows)) return false;
    n_rows = static_cast<int>(rows.size() / static_cast<size_t>(gm_.n_embd));
    grid = {sz.w / (geo.patch * geo.merge), sz.h / (geo.patch * geo.merge)};
    return true;
}

bool OldGpuQwen4Runtime::encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) {
    return encode_canvas(patches, basalt::vision::Size{w, h}, rows);
}

/// The pictures of a feed of `n` tokens from `from` on: what stood there before is gone, and the read's pictures that
/// start in it join the conversation.
bool OldGpuQwen4Runtime::note_pictures(int64_t from, int n, bool prompt) {
    drop_pictures(from);
    if (!prompt) return true;
    for (const model::PrefillImageSpan& sp : spans_) {
        if (sp.pos < from || sp.pos >= from + n || sp.n_rows <= 0) continue;
        if (static_cast<int>(pics_.size()) >= kMostPictures) {
            err_ = "the conversation holds " + std::to_string(kMostPictures) + " pictures already";
            return false;
        }
        pics_.push_back({static_cast<int32_t>(sp.pos), sp.n_rows, sp.grid.nx, sp.grid.ny});
    }
    return true;
}

/// The row that stands at `cell` in place of its token's embedding, null for a text cell.
const float* OldGpuQwen4Runtime::picture_row(int64_t cell) const {
    for (const model::PrefillImageSpan& sp : spans_)
        if (cell >= sp.pos && cell < sp.pos + sp.n_rows && sp.rows != nullptr) return sp.rows + (cell - sp.pos) * gm_.n_embd;
    return nullptr;
}

/// The table's rows below `to` are this card's pictures': the rows from the first cell that another list placed
/// otherwise are made again, a step ahead, and without pictures the rows are as built again.
bool OldGpuQwen4Runtime::place_rows(int64_t to) {
    if (pics_.empty() && table_pics_.empty()) return true;
    size_t same = 0;
    while (same < pics_.size() && same < table_pics_.size() && pics_[same] == table_pics_[same]) ++same;
    if (same < pics_.size() || same < table_pics_.size()) {
        int64_t first = max_pos_;
        if (same < pics_.size()) first = std::min<int64_t>(first, pics_[same].start);
        if (same < table_pics_.size()) first = std::min<int64_t>(first, table_pics_[same].start);
        good_to_ = std::min(good_to_, first);
        table_pics_ = pics_;
    }
    // a drafter's cells lie past the chunk's
    const int64_t from = good_to_, need = std::min(max_pos_, to + kRowTokens * 4);
    if (!pics_.empty() && from >= need) return true;
    const int64_t end = pics_.empty() ? dirty_to_ : std::min(max_pos_, need + kTableStep);
    const size_t half = static_cast<size_t>(gm_.n_rot / 2);
    if (end > from) {
        cos_rows_.resize(static_cast<size_t>(end - from) * half);
        sin_rows_.resize(cos_rows_.size());
        std::vector<int64_t> at(static_cast<size_t>(end - from) * 3);
        basalt::oldgpu::picture_positions(pics_, from, end, at.data());
        for (int64_t c = 0; c < end - from; ++c) {
            const size_t row = static_cast<size_t>(c) * half;
            for (size_t i = 0; i < half; ++i) {
                const size_t src = static_cast<size_t>(std::min<int64_t>(at[static_cast<size_t>(c) * 3 + i % 3], max_pos_ - 1)) * half + i;
                cos_rows_[row + i] = h_cos_[src];
                sin_rows_[row + i] = h_sin_[src];
            }
        }
        const size_t bytes = cos_rows_.size() * sizeof(float);
        if (!copy_h2d_async(d_cos_ + static_cast<size_t>(from) * half, cos_rows_.data(), bytes, "rope rows of the pictures") ||
            !copy_h2d_async(d_sin_ + static_cast<size_t>(from) * half, sin_rows_.data(), bytes, "rope rows of the pictures"))
            return false;
    }
    if (pics_.empty()) good_to_ = max_pos_, dirty_to_ = 0;
    else good_to_ = end, dirty_to_ = std::max(dirty_to_, end);
    return true;
}

/// One prompt and its reply (the command line without --serve).
int OldGpuQwen4Runtime::generate() {
    std::vector<int32_t> prompt(o_.tokens.begin(), o_.tokens.end());
    // each --image's rows go before the token at its --image-at, the picture's token at their positions
    std::vector<std::vector<float>> seen(o_.images.size());
    std::vector<model::PrefillImageSpan> spans;
    if (o_.images.size() != o_.image_at.size()) {
        basalt::log::error("basalt generate", "every --image needs an --image-at");
        return 2;
    }
    for (size_t i = 0, added = 0; i < o_.images.size(); ++i) {
        std::vector<uint8_t> bytes;
        std::string why;
        int n = 0;
        model::ImageGrid grid;
        const int64_t at = o_.image_at[i];
        if (at < 0 || at >= static_cast<int64_t>(o_.tokens.size()) || (i > 0 && at < o_.image_at[i - 1])) {
            basalt::log::error("basalt generate", "--image-at must rise and stay inside the prompt");
            return 2;
        }
        if (!core::read_range(core::FileRange(o_.images[i]), bytes, why) || !encode_picture(bytes.data(), bytes.size(), seen[i], n, grid)) {
            basalt::log::error("basalt generate", "%s: %s", o_.images[i].c_str(), why.empty() ? err_.c_str() : why.c_str());
            return 1;
        }
        prompt.insert(prompt.begin() + static_cast<ptrdiff_t>(at + added), static_cast<size_t>(n), picture_token());
        spans.push_back({at + static_cast<int64_t>(added), seen[i].data(), n, grid});
        added += static_cast<size_t>(n);
    }
    pictures_done();
    pictures(spans);
    const int64_t n_prompt = static_cast<int64_t>(prompt.size());
    const auto t0 = std::chrono::steady_clock::now();
    stage_t0_ = t0;
    std::FILE* diag_logits = nullptr;
    struct DiagLogitsGuard {
        std::FILE* f = nullptr;
        ~DiagLogitsGuard() {
            if (f != nullptr) std::fclose(f);
        }
    } diag_guard;
    if (!o_.diag_logits.empty()) {
        diag_guard.f = basalt::platform::open_file_utf8(o_.diag_logits, "wb");
        if (diag_guard.f == nullptr) {
            basalt::log::error("basalt generate", "old-GPU Qwen4 runtime: cannot open --diag-logits %s",
                               o_.diag_logits.c_str());
            return 1;
        }
        diag_logits = diag_guard.f;
    }
    std::vector<int64_t> oracle;
    if (const auto code = program::cli::load_spec_oracle(o_.spec_oracle, oracle)) return *code;
    std::vector<float> row_logits;
    auto write_diag_logits = [&](int row) -> bool {
        if (diag_logits == nullptr) return true;
        if (!logits(row, row_logits) || std::fwrite(row_logits.data(), sizeof(float), row_logits.size(), diag_logits) != row_logits.size()) {
            basalt::log::error("basalt generate", "old-GPU Qwen4 runtime: writing --diag-logits failed");
            return false;
        }
        return true;
    };
    reading(n_prompt, n_prompt > kExactRows);
    coming({prompt.data(), static_cast<size_t>(n_prompt)});
    for (int64_t p0 = 0; p0 < n_prompt;) {
        const int rows = next_rows(n_prompt - p0);
        if (!feed(prompt.data() + p0, rows, true)) {
            basalt::log::error("basalt generate", "old-GPU Qwen4 runtime: prompt chunk at %lld: %s",
                               static_cast<long long>(p0), err_.c_str());
            return 1;
        }
        p0 += rows;
    }
    coming({});
    const int prompt_row = last_rows_ - 1;
    int32_t next = -1;
    if (!likeliest(prompt_row, next)) {
        basalt::log::error("basalt generate", "old-GPU Qwen4 runtime: head: %s", err_.c_str());
        return 1;
    }
    if (!write_diag_logits(prompt_row)) return 1;
    const auto t_prompt = std::chrono::steady_clock::now();
    const auto read = expert_counts();
    report_stages("prompt", n_prompt);
    if (next_ != nullptr) next_->report_stages("prompt, second card", n_prompt);
    const double prefill_ms = std::chrono::duration<double, std::milli>(t_prompt - t0).count();

    std::vector<int64_t> produced;
    kernels::SamplerParams sampling;
    sampling.greedy = o_.greedy;
    sampling.temperature = o_.temperature;
    sampling.top_k = o_.top_k;
    sampling.top_p = o_.top_p;
    sampling.seed = o_.seed;
    const auto sample = [&](int row, int32_t& token) {
        sampling.counter = produced.size();
        if (!model::draw_short(*this, row, sampling, {}, token, err_)) return false;
        return token >= 0 || (logits(row, row_logits) && model::sample_host(row_logits.data(), static_cast<int>(n_vocab_), sampling, {}, token, err_));
    };
    if (!sample(prompt_row, next)) {
        basalt::log::error("basalt generate", "old-GPU Qwen4 runtime: sample: %s", err_.c_str());
        return 1;
    }
    produced.push_back(next);
    int64_t windows = 0, drafts = 0, drafts_kept = 0;
    spec::DraftPolicy policy(kRowTokens, 0.03, !o_.reproducible, 1.0, draft_gain());
    policy.whole_tiles_above(every_window_to());
    int32_t ids[kRowTokens] = {};
    float chance[kRowTokens] = {};
    int made = 0;   // drafts for the next window
    const auto need = [&](int j, int n) { return policy.may_verify(chance, j - 1, n); };
    const auto draft_ahead = [&]() {
        const int64_t room = std::min(o_.max_new - static_cast<int64_t>(produced.size()), o_.max_context - position_) - 1;
        if (draft(static_cast<int32_t>(produced.back()), static_cast<int>(std::min<int64_t>(policy.drafts(window_rows() - 1, window_rows() - 1), room)), need, ids, chance, made)) return true;
        basalt::log::error("basalt generate", "old-GPU Qwen4 runtime: draft: %s", err_.c_str());
        return false;
    };
    const bool drafting = this->drafts() && oracle.empty() && window_rows() > 1;
    bool stop = o_.stop_eos && std::find(o_.eos_ids.begin(), o_.eos_ids.end(), static_cast<int64_t>(next)) != o_.eos_ids.end();

    if (drafting && !stop && !draft_ahead()) return 1;
    while (!stop && static_cast<int64_t>(produced.size()) < o_.max_new) {
        const auto t_round = std::chrono::steady_clock::now();
        const int64_t pos = position_;
        if (pos >= o_.max_context) {
            basalt::log::error("basalt generate", "old-GPU Qwen4 runtime: ran out of context at position %lld",
                               static_cast<long long>(pos));
            return 2;
        }
        // the last token, then drafts of those after it
        int32_t window[kRowTokens] = {static_cast<int32_t>(produced.back())};
        const bool drafted = made > 0;
        int rows = drafted ? policy.window(chance, made) : 1;
        if (!oracle.empty())
            rows = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>({window_rows(), o_.max_context - pos, o_.max_new - static_cast<int64_t>(produced.size()),
                                                                            static_cast<int64_t>(oracle.size() - produced.size()) + 1})));
        for (int r = 1; r < rows; ++r) {
            window[r] = oracle.empty() ? ids[r - 1] : static_cast<int32_t>(oracle[produced.size() + static_cast<size_t>(r) - 1]);
            if (o_.spec_corrupt > 0 && (drafts + r) % o_.spec_corrupt == 0) window[r] = static_cast<int32_t>((window[r] + 1) % n_vocab_);
        }
        if (!feed(window, rows, false)) {
            basalt::log::error("basalt generate", "old-GPU Qwen4 runtime: decode at %lld: %s",
                               static_cast<long long>(pos), err_.c_str());
            return 1;
        }
        int kept = 0;
        do {
            if (!write_diag_logits(kept)) return 1;
            if (!sample(kept, next)) {
                basalt::log::error("basalt generate", "old-GPU Qwen4 runtime: sample: %s", err_.c_str());
                return 1;
            }
            produced.push_back(next);
            stop = o_.stop_eos && std::find(o_.eos_ids.begin(), o_.eos_ids.end(), static_cast<int64_t>(next)) != o_.eos_ids.end();
            ++kept;
        } while (!stop && kept < rows && window[kept] == next);
        if (!keep(pos + kept)) {
            basalt::log::error("basalt generate", "old-GPU Qwen4 runtime: dropping drafts: %s", err_.c_str());
            return 1;
        }
        ++windows;
        drafts += rows - 1;
        drafts_kept += kept - 1;
        if (!drafting) continue;
        float stated[kRowTokens];
        std::copy(std::begin(chance), std::end(chance), stated);
        made = 0;
        const bool again = !stop && policy.draft_next();
        const auto t_draft = std::chrono::steady_clock::now();
        if (again && !draft_ahead()) return 1;
        const auto t_done = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t_done - t_round).count();
        policy.observe_round(drafted, again, rows, kept, ms, again ? std::chrono::duration<double, std::milli>(t_done - t_draft).count() : 0.0);
        policy.observe_window(stated, rows, kept - 1, ms);
    }
    const auto t_end = std::chrono::steady_clock::now();
    report_stages("decode", static_cast<int64_t>(produced.size()) - 1);
    if (next_ != nullptr) next_->report_stages("decode, second card", static_cast<int64_t>(produced.size()) - 1);
    const double decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prompt).count();
    const double ttft_ms = std::chrono::duration<double, std::milli>(t_prompt - t0).count();
    const auto ran = expert_counts();
    if (windows_)
        basalt::log::info("basalt generate", "drafts: %lld windows, %lld of %lld drafts kept", static_cast<long long>(windows),
                          static_cast<long long>(drafts_kept), static_cast<long long>(drafts));
    basalt::models::qwen4exp::cli::print_generation(o_, produced, n_prompt, decode_ms, prefill_ms, ttft_ms);
    const int64_t hits = ran.hits - read.hits, lookups = ran.lookups - read.lookups;
    basalt::log::info("basalt generate", "old-GPU Qwen4 runtime: %lld prompt tokens, %lld generated, output logits finite",
                      static_cast<long long>(n_prompt), static_cast<long long>(produced.size()));
    if (lookups > 0)
        basalt::log::info("basalt generate", "decode expert cache hit rate: %.1f%% (%lld hits / %lld lookups); %lld more sent to a card for a token",
                          100.0 * static_cast<double>(hits) / static_cast<double>(lookups), static_cast<long long>(hits),
                          static_cast<long long>(lookups), static_cast<long long>(ran.offloaded - read.offloaded));
    return 0;
}

}  // namespace

RamRoom ram_for_experts(const Options& o, const core::ModelGeometry& gm, uint64_t all, uint64_t history) {
    platform::HostMemory hm;
    RamRoom r;
    r.mapped = o.mmap_experts && !o.resident_cpu_experts;
    r.known = platform::host_available_memory(hm);
    if (!r.known) return r;
    r.available = hm.available;
    const uint64_t most = r.mapped ? 0 : o.resident_budget > 0 ? o.resident_budget : UINT64_MAX;
    const uint64_t reserve = platform::ram_reserve(), free = platform::ram_usable(hm, reserve, true), usable = free > history ? free - history : 0;
    r.room = core::ram_tier_room(hm, core::plan_reserve(reserve), true, history);
    r.experts = std::min(r.room, most);
    if (r.room >= all) return r;
    if (o.serve) {
        const int64_t qsa = gm.qsa_interval > 0 ? gm.n_layers / gm.qsa_interval : 0;
        const uint64_t state = 4 * static_cast<uint64_t>(qsa * gm.idx_block * gm.idx_key_dim + (gm.n_layers - qsa) *
                                                         (gm.ssm_state_size * gm.ssm_v_heads * gm.ssm_state_size + gm.ssm_conv_channels * (gm.ssm_d_conv - 1)));
        const int64_t value = o.kv == "int8" ? gm.head_dim + gm.head_dim / 32 : 2 * gm.head_dim;
        const uint64_t cells = static_cast<uint64_t>(qsa * o.max_context * (2 * gm.n_head_kv * value + (gm.idx_block > 0 ? 4 * gm.idx_key_dim / gm.idx_block : 0)));
        namespace cc = program::conv_cache;
        const int64_t n = o.prompt_cache <= 0 ? 0 : cc::share_ram(usable / 2, hm.capacity(platform::total_physical_memory()).available, state, o.max_context, cells,
                                                                  o.prompt_cache_given ? o.prompt_cache : -1).checkpoints;
        if (n > 0) r.conversations = (cc::pool_checkpoints(static_cast<uint64_t>(o.checkpoint_pool_mib) << 20, state, n, o.batch) + 1) * state;
        const uint64_t chat = cells + static_cast<uint64_t>(n + 1) * (state + static_cast<uint64_t>(o.max_context) * sizeof(int32_t));
        const uint64_t most = std::min(usable / 4, hm.capacity(platform::total_physical_memory()).available / 8);   // share_ram()'s bound
        r.conversations += o.conversation_cache_mib_given ? static_cast<uint64_t>(o.conversation_cache_mib) << 20
                                                          : std::min(chat, most > r.conversations ? most - r.conversations : 0);
    }
    r.room = core::ram_tier_room(hm, core::plan_reserve(reserve), true, history + r.conversations);
    if (r.conversations > 0) {   // the checkpoints are locked only with this much beside them
        const uint64_t later = r.conversations + platform::kRamHardFloor + core::CheckpointDeferral::kBounceBytes;
        r.room = std::min(r.room, usable > later ? usable - later : 0);
    }
    r.experts = std::min(r.room, most);
    return r;
}

int run_oldgpu_runtime(Options& o, core::ModelFile& model_file, const core::ModelGeometry& gm, int64_t n_vocab,
                       float model_eps, const std::vector<Card>& cards, int64_t vram_context) {
    for (const Card& c : cards)
        if (c.device->caps().device_index < 0) {
            basalt::log::error("basalt generate", "old-GPU Qwen4 runtime: backend device has no CUDA ordinal");
            return 2;
        }
    const core::OnDevice on(cards.front().device->caps().device_index);
    const auto make = [&](const Card& c) { return std::make_unique<OldGpuQwen4Runtime>(o, model_file, gm, n_vocab, model_eps, c); };
    return make(cards.front())->run(cards.size() > 1 ? make(cards[1]) : nullptr, vram_context);
}

}  // namespace basalt::models::qwen4exp::oldgpu

#else  // !BASALT_TEGEL_OLDGPU

#include "basalt/log.hpp"

namespace basalt::models::qwen4exp::oldgpu {

int run_oldgpu_runtime(Options&, core::ModelFile&, const core::ModelGeometry&, int64_t, float, const std::vector<Card>&, int64_t) {
    basalt::log::error("basalt generate",
                       "old-GPU Qwen4 execution needs a legacy/modern old-GPU profile build (this build has no "
                       "old-GPU Qwen4 runtime)");
    return 2;
}

}  // namespace basalt::models::qwen4exp::oldgpu

#endif  // BASALT_TEGEL_OLDGPU
