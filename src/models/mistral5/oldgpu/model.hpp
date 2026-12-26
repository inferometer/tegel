// src/models/mistral5/oldgpu/model.hpp - the model on cards without FP8 tensor cores: the pack mapped in host memory, a
// stage of blocks per card, and the one conversation they hold.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "model/conversation_session.hpp"
#include "models/mistral5/oldgpu/stage.hpp"

#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::models::mistral5::oldgpu {

/// The blocks after the first card's, on a second card. A prompt's chunks run on it behind the first card, so both work
/// at once; each chunk's streams cross in one of two host buffers.
class SecondStage {
public:
    ~SecondStage();
    bool open(const Stage::Setup& s, std::string& err);
    /// A buffer no queued chunk reads, or null with `err` when an earlier chunk failed.
    float* buffer(std::string& err);
    /// Runs the rows in the last buffer() behind the caller.
    void queue(int rows, int64_t pos, bool cores);
    bool settle(std::string& err);
    Stage stage;

private:
    void work();
    struct Job {
        int rows = 0;
        int64_t pos = 0;
        bool cores = false;
    };
    float* streams_[2] = {nullptr, nullptr};
    int64_t queued_ = 0, done_ = 0;      ///< chunk i crosses in streams_[i % 2]
    Job jobs_[2];
    bool stop_ = false;
    std::string failed_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread worker_;
};

class Model final : public model::LoadedModel, private model::Conversation {
public:
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return context_; }
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

private:
    int64_t vocab() const override { return pack_.geo.n_vocab; }
    int64_t max_context() const override { return context_; }
    int64_t position() const override { return pos_; }
    bool reset() override;
    int feed_rows() const override { return chunk_; }
    void reading(int64_t tokens) override { reading_ = tokens; }
    bool feed(const int32_t* tokens, int n, bool prompt) override;
    /// feed()'s work; the position stays.
    bool advance(const int32_t* tokens, int n, bool prompt);
    bool settle() override { return !second_ || second_->settle(err_); }
    void rest() override;
    bool logits(int row, std::vector<float>& out) override;
    bool shortlist(int row, int n, float temperature, model::ShortList& out) override;
    int window_rows() const override { return window_; }
    bool keep(int64_t position) override;
    double off_card_expert_share() const override;
    void running_state(core::RunningState& s) const override;
    void restored(int64_t position) override { pos_ = position, last_rows_ = decoded_ = 0; }
    std::vector<model::ConversationCells> cells(int64_t positions) const override;
    bool copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) override;
    uint64_t weights_in_file() const override;
    model::ModelSession::ExpertCounts expert_counts() const override;
    std::vector<model::ModelSession::CardExperts> card_experts() const override;
    std::vector<model::ModelSession::CardKv> card_kv() const override;
    model::WeightPlaces weight_places() const override;
    const std::string& error() const override { return err_; }

    static constexpr int kChunk = 4096, kLongChunk = 8192;   ///< a prompt's rows at a time; the longer where the context holds more
    static constexpr int kWindow = 8;    ///< rows a decoded feed has at most

    Pack pack_;
    model::ModelDesc desc_;
    platform::MappedFile map_;
    int64_t context_ = 0;
    int chunk_ = kChunk;
    int window_ = 1;                   ///< rows a decoded feed may hold (--spec)
    int64_t reading_ = 0;              ///< tokens the feeds read together
    std::unique_ptr<Stage> first_;
    std::unique_ptr<SecondStage> second_;
    std::unique_ptr<HeadPart> head_rest_;   ///< on the card that does not run the last block; it reads and writes the last stage's host memory
    std::vector<Stage*> stages_;         ///< first_ and the second card's
    int64_t pos_ = 0;
    int last_rows_ = 0;
    int decoded_ = 0;                  ///< rows of the last feed, if it decoded them
    std::string err_;
};

}  // namespace basalt::models::mistral5::oldgpu
