// src/model/conversation_slots.cpp - a slot's Conversation: select, then the runtime's own call.
#include "model/conversation_slots.hpp"

namespace basalt::model {
namespace {

class Slot final : public Conversation {
public:
    /// The runtime's words of its load are the slot's: they are set before its slots are made.
    Slot(Conversation& c, ConversationSlots& slots, int slot) : c_(c), slots_(slots), slot_(slot) { two_cards_ = c.two_cards(), rounding_ = c.rounding(); }

    // What the runtime is, whatever conversation is current.
    int64_t vocab() const override { return c_.vocab(); }
    int64_t max_context() const override { return c_.max_context(); }
    int checkpoint_rows() const override { return c_.checkpoint_rows(); }
    int window_rows() const override { return c_.window_rows(); }
    int lookup_rows() const override { return c_.lookup_rows(); }
    bool drafts() const override { return c_.drafts(); }
    bool sets_aside() const override { return c_.sets_aside(); }
    int aside_copies() const override { return c_.aside_copies(); }
    int64_t pooled_cells() const override { return c_.pooled_cells(); }
    uint64_t weights_in_file() const override { return c_.weights_in_file(); }
    ModelSession::ExpertCounts expert_counts() const override { return c_.expert_counts(); }
    std::vector<ModelSession::CardExperts> card_experts() const override { return c_.card_experts(); }
    double off_card_expert_share() const override { return c_.off_card_expert_share(); }
    double draft_gain() const override { return c_.draft_gain(); }
    int every_window_to() const override { return c_.every_window_to(); }
    bool gains_ahead() const override { return c_.gains_ahead(); }
    int window_shape(double* check, double* rest, int n) const override { return c_.window_shape(check, rest, n); }
    WeightPlaces weight_places() const override { return c_.weight_places(); }
    /// The runtime's figure is that of all its conversations, and a server adds up its sessions': the first slot has it, the others none.
    std::vector<ModelSession::CardKv> card_kv() const override {
        std::vector<ModelSession::CardKv> v = c_.card_kv();
        for (ModelSession::CardKv& k : v) k.bytes = slot_ == 0 ? k.bytes : 0;
        return v;
    }
    const std::string& error() const override { return c_.error(); }
    /// Bytes between host memory and cells that cells() named: they are this slot's wherever the runtime works now.
    bool copy_cells(int device, void* to, const void* from, size_t bytes, bool to_host) override {
        return c_.copy_cells(device, to, from, bytes, to_host);
    }
    bool move_cells(std::span<const CellPiece> pieces, bool to_host) override { return c_.move_cells(pieces, to_host); }
    int block_rows() const override { return c_.block_rows(); }
    bool lookup_held() const override { return c_.lookup_held(); }
    std::string state_form() const override { return c_.state_form(); }
    bool takes_pictures() const override { return c_.takes_pictures(); }
    int32_t picture_token() const override { return c_.picture_token(); }
    bool reads_patches() const override { return c_.reads_patches(); }
    bool encode_picture(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, ImageGrid& grid) override {
        return c_.encode_picture(data, bytes, rows, n_rows, grid);
    }
    bool encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) override { return c_.encode_patches(patches, w, h, rows); }
    void pictures_done() override { c_.pictures_done(); }
    /// The feed under way asks it, whichever conversation that is.
    void stop_when(std::function<bool()> stop) override { c_.stop_when(std::move(stop)); }

    // This conversation's.
    int64_t position() const override { return on() ? c_.position() : 0; }
    bool reset() override { return on() && c_.reset(); }
    int feed_rows() const override { return on() ? c_.feed_rows() : 1; }
    int next_rows(int64_t left) const override { return on() ? c_.next_rows(left) : 1; }
    void reading(int64_t tokens, bool rounded) override { if (on()) c_.reading(tokens, rounded); }
    void coming(std::span<const int32_t> tokens) override { if (on()) c_.coming(tokens); }
    void no_logits() override { if (on()) c_.no_logits(); }
    bool feed(const int32_t* tokens, int n, bool prompt) override { return on() && c_.feed(tokens, n, prompt); }
    bool settle() override { return on() && c_.settle(); }
    bool logits(int row, std::vector<float>& out) override { return on() && c_.logits(row, out); }
    bool likeliest(int row, int32_t& token) override { return on() && c_.likeliest(row, token); }
    bool shortlist(int row, int n, float temperature, ShortList& out) override { return on() && c_.shortlist(row, n, temperature, out); }
    bool keep(int64_t position) override { return on() && c_.keep(position); }
    bool keep_exact(int64_t position) override { return on() && c_.keep_exact(position); }
    bool draft(int32_t anchor, int n, const std::function<bool(int, int)>& need, int32_t* ids, float* chance, int& made) override {
        return on() && c_.draft(anchor, n, need, ids, chance, made);
    }
    void set_history(const int32_t* tokens, int64_t n) override { if (on()) c_.set_history(tokens, n); }
    void running_state(core::RunningState& s) const override { if (on()) c_.running_state(s); }
    void restored(int64_t position) override { if (on()) c_.restored(position); }
    bool saving() override { return on() && c_.saving(); }
    void restored_head(const uint8_t* head) override { if (on()) c_.restored_head(head); }
    void pictures(std::span<const PrefillImageSpan> spans) override { if (on()) c_.pictures(spans); }
    void aside() override { if (on()) c_.aside(); }
    void aside_state(core::RunningState& s) const override { if (on()) c_.aside_state(s); }
    void aside(int copy) override { if (on()) c_.aside(copy); }
    void aside_state(int copy, core::RunningState& s) const override { if (on()) c_.aside_state(copy, s); }
    std::vector<ConversationCells> cells(int64_t positions) const override { return on() ? c_.cells(positions) : std::vector<ConversationCells>{}; }
    bool hold(int64_t positions) override { return on() && c_.hold(positions); }
    void trim(int64_t positions) override { if (on()) c_.trim(positions); }
    bool refused() const override { return on() && c_.refused(); }

private:
    bool on() const { return slots_.select(slot_); }
    Conversation& c_;
    ConversationSlots& slots_;
    int slot_;
};

}  // namespace

std::unique_ptr<Conversation> conversation_slot(Conversation& c, ConversationSlots& slots, int slot) {
    return std::make_unique<Slot>(c, slots, slot);
}

}  // namespace basalt::model
