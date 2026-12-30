// src/program/serve/session_engine.cpp - the session server's start: its model and slots, the info lines, the memory
// commands, and run_session.
#include "session_runtime.hpp"

namespace basalt::program::serve {

int SessionRuntime::init_before_input() {
    if (sessions_.size() != (size_t) std::max(o.batch, 1)) {   // the start makes one per slot
        basalt::log::error("basalt serve", "the model has %zu sessions for %d slots", sessions_.size(), std::max(o.batch, 1));
        return 1;
    }
    // one policy for the solo windows and one for the batch windows, whose rounds cost differently; --reproducible
    // prices the windows by the prior shape alone, so the picks follow the drafts' outcomes
    const double off_card = session().off_card_expert_share();
    policy.emplace(session().policy_window(), 0.03, session().timed_windows() && !o.reproducible, off_card, session().draft_gain());
    bpolicy.emplace(session().policy_window(), 0.03, session().timed_windows() && !o.reproducible, off_card, session().draft_gain());
    if (const int all = session().every_window_to(); all > 0) policy->whole_tiles_above(all), bpolicy->whole_tiles_above(all);
    double check[basalt::spec::DraftPolicy::kMaxT], rest[basalt::spec::DraftPolicy::kMaxT];
    const int priced = session().window_shape(check, rest, basalt::spec::DraftPolicy::kMaxT);
    if (priced > 0) policy->shape({check, static_cast<size_t>(priced)}, {rest, static_cast<size_t>(priced)});
    // a batch's rounds cost otherwise, but for a model whose long windows run alone there too
    if (priced > 0 && session().batch_session_rows() > 0) bpolicy->shape({check, static_cast<size_t>(priced)}, {rest, static_cast<size_t>(priced)});
    if (session().policy_window() > 1) {
        std::string steps;
        char one[32];
        for (int t = 0; t < priced; ++t) {
            std::snprintf(one, sizeof one, t > 0 ? " %.1f" : "%.1f", check[t] + rest[t]);
            steps += one;
        }
        if (priced > 0) basalt::log::info("basalt serve", "draft policy: the model's prices of a step with 1 to %d rows: %s", priced, steps.c_str());
        else basalt::log::info("basalt serve", "draft policy: no prices from the model, the windows' widths are timed");
    }
    if (lookup_on()) sfx.emplace(std::max(1, o.suffix_draft), 64, (size_t) o.max_context + 4096);
    if (o.batch > 0) {
        bs.resize((size_t) o.batch);
        slot_sampling.resize((size_t) o.batch);
    }
    if (session().checkpoints_in_read() && session().running_bytes() > 0) share_host_ram();
    conversations.emplace((size_t) o.conversation_cache_mib << 20, (size_t) o.conversation_cache_slots,
                          o.conversation_cache_eviction == CommonOptions::ConversationEviction::Value);
    conversations->on_drop([](const basalt::core::SavedConversation& gone, basalt::core::ConversationDrop cause) {
        basalt::log::info("basalt serve", "conversation cache: dropped a parked conversation of %zu tokens (%.0f MiB): %s",
                          gone.live.ids.size(), (double) gone.bytes() / 1048576.0, basalt::core::conversation_drop_text(cause));
    });
    if (o.conversation_cache_mib > 0 && o.conversation_cache_eviction == CommonOptions::ConversationEviction::Value)
        basalt::log::info("basalt serve", "conversation cache: value eviction, the least expected prefill saved per MiB leaves first");
    // Parked conversations are the one host region here nothing else pins, so left alone the OS compresses them
    // and every restore is paid for in major faults.
    conversations->enable_default_lock();
    if (o.conversation_cache_disk_mib > 0) {
        const auto t0 = Clock::now();
        std::string de;
        disk.set_row_cells(session().disk_row_cells());
        disk.set_readers((int) o.conversation_cache_disk_readers);
        if (o.prompt_cache <= 0) {
            basalt::log::warn("basalt serve", "conversation cache on disk off: --prompt-cache 0");
        } else if (!disk.open(o.conversation_cache_dir, stored_identity(), (uint64_t) o.conversation_cache_disk_mib << 20, de)) {
            basalt::log::warn("basalt serve", "conversation cache on disk off: %s", de.c_str());
        } else {
            conversations->set_spill(true);
            const auto st = disk.stats();
            basalt::log::info("basalt serve", "conversation cache on disk: %s, %zu conversations of this model "
                              "(%.2f GiB), budget %lld MiB, at most %lld MiB of RAM on their way to it, parks %s, %d reader%s, "
                              "indexed in %.0f ms", o.conversation_cache_dir.c_str(), st.files,
                              (double) st.bytes / 1073741824.0,
                              (long long) o.conversation_cache_disk_mib, (long long) o.conversation_cache_disk_queue_mib,
                              park_mode_text(), disk.readers(), disk.readers() == 1 ? "" : "s",
                              std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
    }
    if (o.grammar) {   // the token texts the grammar walks, read from the pack's tokenizer files
        std::vector<uint8_t> vj, tj;
        std::string gerr;
        basalt::program::grammar::PackVocab pv;
        std::vector<int32_t> ends(o.eos_ids.begin(), o.eos_ids.end());
        if (!basalt::core::read_range(model_file.range("tokenizer/vocab.json"), vj, gerr) ||
            !basalt::core::read_range(model_file.range("tokenizer/token_type.json"), tj, gerr) ||
            !basalt::program::grammar::vocab_from_pack(std::string_view((const char*) vj.data(), vj.size()),
                                                       std::string_view((const char*) tj.data(), tj.size()),
                                                       (size_t) n_vocab, ends, pv, gerr)) {
            basalt::log::error("basalt serve", "--grammar on: %s", gerr.c_str());
            return 2;
        }
        vocab_ = std::move(pv);
    }
    {
        auto sv = std::make_shared<basalt::program::ScriptVocab>();
        if (vocab_ && vocab_->vocab) {
            sv->build(*vocab_->vocab);
        } else {
            std::vector<uint8_t> vj, tj;
            std::string serr;
            std::vector<std::string> bytes;
            basalt::program::grammar::PackVocab markers;
            std::vector<int32_t> ends(o.eos_ids.begin(), o.eos_ids.end());
            if (basalt::core::read_range(model_file.range("tokenizer/vocab.json"), vj, serr) &&
                basalt::core::read_range(model_file.range("tokenizer/token_type.json"), tj, serr) &&
                basalt::program::grammar::decode_pack_bytes(std::string_view((const char*) vj.data(), vj.size()),
                                                            std::string_view((const char*) tj.data(), tj.size()),
                                                            (size_t) n_vocab, ends, bytes, markers, serr)) {
                sv->build(bytes, ends);
            }
        }
        if (!sv->empty()) script_vocab = std::move(sv);
    }
    return 0;
}

// the pack's quantization label (the model registry's, from its tensor formats) and the PCI bus ids of the cards this engine computes on, primary first: what a
// benchmark row records
std::string SessionRuntime::identity_words() const {
    std::string ids;
    for (const basalt::model::GpuCards::Card& c : o.gpus.cards) {
        const int d = c.device;
        std::string bus;
        if (basalt::core::device_pci_bus_id(d, bus)) ids += (ids.empty() ? "" : ",") + bus;
    }
    const std::string quant = basalt::program::identify_pack(model_file).quant;
    return "quant=" + quant + " gpus=" + ids + " ";
}

/// What the disk store tells conversations of this server from others' by: one it could not take is never matched or read, does
/// not pass for this server's own, and stays for the server that stored it.
uint64_t SessionRuntime::stored_identity() const {
    std::string text = "basalt conversation state " + model_.desc().arch + " vision_in_engine " + (o.vision_in_engine ? "1" : "0");
    if (const std::string rope = basalt::model::rope_flag_words(o.rope); !rope.empty()) text += " " + rope;
    if (const std::string form = sessions_[0]->stored_form(); !form.empty()) text += " " + form;
    return basalt::core::conversation_store_hash_file(o.model, basalt::core::conversation_store_hash(text.data(), text.size(), 1));
}

/// Sizes the checkpoints and the parked conversations that no flag sizes, from the RAM the load left.
void SessionRuntime::share_host_ram() {
    basalt::platform::HostMemory ram;
    if (!basalt::platform::host_available_memory(ram)) {
        check_every = o.prompt_cache_every;
        return;
    }
    const uint64_t usable = basalt::platform::ram_usable(ram, basalt::platform::ram_reserve(), false);
    // not free for a conversation, here or at any park
    const uint64_t in_file = basalt::program::conv_cache::file_cache(usable, session().weights_in_file());
    o.conversation_cache_min_free_mib += (int64_t) (in_file >> 20);
    const size_t state = session().running_bytes(), locked = state == 0 ? 0 : basalt::core::CheckpointBytes::allocator_type::reserved_bytes() / state;
    const auto share = basalt::program::conv_cache::share_ram(
        usable > in_file ? usable - in_file : 0,
        ram.capacity(basalt::platform::total_physical_memory()).available, state, o.max_context,
        session().cells_bytes(o.max_context), o.prompt_cache_given ? o.prompt_cache : -1, locked > 0 ? (int64_t) locked - 1 : 0, o.batch);
    check_every = o.prompt_cache_every_given ? o.prompt_cache_every : share.every;
    o.prompt_cache = share.checkpoints;
    if (!o.conversation_cache_mib_given && session().streams_cells()) o.conversation_cache_mib = (int64_t) ((share.parked + (1u << 20) - 1) >> 20);
    basalt::log::info("basalt serve", "conversations in RAM: %d checkpoints of %.1f MiB, one every %lld tokens of a long prompt; "
                      "%lld MiB for parked conversations", o.prompt_cache, (double) state / 1048576.0,
                      (long long) check_every, (long long) o.conversation_cache_mib);
}

int SessionRuntime::init_after_input() {
    if (!reserve_checkpoints()) return 1;
    for (auto& s : sessions_)
        if (const basalt::model::Result r = s->prepare(); !r.ok()) {
            basalt::log::error("basalt serve", "%s", r.message.c_str());
            return 1;
        }
    note_free_vram();
    note_ram_left();
    start_guard();
    // whether the in-engine encoder reads video: FFmpeg found, for a model that reads the shared patches or its own
    if (o.vision_in_engine && (sessions_[0]->reads_patches() || sessions_[0]->reads_video())) std::printf("%s\n", basalt::vision::video_line().c_str());
    std::printf("INFO %s%s\n", (identity_words() + sessions_[0]->info_words() + (reads_ahead() ? " read_ahead=1" : "")).c_str(),
                sessions_[0]->prefill_yieldable() ? " prefill_yield_media=1 media_cache=1" : " media_cache=1");
    if (o.read_ahead == CommonOptions::ReadAhead::on && !reads_ahead())
        basalt::log::warn("basalt serve", "--read-ahead on: nothing is read ahead here: it needs a card before Blackwell and one chat on it without a batch slot "
                                          "(Qwen4 always has one), --prompt-cache above 0 and no --conversation-idle-seconds");
    kv_ceiling_note();
    std::printf("READY %lld stop\n", (long long) o.max_context);
    std::fflush(stdout);
    basalt::core::progress_at("idle");
    return 0;
}

void SessionRuntime::print_info() {
    // continuous: the slots are state slots over a KV pool; every request runs in a slot, a lone one too (its window is
    // the solo window), so no request moves between the solo session and a slot
    const bool continuous = o.batch > 0 && !sessions_[0]->kv_pool_line().empty();
    const std::string slots = o.batch > 0 ? " batch_slots=" + std::to_string(o.batch) + " slot_cache=" +
                                                std::to_string(o.prompt_cache > 0 ? 1 : 0) + " slot0_solo=1 solo_any_slot=1" +
                                                (continuous ? " continuous=1" : "") + (slot_logit_bias() ? " slot_bias=1" : "")
                                          : std::string();
    const std::string resident = o.resident_budget_given
        ? " resident_budget_requested_bytes=" + std::to_string(o.resident_budget) : std::string();
    std::printf("INFO limit=1 logit_bias=%lld context=%lld spec=%d mtp_max=%d lookup=%d%s%s engine=" BASALT_VERSION "\n",
                (long long) n_vocab, (long long) o.max_context, o.spec, o.mtp_max_t, lookup_on() ? o.suffix_draft : 0,
                slots.c_str(), resident.c_str());
}

bool SessionRuntime::prompt_window_ready() {
    if (halted() || !batch_on()) return false;
    std::lock_guard<std::mutex> lk(in_mu);
    return prompt_window_queue(in_lines, bs);
}

/// A window during a prompt read, beside a chunk or between two (prompt_read_queue).
bool SessionRuntime::read_window_ready() {
    if (halted() || !batch_on()) return false;
    std::lock_guard<std::mutex> lk(in_mu);
    return prompt_read_queue(in_lines, bs);
}

// VRAM <mib>: the session leaves that much free from now on; VRAM alone: the start's reserve.  One reply line.
bool SessionRuntime::vram_command(const std::string& cmd, std::string& e, bool, std::string* reply) {
    char* end = nullptr;
    const long long reserve = cmd.size() > 4 ? std::strtoll(cmd.c_str() + 4, &end, 10) : -1;
    if (cmd.size() > 4 && (end == cmd.c_str() + 4 || reserve < 0)) { e = "expected: VRAM [reserve_mib]"; return false; }
    if (reserve >= 0) {
        const int floor = vram_floor_mib();
        if (reserve < floor) {
            e = "VRAM reserve is below " + std::to_string(floor) + " MiB";
            return false;
        }
        if ((uint64_t) reserve > (UINT64_MAX >> 20)) {
            e = "VRAM reserve is too large";
            return false;
        }
    }
    int64_t slots = 0;
    if (const basalt::model::Result r = session().set_vram_reserve(reserve, slots); !r.ok()) {
        e = r.message;
        return false;
    }
    return model_reply(reserve, slots, reply);
}

void SessionRuntime::sleep_command(bool down, std::string& e, std::string& reply) {
    int64_t slots = -1;
    if (const basalt::model::Result r = session().set_low_memory(down, slots); !r.ok()) {
        e = r.message;
        return;
    }
    model_reply(-1, slots, &reply);
}

int run_session(CommonOptions& o, basalt::core::ModelFile& file, const basalt::model::ModelAdapter& adapter,
                basalt::model::Started& started) {
    basalt::core::progress_at("starting the session");
    std::string err;
    SessionRuntime runtime(o, file, err, started);
    const basalt::core::GpuLeftRunningExit left_running;
    runtime.pre_ = adapter.pretokenizer();
    runtime.pres_ = adapter.pretokenizers();
    return runtime.execute();
}

}  // namespace basalt::program::serve
