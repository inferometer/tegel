// src/program/serve/session_ahead.cpp - reading ahead (read_ahead.hpp) on a session that keeps one conversation.
#include "session_runtime.hpp"

#include <iterator>
#include <utility>

namespace basalt::program::serve {

using basalt::model::Result;
using basalt::model::Status;

bool SessionRuntime::reads_ahead() const {
    if (!bs.empty() || o.prompt_cache <= 0 || o.conversation_idle_seconds > 0 || !sessions_[0]->sets_cells_aside()) return false;
    return o.read_ahead == basalt::program::CommonOptions::ReadAhead::on ||
           (o.read_ahead == basalt::program::CommonOptions::ReadAhead::auto_mode && sessions_[0]->gains_ahead());
}

void SessionRuntime::read_ahead() {
    std::vector<int32_t> next = std::exchange(ahead.next, {});
    if (next.empty() || ahead.held || !reads_ahead() || !live_ok || !live_imgs.empty()) return;
    ckd_finish();
    const AheadPlan plan = plan_ahead(next, live, checks, session().prompt_block_rows(), session().prompt_exact_tokens());
    if (plan.to <= plan.from) return;
    const int64_t end = (int64_t) live.size();
    const uint64_t aside = session().cells_bytes(end) - session().cells_bytes(plan.from) + session().running_bytes();
    if (!capture_admit(aside, untiered_park_floor())) return;
    // a request or a command has come, the engine is to end, or a program needs the RAM
    const auto stop = [&] { return halted() || line_waits() || basalt::platform::ram_guard_level() != basalt::platform::RamLevel::Ok; };
    if (stop()) return;
    const auto t0 = Clock::now();
    Result r = save_running_now(ahead.state, end);
    if (r.ok()) r = session().put_cells_aside(plan.from, end);
    if (!r.ok()) {
        basalt::log::info("basalt serve", "read ahead: nothing read, the conversation cannot be put aside (%s)", r.message.c_str());
        ahead = {};
        return;
    }
    ahead.held = true, ahead.from = plan.from, ahead.to = plan.to;
    r = restore_running_from(checks[plan.checkpoint].state_a, plan.from);
    if (r.ok()) r = session().set_history(next.data(), plan.from);
    int read = 0;
    if (r.ok()) {
        // it ends inside the cells the conversation has (plan_ahead): a K/V that grows with the chat does not move, and what was
        // put aside goes back to where it lay
        basalt::model::PrefillRequest pr;
        pr.tokens = next.data() + plan.from, pr.n_tokens = (int) (plan.to - plan.from), pr.pos = plan.from;
        pr.total_tokens = pr.n_tokens, pr.piece_tokens = (int) ((int64_t) next.size() - plan.from);
        pr.progress = [&](int k) { read = k, basalt::core::progress_beat(); };
        pr.stop = stop;
        r = session().prefill_chunk(pr);
    }
    if (!r.ok()) basalt::log::warn("basalt serve", "read ahead: %s", r.message.c_str());
    ahead.live = std::exchange(live, std::vector<int32_t>(next.begin(), next.begin() + plan.to));
    const auto past = std::stable_partition(checks.begin(), checks.end(), [&](const ConvCheckpoint& c) { return (int64_t) c.ids.size() <= plan.from; });
    ahead.later.assign(std::make_move_iterator(past), std::make_move_iterator(checks.end()));
    checks.erase(past, checks.end());
    ahead.asked = std::move(next);
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (!r.ok() || read < plan.to - plan.from) {
        put_back();
        basalt::log::info("basalt serve", "read ahead: stopped after %.0f ms, the conversation is as it was after %.0f ms", ms,
                          std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    } else {
        basalt::log::info("basalt serve", "read ahead: %lld tokens of the next prompt from %lld on in %.0f ms, %llu MiB put aside",
                          (long long) (plan.to - plan.from), (long long) plan.from, ms, (unsigned long long) (aside >> 20));
    }
}

/// The conversation that read_ahead() put aside is on the card again: its cells, its running state, its checkpoints.
void SessionRuntime::put_back() {
    if (!ahead.held) return;
    const int64_t end = (int64_t) ahead.live.size();
    Result r = session().cells_from_aside();
    if (r.ok()) r = restore_running_from(ahead.state, end);
    if (r.ok()) r = session().set_history(ahead.live.data(), end);
    if (r.ok()) {
        live = std::move(ahead.live);
        checks.insert(checks.end(), std::make_move_iterator(ahead.later.begin()), std::make_move_iterator(ahead.later.end()));
    } else {   // as after a restore that failed: nothing of it is trusted
        basalt::log::warn("basalt serve", "read ahead: putting the conversation back failed (%s); its next turn is read from the start", r.message.c_str());
        conversations->limit_reuse(0);
        live.clear(), checks.clear();
        live_ok = false;
    }
    ahead = {};
}

/// As put_back(), and what was read ahead is asked for once more: nothing has changed that would make the next prompt begin otherwise.
void SessionRuntime::put_back_for_now() {
    std::vector<int32_t> again = ahead.held ? std::move(ahead.asked) : std::vector<int32_t>();
    put_back();
    if (live_ok && !again.empty()) ahead.next = std::move(again);
}

/// A request for `ids` begins: it goes on from what was read ahead, or finds what was there before (`other`: it cannot go on).
void SessionRuntime::settle_ahead(const std::vector<int64_t>& ids, bool other) {
    ahead.next.clear();
    ahead.from = ahead.held ? ahead.from : 0, ahead.to = ahead.held ? ahead.to : 0;
    if (!ahead.held) return;
    if (other || (int64_t) ids.size() <= ahead.to || !std::equal(live.begin(), live.end(), ids.begin())) return put_back();
    conversations->limit_reuse(ahead.from);   // from there on the card has other cells than a copy in RAM
    session().drop_aside();
    ReadAhead taken;
    taken.from = ahead.from, taken.to = ahead.to;
    ahead = std::move(taken);
}

}  // namespace basalt::program::serve
