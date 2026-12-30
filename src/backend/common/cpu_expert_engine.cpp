// src/backend/common/cpu_expert_engine.cpp - shared host CPU expert engine for OpTable::cpu / CpuExpertPlan.
//
// Replaces the four arch-local scalar bridges (src/backend/arch/*/cpu_expert.cpp). The engine:
//   * validates and resolves a CpuExpertPlan exactly like the old scalar bridge;
//   * groups each call's (row, top-k slot) assignments by expert and runs them as output-row tasks of one parallel
//     region on a persistent pool: the up/gate projections with their activation first, then the down projections, each
//     waiting only for its own expert;
//   * calls the AVX2 row kernels (cpu_expert_avx2.cpp) when this CPU supports AVX2/FMA/F16C, with the scalar decoder in
//     cpu_expert_quant.hpp as parity oracle and as fallback for the formats without one;
//   * keeps weights as direct host pointers from CpuExpertPlan (no per-call device copies, no per-layer blob copies)
//     and reuses per-thread scratch buffers, keeping outputs bitwise independent of thread count.
#include "backend/common/cpu_expert_run.hpp"

#include "backend/common/cpu_expert_kernels.hpp"
#include "backend/common/cpu_expert_quant.hpp"
#include "backend/common/cpu_int16_rows.hpp"
#include "basalt/kernels/cpu/cpu_quota.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/cpu.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace basalt::backend::common {
namespace {

// CpuExpertPlan.flags bits 0..2 carry ActivationKind (the old arch headers all define shift 0 / mask 0x7).
constexpr uint32_t kActShift = 0;
constexpr uint32_t kActMask = 0x7u;

bool cpu_expert_avx2_available() {
    static const bool ok = platform::cpu_has_avx2();
    return ok;
}

/// One processor of each physical core: two threads of a core share the units a row kernel keeps busy.
const std::vector<int>& pool_cores() {
    static const std::vector<int> cores = [] {
        std::vector<int> c = platform::detect_cpu_topology(false).worker_cores;
        if (c.empty()) c.assign(std::max(1u, std::thread::hardware_concurrency()), -1);
        if (c.size() > 64) c.resize(64);  // bound the worker pool on very large hosts
        return c;
    }();
    return cores;
}

std::atomic<int> g_asked_threads{0};   // set_cpu_threads()

int default_threads() {
    if (const int asked = g_asked_threads.load(std::memory_order_relaxed); asked > 0) return std::min(asked, static_cast<int>(pool_cores().size()));
    static const int n = [] {
        const int cores = static_cast<int>(pool_cores().size());
        const double quota = kernels::cpu::cgroup_cpu_quota();
        const int fit = cpu_pool_threads(cores, quota);
        if (fit < cores)
            log::info("basalt", "the CPU computes its experts on %d threads, not on all %d cores: this group may use %.2f CPUs (--pool-workers sets another number)",
                      fit, cores, quota);
        return fit;
    }();
    return n;
}

/// The threads of a call that asks for n, or for the default with 0.
int threads_for(int n) { return n > 0 ? std::min(n, static_cast<int>(pool_cores().size())) : default_threads(); }

// ---- persistent worker pool (created lazily on the first multi-threaded call) -----------------------------------

/// How long a worker or the caller polls before it sleeps: longer than the card's share of any layer, so the pool stays
/// awake through a token.
constexpr std::chrono::milliseconds kSpin{20};
/// A polling thread offers its processor to others this often.
constexpr std::chrono::microseconds kYieldEvery{50};

/// Polls `done` for kSpin; false when it stayed false.
template <typename Pred>
bool spin_until(Pred done) {
    const auto t0 = std::chrono::steady_clock::now();
    auto yield_at = t0 + kYieldEvery;
    for (;;) {
        for (int i = 0; i < 64; ++i) {
            if (done()) return true;
            platform::cpu_relax();
        }
        const auto now = std::chrono::steady_clock::now();
        if (now - t0 >= kSpin) return done();
        if (now >= yield_at) {
            std::this_thread::yield();
            yield_at = now + kYieldEvery;
        }
    }
}

class ExpertThreadPool {
public:
    /// At most one worker pinned to each core, started by the first call that asks for so many: an idle one polls too, and
    /// takes CPU time for it.  The caller only waits: the OS may have it on any core, and a second thread there would hold the
    /// whole run up.
    explicit ExpertThreadPool(const std::vector<int>& cores) : cores_(cores) { threads_.reserve(cores_.size()); }

    ~ExpertThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            gen_.fetch_add(1);
        }
        cv_.notify_all();
        for (std::thread& t : threads_) {
            if (t.joinable()) t.join();
        }
    }

    ExpertThreadPool(const ExpertThreadPool&) = delete;
    ExpertThreadPool& operator=(const ExpertThreadPool&) = delete;

    /// `beside`: what the caller does meanwhile.
    void run(int n_threads, int64_t total, int64_t chunk, void (*fn)(void*, int64_t, int64_t), void* ctx, const std::function<void()>* beside) {
        if (chunk <= 0) chunk = 1;
        const int use = std::min(n_threads, static_cast<int>(cores_.size()));
        Job job(total, chunk, fn, ctx);
        if (use <= 1) {
            if (beside != nullptr) (*beside)();
            work_loop(&job);
            return;
        }
        std::lock_guard<std::mutex> serial(run_mu_);
        while (static_cast<int>(threads_.size()) < use) start_worker();
        {
            // Every worker answers every job, so job_ and active_workers_ hold still while one is pending.
            std::lock_guard<std::mutex> lk(mu_);
            job_ = &job;
            active_workers_ = use;
            pending_.store(static_cast<int>(threads_.size()));
            gen_.fetch_add(1);
        }
        cv_.notify_all();
        std::exception_ptr thrown;   // the workers still use this frame
        try {
            if (beside != nullptr) (*beside)();
        } catch (...) {
            thrown = std::current_exception();
        }
        const auto done = [this] { return pending_.load() == 0; };
        if (!spin_until(done)) {
            std::unique_lock<std::mutex> lk(mu_);
            done_cv_.wait(lk, done);
        }
        if (thrown) std::rethrow_exception(thrown);
    }

private:
    struct Job {
        int64_t total;
        int64_t chunk;
        void (*fn)(void*, int64_t, int64_t);
        void* ctx;
        std::atomic<int64_t> next{0};

        Job(int64_t t, int64_t c, void (*f)(void*, int64_t, int64_t), void* p)
            : total(t), chunk(c), fn(f), ctx(p) {}
    };

    static void work_loop(Job* job) {
        for (;;) {
            const int64_t b = job->next.fetch_add(job->chunk, std::memory_order_relaxed);
            if (b >= job->total) break;
            const int64_t e = std::min(b + job->chunk, job->total);
            job->fn(job->ctx, b, e);
        }
    }

    /// Between jobs only: the new worker answers from the next one on.
    void start_worker() {
        const size_t id = threads_.size();
        threads_.emplace_back([this, id, seen = gen_.load()] { worker(static_cast<int>(id), seen); });
        if (cores_[id] >= 0) (void) platform::pin_thread_to_cpus(threads_.back(), {cores_[id]});
    }

    void worker(int id, uint64_t seen) {
        for (;;) {
            const auto posted = [this, &seen] { return gen_.load() != seen; };
            if (!spin_until(posted)) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, posted);
            }
            seen = gen_.load();
            if (stop_.load()) return;
            if (id < active_workers_) work_loop(job_);
            if (pending_.fetch_sub(1) == 1) {
                std::lock_guard<std::mutex> lk(mu_);
                done_cv_.notify_one();
            }
        }
    }

    const std::vector<int> cores_;
    std::mutex run_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> pending_{0};
    std::atomic<bool> stop_{false};
    Job* job_ = nullptr;
    int active_workers_ = 0;
    std::vector<std::thread> threads_;  // last: the workers use everything above
};

ExpertThreadPool& thread_pool() {
    static ExpertThreadPool pool(pool_cores());
    return pool;
}

template <typename Fn>
void parallel_for(int n_threads, int64_t total, int64_t chunk, Fn fn, const std::function<void()>* beside = nullptr) {
    if (chunk <= 0) chunk = 1;
    if (n_threads <= 1 || total <= 0) {
        if (beside != nullptr) (*beside)();
        for (int64_t b = 0; b < total; b += chunk) fn(b, std::min(b + chunk, total));
        return;
    }
    Fn* fp = &fn;
    void (*thunk)(void*, int64_t, int64_t) = [](void* ctx, int64_t b, int64_t e) {
        (*static_cast<Fn*>(ctx))(b, e);
    };
    thread_pool().run(n_threads, total, chunk, thunk, fp, beside);
}

// ---- format dispatch --------------------------------------------------------------------------------------------

/// Once a type and width: a model with such a matrix runs, but far slower than its size suggests.
void say_scalar(QuantFormat fmt, int cols) {
    static std::mutex mu;
    static std::set<std::pair<int, int>> said;
    const std::lock_guard<std::mutex> lk(mu);
    if (!said.emplace(static_cast<int>(fmt), cols).second) return;
    log::warn("basalt", "the CPU has no vector code for matrices in %s, %d values wide%s: it decodes them one weight at a time, which is very slow",
              quant_format_name(fmt), cols, cpu_expert_avx2_available() ? "" : " (it lacks AVX2, FMA or F16C)");
}

void expert_rows(QuantFormat fmt, const uint8_t* w, int64_t row_bytes, int cols, const float* const* act, int nt,
                 float* const* out, int rows) {
    if (nt <= 0 || rows <= 0) return;
    if (cols > 0 && cpu_expert_avx2_available() && cpu_expert_rows_avx2(fmt, w, row_bytes, cols, act, nt, out, rows))
        return;
    say_scalar(fmt, cols);
    for (int t = 0; t < nt; ++t) {
        for (int r = 0; r < rows; ++r) {
            const uint8_t* row = w + static_cast<size_t>(r) * static_cast<size_t>(row_bytes);
            out[t][r] = cpu_detail::dot_row(fmt, row, cols, act[t]);
        }
    }
}

/// The rows `act` in 16 bits in this thread's memory, until its next call.
const common::Int16Row* int16_inputs(const float* const* act, int nt, int cols) {
    struct alignas(64) Line {
        std::byte b[64];
    };
    thread_local std::vector<Line> store;
    thread_local std::vector<common::Int16Row> rows;
    const size_t lines = static_cast<size_t>(common::int16_row_bytes(cols)) / sizeof(Line);
    if (store.size() < lines * static_cast<size_t>(nt)) store.resize(lines * static_cast<size_t>(nt));
    rows.resize(static_cast<size_t>(nt));
    for (size_t t = 0; t < rows.size(); ++t) {
        rows[t] = common::int16_row_at(store.data() + t * lines, cols);
        common::int16_codes(act[t], cols, rows[t]);
    }
    return rows.data();
}

/// expert_rows, or with `in16`, the rows of `act` in 16 bits, their products.
void expert_rows(QuantFormat fmt, const uint8_t* w, int64_t row_bytes, int cols, const float* const* act, const common::Int16Row* in16, int nt,
                 float* const* out, int rows) {
    if (in16 != nullptr) return common::int16_rows(fmt, w, row_bytes, cols, in16, nt, out, rows);
    expert_rows(fmt, w, row_bytes, cols, act, nt, out, rows);
}

void expert_rows_by_column(QuantFormat fmt, const uint8_t* m, int n_rows, int cols, const float* const* act, int nt,
                           float* const* out, int r0, int rows) {
    if (cpu_expert_avx2_available() && cpu_expert_rows_by_column_avx2(fmt, m, n_rows, cols, act, nt, out, r0, rows)) return;
    say_scalar(fmt, cols);
    const expert_math::ByColumn at{n_rows, cols, cpu_detail::by_column_scale_bytes(fmt)};
    for (int t = 0; t < nt; ++t)
        for (int r = 0; r < rows; ++r) out[t][r] = cpu_detail::dot_by_column(fmt, m, at, r0 + r, act[t]);
}

// ---- grouped execution ------------------------------------------------------------------------------------------

struct RunCtx {
    const CpuExpertArgs* args = nullptr;
    const CpuExpertPlan* plan = nullptr;
    bool gated = true;
    bool fused = false;
    bool split = false;
    ActivationKind activation = ActivationKind::SwiGLU;
    int n_embd = 0;
    int n_ff = 0;
    int n_expert = 0;
    int top_k = 0;
    int row_base = 0;
    int64_t gate_row_bytes = 0, up_row_bytes = 0;
    int64_t gate_matrix_bytes = 0, up_matrix_bytes = 0;   ///< the gate's 0 for ungated experts
    int64_t down_row_bytes = 0;
    int64_t down_matrix_bytes = 0;
    int64_t gu_stride = 0;
    int64_t gate_stride = 0;
    int64_t up_stride = 0;
    int64_t down_stride = 0;
    const uint8_t* gu_blob = nullptr;
    const uint8_t* gate_blob = nullptr;
    const uint8_t* up_blob = nullptr;
    const uint8_t* down_blob = nullptr;
    float* ff = nullptr;
    float* delta = nullptr;
    const int32_t* used = nullptr;        ///< the experts of this block, ascending; the arrays below follow this order
    const int* offsets = nullptr;
    const int* slots = nullptr;
    std::atomic<int>* up_left = nullptr;  ///< per expert: its up/gate tasks still running or waiting
};

struct RowTask {
    bool down = false;
    int place = 0;   ///< of the expert in RunCtx::used
    int r0 = 0;
    int r1 = 0;
};

/// A buffer that starts on a cache line, so that no vector load of the rows crosses one.
class Floats {
public:
    float* at_least(size_t n) {
        constexpr size_t kLine = 64;
        if (v_.size() < n + kLine / sizeof(float)) v_.resize(n + kLine / sizeof(float));
        const uintptr_t at = reinterpret_cast<uintptr_t>(v_.data());
        return v_.data() + (kLine - at % kLine) % kLine / sizeof(float);
    }

private:
    std::vector<float> v_;
};

inline bool slot_selected(const CpuExpertArgs& args, int global_row, int k, int n_expert, int top_k, int start,
                          int count, int32_t& id, float& weight) {
    const size_t at = static_cast<size_t>(global_row) * static_cast<size_t>(top_k) + static_cast<size_t>(k);
    id = args.ids[at];
    if (id < 0 || id >= n_expert) return false;
    if (count > 0 && (id < start || id >= start + count)) return false;
    weight = args.weights != nullptr ? args.weights[at] : 1.0f;
    return weight != 0.0f;
}

inline const uint8_t* down_matrix(const RunCtx& ctx, int64_t e) {
    return ctx.plan->blobs != nullptr ? ctx.plan->blobs[e] + ctx.gate_matrix_bytes + ctx.up_matrix_bytes
                                      : ctx.down_blob + e * ctx.down_stride;
}

void run_up_task(const RunCtx& ctx, const RowTask& task) {
    const CpuExpertArgs& args = *ctx.args;
    const int off = ctx.offsets[task.place];
    const int count = ctx.offsets[task.place + 1] - off;
    const int64_t e = ctx.used[task.place];
    const int len = task.r1 - task.r0;
    const int top_k = ctx.top_k;
    const int n_embd = ctx.n_embd;
    const int n_ff = ctx.n_ff;
    const float* x = args.x;
    const int row_base = ctx.row_base;

    thread_local std::vector<const float*> act_ptrs;
    thread_local std::vector<float*> out_ptrs;
    thread_local std::vector<float*> gate_ptrs;
    thread_local std::vector<float> gate_buf;
    thread_local std::vector<float> up_buf;
    act_ptrs.resize(static_cast<size_t>(count));
    out_ptrs.resize(static_cast<size_t>(count));

    const int* slots = ctx.slots + off;
    if (!ctx.gated) {
        for (int t = 0; t < count; ++t) {
            const int slot = slots[t];
            const int lr = slot / top_k;
            act_ptrs[static_cast<size_t>(t)] =
                x + static_cast<size_t>(row_base + lr) * static_cast<size_t>(n_embd);
            out_ptrs[static_cast<size_t>(t)] =
                ctx.ff + static_cast<size_t>(slot) * static_cast<size_t>(n_ff) + static_cast<size_t>(task.r0);
        }
        const uint8_t* up = (ctx.plan->blobs != nullptr ? ctx.plan->blobs[e] : ctx.up_blob + e * ctx.up_stride) +
                            static_cast<int64_t>(task.r0) * ctx.up_row_bytes;
        expert_rows(ctx.plan->gate_up_fmt, up, ctx.up_row_bytes, n_embd, act_ptrs.data(),
                    ctx.plan->int16_inputs ? int16_inputs(act_ptrs.data(), count, n_embd) : nullptr, count, out_ptrs.data(), len);
        for (int t = 0; t < count; ++t) {
            const int slot = slots[t];
            float* dst = ctx.ff + static_cast<size_t>(slot) * static_cast<size_t>(n_ff) +
                         static_cast<size_t>(task.r0);
            const float cap = ctx.plan->relu2_cap;
            if (ctx.activation == ActivationKind::ReLU2 && cap > 0.0f) {
                if (cpu_expert_avx2_available()) cpu_expert_relu2_capped_avx2(dst, cap, len);
                else for (int j = 0; j < len; ++j) dst[j] = expert_math::relu2_capped(dst[j], cap);
                continue;
            }
            for (int j = 0; j < len; ++j) dst[j] = cpu_detail::activation_ungated(ctx.activation, dst[j]);
        }
        return;
    }

    const size_t buf_n = static_cast<size_t>(count) * static_cast<size_t>(len);
    gate_buf.resize(buf_n);
    up_buf.resize(buf_n);
    gate_ptrs.resize(static_cast<size_t>(count));
    for (int t = 0; t < count; ++t) {
        const int slot = slots[t];
        const int lr = slot / top_k;
        act_ptrs[static_cast<size_t>(t)] =
            x + static_cast<size_t>(row_base + lr) * static_cast<size_t>(n_embd);
        gate_ptrs[static_cast<size_t>(t)] = gate_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(len);
        out_ptrs[static_cast<size_t>(t)] = up_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(len);
    }
    const common::Int16Row* const in16 = ctx.plan->int16_inputs ? int16_inputs(act_ptrs.data(), count, n_embd) : nullptr;
    if (ctx.fused) {
        const uint8_t* gu =
            (ctx.plan->blobs != nullptr ? ctx.plan->blobs[e] : ctx.gu_blob + e * ctx.gu_stride) +
            static_cast<int64_t>(task.r0) * ctx.gate_row_bytes;
        const uint8_t* up = gu + ctx.gate_matrix_bytes + static_cast<int64_t>(task.r0) * (ctx.up_row_bytes - ctx.gate_row_bytes);
        expert_rows(ctx.plan->gate(), gu, ctx.gate_row_bytes, n_embd, act_ptrs.data(), in16, count,
                    gate_ptrs.data(), len);
        expert_rows(ctx.plan->gate_up_fmt, up, ctx.up_row_bytes, n_embd, act_ptrs.data(), in16, count,
                    out_ptrs.data(), len);
    } else {
        const uint8_t* gate = ctx.gate_blob + e * ctx.gate_stride +
                              static_cast<int64_t>(task.r0) * ctx.gate_row_bytes;
        const uint8_t* up = ctx.up_blob + e * ctx.up_stride +
                            static_cast<int64_t>(task.r0) * ctx.up_row_bytes;
        expert_rows(ctx.plan->gate(), gate, ctx.gate_row_bytes, n_embd, act_ptrs.data(), in16, count,
                    gate_ptrs.data(), len);
        expert_rows(ctx.plan->gate_up_fmt, up, ctx.up_row_bytes, n_embd, act_ptrs.data(), in16, count,
                    out_ptrs.data(), len);
    }
    float scale[3] = {1.0f, 1.0f, 1.0f};   // of gate, up and down
    if (ctx.plan->scale_tail) {
        std::memcpy(scale, down_matrix(ctx, e) + ctx.down_matrix_bytes, sizeof scale);
        for (int j = 0; j < count * len; ++j) gate_buf[static_cast<size_t>(j)] *= scale[0];
        for (int j = 0; j < count * len; ++j) up_buf[static_cast<size_t>(j)] *= scale[1];
    }
    for (int t = 0; t < count; ++t) {
        const int slot = slots[t];
        float* dst = ctx.ff + static_cast<size_t>(slot) * static_cast<size_t>(n_ff) +
                     static_cast<size_t>(task.r0);
        const float* g = gate_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(len);
        const float* u = up_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(len);
        const bool swiglu = ctx.activation == ActivationKind::SwiGLU || ctx.activation == ActivationKind::SiLU;
        const float gc = ctx.plan->gate_softcap, uc = ctx.plan->up_softcap;
        if (ctx.plan->gelu_tanh) {
            if (cpu_expert_avx2_available()) cpu_expert_gelu_tanh_avx2(g, u, dst, len);
            else for (int j = 0; j < len; ++j) dst[j] = expert_math::gelu_tanh(g[j]) * u[j];
        } else if (ctx.plan->gate_max > 0.0f) {
            const float gm = ctx.plan->gate_max, ul = ctx.plan->up_limit;
            if (cpu_expert_avx2_available()) cpu_expert_swiglu_clamped_avx2(g, u, dst, gm, ul, len);
            else for (int j = 0; j < len; ++j) dst[j] = expert_math::swiglu_clamped(g[j], u[j], gm, ul);
        } else if (swiglu && gc > 0.0f) {
            if (cpu_expert_avx2_available()) cpu_expert_swiglu_softcapped_avx2(g, u, dst, gc, uc, len);
            else for (int j = 0; j < len; ++j) dst[j] = expert_math::swiglu_softcapped(g[j], u[j], gc, uc);
        } else if (swiglu && cpu_expert_avx2_available()) {
            cpu_expert_swiglu_avx2(g, u, dst, len);
        } else {
            for (int j = 0; j < len; ++j) dst[j] = cpu_detail::activation_gated(ctx.activation, g[j], u[j]);
        }
        if (ctx.plan->scale_tail)
            for (int j = 0; j < len; ++j) dst[j] *= scale[2];
    }
}

void run_down_task(const RunCtx& ctx, const RowTask& task) {
    const int off = ctx.offsets[task.place];
    const int count = ctx.offsets[task.place + 1] - off;
    const int64_t e = ctx.used[task.place];
    const int len = task.r1 - task.r0;
    const int n_embd = ctx.n_embd;
    const int n_ff = ctx.n_ff;

    thread_local std::vector<const float*> act_ptrs;
    thread_local std::vector<float*> out_ptrs;
    act_ptrs.resize(static_cast<size_t>(count));
    out_ptrs.resize(static_cast<size_t>(count));
    const int* slots = ctx.slots + off;
    for (int t = 0; t < count; ++t) {
        const int slot = slots[t];
        act_ptrs[static_cast<size_t>(t)] =
            ctx.ff + static_cast<size_t>(slot) * static_cast<size_t>(n_ff);
        out_ptrs[static_cast<size_t>(t)] =
            ctx.delta + static_cast<size_t>(slot) * static_cast<size_t>(n_embd) + static_cast<size_t>(task.r0);
    }
    const uint8_t* down = down_matrix(ctx, e);
    if (ctx.plan->down_by_column) {
        expert_rows_by_column(ctx.plan->down_fmt, down, n_embd, n_ff, act_ptrs.data(), count, out_ptrs.data(), task.r0, len);
        return;
    }
    expert_rows(ctx.plan->down_fmt, down + static_cast<int64_t>(task.r0) * ctx.down_row_bytes, ctx.down_row_bytes, n_ff,
                act_ptrs.data(), ctx.plan->int16_inputs ? int16_inputs(act_ptrs.data(), count, n_ff) : nullptr, count, out_ptrs.data(), len);
}

void run_task(const RunCtx& ctx, const RowTask& task) {
    std::atomic<int>& up_left = ctx.up_left[task.place];
    if (!task.down) {
        run_up_task(ctx, task);
        up_left.fetch_sub(1, std::memory_order_release);
        return;
    }
    while (up_left.load(std::memory_order_acquire) != 0) platform::cpu_relax();
    run_down_task(ctx, task);
}

}  // namespace

Result run_cpu_expert(const CpuExpertArgs& args, const char* backend_tag) {
    const std::string prefix = std::string(backend_tag != nullptr ? backend_tag : "cpu") + " cpu_expert: ";
    const auto fail = [&](const std::string& m) { return error(prefix + m); };
    const auto refuse = [&](const std::string& m) { return refused(prefix + m); };

    const CpuExpertPlan* plan = args.plan;
    if (plan == nullptr) return fail("null plan");
    if (args.x == nullptr || (args.out == nullptr && args.slot_out == nullptr) || args.ids == nullptr || args.rows <= 0) {
        return fail("null x/out/ids or invalid rows");
    }
    if (args.top_k <= 0) return fail("top_k must be positive");
    if (plan->n_embd <= 0 || plan->n_ff <= 0 || plan->n_expert <= 0) {
        return fail("invalid plan geometry");
    }
    const bool gated = plan->gated;
    if (plan->blobs == nullptr && plan->down_weights == nullptr) return fail("host down weights are not populated");
    const bool one_blob = plan->blobs != nullptr || plan->gate_up_weights != nullptr;
    const bool split_gated = gated && !one_blob;
    if (gated) {
        if (!one_blob && (plan->gate_weights == nullptr || plan->up_weights == nullptr)) {
            return fail("gated plan needs gate_up_weights or gate_weights+up_weights");
        }
    } else {
        if (plan->blobs == nullptr && plan->up_weights == nullptr) {
            return fail("ungated plan needs up_weights (gate_up_weights is not used)");
        }
        if (plan->gate_up_weights != nullptr || plan->gate_weights != nullptr) {
            return fail("ungated plan must not carry gate/gate_up weights");
        }
    }
    if (!cpu_detail::format_supported(plan->gate_up_fmt) || !cpu_detail::format_supported(plan->gate()) || !cpu_detail::format_supported(plan->down_fmt)) {
        return refuse("unsupported expert quant format");
    }
    const uint32_t act_code = (plan->flags >> kActShift) & kActMask;
    if (act_code > static_cast<uint32_t>(ActivationKind::Identity)) {
        return refuse("invalid activation flag " + std::to_string(act_code) + " in CpuExpertPlan.flags bits 0..2");
    }
    const ActivationKind activation = static_cast<ActivationKind>(act_code);
    if (!gated && !cpu_detail::activation_ungated_supported(activation)) {
        return refuse("activation kind is gated-only and cannot run on ungated experts");
    }
    const bool capped = plan->gate_softcap != 0.0f || plan->up_softcap != 0.0f;
    if (capped && (!gated || !(plan->gate_softcap > 0.0f) || !(plan->up_softcap > 0.0f) ||
                   (activation != ActivationKind::SwiGLU && activation != ActivationKind::SiLU)))
        return refuse("soft caps need a gated SwiGLU and both caps");
    if ((plan->gelu_tanh || plan->gate_max != 0.0f || plan->up_limit != 0.0f) &&
        (!gated || capped || plan->scale_tail || (plan->gelu_tanh ? plan->gate_max != 0.0f || plan->up_limit != 0.0f : !(plan->gate_max > 0.0f) || !(plan->up_limit > 0.0f))))
        return refuse("hard limits or GELU need gated experts without soft caps or a tail of scales, one of the two, both limits");
    if (plan->down_by_column && (cpu_detail::by_column_scale_bytes(plan->down_fmt) == 0 || plan->n_embd % 32 != 0 || plan->n_ff % 32 != 0))
        return refuse("down weights by column need MXFP4 or Q4_0 and multiples of 32");
    if (plan->scale_tail && !gated) return refuse("a tail of scales needs gated experts");
    if (plan->int16_inputs && (plan->down_by_column || plan->scale_tail || !common::int16_rows_take(plan->gate_up_fmt, plan->n_embd) ||
                               !common::int16_rows_take(plan->gate(), plan->n_embd) || !common::int16_rows_take(plan->down_fmt, plan->n_ff)))
        return refuse("inputs in 16 bits need rows of a type that has them, whole blocks and AVX2");
    const int64_t gate_row_bytes = cpu_detail::format_row_bytes(plan->gate(), plan->n_embd), up_row_bytes = cpu_detail::format_row_bytes(plan->gate_up_fmt, plan->n_embd);
    const int64_t down_row_bytes = cpu_detail::format_row_bytes(plan->down_fmt, plan->n_ff);
    if (gate_row_bytes <= 0 || up_row_bytes <= 0 || down_row_bytes <= 0) return fail("invalid block geometry");

    const int n_embd = plan->n_embd;
    const int n_ff = plan->n_ff;
    const int n_expert = plan->n_expert;
    const int top_k = args.top_k;
    const int64_t gate_matrix_bytes = gated ? static_cast<int64_t>(n_ff) * gate_row_bytes : 0, up_matrix_bytes = static_cast<int64_t>(n_ff) * up_row_bytes;
    const int64_t gu_expert_bytes = gate_matrix_bytes + up_matrix_bytes;
    const int64_t down_expert_bytes = static_cast<int64_t>(n_embd) * down_row_bytes;
    const int64_t gu_stride = plan->gate_up_expert_stride > 0 ? plan->gate_up_expert_stride : gu_expert_bytes;
    const int64_t gate_stride = plan->gate_expert_stride > 0 ? plan->gate_expert_stride : gate_matrix_bytes;
    const int64_t up_stride = plan->up_expert_stride > 0 ? plan->up_expert_stride : up_matrix_bytes;
    const int64_t down_stride = plan->down_expert_stride > 0 ? plan->down_expert_stride : down_expert_bytes;
    if (plan->scale_tail && plan->blobs == nullptr && down_stride < down_expert_bytes + 16)
        return fail("the experts' stride leaves no place for their scales");

    const int n_threads = threads_for(args.n_threads);

    const int64_t per_row_scratch =
        static_cast<int64_t>(top_k) * (static_cast<int64_t>(n_ff) + static_cast<int64_t>(n_embd)) * 4;
    constexpr int64_t kScratchBudget = 64ll << 20;
    int block_rows = args.rows;
    if (args.slot_out == nullptr && per_row_scratch > 0) {
        const int64_t max_rows = kScratchBudget / per_row_scratch;
        if (max_rows < 1) {
            block_rows = 1;
        } else if (block_rows > max_rows) {
            block_rows = static_cast<int>(max_rows);
        }
    }

    // By column, 128 rows are one cache line of every column.
    const int up_chunk = 64, down_chunk = plan->down_by_column ? 128 : 64;
    thread_local std::vector<std::pair<int32_t, int>> picks;   // expert and slot of every assignment
    thread_local std::vector<int32_t> used;
    thread_local std::vector<int32_t> place;   // of an expert in `used`; -1 for every other one, and for all between calls
    if (place.size() < static_cast<size_t>(n_expert)) place.resize(static_cast<size_t>(n_expert), -1);
    thread_local std::vector<int> offsets;
    thread_local std::vector<int> slot_flat;
    thread_local std::vector<RowTask> tasks;
    thread_local std::unique_ptr<std::atomic<int>[]> up_left;
    thread_local int up_left_n = 0;
    thread_local Floats ff_scratch;
    thread_local Floats delta_scratch;

    RunCtx ctx;
    ctx.args = &args;
    ctx.plan = plan;
    ctx.gated = gated;
    ctx.fused = gated && !split_gated;
    ctx.split = split_gated;
    ctx.activation = activation;
    ctx.n_embd = n_embd;
    ctx.n_ff = n_ff;
    ctx.n_expert = n_expert;
    ctx.top_k = top_k;
    ctx.gate_row_bytes = gate_row_bytes, ctx.up_row_bytes = up_row_bytes;
    ctx.gate_matrix_bytes = gate_matrix_bytes, ctx.up_matrix_bytes = up_matrix_bytes;
    ctx.down_row_bytes = down_row_bytes;
    ctx.down_matrix_bytes = down_expert_bytes;
    ctx.gu_stride = gu_stride;
    ctx.gate_stride = gate_stride;
    ctx.up_stride = up_stride;
    ctx.down_stride = down_stride;
    ctx.gu_blob = static_cast<const uint8_t*>(plan->gate_up_weights);
    ctx.gate_blob = static_cast<const uint8_t*>(plan->gate_weights);
    ctx.up_blob = static_cast<const uint8_t*>(plan->up_weights);
    ctx.down_blob = static_cast<const uint8_t*>(plan->down_weights);

    for (int row_base = 0; row_base < args.rows; row_base += block_rows) {
        const int m = std::min(block_rows, args.rows - row_base);
        ctx.row_base = row_base;

        // Only the experts in use are walked: a plan may hold thousands.
        picks.clear();
        used.clear();
        for (int lr = 0; lr < m; ++lr) {
            for (int k = 0; k < top_k; ++k) {
                int32_t id = 0;
                float w = 0.0f;
                if (!slot_selected(args, row_base + lr, k, n_expert, top_k, args.expert_start, args.expert_count, id, w)) {
                    continue;
                }
                picks.emplace_back(id, lr * top_k + k);
                if (place[static_cast<size_t>(id)] < 0) {
                    place[static_cast<size_t>(id)] = 0;
                    used.push_back(id);
                }
            }
        }
        std::sort(used.begin(), used.end());
        const int n_used = static_cast<int>(used.size());
        for (int e = 0; e < n_used; ++e) place[static_cast<size_t>(used[static_cast<size_t>(e)])] = e;
        // offsets[e + 1] first counts, then is where the next slot of expert e goes, and ends as the end of its slots.
        offsets.assign(static_cast<size_t>(n_used) + 2, 0);
        for (const auto& [id, slot] : picks) ++offsets[static_cast<size_t>(place[static_cast<size_t>(id)]) + 2];
        for (size_t e = 2; e < offsets.size(); ++e) offsets[e] += offsets[e - 1];
        slot_flat.resize(picks.size());
        for (const auto& [id, slot] : picks)
            slot_flat[static_cast<size_t>(offsets[static_cast<size_t>(place[static_cast<size_t>(id)]) + 1]++)] = slot;
        for (const int32_t id : used) place[static_cast<size_t>(id)] = -1;
        if (up_left_n < n_used) {
            up_left = std::make_unique<std::atomic<int>[]>(static_cast<size_t>(n_used));
            up_left_n = n_used;
        }

        const size_t ff_n = static_cast<size_t>(m) * static_cast<size_t>(top_k) * static_cast<size_t>(n_ff);
        const size_t delta_n = static_cast<size_t>(m) * static_cast<size_t>(top_k) * static_cast<size_t>(n_embd);
        ctx.ff = ff_scratch.at_least(ff_n);
        ctx.delta = args.slot_out != nullptr ? args.slot_out : delta_scratch.at_least(delta_n);
        ctx.used = used.data();
        ctx.offsets = offsets.data();
        ctx.slots = slot_flat.data();
        ctx.up_left = up_left.get();

        // Every up/gate task is claimed before the first down task, so a down task waits only for tasks already running.
        tasks.clear();
        for (const bool down : {false, true}) {
            const int rows = down ? n_embd : n_ff, chunk = down ? down_chunk : up_chunk;
            for (int e = 0; e < n_used; ++e) {
                if (!down) up_left[static_cast<size_t>(e)].store((rows + chunk - 1) / chunk);
                for (int r0 = 0; r0 < rows; r0 += chunk) tasks.push_back({down, e, r0, std::min(r0 + chunk, rows)});
            }
        }
        const RowTask* list = tasks.data();
        parallel_for(n_threads, static_cast<int64_t>(tasks.size()), 1, [&ctx, list](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) run_task(ctx, list[i]);
        }, row_base == 0 ? args.beside : nullptr);

        if (args.slot_out != nullptr) continue;
        // Weighted reduction over k in fixed ascending order, overwriting out[row][d].
        const int64_t total_out = static_cast<int64_t>(m) * n_embd;
        auto reduce_range = [&](int64_t b, int64_t e) {
            for (int64_t idx = b; idx < e; ++idx) {
                const int lr = static_cast<int>(idx / n_embd);
                const int d = static_cast<int>(idx % n_embd);
                const int gr = row_base + lr;
                float sum = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    int32_t id = 0;
                    float w = 0.0f;
                    if (!slot_selected(args, gr, k, n_expert, top_k, args.expert_start, args.expert_count, id, w)) {
                        continue;
                    }
                    const size_t slot = static_cast<size_t>(lr) * static_cast<size_t>(top_k) + static_cast<size_t>(k);
                    sum += w * ctx.delta[slot * static_cast<size_t>(n_embd) + static_cast<size_t>(d)];
                }
                args.out[static_cast<size_t>(gr) * static_cast<size_t>(n_embd) + static_cast<size_t>(d)] = sum;
            }
        };
        if (total_out > 16384 && n_threads > 1) {
            const int64_t chunk = std::max<int64_t>(64, std::min<int64_t>(2048, total_out / (n_threads * 4)));
            parallel_for(n_threads, total_out, chunk, reduce_range);
        } else {
            reduce_range(0, total_out);
        }
    }
    return {};
}

bool cpu_rows_fast(QuantFormat fmt, int cols) {
    // no rows: the kernels only say whether they take the matrix
    if (cols > 0 && cpu_expert_avx2_available() && cpu_expert_rows_avx2(fmt, nullptr, cpu_detail::format_row_bytes(fmt, cols), cols, nullptr, 0, nullptr, 0)) return true;
    say_scalar(fmt, cols);
    return false;
}

int cpu_pool_threads(int cores, double quota) {
    return kernels::cpu::auto_pool_workers(cores, 0, 0, false, quota, kernels::cpu::PoolAffinity::All);
}

int cpu_task_threads(int n_threads) { return threads_for(n_threads); }

void set_cpu_threads(int n) { g_asked_threads.store(std::max(n, 0), std::memory_order_relaxed); }

void run_cpu_tasks(int n_threads, int n, const std::function<void(int)>& task) {
    parallel_for(threads_for(n_threads), n, 1, [&task](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) task(static_cast<int>(i));
    });
}

Result run_cpu_swiglu(const CpuMatrix& gate, const CpuMatrix& up, const CpuMatrix& down, const float* x, float* y, int rows, int n_threads) {
    constexpr int kRowsATask = 64;
    if (x == nullptr || y == nullptr || rows <= 0 || gate.n_out != up.n_out || gate.n_in != up.n_in || down.n_in != up.n_out) return error("cpu_swiglu: a bad call");
    for (const CpuMatrix* m : {&gate, &up, &down})
        if (m->w == nullptr || !cpu_detail::format_supported(m->fmt) || cpu_detail::format_row_bytes(m->fmt, m->n_in) <= 0) return refused("cpu_swiglu: an unsupported matrix");
    n_threads = threads_for(n_threads);
    /// `v`'s room for n floats, at the start of a cache line.
    const auto lined = [](std::vector<float>& v, size_t n) {
        v.resize(std::max(v.size(), n + 16));
        return reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(v.data()) + 63) / 64 * 64);
    };
    static thread_local std::vector<float> hidden;
    float* h = lined(hidden, static_cast<size_t>(rows) * static_cast<size_t>(up.n_out));
    /// Outputs [b, e) of every row; `ld` apart in `out`.
    const auto product = [rows](const CpuMatrix& m, const float* in, float* out, size_t ld, int64_t b, int64_t e) {
        const int64_t row_bytes = cpu_detail::format_row_bytes(m.fmt, m.n_in);
        thread_local std::vector<const float*> from;
        thread_local std::vector<float*> to;
        from.resize(static_cast<size_t>(rows)), to.resize(static_cast<size_t>(rows));
        for (size_t t = 0; t < static_cast<size_t>(rows); ++t) from[t] = in + t * static_cast<size_t>(m.n_in), to[t] = out + t * ld;
        expert_rows(m.fmt, m.w + b * row_bytes, row_bytes, m.n_in, from.data(), rows, to.data(), static_cast<int>(e - b));
        for (size_t t = 0; m.scale != 1.0f && t < to.size(); ++t)
            for (int64_t i = 0; i < e - b; ++i) to[t][i] *= m.scale;
    };
    parallel_for(n_threads, up.n_out, kRowsATask, [&, h](int64_t b, int64_t e) {
        thread_local std::vector<float> gate_out;
        const int n = static_cast<int>(e - b);
        float* g = lined(gate_out, static_cast<size_t>(rows) * kRowsATask);
        product(gate, x, g, kRowsATask, b, e);
        product(up, x, h + b, static_cast<size_t>(up.n_out), b, e);
        for (int t = 0; t < rows; ++t) {
            float* u = h + static_cast<size_t>(t) * static_cast<size_t>(up.n_out) + b;
            const float* gt = g + static_cast<size_t>(t) * kRowsATask;
            if (cpu_expert_avx2_available()) cpu_expert_swiglu_avx2(gt, u, u, n);
            else for (int i = 0; i < n; ++i) u[i] = expert_math::silu(gt[i]) * u[i];
        }
    });
    parallel_for(n_threads, down.n_out, kRowsATask, [&, h](int64_t b, int64_t e) { product(down, h, y + b, static_cast<size_t>(down.n_out), b, e); });
    return {};
}

}  // namespace basalt::backend::common
