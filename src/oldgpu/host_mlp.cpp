// src/oldgpu/host_mlp.cpp - see host_mlp.hpp.
#include "oldgpu/host_mlp.hpp"

#include "backend/common/cpu_expert_run.hpp"
#include "backend/common/weight_memory.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"
#include "oldgpu/row_product.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace basalt::oldgpu {
namespace {

constexpr size_t kAlign = 256;

bool good(cudaError_t e, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("the MLPs in host memory: ") + cudaGetErrorString(e);
    return false;
}

/// Calls f(matrix, its offset, its bytes) for the three, one behind another.
template <class M, class F>
size_t lay_out(M& m, F f) {
    size_t at = 0;
    for (auto* x : {&m.gate, &m.up, &m.down}) {
        const size_t n = matrix_bytes(x->type, x->n_out, x->n_in);
        f(*x, at, n);
        at += (n + matrix_tail(x->type, x->n_in) + kAlign - 1) / kAlign * kAlign;
    }
    return at;
}

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

constexpr double kSlow = 2.5;   ///< the CPU's time for an MLP's single row over a copy's from which the link takes them all

/// `to` follows `seen` by a quarter; the first one sets it.
void follow(double& to, double seen) { to = to == 0 ? seen : to + (seen - to) / 4; }

}  // namespace

HostMlps::~HostMlps() {
    if (link_ != nullptr) cudaStreamSynchronize(link_);
    for (Place& p : places_) {
        if (p.p != nullptr) backend::WeightMemory::instance().free(p.p);
        if (p.begun != nullptr) cudaEventDestroy(p.begun);
        if (p.ready != nullptr) cudaEventDestroy(p.ready);
        if (p.used != nullptr) cudaEventDestroy(p.used);
    }
    if (link_ != nullptr) cudaStreamDestroy(link_);
    for (const Held& h : mlps_) {
        if (h.locked) cudaFreeHost(h.host);
        else platform::free_aligned(h.host);
    }
}

void share_with_cpu(Mlp& m) {
    for (Matrix* x : {&m.gate, &m.up, &m.down}) x->on_cpu = x->scales == nullptr && row_product_takes(static_cast<backend::QuantFormat>(x->type), x->n_in);
}

size_t HostMlps::bytes(const Mlp& m) {
    return lay_out(m, [](const Matrix&, size_t, size_t) {});
}

uint64_t HostMlps::held() const {
    uint64_t n = 0;
    for (const Held& h : mlps_) n += h.bytes;
    return n;
}

/// Memory for an MLP: page-locked, or where the driver locks no more of it (half of the RAM under Windows) and the RAM has room,
/// ordinary memory, from which a copy to the card goes through the driver's own.
bool HostMlps::take(Held& h, bool lock, std::string& err) {
    const cudaError_t e = lock ? cudaHostAlloc(reinterpret_cast<void**>(&h.host), h.bytes, cudaHostAllocDefault) : cudaErrorMemoryAllocation;
    if (e == cudaSuccess) return true;
    const bool refused = e == cudaErrorMemoryAllocation || e == cudaErrorOperatingSystem || e == cudaErrorNotSupported;
    if (refused && platform::available_memory() > h.bytes + platform::ram_reserve())
        h.host = static_cast<uint8_t*>(platform::alloc_aligned(h.bytes, platform::system_page_size()));
    else h.host = nullptr;
    h.locked = false;
    return h.host != nullptr || good(e, err);
}

bool HostMlps::add(const Mlp& m, std::string& err, bool lock) {
    for (const Matrix* x : {&m.gate, &m.up, &m.down})
        if (!x->on_cpu)
            return err = "an MLP with a matrix of type " + std::to_string(x->type) + " cannot stay in host memory: the card has no rows with the CPU's bits", false;
    for (const Matrix* x : {&m.gate, &m.up, &m.down}) backend::common::cpu_rows_fast(static_cast<backend::QuantFormat>(x->type), x->n_in);
    Held h;
    h.m = m, h.bytes = bytes(m);
    if (!take(h, lock, err)) return false;
    mlps_.push_back(h);
    std::memset(h.host, 0, h.bytes);
    lay_out(mlps_.back().m, [&](Matrix& x, size_t at, size_t n) {
        std::memcpy(h.host + at, x.w, n);
        x.w = h.host + at;
        x.tail = matrix_tail(x.type, x.n_in);
    });
    return true;
}

bool HostMlps::open(const Dense& dense, size_t place_bytes, std::string& err) {
    if (mlps_.empty()) return true;
    uint64_t loose = 0;
    for (const Held& h : mlps_) loose += h.locked ? 0 : h.bytes;
    if (loose > 0)
        log::warn("basalt", "the model will run slower: the driver refused to lock %.1f of the %.1f GiB that it keeps in RAM", static_cast<double>(loose) / 0x1p30,
                  static_cast<double>(held()) / 0x1p30);
    if (!good(cudaStreamCreateWithFlags(&link_, cudaStreamNonBlocking), err)) return false;
    for (Place& p : places_)
        if (!good(backend::WeightMemory::instance().alloc(reinterpret_cast<void**>(&p.p), place_bytes), err) ||
            !good(cudaEventCreate(&p.begun), err) || !good(cudaEventCreate(&p.ready), err) || !good(cudaEventCreateWithFlags(&p.used, cudaEventDisableTiming), err))
            return false;
    for (Held& h : mlps_)
        for (Matrix* x : {&h.m.gate, &h.m.up, &h.m.down}) dense.load(*x);
    // the first MLP crosses now: it is the link's first time, and with one or two MLPs they stay on the card
    if (!bring(0, 0, err) || !good(cudaEventSynchronize(places_[0].ready), err)) return false;
    copied(places_[0]);
    return true;
}

bool HostMlps::bring(int i, int place, std::string& err) {
    Place& p = places_[place];
    const Held& h = mlps_[static_cast<size_t>(i)];
    p.holds = i, p.timed = false, p.wanted = false;
    p.due = link_free_ = std::max(now_s(), link_free_) + link_byte_ * static_cast<double>(h.bytes);
    return good(cudaStreamWaitEvent(link_, p.used, 0), err) && good(cudaEventRecord(p.begun, link_), err) &&
           good(cudaMemcpyAsync(p.p, h.host, h.bytes, cudaMemcpyHostToDevice, link_), err) && good(cudaEventRecord(p.ready, link_), err);
}

void HostMlps::copied(Place& p) {
    float ms = 0;
    if (p.timed || cudaEventElapsedTime(&ms, p.begun, p.ready) != cudaSuccess) return;
    p.timed = true;
    follow(link_byte_, 1e-3 * static_cast<double>(ms) / static_cast<double>(mlps_[static_cast<size_t>(p.holds)].bytes));
}

bool HostMlps::send_ahead(int i, int rows, bool card, double now, std::string& err) {
    const struct { double cpu, between; } pace{pace_.cpu_byte(rows), between_[rows]};
    const int n = static_cast<int>(mlps_.size());
    if (pace.cpu == 0) return true;   // the CPU has not shown its time yet
    for (int place = 0; place < 2; ++place) {
        Place& p = places_[place];
        const Place& other = places_[place ^ 1];
        if (p.wanted || (card && p.holds == i)) continue;
        // the layers' way from here, every MLP that is not due on the card taken by the CPU
        double at = now + (card ? 0 : pace.cpu * static_cast<double>(mlps_[static_cast<size_t>(i)].bytes));
        for (int k = 1; k < n; ++k) {
            const int j = (i + k) % n;
            const double bytes = static_cast<double>(mlps_[static_cast<size_t>(j)].bytes);
            at += pace.between;
            if (other.holds == j) continue;   // the card's
            if (p.holds == j) break;          // what this place has comes first
            // a copy that comes a little late is waited for (few()): that costs less than leaving the place empty
            if (at + pace.cpu * bytes / 4 >= std::max(now, link_free_) + link_byte_ * bytes) {
                if (!bring(j, place, err)) return false;
                p.wanted = true;
                break;
            }
            at += pace.cpu * bytes;
        }
    }
    return true;
}

bool HostMlps::few(int i, int rows, cudaStream_t s, Mlp& m, bool& card, std::string& err) {
    if (rows < 1 || rows > kFew) return err = "the MLPs in host memory: " + std::to_string(rows) + " rows are not a few", false;
    const double now = now_s();
    const Held& h = mlps_[static_cast<size_t>(i)];
    if (i <= walk_at_ || rows != walk_rows_) {   // a new walk
        if (walk_at_ >= 0 && walk_rows_ == 1) walked(now - walk_from_);
        walk_from_ = now, walk_rows_ = rows;
    }
    walk_at_ = i;
    card = false;
    // While the CPU computes one MLP the link fills both places at most, so a CPU that needs kSlow copies' time has no
    // part in single rows: one MLP shows it, and no walk is spent on it.
    if (rows == 1 && trial_.way != kLink && pace_.timed(1) > kSlow * link_byte_) trial_ = Trial{kLink, kLink, {}, 0, 0};
    const Way way = rows == 1 ? trial_.way : pace_.way(rows, link_byte_);
    if (way == kCpu) return true;
    if (way == kLink) return card = true, on_card(i, s, m, err);
    const double cpu = pace_.cpu_byte(rows);
    for (Place& p : places_) {
        if (p.holds != i) continue;
        // there already, or nearer than the CPU's own time for it
        if (cudaEventQuery(p.ready) == cudaSuccess) copied(p), card = true;
        else card = p.due - now < cpu * static_cast<double>(h.bytes);
        p.wanted = false;
        if (!card) continue;
        m = h.m;
        for (Matrix* x : {&m.gate, &m.up, &m.down}) x->w = p.p + (x->w - h.host);
        if (!good(cudaStreamWaitEvent(s, p.ready, 0), err)) return false;
    }
    if (!send_ahead(i, rows, card, now, err)) return false;
    if (card) last_ = i, last_rows_ = rows, left_ = now_s();
    return true;
}

void HostMlps::walked(double s) {
    Trial& t = trial_;
    if (t.left == 0) {
        if (++t.settled < kEvery) return;
        t = Trial{kCpu, t.best};   // the trial again, every way timed anew: the CPU by one MLP where it was too slow
        if (pace_.timed(1) > kSlow * link_byte_) pace_.forget(1);
        return;
    }
    if (t.left < kWalks) t.least[t.way] = t.least[t.way] == 0 ? s : std::min(t.least[t.way], s);
    if (--t.left > 0) return;
    // the next way; the link alone only where a copy takes no longer than the CPU: otherwise both together beat it
    Way next = static_cast<Way>(t.way + 1);
    if (next == kLink && pace_.timed(1) < link_byte_) next = kWays;
    if (next < kWays) {
        t.way = next, t.left = kWalks;
        return;
    }
    Way best = t.best;   // what it had stays unless another way is 3 % quicker
    if (t.least[best] == 0) best = kCpu;
    for (const Way w : {kCpu, kBoth, kLink})
        if (t.least[w] > 0 && t.least[w] < 0.97 * t.least[best]) best = w;
    t.way = t.best = best, t.settled = 0;
}

bool HostMlps::on_card(int i, cudaStream_t s, Mlp& m, std::string& err) {
    int place = places_[0].holds == i ? 0 : 1;
    if (places_[place].holds != i && !bring(i, place, err)) return false;
    if (const int next = (i + 1) % static_cast<int>(mlps_.size()); places_[0].holds != next && places_[1].holds != next && !bring(next, place ^ 1, err)) return false;
    places_[0].wanted = places_[1].wanted = false;
    last_ = -1;
    const Held& h = mlps_[static_cast<size_t>(i)];
    m = h.m;
    for (Matrix* x : {&m.gate, &m.up, &m.down}) x->w = places_[place].p + (x->w - h.host);
    return good(cudaStreamWaitEvent(s, places_[place].ready, 0), err);
}

bool HostMlps::used(int i, cudaStream_t s, std::string& err) {
    for (Place& p : places_)
        if (p.holds == i) return good(cudaEventRecord(p.used, s), err);
    return true;
}

bool HostMlps::run(int i, const float* x, float* y, int rows, int threads, std::string& err) {
    const Mlp& m = mlps_[static_cast<size_t>(i)].m;
    const auto host = [](const Matrix& w) { return backend::common::CpuMatrix{static_cast<backend::QuantFormat>(w.type), w.w, w.n_out, w.n_in, w.scale}; };
    const double from = now_s();
    const backend::Result r = backend::common::run_cpu_swiglu(host(m.gate), host(m.up), host(m.down), x, y, rows, threads);
    if (!r.ok()) return err = r.message, false;
    if (rows > kFew) return true;
    // the pace of a few rows: this MLP's time, and the layers' since the MLP before it in the same round
    if (last_ >= 0 && last_ < i && last_rows_ == rows) follow(between_[rows], from - left_);
    left_ = now_s(), last_ = i, last_rows_ = rows;
    pace_.cpu_took(rows, (left_ - from) / static_cast<double>(mlps_[static_cast<size_t>(i)].bytes));
    return true;
}

}  // namespace basalt::oldgpu
