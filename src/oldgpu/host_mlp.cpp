// src/oldgpu/host_mlp.cpp - see host_mlp.hpp.
#include "oldgpu/host_mlp.hpp"

#include "backend/common/cpu_expert_run.hpp"
#include "backend/common/weight_memory.hpp"
#include "oldgpu/row_product.hpp"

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

}  // namespace

HostMlps::~HostMlps() {
    if (link_ != nullptr) cudaStreamSynchronize(link_);
    for (Place& p : places_) {
        if (p.p != nullptr) backend::WeightMemory::instance().free(p.p);
        if (p.ready != nullptr) cudaEventDestroy(p.ready);
        if (p.used != nullptr) cudaEventDestroy(p.used);
    }
    if (link_ != nullptr) cudaStreamDestroy(link_);
    for (const Held& h : mlps_) cudaFreeHost(h.host);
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

bool HostMlps::add(const Mlp& m, std::string& err) {
    for (const Matrix* x : {&m.gate, &m.up, &m.down})
        if (!x->on_cpu)
            return err = "an MLP with a matrix of type " + std::to_string(x->type) + " cannot stay in host memory: the card has no rows with the CPU's bits", false;
    for (const Matrix* x : {&m.gate, &m.up, &m.down}) backend::common::cpu_rows_fast(static_cast<backend::QuantFormat>(x->type), x->n_in);
    Held h;
    h.m = m, h.bytes = bytes(m);
    if (!good(cudaHostAlloc(reinterpret_cast<void**>(&h.host), h.bytes, cudaHostAllocDefault), err)) return false;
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
    if (!good(cudaStreamCreateWithFlags(&link_, cudaStreamNonBlocking), err)) return false;
    for (Place& p : places_)
        if (!good(backend::WeightMemory::instance().alloc(reinterpret_cast<void**>(&p.p), place_bytes), err) ||
            !good(cudaEventCreateWithFlags(&p.ready, cudaEventDisableTiming), err) || !good(cudaEventCreateWithFlags(&p.used, cudaEventDisableTiming), err))
            return false;
    for (Held& h : mlps_)
        for (Matrix* x : {&h.m.gate, &h.m.up, &h.m.down}) dense.load(*x);
    return true;
}

bool HostMlps::bring(int i, int place, std::string& err) {
    Place& p = places_[place];
    const Held& h = mlps_[static_cast<size_t>(i)];
    p.holds = i;
    return good(cudaStreamWaitEvent(link_, p.used, 0), err) && good(cudaMemcpyAsync(p.p, h.host, h.bytes, cudaMemcpyHostToDevice, link_), err) &&
           good(cudaEventRecord(p.ready, link_), err);
}

bool HostMlps::on_card(int i, cudaStream_t s, Mlp& m, std::string& err) {
    int place = places_[0].holds == i ? 0 : 1;
    if (places_[place].holds != i && !bring(i, place, err)) return false;
    if (const int next = (i + 1) % static_cast<int>(mlps_.size()); places_[0].holds != next && places_[1].holds != next && !bring(next, place ^ 1, err)) return false;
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
    const backend::Result r = backend::common::run_cpu_swiglu(host(m.gate), host(m.up), host(m.down), x, y, rows, threads);
    if (!r.ok()) err = r.message;
    return r.ok();
}

}  // namespace basalt::oldgpu
