// src/models/mistral5/oldgpu/head_part.cpp - see head_part.hpp.
#include "models/mistral5/oldgpu/head_part.hpp"

#include "backend/common/weight_memory.hpp"
#include "basalt/core/on_device.hpp"

namespace basalt::models::mistral5::oldgpu {
using basalt::oldgpu::matrix_bytes, basalt::oldgpu::TopLogit;

namespace {

constexpr size_t kListed = basalt::oldgpu::top_room(basalt::oldgpu::kMostTop) * sizeof(TopLogit);

bool good(cudaError_t e, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("the output matrix's part: ") + cudaGetErrorString(e);
    return false;
}

}  // namespace

HeadPart::~HeadPart() {
    if (stream_ == nullptr) return;
    const core::OnDevice on(device_);
    cudaStreamSynchronize(stream_);
    for (void* p : {w_, static_cast<void*>(x_), static_cast<void*>(out_), static_cast<void*>(list_.scratch), static_cast<void*>(list_.card)})
        if (p != nullptr) backend::WeightMemory::instance().free(p);
    if (list_.host != nullptr) cudaFreeHost(list_.host);
    cudaStreamDestroy(stream_);
}

uint64_t HeadPart::bytes(const Pack& p) {
    const TensorRef* t = p.find("output");
    const int64_t rows = p.geo.n_vocab - first(p.geo);
    backend::WeightMemory::Count n;
    n.add(t != nullptr ? matrix_bytes(t->type, rows, p.geo.n_embd) : 0);
    for (const int64_t values : {static_cast<int64_t>(p.geo.n_embd), rows}) n.add(static_cast<size_t>(values) * 4);
    n.add(basalt::oldgpu::kTopScratch * 4);
    n.add(kListed);
    return n.bytes();
}

bool HeadPart::open(const Pack& p, const uint8_t* file, int device, std::string& err) {
    const Geometry& g = p.geo;
    const TensorRef* t = p.find("output");
    if (t == nullptr || matrix_bytes(t->type, g.n_vocab, g.n_embd) != t->bytes)
        return err = "the pack's output matrix has a type or a size without products here", false;
    device_ = device, first_ = first(g);
    const int64_t rows = g.n_vocab - first_;
    const uint64_t n = matrix_bytes(t->type, rows, g.n_embd);
    const core::OnDevice on(device);
    auto& mem = backend::WeightMemory::instance();
    if (!good(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), err) || !good(mem.alloc(&w_, n), err) ||
        !good(mem.alloc(reinterpret_cast<void**>(&x_), static_cast<size_t>(g.n_embd) * 4), err) ||
        !good(mem.alloc(reinterpret_cast<void**>(&out_), static_cast<size_t>(rows) * 4), err) ||
        !good(mem.alloc(reinterpret_cast<void**>(&list_.scratch), basalt::oldgpu::kTopScratch * 4), err) ||
        !good(mem.alloc(reinterpret_cast<void**>(&list_.card), kListed), err) ||
        !good(cudaHostAlloc(reinterpret_cast<void**>(&list_.host), kListed, cudaHostAllocMapped | cudaHostAllocPortable), err) ||
        !good(cudaMemcpy(w_, file + t->offset + t->bytes - n, n, cudaMemcpyHostToDevice), err))
        return false;
    m_.type = t->type, m_.w = static_cast<const uint8_t*>(w_);
    m_.n_out = static_cast<int>(rows), m_.n_in = static_cast<int>(g.n_embd);
    return true;
}

bool HeadPart::start(const float* x, cudaEvent_t ready, std::string& err) {
    const core::OnDevice on(device_);
    return good(cudaStreamWaitEvent(stream_, ready, 0), err) &&
           good(cudaMemcpyAsync(x_, x, static_cast<size_t>(m_.n_in) * 4, cudaMemcpyHostToDevice, stream_), err) &&
           dense_.run(stream_, m_, x_, out_, 1, false, err);
}

bool HeadPart::give(float* logits, std::string& err) {
    const core::OnDevice on(device_);
    return good(cudaMemcpyAsync(logits + first_, out_, static_cast<size_t>(m_.n_out) * 4, cudaMemcpyDeviceToHost, stream_), err);
}

bool HeadPart::list(int n, float temperature, std::string& err) {
    const core::OnDevice on(device_);
    return good(list_.queue(out_, m_.n_out, n, temperature, stream_), err);
}

bool HeadPart::wait(std::string& err) {
    const core::OnDevice on(device_);
    return good(cudaStreamSynchronize(stream_), err);
}

}  // namespace basalt::models::mistral5::oldgpu
