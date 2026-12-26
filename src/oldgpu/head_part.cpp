// src/oldgpu/head_part.cpp - see head_part.hpp.
#include "oldgpu/head_part.hpp"

#include "backend/common/weight_memory.hpp"
#include "basalt/core/on_device.hpp"

namespace basalt::oldgpu {

namespace {

constexpr size_t kListed = top_room(kMostTop) * sizeof(TopLogit);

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

uint64_t HeadPart::bytes(const Head& h) {
    const int64_t rows = h.n_vocab - first(h.n_vocab);
    backend::WeightMemory::Count n;
    n.add(matrix_bytes(h.type, rows, h.n_embd));
    for (const int64_t values : {h.n_embd, rows}) n.add(static_cast<size_t>(values) * static_cast<size_t>(h.rows) * 4);
    n.add(kTopScratch * 4);
    n.add(kListed);
    return n.bytes();
}

bool HeadPart::open(const Head& h, int device, std::string& err) {
    if (h.host == nullptr || h.rows < 1 || matrix_bytes(h.type, h.n_vocab, h.n_embd) != h.bytes)
        return err = "the pack's output matrix has a type or a size without products here", false;
    device_ = device, first_ = first(h.n_vocab);
    const int64_t rows = h.n_vocab - first_;
    const uint64_t n = matrix_bytes(h.type, rows, h.n_embd);
    const core::OnDevice on(device);
    auto& mem = backend::WeightMemory::instance();
    if (!good(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), err) || !good(mem.alloc(&w_, n), err) ||
        !good(mem.alloc(reinterpret_cast<void**>(&x_), static_cast<size_t>(h.n_embd) * static_cast<size_t>(h.rows) * 4), err) ||
        !good(mem.alloc(reinterpret_cast<void**>(&out_), static_cast<size_t>(rows) * static_cast<size_t>(h.rows) * 4), err) ||
        !good(mem.alloc(reinterpret_cast<void**>(&list_.scratch), kTopScratch * 4), err) ||
        !good(mem.alloc(reinterpret_cast<void**>(&list_.card), kListed), err) ||
        !good(cudaHostAlloc(reinterpret_cast<void**>(&list_.host), kListed, cudaHostAllocMapped | cudaHostAllocPortable), err) ||
        !good(cudaMemcpy(w_, h.host + h.bytes - n, n, cudaMemcpyHostToDevice), err))
        return false;
    m_.type = h.type, m_.w = static_cast<const uint8_t*>(w_);
    m_.n_out = static_cast<int>(rows), m_.n_in = static_cast<int>(h.n_embd);
    return true;
}

bool HeadPart::start(const float* x, int rows, cudaEvent_t ready, std::string& err) {
    const core::OnDevice on(device_);
    return good(cudaStreamWaitEvent(stream_, ready, 0), err) &&
           good(cudaMemcpyAsync(x_, x, static_cast<size_t>(m_.n_in) * static_cast<size_t>(rows) * 4, cudaMemcpyHostToDevice, stream_), err) &&
           dense_.run(stream_, m_, x_, out_, rows, false, err);
}

bool HeadPart::give(int row, float* logits, std::string& err) {
    const core::OnDevice on(device_);
    return good(cudaMemcpyAsync(logits + first_, out_ + static_cast<size_t>(row) * static_cast<size_t>(m_.n_out), static_cast<size_t>(m_.n_out) * 4,
                                cudaMemcpyDeviceToHost, stream_), err);
}

bool HeadPart::list(int row, int n, float temperature, std::string& err) {
    const core::OnDevice on(device_);
    return good(list_.queue(out_ + static_cast<size_t>(row) * static_cast<size_t>(m_.n_out), m_.n_out, n, temperature, stream_), err);
}

bool HeadPart::wait(std::string& err) {
    const core::OnDevice on(device_);
    return good(cudaStreamSynchronize(stream_), err);
}

}  // namespace basalt::oldgpu
