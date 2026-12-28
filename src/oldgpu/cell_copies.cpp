// src/oldgpu/cell_copies.cpp - see cell_copies.hpp.
#include "oldgpu/cell_copies.hpp"

#include "basalt/core/on_device.hpp"

#include <algorithm>
#include <cstring>
#include <system_error>
#include <thread>
#include <utility>

namespace basalt::oldgpu {

CellCopies::~CellCopies() {
    for (const auto& l : lanes_) {
        if (l->device < 0) continue;
        const core::OnDevice on(l->device);
        for (cudaEvent_t e : l->landed)
            if (e != nullptr) (void) cudaEventDestroy(e);
        if (l->stream != nullptr) (void) cudaStreamDestroy(l->stream);
        if (l->locked != nullptr) (void) cudaFreeHost(l->locked);
    }
}

CellCopies::Lane* CellCopies::lane(int device) {
    for (const auto& l : lanes_)
        if (l->device == device) return l.get();
    auto l = std::make_unique<Lane>();
    l->device = device;
    if (device >= 0) {   // below 0: cells that lie in RAM themselves
        const core::OnDevice on(device);
        if (cudaStreamCreateWithFlags(&l->stream, cudaStreamNonBlocking) != cudaSuccess) return nullptr;
        bool events = true;
        for (cudaEvent_t& e : l->landed) events = events && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
        void* p = nullptr;
        if (events && cudaHostAlloc(&p, 2 * kWorkers * kPieceBytes, cudaHostAllocDefault) == cudaSuccess) l->locked = static_cast<uint8_t*>(p);
    }
    lanes_.push_back(std::move(l));
    return lanes_.back().get();
}

/// One worker: while one of its two pieces is on the link it copies the other in RAM.
bool CellCopies::copy(Lane& l, int worker, bool to_host) {
    const auto take = [&]() -> const model::CellPiece* {
        const size_t i = l.next.fetch_add(1, std::memory_order_relaxed);
        return i < l.work.size() ? &l.work[i] : nullptr;
    };
    if (l.device < 0) {
        while (const model::CellPiece* p = take()) std::memcpy(to_host ? p->host : p->card, to_host ? p->card : p->host, p->bytes);
        return true;
    }
    const core::OnDevice on(l.device);
    const cudaMemcpyKind way = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
    if (l.locked == nullptr) {
        while (const model::CellPiece* p = take())
            if (cudaMemcpyAsync(to_host ? p->host : p->card, to_host ? p->card : p->host, p->bytes, way, l.stream) != cudaSuccess) return false;
        return true;
    }
    const model::CellPiece* flying[2] = {};
    for (int side = 0;; side ^= 1) {
        const int own = 2 * worker + side;
        uint8_t* locked = l.locked + static_cast<size_t>(own) * kPieceBytes;
        if (const model::CellPiece* p = std::exchange(flying[side], nullptr); p != nullptr) {
            if (cudaEventSynchronize(l.landed[own]) != cudaSuccess) return false;
            if (to_host) std::memcpy(p->host, locked, p->bytes);
        }
        const model::CellPiece* p = take();
        if (p == nullptr) {
            if (flying[side ^ 1] == nullptr) return true;
            continue;
        }
        if (!to_host) std::memcpy(locked, p->host, p->bytes);
        if (cudaMemcpyAsync(to_host ? locked : p->card, to_host ? p->card : locked, p->bytes, way, l.stream) != cudaSuccess ||
            cudaEventRecord(l.landed[own], l.stream) != cudaSuccess)
            return false;
        flying[side] = p;
    }
}

bool CellCopies::run(std::span<const model::CellPiece> pieces, bool to_host) {
    for (const auto& l : lanes_) l->work.clear(), l->next = 0;
    std::vector<Lane*> busy;
    for (const model::CellPiece& p : pieces) {
        if (p.bytes == 0) continue;
        Lane* l = lane(p.device);
        if (l == nullptr) return false;
        if (l->work.empty()) busy.push_back(l);
        for (size_t at = 0; at < p.bytes; at += kPieceBytes)
            l->work.push_back({p.device, p.card + at, p.host + at, std::min(kPieceBytes, p.bytes - at)});
    }
    for (Lane* l : busy) {
        if (l->device < 0) continue;
        const core::OnDevice on(l->device);
        if (cudaDeviceSynchronize() != cudaSuccess) return false;
    }
    std::atomic<bool> ok{true};
    const auto work = [&](Lane* l, int worker) {
        if (!copy(*l, worker, to_host)) ok = false;
    };
    // half of the processor's threads, which is its cores where each runs two
    const int each = std::clamp(static_cast<int>(std::thread::hardware_concurrency()) / (2 * std::max<int>(1, static_cast<int>(busy.size()))), 1, kWorkers);
    std::vector<std::thread> helpers;
    try {
        for (Lane* l : busy)
            for (int w = 1; w < each && static_cast<size_t>(w) < l->work.size(); ++w) helpers.emplace_back(work, l, w);
        for (size_t i = 1; i < busy.size(); ++i) helpers.emplace_back(work, busy[i], 0);
        if (!busy.empty()) work(busy[0], 0);
    } catch (const std::system_error&) {   // no thread to be had: this one does what is left, below
        for (std::thread& t : helpers) t.join();
        helpers.clear();
        for (Lane* l : busy) work(l, 0);
    }
    for (std::thread& t : helpers) t.join();
    for (Lane* l : busy) {
        if (l->device < 0) continue;
        const core::OnDevice on(l->device);
        if (cudaStreamSynchronize(l->stream) != cudaSuccess) ok = false;
    }
    return ok;
}

}  // namespace basalt::oldgpu
