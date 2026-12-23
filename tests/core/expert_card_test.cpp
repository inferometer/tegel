// tests/core/expert_card_test.cpp - an expert card's places and upload ring bring the bytes they were given (needs a GPU).
#include "basalt/core/expert_card.hpp"

#include <cstdio>
#include <vector>

using basalt::core::ExpertCard;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) { ++failures; std::printf("FAIL %s\n", what); }
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    constexpr size_t kBlob = 1 << 20;
    constexpr int kExperts = 70, kParts = 2;
    std::vector<uint8_t> loose(kExperts * kBlob);
    uint8_t* pinned = nullptr;
    int device = 0;
    cudaStream_t s = nullptr;
    cudaGetDevice(&device);
    check(cudaHostAlloc((void**) &pinned, loose.size(), cudaHostAllocDefault) == cudaSuccess && cudaStreamCreate(&s) == cudaSuccess, "setup");
    for (size_t i = 0; i < loose.size(); ++i) loose[i] = pinned[i] = (uint8_t) (i / kBlob * 3 + i % 251);

    std::string err;
    ExpertCard c;
    check(c.open({device, s, kBlob, kParts}, err), "open");
    std::vector<const uint8_t*> from;
    for (int e = 0; e < 40; ++e) from.push_back(loose.data() + (size_t) (39 - e) * kBlob);
    check(c.fill(from, 1, kExperts, err) && c.places() == 40, "fill");
    std::vector<uint8_t> back(kBlob);
    const auto same = [&](const uint8_t* dev, int e) {
        return cudaMemcpy(back.data(), dev, kBlob, cudaMemcpyDeviceToHost) == cudaSuccess && std::equal(back.begin(), back.end(), loose.begin() + (std::ptrdiff_t) ((size_t) e * kBlob));
    };
    bool ok = true;
    for (int p = 0; p < 40; ++p) ok &= c.holds(p) && same(c.place(p), 39 - p);
    check(ok, "every place holds its expert");

    // rounds over the ring, both parts ahead: what the stream reads of a part is what was sent, though the next round
    // is queued before the stream has run
    constexpr int kRounds = 24;
    std::vector<uint8_t*> kept;
    std::vector<int> want;
    uint8_t* room = nullptr;
    check(cudaMalloc((void**) &room, (size_t) kRounds * kParts * ExpertCard::kPartExperts * kBlob / 4) == cudaSuccess, "room");
    ok = true;
    for (int r = 0; r < kRounds; ++r) {
        for (int p = 0; p < kParts; ++p) {
            std::vector<ExpertCard::Source> part;
            for (int i = 0; i < ExpertCard::kPartExperts - p; ++i) {
                const int e = (r * 31 + p * 17 + i * 7) % kExperts;
                part.push_back({e, ((r + i) % 3 ? pinned : loose.data()) + (size_t) e * kBlob, (r + i) % 3 != 0});
            }
            ok &= c.send(part, err);
        }
        ok &= c.ahead() == kParts && !c.send({}, err);
        while (c.ahead() > 0) {
            ExpertCard::Part& p = c.take();
            ok &= c.wait(p, err);
            for (size_t i = 0; i < p.experts.size(); i += 4) {
                kept.push_back(room + kept.size() * kBlob);
                want.push_back(p.experts[i]);
                ok &= cudaMemcpyAsync(kept.back(), p.blob(i), kBlob, cudaMemcpyDeviceToDevice, s) == cudaSuccess;
            }
            ok &= c.done(p, err);
        }
    }
    ok &= cudaStreamSynchronize(s) == cudaSuccess;
    for (size_t i = 0; i < kept.size(); ++i) ok &= same(kept[i], want[i]);
    check(ok, "every part read holds what was sent");
    c.close();
    cudaFree(room);
    cudaFreeHost(pinned);
    cudaStreamDestroy(s);
    std::printf("expert_card_test: %s\n", failures == 0 ? "ok" : ("FAILED " + err).c_str());
    return failures == 0 ? 0 : 1;
}
