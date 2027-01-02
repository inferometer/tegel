// tests/core/expert_card_test.cpp - an expert card's places and upload ring bring the bytes they were given (needs a GPU).
#include "basalt/core/expert_card.hpp"
#include "swapped_form.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

using basalt::core::ExpertCard;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) { ++failures; std::printf("FAIL %s\n", what); }
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    constexpr size_t kBlob = 1 << 20, kPart = ExpertCard::kPartExperts * kBlob;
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
    check(c.open({device, s, kBlob, kParts, kPart}, err), "open");
    std::vector<ExpertCard::Resident> from;
    for (int e = 0; e < 40; ++e) from.push_back({loose.data() + (size_t) (39 - e) * kBlob, {kBlob, 0}});
    cudaLaunchHostFunc(s, [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(200)); }, nullptr);   // fill() may leave nothing behind it
    check(c.fill(from, 1, kExperts, err) && c.places() == 40, "fill");
    cudaStreamSynchronize(s);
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
    if (failures > 0) return 1;
    ok = true;
    for (int r = 0; r < kRounds; ++r) {
        for (int p = 0; p < kParts; ++p) {
            std::vector<ExpertCard::Source> part;
            for (int i = 0; i < ExpertCard::kPartExperts - p; ++i) {
                const int e = (r * 31 + p * 17 + i * 7) % kExperts;
                part.push_back({e, ((r + i) % 3 ? pinned : loose.data()) + (size_t) e * kBlob, (r + i) % 3 != 0});
            }
            ok &= c.send(part, {kBlob, 0}, err);
        }
        ok &= c.ahead() == kParts && !c.send({}, {}, err);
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
    // experts that stay: the ones they replace go back to host memory, then the ring moves on
    std::vector<ExpertCard::Source> part;
    for (int i = 0; i < 8; ++i) part.push_back({50 + i, pinned + (size_t) (50 + i) * kBlob, true});
    uint8_t* home = nullptr;
    ok = cudaHostAlloc((void**) &home, 8 * kBlob, cudaHostAllocDefault) == cudaSuccess && c.send(part, {kBlob, 0}, err);
    {
        ExpertCard::Part& p = c.take();
        std::vector<ExpertCard::Stay> stay;
        for (int i = 0; i < 8; ++i) stay.push_back({(size_t) (7 - i), i * 3, i % 2 ? home + (size_t) i * kBlob : nullptr, {kBlob, 0}});
        ok &= c.wait(p, err) && c.done(p, stay, err);
        for (int r = 0; r < kParts; ++r) ok &= c.send({{0, pinned, true}}, {kBlob, 0}, err) && c.done(c.take(), err);
        ok &= c.settled(err);
        for (int i = 0; i < 8; ++i) ok &= same(c.place(i * 3), 57 - i) && (i % 2 == 0 || std::equal(home + (size_t) i * kBlob, home + (size_t) (i + 1) * kBlob, loose.begin() + (std::ptrdiff_t) ((size_t) (39 - i * 3) * kBlob)));
    }
    check(ok, "an expert that stays takes the place, and the one before it is back in host memory");
    c.close();

    {   // a ring with parts in memory lent to it: they carry experts while it has them, and nothing writes there afterwards
        constexpr int kMore = 3;
        uint8_t* lent = nullptr;
        ExpertCard more;
        ok = cudaMalloc((void**) &lent, kMore * kPart) == cudaSuccess && more.open({device, s, kBlob, kParts, kPart}, err) && more.more_parts(lent, kMore, err);
        for (const bool with : {false, true, false, true}) {
            const int parts = with ? kParts + kMore : kParts;
            ok = ok && more.use_more(with ? kMore : 0, err) && cudaMemsetAsync(lent, 9, kMore * kPart, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess;
            for (int r = 0; r < 2; ++r) {
                for (int p = 0; ok && p < parts; ++p) ok = more.send({{p * 5 + r, pinned + (size_t) (p * 5 + r) * kBlob, true}, {60, loose.data() + 60 * kBlob, false}}, {kBlob, 0}, err);
                ok = ok && !more.send({}, {}, err);
                for (int p = 0; ok && p < parts; ++p) {
                    ExpertCard::Part& q = more.take();
                    ok = more.wait(q, err) && cudaStreamSynchronize(s) == cudaSuccess && same(q.blob(0), p * 5 + r) && same(q.blob(1), 60) && more.done(q, err);
                }
            }
            for (int p = 0; ok && p < kMore; ++p) {
                ok = cudaMemcpy(back.data(), lent + (size_t) p * kPart, kBlob, cudaMemcpyDeviceToHost) == cudaSuccess;
                ok = ok && std::all_of(back.begin(), back.end(), [](uint8_t b) { return b == 9; }) == !with;
            }
        }
        check(ok, "a ring uses the parts lent to it, and only while it has them");
        more.close();
        cudaFree(lent);
    }

    // two sizes, the small one with zeros behind it: a part's experts have its size, a place gets the zeros too, and the
    // expert that leaves goes back with its own bytes
    constexpr size_t kSmall = kBlob / 2 + 36, kZeros = 220, kRoom = kBlob + 256;
    const auto starts = [&](const uint8_t* dev, int e, size_t bytes, size_t zeros) {
        std::vector<uint8_t> v(bytes + zeros, 1);
        const auto want_at = loose.begin() + (std::ptrdiff_t) ((size_t) e * kBlob);
        return cudaMemcpy(v.data(), dev, v.size(), cudaMemcpyDeviceToHost) == cudaSuccess && std::equal(v.begin(), v.begin() + (std::ptrdiff_t) bytes, want_at) &&
               std::all_of(v.begin() + (std::ptrdiff_t) bytes, v.end(), [](uint8_t b) { return b == 0; });
    };
    ExpertCard two;
    std::vector<ExpertCard::Resident> mixed;
    for (int e = 0; e < 20; ++e) mixed.push_back({loose.data() + (size_t) e * kBlob, e % 2 ? ExpertCard::Size{kSmall, kZeros} : ExpertCard::Size{kBlob, 0}});
    // a part full of small ones holds half as many large ones
    const ExpertCard::Size small{kSmall, kZeros}, large{kBlob, 0};
    ok = two.open({device, s, kRoom, kParts, ExpertCard::kPartExperts * ExpertCard::stride(small)}, err) && two.fill(mixed, 1, kExperts, err);
    for (int p = 0; ok && p < 20; ++p) ok = starts(two.place(p), p, mixed[(size_t) p].size.bytes, mixed[(size_t) p].size.zeros);
    check(ok, "places of two sizes hold their experts and zeros");
    ok = !two.send({{0, pinned, true}}, {kRoom, 1}, err) && two.fit(small) == ExpertCard::kPartExperts && two.fit(large) == ExpertCard::kPartExperts / 2;
    // large experts through both parts first, so that zeros and short copies land on old bytes
    for (int r = 0; r < kParts; ++r) {
        std::vector<ExpertCard::Source> big;
        for (int i = 0; i < ExpertCard::kPartExperts; ++i) big.push_back({20 + i, pinned + (size_t) (20 + i) * kBlob, true});
        ok &= !two.send(big, large, err);
        big.resize((size_t) two.fit(large));
        ok &= two.send(big, large, err);
        ExpertCard::Part& p = two.take();
        ok &= two.wait(p, err) && cudaStreamSynchronize(s) == cudaSuccess && same(p.blob(big.size() - 1), 19 + (int) big.size()) && two.done(p, err);
    }
    ok &= two.send({{40, pinned + 40 * kBlob, true}, {41, loose.data() + 41 * kBlob, false}}, {kSmall, kZeros}, err);
    {
        ExpertCard::Part& p = two.take();
        std::fill(home, home + 2 * kBlob, uint8_t{7});
        ok &= two.wait(p, err) && p.size.bytes == kSmall && cudaStreamSynchronize(s) == cudaSuccess && starts(p.blob(0), 40, kSmall, kZeros) && starts(p.blob(1), 41, kSmall, kZeros);
        ok &= two.done(p, {{0, 4, home, {kBlob, 0}}, {1, 5, home + kBlob, {kSmall, kZeros}}}, err) && two.settled(err);   // a large place and a small one
        ok &= starts(two.place(4), 40, kSmall, kZeros) && starts(two.place(5), 41, kSmall, kZeros) && starts(two.place(6), 6, kBlob, 0);
        ok &= std::equal(home, home + kBlob, loose.begin() + (std::ptrdiff_t) (4 * kBlob)) &&
              std::equal(home + kBlob, home + kBlob + kSmall, loose.begin() + (std::ptrdiff_t) (5 * kBlob)) &&
              std::all_of(home + kBlob + kSmall, home + 2 * kBlob, [](uint8_t b) { return b == 7; });
    }
    check(ok, "a part of small experts leaves nothing of the large ones before it, on the card or in host memory");
    two.close();

    {   // uploads beside decoded tokens: more loose experts at once than there are staged blobs, between two that go straight
        ExpertCard beside;
        std::vector<ExpertCard::Resident> first;
        for (int e = 0; e < 4; ++e) first.push_back({loose.data() + (size_t) e * kBlob, {kBlob, 0}});
        ok = beside.open({device, s, kBlob, kParts, kPart}, err) && beside.fill(first, 1, kExperts, err);
        for (int round = 0; ok && round < 2; ++round) {
            const auto from = [&](int p) { return 40 + 4 * round + p; };
            for (int p = 0; p < 4; ++p) beside.upload(p, (p % 3 == 0 ? pinned : loose.data()) + (size_t) from(p) * kBlob, {kBlob, 0}, p % 3 == 0);
            ok = beside.uploads().collect(true, err);
            for (int p = 0; p < 4; ++p) ok &= same(beside.place(p), from(p));
        }
        check(ok, "locked experts go straight to their places, others through the staged blobs");
        beside.close();
    }

    // RAM has a form of its own: a part's experts from there and from the file end up alike, those that leave go back in it
    const SwappedHalves form(kBlob);
    const ExpertCard::Size swapped{kBlob, 0, &form};
    std::vector<uint8_t> none;
    for (int e = 0; e < kExperts; ++e) form.from_file(pinned + (size_t) e * kBlob, none);
    const auto in_ram = [&](const uint8_t* ram, int e) { return std::equal(ram, ram + kBlob, pinned + (size_t) e * kBlob); };
    for (const bool straight : {false, true}) {   // arrivals turned behind their copy, and on their way in
        ExpertCard own;
        std::vector<ExpertCard::Resident> first;
        for (int e = 0; e < 20; ++e) first.push_back({loose.data() + (size_t) e * kBlob, swapped});
        ok = own.open({device, s, kBlob, kParts, kPart, form.scratch_bytes(), straight}, err) && own.fill(first, 1, kExperts, err);
        for (int r = 0; r < kParts; ++r) {
            std::vector<ExpertCard::Source> of;
            for (int i = 0; i < ExpertCard::kPartExperts; ++i) {
                const bool ram = r == 0 ? i % 5 != 2 : i > 2;   // runs of four, and a longer one
                of.push_back({30 + r * 16 + i, (ram ? pinned : loose.data()) + (size_t) (30 + r * 16 + i) * kBlob, ram});
            }
            ok &= own.send(of, swapped, err);
        }
        for (int r = 0; r < kParts; ++r) {
            ExpertCard::Part& p = own.take();
            ok &= own.wait(p, err) && cudaStreamSynchronize(s) == cudaSuccess;
            for (size_t i = 0; i < p.experts.size(); ++i) ok &= same(p.blob(i), p.experts[i]);
            ok &= own.done(p, {{3, 2 * r, home + (size_t) r * kBlob, swapped}, {9, 2 * r + 1, nullptr, swapped}}, err);
        }
        ok &= own.settled(err);
        for (int r = 0; r < kParts; ++r) ok &= same(own.place(2 * r), 33 + 16 * r) && same(own.place(2 * r + 1), 39 + 16 * r) && in_ram(home + (size_t) r * kBlob, 2 * r);
        check(ok, "a part's experts leave RAM's form, and an expert goes back in it");
        {   // nothing reads a part whose turn is held up, and its room is filled again
            struct Late final : SwappedHalves {
                using SwappedHalves::SwappedHalves;
                cudaError_t turn(cudaStream_t t, uint8_t* e, size_t stride, int n, bool to_ram, uint8_t* scratch) const override {
                    const cudaError_t r = cudaLaunchHostFunc(t, [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(200)); }, nullptr);
                    return r == cudaSuccess ? SwappedHalves::turn(t, e, stride, n, to_ram, scratch) : r;
                }
            };
            const Late late(kBlob);
            ok = own.send({{50, pinned + 50 * kBlob, true}}, {kBlob, 0, &late}, err);
            own.take();
            for (int e = 51; ok && e < 51 + kParts; ++e) ok = own.send({{e, loose.data() + (size_t) e * kBlob, false}}, swapped, err) && (e == 50 + kParts || own.done(own.take(), err));
            ok = ok && own.settled(err);
            ExpertCard::Part& p = own.take();
            ok = ok && own.wait(p, err) && cudaStreamSynchronize(s) == cudaSuccess && same(p.blob(0), 50 + kParts) && own.done(p, err);
            check(ok, "a part nothing read is filled again after its turn");
        }
        const auto turned = [&](const uint8_t* dev, int e) {
            std::vector<uint8_t> v(kBlob);
            return cudaMemcpy(v.data(), dev, kBlob, cudaMemcpyDeviceToHost) == cudaSuccess && in_ram(v.data(), e);
        };
        // a place takes an expert in the form it comes in, and the one that leaves goes to RAM in RAM's form
        own.upload(7, pinned + 60 * kBlob, swapped, true, {home, swapped});
        own.upload(8, loose.data() + 61 * kBlob, swapped, false);
        ok = own.uploads().collect(true, err) && own.holds(7) && own.holds(8) && turned(own.place(7), 60) && own.ram_form(7) && same(own.place(8), 61) && !own.ram_form(8) &&
             in_ram(home, 7);
        check(ok, "and so do the uploads beside decoded tokens");
        // the places that are used turn to RAM's form, on the owner's stream
        std::vector<int32_t> some;
        for (int p = 9; p < 20; ++p) some.push_back(p);
        ok = own.turn(some, swapped, true, err) && own.turn(some, swapped, true, err) && cudaStreamSynchronize(s) == cudaSuccess && !own.ram_form(8);
        for (int p = 9; p < 20; ++p) ok &= turned(own.place(p), p) && own.ram_form(p);
        ok &= same(own.place(8), 61);
        ok &= own.send({{62, pinned + 62 * kBlob, true}, {63, loose.data() + 63 * kBlob, false}}, swapped, err, true);
        {
            ExpertCard::Part& p = own.take();
            ok &= own.wait(p, err) && cudaStreamSynchronize(s) == cudaSuccess && turned(p.blob(0), 62) && turned(p.blob(1), 63);
            ok &= own.done(p, {{1, 10, home, swapped}}, err) && own.settled(err) && turned(own.place(10), 63) && in_ram(home, 10);
        }
        own.upload(11, pinned + 64 * kBlob, swapped, true, {home, swapped});
        ok &= own.uploads().collect(true, err) && turned(own.place(11), 64) && in_ram(home, 11);
        own.upload(12, loose.data() + 65 * kBlob, swapped, false, {home, swapped});
        ok &= own.uploads().collect(true, err) && same(own.place(12), 65) && !own.ram_form(12) && in_ram(home, 12);
        check(ok, "a card's places may hold their experts in RAM's form");
        some.assign({7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19});
        ok = own.turn(some, swapped, false, err) && cudaStreamSynchronize(s) == cudaSuccess && own.settled(err);
        for (int p = 13; p < 20; ++p) ok &= same(own.place(p), p) && !own.ram_form(p);
        check(ok && same(own.place(10), 63) && same(own.place(7), 60) && same(own.place(8), 61) && same(own.place(11), 64) && same(own.place(12), 65), "and turn them again");
        own.close();
        // an owner whose products of decoded tokens read the file's form: what comes out of RAM beside them is turned behind its copy
        ExpertCard rows;
        ExpertCard::Setup as_file{device, s, kBlob, kParts, kPart, swapped.form->scratch_bytes()};
        as_file.reads_ram_form = false;
        ok = rows.open(as_file, err) && rows.fill({{loose.data(), swapped}, {loose.data() + kBlob, swapped}, {loose.data() + 2 * kBlob, {kBlob, 0}}}, 1, kExperts, err);
        if (ok) {
            rows.upload(0, pinned + 60 * kBlob, swapped, true, {home, swapped});
            rows.upload(1, loose.data() + 61 * kBlob, swapped, false);
            rows.upload(2, loose.data() + 62 * kBlob, {kBlob, 0}, true);   // an expert without another form lies in RAM as in the file
            ok = rows.uploads().collect(true, err);
            for (int p = 0; p < 3; ++p) ok &= rows.holds(p) && same(rows.place(p), 60 + p) && !rows.ram_form(p);
            ok &= in_ram(home, 0);
            rows.upload(0, pinned + 63 * kBlob, swapped, true, {home, swapped});
            ok &= rows.uploads().collect(true, err) && same(rows.place(0), 63) && in_ram(home, 60);
        }
        check(ok, "or arrives in the file's form where the owner reads that");
        rows.close();
    }
    cudaFreeHost(home);
    cudaFree(room);
    cudaFreeHost(pinned);
    cudaStreamDestroy(s);
    std::printf("expert_card_test: %s\n", failures == 0 ? "ok" : ("FAILED " + err).c_str());
    return failures == 0 ? 0 : 1;
}
