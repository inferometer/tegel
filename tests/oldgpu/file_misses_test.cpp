// tests/oldgpu/file_misses_test.cpp - experts read from the file while decoding (src/oldgpu/file_misses.hpp): every expert
// arrives with the file's bytes, one that a place still has is not read again, the place used longest ago goes first, a second
// request is reported once, and layers of different sizes share the places. Around the page cache and through it.
#include "oldgpu/file_misses.hpp"

#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) ++failures, std::printf("FAIL %s\n", what);
}
}  // namespace

int main() {
    using basalt::oldgpu::FileMisses;
    constexpr uint64_t kStart = 1000, kPlace = 4 * 4096;                 // the section does not start on a page
    constexpr int kLayers = 3, kExperts = 40, kPlaces = 12;
    const uint64_t bytes[kLayers] = {3 * 4096 + 512, 4096, 4 * 4096};    // an odd size, a page, a whole place
    uint64_t at[kLayers], total = 0;
    for (int l = 0; l < kLayers; ++l) at[l] = total, total += bytes[l] * kExperts;
    const std::string path = (std::filesystem::temp_directory_path() / ("file_misses_test." + std::to_string(std::random_device{}()))).string();
    std::mt19937 rng(11);
    std::vector<uint8_t> file(kStart + total);
    for (uint8_t& b : file) b = static_cast<uint8_t>(rng());
    const int out = basalt::platform::open_write_utf8(path);
    check(out >= 0 && basalt::platform::pwrite_all(out, file.data(), file.size(), 0), "the test's file is written");
    basalt::platform::close_fd(out);
    auto* const places = static_cast<uint8_t*>(basalt::platform::alloc_aligned(kPlaces * kPlace, 4096));
    const int fd = basalt::platform::open_fd_utf8(path);
    const auto expert = [&](int l, int e) { return file.data() + kStart + at[l] + static_cast<uint64_t>(e) * bytes[l]; };

    for (const bool cached : {false, true}) {
        FileMisses m;
        FileMisses::Setup s;
        s.file = basalt::core::FileRange(path, kStart, total), s.fd = fd;
        s.at.assign(at, at + kLayers), s.bytes.assign(bytes, bytes + kLayers), s.n_expert = kExperts;
        s.places = places, s.place = kPlace, s.count = kPlaces, s.twice_within = 5;
        std::string err;
        check(m.open(s, err), "it opens");
        m.through_cache(cached);
        check(!cached || !m.around_cache(), "the reader says which way it takes");
        if (cached) {   // the same reads through the page cache, as on a file system that refuses others
            FileMisses::Setup bad = s;
            bad.place = 4096;
            FileMisses n;
            check(!n.open(bad, err) && !err.empty(), "places smaller than an expert are refused");
            err.clear();
        }
        // random layers' requests
        bool same = true;
        for (int turn = 0; turn < 400 && same; ++turn) {
            const int l = static_cast<int>(rng() % kLayers), n = 1 + static_cast<int>(rng() % 8);
            std::vector<FileMisses::Want> w;
            std::vector<uint8_t> named(kExperts, 0);
            while (static_cast<int>(w.size()) < n) {
                const int e = static_cast<int>(rng() % (turn % 3 == 0 ? 10 : kExperts));   // some turns stay among few experts
                if (!named[static_cast<size_t>(e)]) named[static_cast<size_t>(e)] = 1, w.push_back({l, e});
            }
            same = m.fetch(w.data(), n, err) && m.wait(err);
            for (int i = 0; i < n && same; ++i) same = std::memcmp(m.at(i), expert(l, w[static_cast<size_t>(i)].expert), bytes[l]) == 0;
        }
        check(same && err.empty(), "every expert arrives with the file's bytes");
        const FileMisses::Counts c = m.counts();
        check(c.kept > 0 && c.read > 0 && c.kept + c.read == c.asked, "experts a place still has are not read again");
        (void) m.twice();

        // which place goes: 12 places, experts 0..11 of layer 1, then 0..5 again, then 6 new ones: 6..11 leave, 0..5 stay
        FileMisses k;
        check(k.open(s, err), "it opens again");
        std::vector<FileMisses::Want> first, again, fresh;
        for (int e = 0; e < 12; ++e) first.push_back({1, e});
        for (int e = 0; e < 6; ++e) again.push_back({1, e}), fresh.push_back({1, 20 + e});
        bool ok = k.fetch(first.data(), 8, err) && k.wait(err) && k.fetch(first.data() + 8, 4, err) && k.wait(err);
        ok = ok && k.counts().read == 12 && k.twice().empty();
        ok = ok && k.fetch(again.data(), 6, err) && k.wait(err) && k.counts().read == 12 && k.counts().kept == 6;
        const std::vector<FileMisses::Want> two = k.twice();
        ok = ok && two.size() == 6 && two.front().expert == 0 && k.twice().empty();
        ok = ok && k.fetch(fresh.data(), 6, err) && k.wait(err) && k.counts().read == 18;
        ok = ok && k.fetch(again.data(), 6, err) && k.wait(err) && k.counts().read == 18;              // 0..5 stayed
        for (int i = 0; i < 6 && ok; ++i) ok = std::memcmp(k.at(i), expert(1, i), bytes[1]) == 0;
        ok = ok && k.fetch(first.data() + 6, 6, err) && k.wait(err) && k.counts().read == 24;          // 6..11 had left
        check(ok, "the place asked for longest ago goes first, and a second request is told once");
        k.forget(1, 6);
        std::vector<FileMisses::Want> one = {{1, 6}};
        check(k.fetch(one.data(), 1, err) && k.wait(err) && k.counts().read == 25 && std::memcmp(k.at(0), expert(1, 6), bytes[1]) == 0, "a forgotten expert is read again");
        std::vector<FileMisses::Want> many;
        for (int e = 0; e < 13; ++e) many.push_back({0, e});
        check(!k.fetch(many.data(), 13, err) && !err.empty(), "more experts than places are refused");
        std::printf("%s: %llu asked, %llu read, %llu found in a place, around the cache: %s\n", cached ? "second pass" : "first pass", static_cast<unsigned long long>(c.asked),
                    static_cast<unsigned long long>(c.read), static_cast<unsigned long long>(c.kept), m.around_cache() ? "yes" : "no");
    }
    basalt::platform::close_fd(fd);
    std::filesystem::remove(path);
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures != 0;
}
