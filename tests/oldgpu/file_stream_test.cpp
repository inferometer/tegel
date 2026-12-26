// tests/oldgpu/file_stream_test.cpp - experts read ahead arrive whole and in order, whichever of them are skipped.
#include "oldgpu/file_stream.hpp"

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
    using basalt::oldgpu::FileStream;
    constexpr uint64_t kBytes = 3 * 4096 + 512, kPlace = 4 * 4096, kStart = 1000;   // neither the size nor the start is a page's
    constexpr int kExperts = 400, kParts = 3, kPerPart = 4;
    const std::string path = (std::filesystem::temp_directory_path() / ("file_stream_test." + std::to_string(std::random_device{}()))).string();
    std::mt19937 rng(7);
    std::vector<uint8_t> file(kStart + kExperts * kBytes);
    for (uint8_t& b : file) b = static_cast<uint8_t>(rng());
    std::string err;
    const int out = basalt::platform::open_write_utf8(path);
    check(out >= 0 && basalt::platform::pwrite_all(out, file.data(), file.size(), 0), "the test's file is written");
    basalt::platform::close_fd(out);

    auto* const buffer = static_cast<uint8_t*>(basalt::platform::alloc_aligned(kParts * kPerPart * kPlace, 4096));
    const int fd = basalt::platform::open_fd_utf8(path);
    std::vector<uint8_t> to(kBytes);
    for (const bool cached : {false, true}) {
        FileStream s;
        check(s.open(path, fd, {buffer, kPlace, kParts, kPerPart, [](int) { return true; }}, err), "the stream opens");
        s.reads().through_cache(cached);
        check(!cached || !s.reads().unbuffered(), "the reader says which way it takes");
        const auto offset = [&](size_t k) { return kStart + k * kBytes; };
        for (int chunk = 0; chunk < 200 && failures == 0; ++chunk) {
            s.restart();
            struct Copy {
                size_t key;
                const uint8_t* from;
            };
            std::vector<Copy> queued;   // not copied yet, as the card's copies are not: the bytes must last until leave()
            bool same = true;
            const auto leave = [&](int) {
                for (const Copy& c : queued) same = same && std::memcmp(c.from, file.data() + offset(c.key), kBytes) == 0;
                queued.clear();
            };
            size_t key = 0;
            for (int layer = 0; layer < 8; ++layer) {
                const size_t first = key, end = key + 1 + rng() % 50;
                std::vector<FileStream::Want> wants;
                std::vector<size_t> added, missing;
                for (; key < end; ++key) (rng() % 5 != 0 ? added : missing).push_back(key);
                for (const size_t k : added) wants.push_back({k, offset(k), kBytes});
                s.add(wants);
                const uint32_t skip = rng() % 4;   // of four
                std::vector<size_t> needed;
                for (const size_t k : added)
                    if (rng() % 4 >= skip) needed.push_back(k);
                if (rng() % 2 == 0) s.only(first, end, needed);
                for (const size_t k : needed) {
                    const uint8_t* at = s.take(k, leave, err);
                    check(at != nullptr && err.empty(), "an expert that was added arrives");
                    queued.push_back({k, at});
                }
                if (!missing.empty() && missing.back() > (added.empty() ? 0 : added.back())) check(s.take(missing.back(), leave, err) == nullptr && err.empty(), "one that was not added does not");
            }
            leave(0);
            check(same, "its bytes are the file's until its part is left");
        }
        s.restart();
        s.reads().start({{offset(5), kBytes, to.data()}});
        check(s.reads().wait(err) && std::memcmp(to.data(), file.data() + offset(5), kBytes) == 0, "a single read goes where the caller wants it");
        s.add({{1, file.size() + 4096, kBytes}});
        check(s.take(1, [](int) {}, err) == nullptr && !err.empty(), "a read past the file's end is an error, not a hang");
        s.restart();
        err.clear();
        s.add({{1, offset(1), kBytes}, {2, offset(2), kBytes}});
        const uint8_t* const at = s.take(1, [](int) {}, err);
        check(at != nullptr && err.empty() && std::memcmp(at, file.data() + offset(1), kBytes) == 0, "and the next chunk reads again");
        s.restart();
        s.reads().start({{offset(9), kBytes, to.data()}});   // closed with a read under way
    }
    basalt::platform::close_fd(fd);
    basalt::platform::free_aligned(buffer);
    std::filesystem::remove(path);
    std::printf("oldgpu_file_stream_test: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
