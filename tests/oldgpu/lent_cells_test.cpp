// tests/oldgpu/lent_cells_test.cpp - which bytes of a model's caches wait in host memory while their end is lent
// (oldgpu/lent_cells.hpp): against a byte map. CPU only.
#include "oldgpu/lent_cells.hpp"

#include <cstdio>
#include <string>
#include <vector>

using basalt::oldgpu::Held;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("lent cells %-56s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}
}  // namespace

int main() {
    // caches of `cells` rows one behind the other, each filled up to `used` rows, as a stage lays keys and values
    alignas(4096) static uint8_t memory[1 << 16];
    uint8_t* const first = memory + 4096;
    for (const size_t row : {size_t{512}, size_t{96}})
        for (const size_t cells : {size_t{16}, size_t{37}})
            for (const size_t used : {size_t{0}, size_t{5}, cells})
                for (const uint64_t bytes : {uint64_t{1}, uint64_t{4096}, uint64_t{5000}, uint64_t{20000}, uint64_t{1} << 20}) {
                    const size_t caches = 3;
                    uint8_t* const end = first + caches * cells * row;
                    std::vector<Held> held;
                    for (size_t c = 0; c < caches; ++c) held.push_back({first + c * cells * row, used * row});
                    uint8_t* const at = basalt::oldgpu::region_start(first, end, bytes);
                    const std::string name = "rows of " + std::to_string(row) + ", " + std::to_string(cells) + " cells, " + std::to_string(used) + " used, " + std::to_string(bytes) + " lent";
                    if (bytes > static_cast<uint64_t>(end - first)) {
                        check(at == nullptr, name + ": refused");
                        continue;
                    }
                    bool ok = at == nullptr || (at >= first && static_cast<uint64_t>(end - at) >= bytes && reinterpret_cast<uintptr_t>(at) % 4096 == 0);
                    if (at != nullptr) {
                        std::vector<int> map(static_cast<size_t>(end - first), 0), got(map.size(), 0);
                        for (const Held& h : held)
                            for (size_t i = 0; i < h.bytes; ++i)
                                if (h.at + i >= at) map[static_cast<size_t>(h.at + i - first)] = 1;
                        for (const Held& h : basalt::oldgpu::inside(held, at, end))
                            for (size_t i = 0; i < h.bytes; ++i) {
                                ok = ok && h.at + i >= at && h.at + i < end;
                                if (h.at + i >= first && h.at + i < end) ++got[static_cast<size_t>(h.at + i - first)];
                            }
                        ok = ok && map == got;
                    }
                    check(ok, name);
                }
    return failures;
}
