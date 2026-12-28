// tests/core/no_vmm.hpp - a driver without virtual memory management: these stand in for the library's vmm functions in the one
// source file of a test that includes them.
#pragma once

#include "basalt/core/vmm.hpp"

#include <cstdint>

namespace basalt::core::vmm {
bool supported() { return false; }
uint64_t granularity() { return 0; }
uint64_t host_granularity() { return 0; }
bool host_mappable(int) { return false; }
uint8_t* alloc_host(uint64_t, uint64_t& mapped, bool) { return mapped = 0, nullptr; }
void free_host(uint8_t*, uint64_t) {}
uint8_t* reserve(uint64_t, uint64_t) { return nullptr; }
bool release_range(uint8_t*, uint64_t) { return false; }
unsigned long long map(uint8_t*, uint64_t, bool*) { return 0; }
bool unmap(uint8_t*, uint64_t, unsigned long long) { return false; }
unsigned long long create(uint64_t, bool*) { return 0; }
bool map_handle(uint8_t*, uint64_t, unsigned long long) { return false; }
bool unmap_only(uint8_t*, uint64_t) { return false; }
bool release(unsigned long long) { return false; }
}  // namespace basalt::core::vmm
