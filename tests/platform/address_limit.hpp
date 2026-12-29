// tests/platform/address_limit.hpp - for as long as it lives, the process gets at most `room` bytes of new address space, so
// that a large allocation is refused. `set` is false where the OS has no such limit.
#pragma once

#include <cstdint>

#if defined(__linux__)
#include <fstream>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace basalt::test {

#if defined(__linux__)
class AddressLimit {
public:
    explicit AddressLimit(uint64_t room) {
        uint64_t pages = 0;
        std::ifstream("/proc/self/statm") >> pages;
        if (pages == 0 || getrlimit(RLIMIT_AS, &old_) != 0) return;
        rlimit few = old_;
        few.rlim_cur = pages * static_cast<uint64_t>(sysconf(_SC_PAGESIZE)) + room;
        set = setrlimit(RLIMIT_AS, &few) == 0;
    }
    ~AddressLimit() {
        if (set) setrlimit(RLIMIT_AS, &old_);
    }
    AddressLimit(const AddressLimit&) = delete;
    AddressLimit& operator=(const AddressLimit&) = delete;
    bool set = false;

private:
    rlimit old_{};
};
#else
struct AddressLimit {
    explicit AddressLimit(uint64_t) {}
    bool set = false;
};
#endif

}  // namespace basalt::test
