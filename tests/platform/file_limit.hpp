// tests/platform/file_limit.hpp - test helper: no file grows past `bytes` while this lives, the way a full drive ends a write
// partway.  Linux: RLIMIT_FSIZE, whose signal is ignored so that the write fails.  Elsewhere set() is false.
#pragma once

#include <cstdint>
#ifndef _WIN32
#include <csignal>
#include <sys/resource.h>
#endif

namespace basalt::test {

class FileSizeLimit {
public:
    explicit FileSizeLimit(uint64_t bytes) {
#ifndef _WIN32
        if (getrlimit(RLIMIT_FSIZE, &before_) != 0) return;
        handler_ = std::signal(SIGXFSZ, SIG_IGN);
        rlimit now = before_;
        now.rlim_cur = static_cast<rlim_t>(bytes);
        set_ = setrlimit(RLIMIT_FSIZE, &now) == 0;
#else
        (void) bytes;
#endif
    }
    ~FileSizeLimit() {
#ifndef _WIN32
        if (set_) setrlimit(RLIMIT_FSIZE, &before_);
        std::signal(SIGXFSZ, handler_);
#endif
    }
    FileSizeLimit(const FileSizeLimit&) = delete;
    FileSizeLimit& operator=(const FileSizeLimit&) = delete;
    bool set() const { return set_; }

private:
    bool set_ = false;
#ifndef _WIN32
    rlimit before_{};
    void (*handler_)(int) = SIG_DFL;
#endif
};

}  // namespace basalt::test
