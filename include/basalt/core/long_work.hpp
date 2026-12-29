// basalt/core/long_work.hpp - a step of work that can take minutes tells whoever waits that it goes on (fork-owned).
//
// The serve program listens while it runs an ENC command and writes `ENC BUSY` for the server, which then waits anew
// (serve/engine/process_control.py): a picture read by the CPU encoder at its own size takes minutes. Whatever does such
// work calls long_work() between its steps; without a listener the call does nothing. One thread: the one that works.
#pragma once

#include <functional>

namespace basalt::core {

inline std::function<void()>& long_work_listener() {
    static std::function<void()> listener;
    return listener;
}
inline void long_work() {
    if (const std::function<void()>& listener = long_work_listener()) listener();
}

}  // namespace basalt::core
