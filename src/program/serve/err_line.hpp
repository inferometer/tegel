// src/program/serve/err_line.hpp - the engine's `ERR <text>` protocol line, also written to the engine log.
#pragma once

#include "basalt/log.hpp"
#include "basalt/protocol.hpp"

#include <cstdarg>
#include <string>

namespace basalt::program::serve {

/// Writes `ERR <text>` to stdout as the server reads it and logs the same text as an error, so a runtime failure
/// stays in engine.log (the server filters `ERR` protocol lines out of it).
inline void emit_err(const char* fmt, ...) BASALT_PRINTF_FORMAT(1, 2);
inline void emit_err(const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    const std::string text = basalt::log::detail::format(fmt, ap);
    va_end(ap);
    basalt::log::error("basalt serve", "%s", text.c_str());
    basalt::protocol::emit_text("ERR " + text + "\n");
}

/// The engine asks the server for media rows it no longer holds; the server sends them and the request goes on. The same
/// line as a refusal for the server, no error in the log.
inline void emit_rows_needed(const std::string& need) {
    basalt::log::info("basalt serve", "%s: asked of the server", need.c_str());
    basalt::protocol::emit_text("ERR " + need + "\n");
}

/// Only for a request that ends the engine. The server must retire this child before a caller can retry.
inline void emit_engine_exit(const std::string& message) {
    emit_err("engine_exit: %s", message.c_str());
}

}  // namespace basalt::program::serve
