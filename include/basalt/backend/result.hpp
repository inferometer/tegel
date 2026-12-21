// include/basalt/backend/result.hpp - outcome of a backend operation.
//
// Same status vocabulary as the rest of Basalt (model::Status), kept independent so the public backend boundary does
// not pull in model headers. `Refused` is a capability/policy refusal (the caller may select a fallback or report it);
// `NotImplemented` means this backend does not provide the op; `Error` is an invalid call or device failure.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

namespace basalt::backend {

enum class Status : uint8_t { Ok = 0, NotImplemented, Error, Refused };

struct Result {
    Status status = Status::Ok;
    std::string message;

    bool ok() const { return status == Status::Ok; }
    explicit operator bool() const { return ok(); }
};

inline Result ok_result() { return {}; }
inline Result not_implemented(std::string message) { return {Status::NotImplemented, std::move(message)}; }
inline Result error(std::string message) { return {Status::Error, std::move(message)}; }
inline Result refused(std::string message) { return {Status::Refused, std::move(message)}; }

inline const char* status_name(Status status) {
    switch (status) {
        case Status::Ok: return "ok";
        case Status::NotImplemented: return "not implemented";
        case Status::Error: return "error";
        case Status::Refused: return "refused";
    }
    return "?";
}

inline std::string_view result_text(const Result& r) {
    return r.ok() ? std::string_view("ok") : std::string_view(r.message);
}

}  // namespace basalt::backend
