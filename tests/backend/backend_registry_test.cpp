// tests/backend/backend_registry_test.cpp - explicit backend validation/selection and Device lifetime (host only).
#include "fake_backend.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <string>

using namespace basalt::backend;

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++fails;
    }
}
bool contains(const std::string& s, const char* needle) { return s.find(needle) != std::string::npos; }
}  // namespace

int run_backend_registry_test() {
    fails = 0;
    using namespace basalt::backend::test;

    check(std::strcmp(backend_kind_name(BackendKind::Cuda), "cuda") == 0, "backend_kind_name(cuda)");
    check(std::strcmp(backend_kind_name(static_cast<BackendKind>(1)), "?") == 0, "backend_kind_name unknown");

    // ---- valid_backend ----
    {
        FakeBackend fb;
        init_fake_backend(fb, "fake-ampere", 8, 6);
        std::string why;
        check(valid_backend(fb.backend, &why) && why.empty(), "valid backend accepted");

        Backend bad = fb.backend;
        bad.name = nullptr;
        check(!valid_backend(bad, &why) && contains(why, "no name"), "null name rejected");

        bad = fb.backend;
        bad.name = "";
        check(!valid_backend(bad, &why) && contains(why, "no name"), "empty name rejected");

        bad = fb.backend;
        bad.api_version = kBackendApiVersion + 1;
        check(!valid_backend(bad, &why) && contains(why, "api_version"), "backend api version rejected");

        bad = fb.backend;
        bad.ops = nullptr;
        check(!valid_backend(bad, &why) && contains(why, "null op table"), "null ops rejected");

        bad = fb.backend;
        OpTable wrong = fb.ops;
        wrong.api_version = kStageApiVersion + 1;
        bad.ops = &wrong;
        check(!valid_backend(bad, &why) && contains(why, "op table api_version"), "op table api version rejected");

        check(valid_backend(fb.backend, &why) && why.empty(), "why cleared after valid backend");
    }

    // ---- builtin table idempotence / lookup consistency (empty in a standalone host build) ----
    {
        const auto a = builtin_backends();
        const auto b = builtin_backends();
        check(a.data() == b.data() && a.size() == b.size(), "builtin_backends idempotent span");
        const std::vector<BackendKind> kinds = compiled_backends();
        for (const Backend* backend : a) {
            check(backend != nullptr && valid_backend(*backend), "builtin backend is valid");
            if (backend != nullptr) {
                check(backend_for_kind(backend->kind) == backend || backend->kind == BackendKind::Cuda,
                      "backend_for_kind finds a compiled backend");
                check(find_backend_by_name(backend->name) == backend, "find_backend_by_name finds compiled backend");
            }
        }
        if (a.empty()) {
            check(kinds.empty(), "compiled_backends empty when no backends built");
            check(backend_for_kind(BackendKind::Cuda) == nullptr, "backend_for_kind null when empty");
            check(find_backend_by_name("cuda-ampere") == nullptr, "find_backend_by_name null when empty");
            const Backend* selected = nullptr;
            std::string err;
            const Result r = select_backend(fake_caps("RTX 3070", 8, 6), selected, err);
            check(r.status == Status::Refused && selected == nullptr && contains(err, "empty"),
                  "select_backend refuses when table empty");
        }
        check(find_backend_by_name("") == nullptr, "empty name lookup returns null");
    }

    // ---- select_backend_from ----
    {
        FakeBackend ampere, turing, invalid;
        init_fake_backend(ampere, "fake-ampere", 8, 6);
        init_fake_backend(turing, "fake-turing", 7, 5);
        init_fake_backend(invalid, "fake-invalid", 8, 6);
        invalid.backend.api_version = kBackendApiVersion + 2;

        const std::array<const Backend*, 4> candidates = {&ampere.backend, &turing.backend, &invalid.backend, nullptr};

        const Backend* out = nullptr;
        std::string err;
        Result r = select_backend_from(candidates, fake_caps("RTX 3070", 8, 6), out, err);
        check(r.ok() && out == &ampere.backend && err.empty(), "selects matching ampere backend");

        out = nullptr;
        r = select_backend_from(candidates, fake_caps("RTX 2070 SUPER", 7, 5), out, err);
        check(r.ok() && out == &turing.backend, "selects matching turing backend");

        out = reinterpret_cast<const Backend*>(0x1);
        r = select_backend_from(candidates, fake_caps("RTX 4090", 8, 9), out, err);
        check(r.status == Status::Refused && out == reinterpret_cast<const Backend*>(0x1),
              "unsupported device refuses and leaves out untouched");
        check(contains(err, "no compiled backend matches") && contains(err, "fake-ampere") &&
                  contains(err, "fake-turing") && contains(err, "does not support") && contains(err, "<null>"),
              "refusal names device and rejected candidates");
        check(contains(err, "api_version"), "refusal notes invalid candidate");

        const std::array<const Backend*, 0> none{};
        out = nullptr;
        r = select_backend_from(none, fake_caps("RTX 3070", 8, 6), out, err);
        check(r.status == Status::Refused && contains(err, "empty") && out == nullptr,
              "empty candidate list refuses");

        // kind mismatch (future backend kind)
        FakeBackend other;
        init_fake_backend(other, "fake-cuda", 8, 6);
        other.backend.supports_device = nullptr;
        DeviceCaps hip_caps = fake_caps("future AMD", 9, 0);
        hip_caps.kind = static_cast<BackendKind>(1);
        out = nullptr;
        r = select_backend_from(std::array<const Backend*, 1>{&other.backend}, hip_caps, out, err);
        check(r.status == Status::Refused && contains(err, "kind"), "kind mismatch rejected");

        // null supports_device matches every device of its kind
        out = nullptr;
        r = select_backend_from(std::array<const Backend*, 1>{&other.backend}, fake_caps("H100", 9, 0), out, err);
        check(r.ok() && out == &other.backend, "null supports_device matches any device of the kind");
    }

    // ---- Device creation / open / close hooks ----
    {
        reset_fake_counters();
        FakeBackend fb;
        init_fake_backend(fb, "fake-ampere", 8, 6);
        std::unique_ptr<Device> device;
        std::string err;
        Result r = create_device(fb.backend, fake_caps("RTX 3070", 8, 6), device, &err);
        check(r.ok() && device != nullptr && err.empty(), "create_device succeeds");
        check(fake_counters.open == 1 && fake_counters.close == 0, "open hook called once");
        check(device->kind() == BackendKind::Cuda && device->backend_name() != nullptr &&
                  std::strcmp(device->backend_name(), "fake-ampere") == 0,
              "device exposes kind/backend name");
        check(device->caps().name == "RTX 3070" && device->caps().sms == 46, "device keeps caps");
        check(&device->ops() == &fb.ops && device->state() == nullptr, "device ops table bound, state null");
        int marker = 0;
        device->set_state(&marker);
        check(device->state() == &marker && device->state_as<int>() == &marker, "device state accessors");
        device->set_state(nullptr);
        device.reset();
        check(fake_counters.close == 1, "close hook called on destroy");

        // backend kind mismatch
        DeviceCaps wrong_caps = fake_caps("mismatch", 8, 6);
        wrong_caps.kind = static_cast<BackendKind>(1);
        r = create_device(fb.backend, wrong_caps, device, &err);
        check(r.status == Status::Error && device == nullptr && contains(err, "kind"), "kind mismatch on create");

        // invalid backend rejected
        Backend bad = fb.backend;
        bad.ops = nullptr;
        r = create_device(bad, fake_caps("RTX 3070", 8, 6), device, &err);
        check(r.status == Status::Error && device == nullptr && contains(err, "op table"), "invalid backend on create");

        // open hook failure propagates and does not leak/close an unopened device
        reset_fake_counters();
        FakeBackend failing;
        init_fake_backend(failing, "fake-fail", 8, 6, true, true, false);
        failing.backend.open_device = [](Device&) -> Result { return refused("open failed"); };
        failing.backend.close_device = &fake_close_hook;
        r = create_device(failing.backend, fake_caps("RTX 3070", 8, 6), device, &err);
        check(r.status == Status::Refused && contains(err, "open failed") && device == nullptr,
              "open hook failure propagates");
        check(fake_counters.close == 0, "close hook not called when open failed");

        // open_device with no builtin backends refuses
        if (builtin_backends().empty()) {
            r = open_device(fake_caps("RTX 3070", 8, 6), device, &err);
            check(r.status == Status::Refused && device == nullptr && !err.empty(), "open_device refuses empty registry");
        }
    }

    return fails ? 1 : 0;
}

int main() { return run_backend_registry_test(); }
