// tests/backend/backend_ext_test.cpp - versioned extension lookup and transitional compat helpers (host only).
#include "fake_backend.hpp"

#include "basalt/backend/compat.hpp"
#include "basalt/backend/ext.hpp"

#include <cstdio>
#include <cstring>
#include <memory>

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

struct FakeExt {
    uint32_t magic = 0;
    int (*ping)(int) = nullptr;
};

int ping_impl(int x) { return x + 1; }

const FakeExt kExtV1{0x1111u, &ping_impl};
const FakeExt kExtV2{0x2222u, &ping_impl};

const ExtensionEntry kEntries[] = {
    {"qwen4exp", 1, &kExtV1},
    {"qwen4exp", 2, &kExtV2},
    {"deepseek41", 1, nullptr},   // registered with no implementation: must be treated as absent
    {"", 1, &kExtV1},
};

const void* fake_extension_hook(const char* model_arch, uint32_t version) {
    return lookup_extension(kEntries, model_arch, version);
}

}  // namespace

int run_backend_ext_test() {
    fails = 0;
    using namespace basalt::backend::test;

    // ---- lookup_extension table semantics ----
    {
        check(lookup_extension(kEntries, "qwen4exp", 1) == &kExtV1, "exact model+version match");
        check(lookup_extension(kEntries, "qwen4exp", 2) == &kExtV2, "second version selected exactly");
        check(lookup_extension(kEntries, "qwen4exp", 3) == nullptr, "wrong version returns null");
        check(lookup_extension(kEntries, "unknown", 1) == nullptr, "unknown model returns null");
        check(lookup_extension(kEntries, "deepseek41", 1) == nullptr, "null abi entry returns null");
        check(lookup_extension(kEntries, "", 1) == &kExtV1, "empty arch string still matched literally");
        check(lookup_extension(kEntries, "qwen4exp", 1) == &kExtV1, "array overload matches");
        check(lookup_extension(static_cast<const ExtensionEntry*>(nullptr), 0, "qwen4exp", 1) == nullptr,
              "null table returns null");
        check(lookup_extension(kEntries, nullptr, 1) == nullptr, "null arch returns null");
        check(lookup_extension(kEntries, "qwen4exp", 0) == nullptr, "zero version returns null");
    }

    // ---- find_extension / extension_for through a Device ----
    {
        reset_fake_counters();
        FakeBackend fb;
        init_fake_backend(fb, "fake-ampere", 8, 6);
        std::unique_ptr<Device> device;
        check(make_fake_device(fb, fake_caps("RTX 3070", 8, 6), device).ok(), "device for extension test");
        check(find_extension(device->ops(), "qwen4exp", 1) == nullptr, "no extension hook -> null");
        check(find_extension(*device, "qwen4exp", 1) == nullptr, "device overload without hook -> null");
        check(!has_extension(*device, "qwen4exp", 1), "has_extension false without hook");

        fb.ops.extension = &fake_extension_hook;
        const FakeExt* ext = extension_for<FakeExt>(*device, "qwen4exp", 1);
        check(ext == &kExtV1 && ext->magic == 0x1111u && ext->ping(41) == 42,
              "extension_for returns typed v1 extension");
        check(extension_for<FakeExt>(*device, "qwen4exp", 2) == &kExtV2, "typed extension v2");
        check(extension_for<FakeExt>(*device, "qwen4exp", 3) == nullptr, "typed extension wrong version null");
        check(extension_for<FakeExt>(*device, "other", 1) == nullptr, "typed extension unknown model null");
        check(has_extension(*device, "qwen4exp", 2) && !has_extension(*device, "qwen4exp", 9),
              "has_extension checks version");
        check(find_extension(device->ops(), nullptr, 1) == nullptr, "null arch through hook returns null");
        const OpTable no_hook;
        check(find_extension(no_hook, "qwen4exp", 1) == nullptr, "op table without hook returns null");
    }

    // ---- compat helpers ----
    {
        Result ok = compat::from_legacy(true, "ignored");
        check(ok.ok(), "from_legacy true -> ok");
        Result bad = compat::from_legacy(false, "cuda call", "out of memory");
        check(bad.status == Status::Error && contains(bad.message, "cuda call") &&
                  contains(bad.message, "out of memory"),
              "from_legacy false -> error with context");
        Result nodetail = compat::from_legacy(false, nullptr);
        check(nodetail.status == Status::Error && !nodetail.message.empty(), "from_legacy null context safe");

        Result unmigrated = compat::unmigrated_kernel("gqa_decode_attn");
        check(unmigrated.status == Status::NotImplemented && contains(unmigrated.message, "gqa_decode_attn"),
              "unmigrated_kernel names kernel and is NotImplemented");
        Result unnamed = compat::unmigrated_kernel(nullptr);
        check(unnamed.status == Status::NotImplemented, "unmigrated_kernel null name safe");

        check(!compat::device_ready(nullptr), "device_ready null device false");
        FakeBackend fb;
        init_fake_backend(fb, "fake-ampere", 8, 6);
        std::unique_ptr<Device> device;
        check(make_fake_device(fb, fake_caps("RTX 3070", 8, 6), device).ok(), "device for compat ready");
        check(compat::device_ready(device.get()), "device_ready open device true");
    }

    return fails ? 1 : 0;
}

int main() { return run_backend_ext_test(); }
