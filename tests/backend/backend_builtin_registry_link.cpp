// tests/backend/backend_builtin_registry_test.cpp - validates the generated builtin_backends.inc registration hook.
//
// Built by run_host_tests.sh with a generated include directory containing:
//   BASALT_BUILT_BACKEND(pascal)
//   BASALT_BUILT_BACKEND(ampere)
// This test provides the two arch::<name>::make_backend() factories the generated include declares, mirroring the
// per-arch backend static libraries and checking explicit table order, selection and device open with no global
// initializers.
#include "basalt/backend/backend.hpp"
#include "basalt/backend/device.hpp"
#include "basalt/backend/ops.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

namespace basalt::backend::arch {

namespace {
template <int Major, int Minor>
bool cc_supports(const DeviceCaps& caps) {
    return caps.kind == BackendKind::Cuda && caps.cc_major == Major && caps.cc_minor == Minor;
}
bool pascal_supports(const DeviceCaps& caps) { return cc_supports<6, 1>(caps); }
bool ampere_supports(const DeviceCaps& caps) { return cc_supports<8, 6>(caps); }
}  // namespace

namespace pascal {
const Backend& make_backend() {
    static const OpTable table;
    static const Backend backend{
        .kind = BackendKind::Cuda,
        .name = "cuda-pascal",
        .api_version = kBackendApiVersion,
        .ops = &table,
        .supports_device = &pascal_supports,
    };
    return backend;
}
}  // namespace pascal

namespace ampere {
const Backend& make_backend() {
    static const OpTable table;
    static const Backend backend{
        .kind = BackendKind::Cuda,
        .name = "cuda-ampere",
        .api_version = kBackendApiVersion,
        .ops = &table,
        .supports_device = &ampere_supports,
    };
    return backend;
}
}  // namespace ampere

}  // namespace basalt::backend::arch

using namespace basalt::backend;

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++fails;
    }
}
}  // namespace

int main() {
    const auto built = builtin_backends();
    check(built.size() == 2, "builtin table has two generated backend entries");
    if (built.size() == 2) {
        check(std::strcmp(built[0]->name, "cuda-pascal") == 0 &&
                  std::strcmp(built[1]->name, "cuda-ampere") == 0,
              "backend table preserves generated order");
        check(built[0]->ops != nullptr && valid_backend(*built[0]) && valid_backend(*built[1]),
              "generated backend descriptors valid");
        check(builtin_backends().data() == built.data() && builtin_backends().size() == built.size(),
              "table initialized once and stable");
    }
    const std::vector<BackendKind> kinds = compiled_backends();
    check(kinds.size() == 1 && kinds[0] == BackendKind::Cuda, "compiled_backends reports unique kinds");
    check(backend_for_kind(BackendKind::Cuda) == built[0], "backend_for_kind returns first compiled backend");
    check(find_backend_by_name("cuda-ampere") == built[1], "find_backend_by_name finds ampere");
    check(find_backend_by_name("cuda-turing") == nullptr, "find_backend_by_name misses unbuilt backend");

    DeviceCaps ampere_caps;
    ampere_caps.kind = BackendKind::Cuda;
    ampere_caps.name = "RTX 3070";
    ampere_caps.cc_major = 8;
    ampere_caps.cc_minor = 6;
    DeviceCaps pascal_caps = ampere_caps;
    pascal_caps.name = "GTX 1080";
    pascal_caps.cc_major = 6;
    pascal_caps.cc_minor = 1;
    DeviceCaps unsupported = ampere_caps;
    unsupported.name = "RTX 2070 SUPER (not built)";
    unsupported.cc_major = 7;
    unsupported.cc_minor = 5;

    const Backend* selected = nullptr;
    std::string err;
    Result r = select_backend(ampere_caps, selected, err);
    check(r.ok() && selected == built[1], "select_backend picks ampere for sm86");
    selected = nullptr;
    r = select_backend(pascal_caps, selected, err);
    check(r.ok() && selected == built[0], "select_backend picks pascal for sm61");
    selected = nullptr;
    r = select_backend(unsupported, selected, err);
    check(r.status == Status::Refused && selected == nullptr && err.find("no compiled backend matches") != std::string::npos,
          "select_backend refuses unbuilt arch");

    std::unique_ptr<Device> device;
    r = open_device(ampere_caps, device, &err);
    check(r.ok() && device != nullptr && std::strcmp(device->backend_name(), "cuda-ampere") == 0 &&
              &device->ops() == built[1]->ops,
          "open_device creates the selected backend's Device");
    device.reset();
    r = open_device(unsupported, device, &err);
    check(r.status == Status::Refused && device == nullptr, "open_device refuses unbuilt arch");

    if (fails == 0) std::printf("backend_builtin_registry_link: ok\n");
    return fails ? 1 : 0;
}
