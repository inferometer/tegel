// include/basalt/backend/backend.hpp - backend descriptor, kind tag and explicit builtin registry.
//
// One Backend describes one compiled backend family (for CUDA: cuda-pascal, cuda-volta, cuda-turing, cuda-ampere).
// Per-arch backend static libraries expose `basalt::backend::arch::<name>::make_backend()`; the CMake-generated
// `builtin_backends.inc` lists the ones compiled into this binary (BASALT_BUILT_BACKEND(<name>) lines) and is expanded
// explicitly in src/backend/registry.cpp so static archives are referenced directly (no --whole-archive, no static
// initializers, no duplicate registration). Host tests compile without the generated include and see an empty table.
#pragma once

#include "basalt/backend/result.hpp"
#include "basalt/backend/types.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::backend {

class Device;
struct DeviceCaps;
struct OpTable;
struct StagePlan;

/// Backend family tag. Kept backend-agnostic for D7: a future HIP/RDNA backend adds a value here and implements the
/// same OpTable/stage contract without changing model, pack or server code. No HIP code is compiled in Inferrum now.
enum class BackendKind : uint8_t { Cuda = 0 };

constexpr uint32_t kBackendApiVersion = 1;
/// 2: D0 T0 additions (DrafterKind arms, DrafterCaps/DrafterArmDesc/selection, DrafterOps::caps, KvFormat::Zha
/// and KvFormatCaps; appended fields/values preserve source compatibility for default-initialized plans/ops).
constexpr uint32_t kStageApiVersion = 2;

/// Stable name of a backend family tag for diagnostics ("cuda", "hip", ...); unknown values return "?".
const char* backend_kind_name(BackendKind kind);

/// A compiled backend family. Static per-engine data; the registry returns pointers to static Backend objects.
/// Optional hooks are null when the backend does not need them.
struct Backend {
    BackendKind kind = BackendKind::Cuda;
    const char* name = "";              ///< stable id: "cuda-pascal", "cuda-volta", "cuda-turing", "cuda-ampere"
    uint32_t api_version = kBackendApiVersion;
    /// Never null in a registered backend; optional ops inside may be unavailable/null.
    const OpTable* ops = nullptr;

    /// True when this backend's compiled kernels can run on a device described by `caps` (the registry's per-device
    /// selection predicate). Null means "matches every device of its kind" (useful for a single-arch or future HIP
    /// backend). CUDA backends check the device CC against their compiled arch family here.
    bool (*supports_device)(const DeviceCaps& caps) = nullptr;

    /// Optional per-device open/close hooks. `open_device` runs once when the Device is created (resolve per-device
    /// kernel handles, warm tables); `close_device` runs in ~Device after all plans are gone.
    Result (*open_device)(Device& device) = nullptr;
    void (*close_device)(Device& device) = nullptr;

    /// Optional plan warmup hook, called by prepare_stage_plan() outside graph capture: applies kernel attributes
    /// (cudaFuncSetAttribute equivalent), resolves plan tables and validates that every op used is capturable.
    Result (*prepare)(Device& device, StagePlan& plan, Stream stream) = nullptr;
};

/// The backends compiled into this binary, in generated registration order. Idempotent: calls return the same table.
std::span<const Backend* const> builtin_backends();

/// Backend families present in builtin_backends() (unique kinds, in order).
std::vector<BackendKind> compiled_backends();

/// First compiled backend of `kind`, or null. A kind can have several arch backends (CUDA); use select_backend() or
/// select_backend_from() for per-device choice.
const Backend* backend_for_kind(BackendKind kind);

/// Look up a compiled backend by its stable name ("cuda-ampere", ...); null when not built.
const Backend* find_backend_by_name(std::string_view name);

/// Validates a backend descriptor: non-empty name, matching API versions, non-null ops. `why` receives the reason.
bool valid_backend(const Backend& backend, std::string* why = nullptr);

/// Select the backend for a probed device from an explicit candidate list (tests, or a runtime that keeps its own
/// backend table). Checks valid_backend(), kind match, and supports_device(caps). On failure returns Refused with an
/// actionable message naming the device and why each candidate was rejected; `out` is unchanged.
Result select_backend_from(std::span<const Backend* const> candidates, const DeviceCaps& caps, const Backend*& out,
                           std::string& err);

/// Select from builtin_backends().
Result select_backend(const DeviceCaps& caps, const Backend*& out, std::string& err);

}  // namespace basalt::backend
