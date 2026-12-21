// src/backend/arch/pascal/ext_pascal.hpp - model extension registration for the Pascal backend's
// OpTable::extension.
//
// T0 (include/basalt/backend/ext.hpp) keeps model extension ABIs as model-owned POD structs and asks each backend for
// them through OpTable::extension(model_arch, version). The Pascal backend always installs a hook that scans a
// plan-time registration table, so T5 model extensions can be attached without editing Pascal kernel files:
//
//     static const backend::ExtensionEntry kQwen4Ext[] = {
//         {"qwen4exp", 1, &my_qwen4_ops},
//     };
//     backend::arch::pascal::register_extension_table(kQwen4Ext, 1);
//
// Registration is plan-time/startup only (mutex-protected); lookups through the T0 extension_for()/has_extension()
// helpers work per Device before/after plan creation. Unknown arch/version returns null so models fall back to the
// generic stage ops. Mirrors the Ampere/Turing backend ext_*.hpp APIs so a model can register per-arch extensions
// uniformly on sm_86/sm_75/sm_70/sm_72/sm_61/sm_60 cards. Also included by pascal.hpp (the backend contract header).
#pragma once

#include "basalt/backend/ext.hpp"

#include <cstddef>

namespace basalt::backend::arch::pascal {

/// Registers every non-null entry of a model extension table (entries with null model_arch or null abi are skipped).
/// Duplicate (model_arch, version) with identical abi is idempotent; a conflicting abi returns Refused without
/// modifying existing registrations. Null `entries` with count > 0 is an Error.
Result register_extension_table(const ExtensionEntry* entries, std::size_t count);

/// Registers one extension entry. `version` matches exactly (as in lookup_extension); null arch/abi is an Error.
Result register_extension(const char* model_arch, uint32_t version, const void* abi);

/// Removes all registered entries (tests/teardown). Plan-time only.
void clear_extension_registry();

/// The OpTable::extension hook installed on the Pascal backend. Returns the registered ABI pointer for exact
/// (model_arch, version) or null; safe before any registration (empty table).
const void* extension_lookup(const char* model_arch, uint32_t version);

}  // namespace basalt::backend::arch::pascal
