// src/backend/arch/turing/ext_turing.hpp - model extension registration for the Turing backend's
// OpTable::extension.
//
// T0 (include/basalt/backend/ext.hpp) keeps model extension ABIs as model-owned POD structs and asks each backend for
// them through OpTable::extension(model_arch, version). The Turing backend always installs a hook that scans a
// plan-time registration table, so T5/T6 model extensions can be attached without editing Turing kernel files:
//
//     static const backend::ExtensionEntry kQwen4Ext[] = {
//         {"qwen4exp", 1, &my_qwen4_ops},
//     };
//     backend::arch::turing::register_extension_table(kQwen4Ext, 1);
//
// Registration is plan-time/startup only (mutex-protected); lookups through the T0 extension_for()/has_extension()
// helpers work per Device before/after plan creation. Unknown arch/version returns null so models fall back to the
// generic stage ops. Mirrors the Ampere backend's ext_ampere.hpp API so a model can register per-arch extensions
// uniformly on sm86 and sm75 cards.
#pragma once

#include "basalt/backend/ext.hpp"

#include <cstddef>

namespace basalt::backend::arch::turing {

/// Registers every non-null entry of a model extension table (entries with null model_arch or null abi are skipped).
/// Duplicate (model_arch, version) with identical abi is idempotent; a conflicting abi returns Refused without
/// modifying existing registrations. Null `entries` with count > 0 is an Error.
Result register_extension_table(const ExtensionEntry* entries, std::size_t count);

/// Registers one extension entry. `version` matches exactly (as in lookup_extension); null arch/abi is an Error.
Result register_extension(const char* model_arch, uint32_t version, const void* abi);

/// Removes all registered entries (tests/teardown). Plan-time only.
void clear_extension_registry();

/// The OpTable::extension hook installed on the Turing backend. Returns the registered ABI pointer for exact
/// (model_arch, version) or null; safe before any registration (empty table).
const void* extension_lookup(const char* model_arch, uint32_t version);

}  // namespace basalt::backend::arch::turing
