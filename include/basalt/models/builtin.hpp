// include/basalt/models/builtin.hpp - the composition root: registers every model adapter that ships.
// Programs call it once at startup; shared libraries never do.
#pragma once

#include <string>
#include <vector>

namespace basalt::models {
void register_builtin_models();
/// Registers the table of supported models with the model registry (register_builtin_models does it too); data only, so it
/// needs none of the models built.
void register_model_table();
/// The names of the supported models that this build runs on cards before sm_80 (ModelAdapter::before_sm80).
// TEGEL-BEGIN: or the names of their architectures
std::vector<std::string> models_before_sm80(bool architectures = false);
// TEGEL-END
}
