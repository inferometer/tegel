#include "basalt/models/builtin.hpp"

#include "basalt/model/adapter.hpp"
#include "basalt/program/model_registry.hpp"

#include <algorithm>
#include <memory>

// One BASALT_BUILT_MODEL(<arch>) line per model in BASALT_MODELS, written by cmake/models.cmake. Each model's adapter
// factory is basalt::models::<arch>::make_adapter(), declared here so the model's headers stay out of this file.
namespace basalt::models {
#define BASALT_BUILT_MODEL(arch) \
    namespace arch { std::unique_ptr<model::ModelAdapter> make_adapter(); }
#include "builtin_models.inc"
#undef BASALT_BUILT_MODEL

void register_builtin_models() {
    register_model_table();
#define BASALT_BUILT_MODEL(arch) \
    if (model::find_adapter(#arch) == nullptr) model::register_adapter(arch::make_adapter());
#include "builtin_models.inc"
#undef BASALT_BUILT_MODEL
}

// TEGEL-BEGIN: `architectures`
std::vector<std::string> models_before_sm80(bool architectures) {
    std::vector<std::string> names;
    size_t n = 0;
    const program::ModelShape* shapes = program::model_shapes(n);
    for (size_t i = 0; i < n; ++i)
        if (const model::ModelAdapter* a = model::find_adapter(shapes[i].arch); a != nullptr && a->before_sm80()) {
            const std::string name = architectures ? shapes[i].arch : shapes[i].model;
            if (std::find(names.begin(), names.end(), name) == names.end()) names.push_back(name);
        }
    return names;
}
// TEGEL-END

}  // namespace basalt::models
