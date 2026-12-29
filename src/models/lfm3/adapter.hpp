// src/models/lfm3/adapter.hpp - the factory the engine's model registry calls.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::lfm3 {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::lfm3
