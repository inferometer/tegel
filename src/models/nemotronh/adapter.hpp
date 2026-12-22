// src/models/nemotronh/adapter.hpp - the nemotronh (Nemotron-H / Nemotron Cascade 3) adapter.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::nemotronh {
std::unique_ptr<model::ModelAdapter> make_adapter();
}  // namespace basalt::models::nemotronh
