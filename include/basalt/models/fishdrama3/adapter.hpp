// include/basalt/models/fishdrama3/adapter.hpp - Fish Drama 3 backbone adapter (qwen35moe stack under fishdrama3 id).
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::fishdrama3 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}  // namespace basalt::models::fishdrama3
