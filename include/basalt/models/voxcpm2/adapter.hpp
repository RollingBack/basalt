// include/basalt/models/voxcpm2/adapter.hpp - the VoxCPM2 adapter factory.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::voxcpm2 {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::voxcpm2
