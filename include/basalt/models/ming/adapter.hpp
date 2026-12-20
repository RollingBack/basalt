// include/basalt/models/ming/adapter.hpp - the Ming-3.0-tts adapter factory.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::ming {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::ming
