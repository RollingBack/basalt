// include/basalt/models/cosyvoice2/adapter.hpp - the CosyVoice2 adapter factory.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::cosyvoice2 {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::cosyvoice2
