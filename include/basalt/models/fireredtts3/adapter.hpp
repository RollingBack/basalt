// include/basalt/models/fireredtts3/adapter.hpp - the FireRedTTS3 adapter factory.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::fireredtts3 {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::fireredtts3
