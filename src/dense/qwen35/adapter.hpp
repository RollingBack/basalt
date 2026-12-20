// src/models/qwen35/adapter.hpp - the qwen35 (Qwen3.5-family dense hybrid) adapter.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>
#include <string>

namespace basalt::models::qwen35 {
/// The shared Qwen3.5-family adapter: dense (`moe` false) or routed-expert, under the given architecture id.
std::unique_ptr<model::ModelAdapter> make_family_adapter(bool moe, std::string arch);
/// The qwen35 and qwen35moe registrations (model_qwen35/registration.cpp).
std::unique_ptr<model::ModelAdapter> make_adapter();
std::unique_ptr<model::ModelAdapter> make_moe_adapter();
}  // namespace basalt::models::qwen35
