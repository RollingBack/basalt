// src/models/qwen35/registration.cpp - registers the qwen35/qwen35moe architecture ids over the shared dense family adapter.
#include "dense/qwen35/adapter.hpp"

namespace basalt::models::qwen35 {
std::unique_ptr<model::ModelAdapter> make_adapter() { return make_family_adapter(false, "qwen35"); }
std::unique_ptr<model::ModelAdapter> make_moe_adapter() { return make_family_adapter(true, "qwen35moe"); }
}  // namespace basalt::models::qwen35

namespace basalt::models::qwen35moe {
std::unique_ptr<model::ModelAdapter> make_adapter() { return qwen35::make_moe_adapter(); }
}  // namespace basalt::models::qwen35moe
