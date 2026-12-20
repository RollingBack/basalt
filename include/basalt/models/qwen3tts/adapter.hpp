// include/basalt/models/qwen3tts/adapter.hpp - the Qwen3-TTS 12Hz adapter factory.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::qwen3tts {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::qwen3tts
