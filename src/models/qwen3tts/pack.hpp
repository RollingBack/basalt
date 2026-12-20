// src/models/qwen3tts/pack.hpp - a qwen3tts .basalt pack's geometry and tensor table.
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::models::qwen3tts {

struct TensorInfo {
    std::string name;
    std::string type;          ///< BF16 | F32
    uint64_t offset = 0;       ///< inside the gguf section
    uint64_t bytes = 0;
    std::vector<int64_t> shape;   ///< PyTorch order: [out, in] or [C, ...]
};

struct Pack {
    std::string path;
    core::ModelFile file;
    core::FileRange gguf;
    core::Json config;
    core::Json speech_config;
    std::vector<TensorInfo> tensors;
    std::unordered_map<std::string, size_t> by_name;

    // geometry from the configs
    int n_layers = 0, hidden = 0, ff = 0, n_heads = 0, n_kv = 0, head_dim = 0;
    int text_hidden = 0, text_vocab = 0, codec_vocab = 0, num_groups = 0;
    int cp_layers = 0, cp_hidden = 0, cp_ff = 0, cp_heads = 0, cp_kv = 0, cp_head_dim = 0, cp_vocab = 0;
    float eps = 1e-6f, rope_theta = 1000000.0f;
    int max_pos = 32768;
    std::string model_type;
    int tts_bos_id = 0, tts_eos_id = 0, tts_pad_id = 0;
    int codec_bos_id = 0, codec_eos_id = 0, codec_pad_id = 0, codec_think_id = 0, codec_nothink_id = 0;
    int codec_think_bos_id = 0, codec_think_eos_id = 0;
    int sample_rate = 24000, decode_upsample_rate = 1920;
    int speaker_enc_dim = 0;

    bool open(const std::string& path, std::string& err);
    const TensorInfo* find(const std::string& name) const;
};

}  // namespace basalt::models::qwen3tts
