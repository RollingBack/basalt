// src/models/ming/pack.hpp - a ming .basalt pack's geometry and tensor table.
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::models::ming {

struct TensorInfo {
    std::string name;
    std::string type;          ///< BF16 | F32
    uint64_t offset = 0;       ///< inside the gguf section
    uint64_t bytes = 0;
    std::vector<int64_t> shape;   ///< PyTorch order
};

struct Pack {
    std::string path;
    core::ModelFile file;
    core::FileRange gguf;
    core::Json config;
    std::vector<TensorInfo> tensors;
    std::unordered_map<std::string, size_t> by_name;

    // Qwen2-0.5B backbone
    int n_layers = 24, hidden = 896, ff = 4864, n_heads = 14, n_kv = 2, head_dim = 64;
    int vocab = 151936;
    float eps = 1e-6f, rope_theta = 1000000.0f;
    int max_pos = 32768;
    // AudioVAE encoder / decoder (Qwen2 backbone + latent head)
    int audio_layers = 24, audio_hidden = 896, audio_ff = 4864, audio_heads = 14, audio_kv = 2,
        audio_head_dim = 64;
    int audio_window = 64;
    float audio_eps = 1e-6f, audio_rope_theta = 1000000.0f;
    int latent_dim = 64, patch_size = 4, hop = 882, sample_rate = 44100;
    int n_fft = 3528, n_bins = 1765, spec_dim = 3530;
    // Flow-matching DiT and the CLS aggregator
    int flow_depth = 8, flow_hidden = 1024, flow_heads = 16, flow_ff = 4096;
    int agg_depth = 8, agg_hidden = 1024, agg_heads = 16, agg_ff = 4096;
    float flow_eps = 1e-6f;
    int speaker_dim = 192, speaker_enc_dim = 896;
    bool has_campplus = false;

    bool open(const std::string& path, std::string& err);
    const TensorInfo* find(const std::string& name) const;
};

}  // namespace basalt::models::ming
