// src/models/fireredtts3/pack.hpp - a fireredtts3 .basalt pack's geometry and tensor table.
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::models::fireredtts3 {

struct TensorInfo {
    std::string name;
    std::string type;          ///< F32
    uint64_t offset = 0;       ///< inside the gguf section
    uint64_t bytes = 0;
    std::vector<int64_t> shape;   ///< PyTorch order
};

struct Pack {
    std::string path;
    core::ModelFile file;
    core::FileRange gguf;
    core::Json config;
    core::Json redae_config;
    std::vector<TensorInfo> tensors;
    std::unordered_map<std::string, size_t> by_name;

    std::string variant = "base";
    bool base() const { return variant == "base"; }
    int n_layers = 28, hidden = 2048, ff = 6144, n_heads = 16, n_kv = 8, head_dim = 128;
    float eps = 1e-6f, rope_theta = 1e6f;
    int vocab = 151936;
    int redae_layers = 18, redae_down_layers = 4;
    int redae_hidden = 896, redae_ff = 3584, redae_heads = 14, redae_kv = 2, redae_head_dim = 128;
    float redae_eps = 1e-6f, redae_theta = 10000.0f;
    int redae_window = 64;
    int redae_dim = 64, patch_size = 4, history_patches = 2;
    int dit_depth = 11, dit_hidden = 1024, dit_heads = 16;
    int patch_depth = 8, patch_hidden = 1024, patch_heads = 16;
    int speaker_dim = 512;
    bool has_campplus = false;
    int sample_rate = 24000, downsample_rate = 960, hop = 480, audio_patch = 480;
    int n_fft = 1920, spec_dim = 1922;
    int text_eot_id = 151677, audio_sos_id = 151669, image_pad_id = 151655, video_pad_id = 151656;
    int sosp_id = 151669, eosp_id = 151670;

    bool open(const std::string& path, std::string& err);
    const TensorInfo* find(const std::string& name) const;
};

}  // namespace basalt::models::fireredtts3
