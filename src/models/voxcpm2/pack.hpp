// src/models/voxcpm2/pack.hpp - a voxcpm2 .basalt pack's geometry, tensor table and tokenizer remap.
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace basalt::models::voxcpm2 {

/// Parse the `[[piece id, [character ids]], ...]` CJK split table. core::parse_json keeps only 64 array
/// items (Json::n), so the ~19700-row table needs this scanner.
bool parse_cjk_split(std::string_view text, std::vector<std::pair<int32_t, std::vector<int32_t>>>& out,
                     std::string& err);

struct TensorInfo {
    std::string name;
    std::string type;          ///< F32 (VAE) or BF16 (the four MiniCPM stacks and projections)
    uint64_t offset = 0;       ///< inside the gguf section
    uint64_t bytes = 0;
    std::vector<int64_t> shape;   ///< PyTorch order
};

struct Pack {
    std::string path;
    core::ModelFile file;
    core::FileRange gguf;
    core::Json config;                        ///< the released config.json
    std::vector<std::pair<int32_t, std::vector<int32_t>>> cjk_split;  ///< multi-char CJK piece -> character ids

    int n_layers = 28, hidden = 2048, ff = 6144, n_heads = 16, n_kv = 2, head_dim = 128;
    float eps = 1e-5f, rope_theta = 10000.0f;
    int vocab = 73448;
    int residual_layers = 8;
    bool residual_no_rope = true;
    int enc_layers = 12, enc_hidden = 1024, enc_ff = 4096, enc_heads = 16;
    int dit_layers = 12, dit_hidden = 1024, dit_ff = 4096, dit_heads = 16;
    int fsq_latent = 512, fsq_scale = 9;
    int latent_dim = 64, patch_size = 4, max_length = 8192;
    int sample_rate = 48000, encode_rate = 16000, encode_hop = 640, decode_hop = 1920;
    int audio_start_id = 101, audio_end_id = 102, ref_audio_start_id = 103, ref_audio_end_id = 104;

    std::vector<TensorInfo> tensors;
    std::unordered_map<std::string, size_t> by_name;

    bool open(const std::string& path, std::string& err);
    const TensorInfo* find(const std::string& name) const;
};

}  // namespace basalt::models::voxcpm2
