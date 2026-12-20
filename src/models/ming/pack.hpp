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

    // Backbone geometry (dense 0.5B Qwen2 or lingv3_tts BailingMoeV3).
    std::string model_type = "dense";
    int n_layers = 24, hidden = 896, ff = 4864, n_heads = 14, n_kv = 2, head_dim = 64;
    int vocab = 151936;
    float eps = 1e-6f, rope_theta = 1000000.0f;
    int max_pos = 32768;
    // lingv3_tts: 24 layers, 18 KDA + 6 MLA, 128-expert MoE from layer 1.
    int layer_group_size = 4, kv_lora_rank = 0, q_lora_rank = 0, qk_rope_head_dim = 0,
        qk_nope_head_dim = 0, v_head_dim = 0;
    bool rope_interleave = true;
    int n_experts = 0, n_experts_per_tok = 0, n_shared_experts = 0, moe_inter = 0,
        moe_shared_inter = 0, first_k_dense_replace = 1, n_group = 0, topk_group = 0;
    float routed_scale = 2.5f;
    int kda_heads = 0, kda_head_dim = 0, short_conv_kernel = 4;
    float kda_lower_bound = -5.0f;
    bool kda_safe_gate = true;
    bool tiny() const { return model_type == "lingv3_tts"; }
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
