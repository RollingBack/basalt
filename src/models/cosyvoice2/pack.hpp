// src/models/cosyvoice2/pack.hpp - a cosyvoice2 .basalt pack's geometry, tensor table and speaker list.
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::models::cosyvoice2 {

struct TensorInfo {
    std::string name;
    std::string type;          ///< F32 (every network weight and table) or I32 (speaker token/length tensors)
    uint64_t offset = 0;       ///< inside the gguf section
    uint64_t bytes = 0;
    std::vector<int64_t> shape;   ///< PyTorch order
};

struct Speaker {
    std::string name;
    int index = 0;
};

struct Pack {
    std::string path;
    core::ModelFile file;
    core::FileRange gguf;

    int n_layers = 24, hidden = 896, ff = 4864, n_heads = 14, n_kv = 2, head_dim = 64;
    float eps = 1e-6f, rope_theta = 1000000.0f;
    int vocab = 151936, speech_vocab = 6564, token_size = 6561;
    int sos = 0, task_id = 1, eos = 6561;
    std::vector<int32_t> stop{6561, 6562, 6563};
    float top_p = 0.8f, tau = 0.1f;
    int top_k = 25, win_size = 10;
    int sample_rate = 24000, encode_rate = 16000, hop = 480;
    int flow_mel = 80, flow_spk = 192, flow_emb = 512, flow_enc_hidden = 512, flow_enc_heads = 8, flow_enc_ffn = 2048;
    int flow_enc_layers = 6, flow_up_layers = 4, flow_lookahead = 3, flow_upsample = 2;
    int est_chan = 320, est_base = 256, est_down = 1, est_mid = 12, est_up = 1, est_attn = 4, flow_steps = 10;
    float flow_cfg = 0.7f;
    int sanm_dim = 1280, sanm_heads = 20, sanm_hd = 64, sanm_layers = 6, fsq_dim = 8, fsq_levels = 3;
    int sanm_nfft = 400, sanm_mel = 128, campp_dim = 512;

    std::vector<TensorInfo> tensors;
    std::unordered_map<std::string, size_t> by_name;
    std::vector<Speaker> speakers;

    bool open(const std::string& path, std::string& err);
    const TensorInfo* find(const std::string& name) const;
};

}  // namespace basalt::models::cosyvoice2
