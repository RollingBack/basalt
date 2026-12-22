// src/models/cosyvoice2/model.hpp - the pack-resident model context: gguf bytes on the host, tensor accessors and
// the transposed copies the ONNX MatMul weights need. CPU and CUDA network paths share this pack view.
#pragma once

#include "pack.hpp"
#include "math.hpp"
#include "rng.hpp"

#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::models::cosyvoice2 {

struct Model {
    Pack pack;
    std::vector<uint8_t> bytes;   ///< the gguf section, read once
    std::unordered_map<std::string, std::vector<float>> transposed;   ///< [K, N] -> [N, K] copies
    std::mutex transposed_mu_;

    bool load(const std::string& path, std::string& err);
    const TensorInfo* info(const std::string& name) const { return pack.find(name); }
    const float* w(const std::string& name) const;
    const int32_t* wi(const std::string& name) const;
    std::vector<int64_t> shape(const std::string& name) const;
    /// Linear-style [N, K] copy of an ONNX MatMul weight stored as [K, N] (SANM); cached after first use.
    const float* wn(const std::string& name, std::string& err);
};

bool campp_forward(Model& m, const float* fbank, int frames, std::vector<float>& embedding, std::string& err);
bool sanm_forward(Model& m, const float* whisper_mel, int T, std::vector<int32_t>& tokens, std::string& err);

struct LlmResult {
    std::vector<int32_t> tokens;   ///< generated speech tokens (stop ids excluded)
    std::vector<float> hidden;     ///< [steps, 896] last-position hidden of every decode step
    std::vector<float> logp0;      ///< [6564] step-0 log-softmax before EOS masking
};

bool llm_decode(Model& m, const std::vector<int32_t>& text, const std::vector<int32_t>& prompt_text,
                const std::vector<int32_t>& prompt_speech, int max_len, CudaRng& rng,
                LlmResult& out, std::string& err);
bool llm_decode_cuda(Model& m, const std::vector<int32_t>& text, const std::vector<int32_t>& prompt_text,
                     const std::vector<int32_t>& prompt_speech, int max_len, CudaRng& rng, LlmResult& out,
                     std::string& err);

struct FlowResult {
    std::vector<float> spk80;    ///< [80] normalized/projected speaker embedding
    std::vector<float> tok_emb;  ///< [N, 512] token embeddings
    std::vector<float> enc_input;///< [N, 512] after embed.out
    std::vector<float> enc_tok;  ///< [N, 512] after the token-rate conformer layers
    std::vector<float> enc_h;    ///< [H, 512] encoder output before projection
    std::vector<float> mu;       ///< [80, H]
    std::vector<float> cond;     ///< [80, H]
    std::vector<float> x0;       ///< [80, H] initial Euler noise
    std::vector<float> tspan;    ///< [11]
    std::vector<float> steps;    ///< [11, 80, H] initial state + ten Euler updates
    std::vector<float> mel;      ///< [80, H - M1] generated mel
};

bool flow_forward(Model& m, const float* spk192, const int32_t* prompt_tokens, int P,
                  const int32_t* gen_tokens, int G, const float* prompt_feat, int M1,
                  FlowResult& out, std::string& err);

struct HiftResult {
    std::vector<float> f0;         ///< [Tm]
    std::vector<float> rand_ini;   ///< [9] raw CUDA rand draw
    std::vector<float> sine_waves; ///< [L, 9] logical sine + noise
    std::vector<float> sine_uv;    ///< [L]
    std::vector<float> sine_noise; ///< [L, 9] logical noise
    std::vector<float> source;     ///< [L] sine_merge
    std::vector<float> conv_pre;   ///< [512, Tm]
    std::vector<float> ups[3];     ///< upsample stage outputs (ups.2 before reflection pad)
    std::vector<float> conv_post;  ///< [18, 120*Tm + 1]
    std::vector<float> audio;      ///< [L] final waveform
};

bool hift_forward(Model& m, const float* mel, int Tm, CudaRng& rng, HiftResult& out, std::string& err);
bool hift_decode(Model& m, const float* mel, int Tm, const float* source, int L, HiftResult& out, std::string& err);
bool flow_forward_cuda(Model& m, const float* spk192, const int32_t* prompt_tokens, int P,
                       const int32_t* gen_tokens, int G, const float* prompt_feat, int M1, FlowResult& out,
                       std::string& err);
bool hift_forward_cuda(Model& m, const float* mel, int Tm, CudaRng& rng, HiftResult& out, std::string& err);
bool hift_decode_cuda(Model& m, const float* mel, int Tm, const float* source, int L, HiftResult& out,
                      std::string& err);
bool campp_forward_cuda(Model& m, const float* fbank, int frames, std::vector<float>& embedding, std::string& err);
bool sanm_forward_cuda(Model& m, const float* whisper_mel, int T, std::vector<int32_t>& tokens, std::string& err);

}  // namespace basalt::models::cosyvoice2
