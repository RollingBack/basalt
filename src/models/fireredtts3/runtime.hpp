// src/models/fireredtts3/runtime.hpp - FireRedTTS3 Base / Instruct inference (Qwen3-1.7B backbone, PatchEncoder,
// flow DiT, RedAE 24 kHz codec, CAM++ 512 speaker encoder).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::fireredtts3 {

struct SynthParams {
    std::string text;
    std::string speaker;
    std::string language;
    std::string instruct;                 ///< instruct variant: voice design or editing instruction
    const float* reference_pcm = nullptr; ///< reference / edit input waveform (mono)
    int reference_samples = 0;
    int reference_rate = 24000;
    std::string reference_transcript;     ///< Base/Instruct clone prompt text
    int max_new_frames = 600;             ///< maximum generated patch steps (160 ms each)
    int max_gen_steps = 0;                ///< test override; 0: max_new_frames
    int n_timesteps = 10;
    float inference_cfg = -1.f;           ///< < 0: task default (2.0 clone, 1.2 instruct)
    float stop_threshold = 0.5f;
    int min_gen_steps = 6;
    float temperature = 0.9f;
    float top_p = 1.0f;
    int top_k = 50;
    uint64_t seed = 0;                    ///< 0: default seed (1234; voice design 2)
    bool trim_silence = false;
};

struct SynthOutput {
    std::vector<int32_t> codes;   ///< empty
    int frames = 0;               ///< generated patch steps
    std::vector<float> pcm;       ///< mono float, 24000 Hz
    int sample_rate = 24000;
    std::vector<float> latents;   ///< generated latent rows [frames * 4 * 64]
};

using TextEncode = std::function<bool(const std::string&, std::vector<int32_t>&, std::string&)>;
using StopPoll = std::function<bool()>;

class Runtime {
public:
    Runtime();
    ~Runtime();
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    bool load(const std::string& pack_path, std::string& err);
    bool warmup(std::string& err);
    bool loaded() const { return loaded_; }
    int sample_rate() const { return sample_rate_; }
    int num_groups() const { return static_cast<int>(latent_dim_); }
    int latent_dim() const { return latent_dim_; }
    bool is_base() const { return is_base_; }
    int speaker_dim() const { return speaker_dim_; }

    bool synthesize(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop,
                    std::string& err);
    bool speaker_embedding(const float* pcm, int samples, int rate, std::vector<float>& out, std::string& err);
    bool encode_waveform(const float* wav, int samples, int rate, std::vector<float>& latents, int& n_latents,
                         std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool loaded_ = false;
    int sample_rate_ = 24000;
    int latent_dim_ = 64;
    bool is_base_ = true;
    int speaker_dim_ = 512;
};

}  // namespace basalt::models::fireredtts3
