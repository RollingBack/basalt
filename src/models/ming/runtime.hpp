// src/models/ming/runtime.hpp - Ming-3.0-tts-0.5B inference (Qwen2 backbone, flow DiT, AudioVAE).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::ming {

struct SynthReference {
    const float* pcm = nullptr;
    int samples = 0;
    int rate = 44100;
    std::string transcript;
};

struct SynthParams {
    std::string text;
    std::string speaker;                 ///< built-in IP voice name (empty: none)
    std::string language = "Auto";
    std::string instruct;                ///< free-form instruction or structured caption
    const float* reference_pcm = nullptr;   ///< reference waveform (mono)
    int reference_samples = 0;
    int reference_rate = 44100;
    std::string reference_transcript;    ///< enables the acoustic prompt with reference audio
    std::vector<SynthReference> references;  ///< 2+ ordered references: tiny multi-speaker podcast
    int max_new_frames = 600;            ///< maximum latent frames (80 ms each)
    float temperature = 0.9f;            ///< kept for the shared request shape; flow runs at temperature 0
    float top_p = 1.0f;
    int top_k = 50;
    uint64_t seed = 0;                   ///< 0: the reference default seed (1895)
    bool trim_silence = true;
};

struct SynthOutput {
    std::vector<int32_t> codes;   ///< empty (no discrete codes)
    int frames = 0;               ///< latent frames (12.5 Hz)
    std::vector<float> pcm;       ///< mono float, 44100 Hz
    int sample_rate = 44100;
    std::vector<float> latents;   ///< optional raw latents [frames * 64]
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
    int num_groups() const { return 0; }

    bool synthesize(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop,
                    std::string& err);
    bool speaker_embedding(const float* pcm, int samples, int rate, std::vector<float>& out, std::string& err);
    // AudioVAE-encode a 44.1 kHz mono waveform; noise is the posterior draw [64, P] (P * 64 values).
    bool encode_waveform(const float* wav, int samples, const float* noise, int noise_len, std::vector<float>& latents,
                         std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool loaded_ = false;
    int sample_rate_ = 44100;
};

}  // namespace basalt::models::ming
