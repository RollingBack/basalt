// src/models/qwen3tts/runtime.hpp - Qwen3-TTS 12Hz inference (Talker, code predictor, 12Hz codec decoder).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::qwen3tts {

struct SynthParams {
    std::string text;
    std::string speaker;
    std::string language = "Auto";
    std::string instruct;
    const float* reference_pcm = nullptr;   ///< Base voice-clone reference audio (mono)
    int reference_samples = 0;
    int reference_rate = 24000;
    std::string reference_transcript;       ///< Base ICL transcript
    int max_new_frames = 600;   ///< maximum code frames (12.5 fps); generation also stops on EOS
    float temperature = 0.9f;   ///< 0: greedy
    float top_p = 1.0f;
    int top_k = 50;
    uint64_t seed = 0;
    float repetition_penalty = 1.05f;
    bool codec_decode = true;
};

struct SynthOutput {
    std::vector<int32_t> codes;   ///< [frames * num_groups]
    int frames = 0;
    std::vector<float> pcm;       ///< mono float [-1, 1], 24000 Hz (empty when !codec_decode)
    int sample_rate = 24000;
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
    int num_groups() const { return num_groups_; }

    bool synthesize(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool loaded_ = false;
    int sample_rate_ = 24000;
    int num_groups_ = 16;
};

}  // namespace basalt::models::qwen3tts
