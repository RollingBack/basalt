// src/models/cosyvoice2/runtime.hpp - CosyVoice2 inference runtime: zero-shot and preset-speaker TTS over the
// CUDA networks, with the CPU reference path retained for correctness and fallback.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::cosyvoice2 {

struct SynthParams {
    std::string text;
    std::string prompt_text;             // zero-shot prompt transcript
    const float* prompt_pcm = nullptr;   // prompt waveform (mono float)
    int prompt_samples = 0;
    int prompt_rate = 16000;             // native sample rate of prompt_pcm
    int speaker = -1;                    // >=0: preset speaker index from spk2info (overrides prompt audio)
    int max_new_tokens = 0;              // 0: 20 * text token count
    uint64_t seed = 0;                   // 0: 1986
    bool debug_capture = false;
};

struct SynthOutput {
    std::vector<int32_t> speech_tokens;
    std::vector<float> mel;              // [80 * frames] channel-major
    int mel_frames = 0;
    std::vector<float> pcm;              // 24 kHz mono
    int sample_rate = 24000;
    // debug captures (only when SynthParams::debug_capture)
    std::vector<float> spk_embedding;    // [192]
    std::vector<float> prompt_feat;      // [M1 * 80]
    std::vector<float> whisper_mel;      // [128 * T]
    std::vector<float> llm_hidden;       // [steps * 896]
    std::vector<float> flow_mel;         // same as mel
    std::vector<float> hift_audio;       // same as pcm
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
    bool cuda_available() const;
    bool loaded() const { return loaded_; }
    int sample_rate() const { return 24000; }

    bool synthesize(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop,
                    std::string& err);
    /// CUDA network path; the CPU synthesize above remains the reference/fallback.
    bool synthesize_cuda(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop,
                         std::string& err);
    /// Preset speaker index from spk2info for a speaker name, or -1 when unknown.
    int speaker_index(const std::string& name) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool loaded_ = false;
};

}  // namespace basalt::models::cosyvoice2
