// src/models/voxcpm2/runtime.hpp - VoxCPM2 inference (MiniCPM4 base LM + residual acoustic LM, local feature
// encoder, local flow-matching DiT, 48 kHz AudioVAE codec).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::voxcpm2 {

struct SynthParams {
    std::string text;
    const float* reference_pcm = nullptr; ///< prompt waveform (continuation mode); null: zero-shot
    int reference_samples = 0;
    int reference_rate = 16000;
    std::string reference_transcript; ///< continuation prompt text, prepended to `text`
    int max_new_frames = 2000;        ///< maximum generated patches (each 1920 output samples)
    int max_gen_steps = 0;            ///< test override; 0: max_new_frames
    int n_timesteps = 10;
    float inference_cfg = 2.0f;
    int min_gen_steps = 2;
    uint64_t seed = 0;                ///< 0: default seed (1986)
    bool debug_capture = false;       ///< test: capture the prefill lm/residual/dit hiddens of the first step
};

struct SynthOutput {
    std::vector<int32_t> codes;   ///< empty
    int frames = 0;               ///< generated patches
    std::vector<float> pcm;       ///< mono float, 48000 Hz
    int sample_rate = 48000;
    std::vector<float> latents;   ///< generated latent patches [frames * 4 * 64]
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
    int num_groups() const { return latent_dim_; }
    int latent_dim() const { return latent_dim_; }
    int patch_size() const { return patch_size_; }

    bool synthesize(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop,
                    std::string& err);
    /// VAE encode of 16 kHz mono samples (padded left to a multiple of patch * hop): (steps, 64) rows,
    /// n_latents = steps (patches * patch_size).
    bool encode_waveform(const float* wav, int samples, int rate, std::vector<float>& latents, int& n_latents,
                         std::string& err);
    /// VAE decode of (steps, 64) latent rows: full 48 kHz waveform (steps * decode_hop samples).
    bool decode_latents(const float* latents, int steps, std::vector<float>& pcm, std::string& err);
    /// The prefill hiddens captured by the last synthesize with SynthParams::debug_capture
    /// (test parity hook): each 2048 floats; false when nothing was captured.
    bool debug_hiddens(std::vector<float>& lm, std::vector<float>& res, std::vector<float>& dit) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool loaded_ = false;
    int sample_rate_ = 48000;
    int latent_dim_ = 64;
    int patch_size_ = 4;
};

}  // namespace basalt::models::voxcpm2
