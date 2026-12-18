// include/basalt/models/fishdrama3/voice.hpp - Drama 3 TTS loop: backbone + tower → codes → DAC wav.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/models/fishdrama3/dac_cuda.hpp"
#include "basalt/models/fishdrama3/tower_cuda.hpp"
#include "basalt/models/fishdrama3/tower_weights.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::models::fishdrama3 {

struct VoiceRequest {
    /// Prompt frames [rows * (1 + num_codebooks)] row-major. Text rows have codes 0; may end open on assistant voice.
    const int64_t* frames = nullptr;
    int n_prompt_rows = 0;
    int max_new_frames = 64;
    int64_t n_vocab = 252288;
    int n_embd = 2048;
    SamplingParams sampling{};
    uint64_t seed = 0;
    /// First PCM emit after this many new frames; 0 = only at the end (with emit_steady_frames).
    int emit_every_frames = 0;
    /// After the first emit, subsequent emits use this stride (0 = keep emit_every_frames).
    int emit_steady_frames = 0;
    /// Return true to stop early (serve STOP). Polled between frames.
    std::function<bool()> stop;
    /// Called with float mono PCM chunks. Return false to abort.
    std::function<bool(const float* pcm, int n)> emit;
};

struct VoiceResult {
    std::vector<Frame> frames;   // generated only (no prompt)
    std::vector<float> wav;      // 44.1 kHz mono (full, when emit is unset or for convenience)
    std::string finish;          // "eos" | "length" | "stop"
};

/// Prefill prompt rows (token path for non-semantic; embeddings override for semantic), then sample frames until EOS.
bool generate_voice(model::ModelSession& sess, TowerCuda& tower, const TowerWeights& tw, DacCuda& dac,
                    const VoiceRequest& req, VoiceResult& out, std::string& err);

}  // namespace basalt::models::fishdrama3
