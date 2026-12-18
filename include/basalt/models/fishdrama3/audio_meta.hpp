// include/basalt/models/fishdrama3/audio_meta.hpp - fishdrama3.audio.* geometry from pack GGUF meta.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <string>

namespace basalt::models::fishdrama3 {

/// Drama 3 audio-tower / codec loop geometry. Packs converted before the tower-geometry keys land fall back
/// to the released Drama 3 config.json constants.
struct AudioGeometry {
    int sample_rate = 44100;
    int frame_samples = 2048;
    int num_codebooks = 10;
    int shared_layers = 4;
    int codebook_layers = 9;   // num_codebooks - 1
    int dim = 2048;
    int text_dim = 2048;
    int hidden_dim = 4096;
    int intermediate_size = 6144;
    int n_head = 16;
    int n_local_heads = 2;
    int head_dim = 256;
    float rope_base = 1e7f;
    float rotary_percent = 0.25f;
    float norm_eps = 1e-6f;
    int codebook_vocab = 4096;
    int residual_codebook = 1024;
    int vq_backbone_codebooks = 1;
    int64_t semantic_start_token = 248099;
    int64_t semantic_end_token = 252194;
    int64_t pad_token = 248076;
    int64_t eos_token = 248046;
};

/// Read `fishdrama3.audio.*`. Missing keys keep the Drama 3 defaults.
AudioGeometry audio_geometry(const GgufFile& g);
/// Same keys from pack `meta.gguf_kv` (avoids opening a GgufFile).
AudioGeometry audio_geometry(const core::Json& gguf_kv);

/// One-line describe for load logs.
std::string describe_audio(const AudioGeometry& a);

}  // namespace basalt::models::fishdrama3
