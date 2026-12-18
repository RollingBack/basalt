// include/basalt/models/fishdrama3/tower_weights.hpp - host views over the pack's audio_tower section.
#pragma once

#include "basalt/models/fishdrama3/audio_meta.hpp"
#include "basalt/models/fishdrama3/pack.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::fishdrama3 {

/// One BF16 matrix as stored: row-major `[rows, cols]` uint16 bit patterns (IEEE BF16).
struct Bf16Mat {
    const uint16_t* data = nullptr;
    int64_t rows = 0, cols = 0;
};

struct TowerLayerWeights {
    Bf16Mat embed;   // semantic_embedding or codebook_embedding [V, D]
    Bf16Mat enorm;   // [D] stored as [1,D] or [D] — cols==1 means vector
    Bf16Mat hnorm;
    Bf16Mat eh_proj;   // [D, 2D]
    Bf16Mat attn_norm, ffn_norm, final_norm;
    Bf16Mat wqkv;   // [2*q_w + 2*kv_w, D]
    Bf16Mat wo;     // [D, q_w]
    Bf16Mat q_norm, k_norm;   // [H]
    Bf16Mat w1, w3;   // [I, D]
    Bf16Mat w2;       // [D, I]
};

/// Host-resident audio tower: one allocation for the whole section, named views for the 4+9 layers.
struct TowerWeights {
    AudioGeometry geo;
    std::vector<uint8_t> blob;   // full audio_tower section
    Bf16Mat codebook_embeddings;   // [num_codebooks * V, D]
    std::vector<TowerLayerWeights> shared;     // size shared_layers
    std::vector<TowerLayerWeights> residual;   // size codebook_layers
    std::vector<Bf16Mat> heads;                // size codebook_layers, [V, D]

    /// Read the whole `audio_tower` section into `blob` and bind views. False with `err` on layout/IO failure.
    bool load(const AudioPack& pack, std::string& err);
};

}  // namespace basalt::models::fishdrama3
