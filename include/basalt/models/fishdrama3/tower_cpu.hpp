// include/basalt/models/fishdrama3/tower_cpu.hpp - host FP32 reference for one Drama 3 audio-tower decode step.
#pragma once

#include "basalt/models/fishdrama3/tower_weights.hpp"

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace basalt::models::fishdrama3 {

/// One frame: [main, c0, c1, ..., c9] (width = 1 + num_codebooks).
struct Frame {
    std::vector<int64_t> ids;   // size 1 + num_codebooks
};

/// Sampling parameters of one decode step (Fish Drama 3 defaults).
struct SamplingParams {
    float temperature = 0.7f;
    int top_k = 30;
    float top_p = 0.7f;
};

/// Sample the main token over {eos} U [semantic_start, semantic_end] with the reference RAS retry.
bool sample_tower_main(const float* logits, int64_t vocab, const AudioGeometry& geo, const SamplingParams& sp,
                       std::mt19937_64& rng, const int64_t* history, int n_history, int64_t& main_id, std::string& err);
/// Sample one residual codebook token over the legal residual vocabulary.
bool sample_tower_residual(const float* logits, int legal, const SamplingParams& sp, std::mt19937_64& rng, int& code,
                           std::string& err);

/// CPU tower with per-layer KV caches. Weights stay BF16 in `TowerWeights`; math is FP32.
class TowerCpu {
public:
    TowerCpu();
    ~TowerCpu();
    TowerCpu(const TowerCpu&) = delete;
    TowerCpu& operator=(const TowerCpu&) = delete;

    bool init(const TowerWeights& w, int max_seq_len, std::string& err);
    void set_seed(uint64_t seed);

    /// Teacher-force one row into the caches (prefill). `prev` is frames[p], `next` is frames[p+1].
    bool prefill_row(const float* hidden_d, int position, const Frame& prev, const Frame& next, std::string& err);

    /// Sample one frame after `position` from backbone `logits` [vocab] and `hidden` [dim].
    /// Main token: top-k/top-p over eos+semantic band with the reference RAS retry; residual heads: top-k/top-p over
    /// the legal residual codebook. `history` holds the main tokens up to (and excluding) the frame being sampled.
    bool decode_step(const float* logits, int64_t vocab, const float* hidden_d, int position, const Frame& prev,
                     const SamplingParams& sampling, const int64_t* history, int n_history, Frame& out,
                     std::string& err);

    const AudioGeometry& geo() const { return geo_; }

private:
    struct Pool;

    struct LayerCache {
        std::vector<float> k, v;   // [max_seq][n_local][head_dim] flattened as [max][n_local * head_dim]
    };

    AudioGeometry geo_;
    const TowerWeights* w_ = nullptr;
    int max_seq_ = 0;
    int rotary_dim_ = 0;
    std::vector<LayerCache> shared_cache_, residual_cache_;
    std::unique_ptr<Pool> pool_;
    std::mt19937_64 rng_{0};

    bool layer_forward(const TowerLayerWeights& L, LayerCache& cache, const float* hidden_in, int position, int code,
                       bool semantic, const float* shared_extra /*nullable [dim]*/, float* hidden_out, std::string& err);
    bool attn_ffn(const TowerLayerWeights& L, LayerCache& cache, const float* x_d, int position, float* y_d,
                  std::string& err);
    void gemv(const Bf16Mat& W, const float* x, float* y);
};

}  // namespace basalt::models::fishdrama3
