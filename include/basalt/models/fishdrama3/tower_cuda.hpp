// include/basalt/models/fishdrama3/tower_cuda.hpp - GPU Fish Drama 3 audio-codebook tower.
#pragma once

#include "basalt/models/fishdrama3/tower_cpu.hpp"
#include "basalt/models/fishdrama3/tower_weights.hpp"

#include <cstdint>
#include <memory>
#include <random>
#include <string>

namespace basalt::models::fishdrama3 {

class TowerCuda;

/// One activated slot's decode step for the cross-slot batched tower path.
struct TowerBatchItem {
    TowerCuda* tower = nullptr;
    const float* logits = nullptr;
    int64_t vocab = 0;
    const float* hidden_d = nullptr;
    int position = 0;
    const Frame* prev = nullptr;
    const SamplingParams* sampling = nullptr;
    const int64_t* history = nullptr;
    int n_history = 0;
};

/// One teacher-forced prompt row for the batched tower prefill.
struct TowerPrefillItem {
    TowerCuda* tower = nullptr;
    const float* hidden_d = nullptr;
    int position = 0;
    const Frame* prev = nullptr;
    const Frame* next = nullptr;
};

/// Device implementation of FishOmniAudioDecoder's codebook tower (shared + residual layers).
/// Weights stay in the pack's BF16 layout on the GPU and products run through the shared BF16 GEMV
/// kernels; norms, RoPE, gated attention and the layer mix run as fused CUDA kernels. Falls back to
/// host `TowerCpu` when no CUDA device is available.
class TowerCuda {
public:
    TowerCuda();
    ~TowerCuda();
    TowerCuda(const TowerCuda&) = delete;
    TowerCuda& operator=(const TowerCuda&) = delete;

    /// Upload weights once (blob views stay in `w`, which must outlive this object until the next load).
    bool load(const TowerWeights& w, std::string& err);
    /// Another independent tower state (its own K/V cache, scratch and RNG) sharing the loaded weights.
    std::unique_ptr<TowerCuda> clone() const;
    /// Start a request: ensure the layer K/V caches hold `max_seq_len` positions and reset the sampler seed later.
    bool begin(int max_seq_len, std::string& err);
    void set_seed(uint64_t seed);

    bool prefill_row(const float* hidden_d, int position, const Frame& prev, const Frame& next, std::string& err);
    bool decode_step(const float* logits, int64_t vocab, const float* hidden_d, int position, const Frame& prev,
                     const SamplingParams& sampling, const int64_t* history, int n_history, Frame& out,
                     std::string& err);
    /// Split decode: launch the device work on this tower's stream without waiting;
    /// a later decode_step_collect waits and reads the sampled codes.
    bool decode_step_launch(const float* logits, int64_t vocab, const float* hidden_d, int position, const Frame& prev,
                            const SamplingParams& sampling, const int64_t* history, int n_history, std::string& err);
    bool decode_step_collect(Frame& out, std::string& err);
    /// Batched decode over slots that share the loaded weights: launch runs all `n` tokens through the
    /// tower as one n-row GEMM per layer (weights read once); collect waits once and returns each slot's frame.
    static constexpr int kMaxBatch = 16;
    static bool decode_batch_launch(const TowerBatchItem* items, int n, std::string& err);
    static bool decode_batch_collect(TowerCuda* const* towers, int n, Frame* out, std::string& err);
    /// Batched teacher-forced prefill rows (any mix of slots/positions) as one launch per layer. Async on the
    /// batch stream: ordering with the next decode_batch_launch is automatic; the rows' hidden sources and the
    /// next/prev frames are read on the host before this returns.
    static bool prefill_batch(const TowerPrefillItem* items, int n, std::string& err);
    /// Mix token embeddings already on the device with this frame's backbone codebook rows, into device `out`.
    bool mix_backbone(const float* text_d, const int64_t* ids, float* out_d, std::string& err);

    const AudioGeometry& geo() const { return geo_; }
    /// True when the device path is loaded and used (false: host fallback).
    bool ok() const { return ready_; }

private:
    struct Shared;
    struct Impl;

    const TowerWeights* w_ = nullptr;
    AudioGeometry geo_;
    TowerCpu cpu_;
    std::shared_ptr<Shared> shared_;
    std::unique_ptr<Impl> impl_;
    std::mt19937_64 rng_{0};
    bool ready_ = false;
    Frame pending_;                                 // partial frame from decode_step_launch

    bool prefill_row_gpu(const float* hidden_d, int position, const Frame& prev, const Frame& next, std::string& err);
    bool decode_step_gpu(const float* logits, int64_t vocab, const float* hidden_d, int position, const Frame& prev,
                         const SamplingParams& sampling, const int64_t* history, int n_history, Frame& out,
                         std::string& err);
    bool decode_step_launch_gpu(const float* logits, int64_t vocab, const float* hidden_d, int position, const Frame& prev,
                                const SamplingParams& sampling, const int64_t* history, int n_history, std::string& err);
    bool decode_step_collect_gpu(Frame& out, std::string& err);
};

}  // namespace basalt::models::fishdrama3
