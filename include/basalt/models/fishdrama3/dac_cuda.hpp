// include/basalt/models/fishdrama3/dac_cuda.hpp - device FP32 DAC decode (codes → 44.1 kHz mono).
#pragma once

#include "basalt/models/fishdrama3/dac_cpu.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::fishdrama3 {

/// GPU decode path for Fish Drama 3 codec. Encode stays on the host `DacCpu` (clone is not the stream hot path).
/// Weights are the same folded FP32 tensors uploaded after `DacCpu::load`.
class DacCuda {
public:
    DacCuda();
    ~DacCuda();
    DacCuda(const DacCuda&) = delete;
    DacCuda& operator=(const DacCuda&) = delete;

    /// Load codec via host fold, then upload decode weights. Falls back to CPU-only if CUDA is unavailable.
    bool load(const AudioPack& pack, std::string& err);

    /// Same contract as `DacCpu::from_indices`. Uses the GPU path when `ok()`, else the host decoder.
    bool from_indices(const int32_t* codes, int num_codebooks, int T, std::vector<float>& wav, std::string& err) const;

    /// Decode codes[:, 0:T] and return only the PCM for frames [t0, T). Full re-decode (legacy helper).
    bool decode_prefix(const int32_t* codes, int num_codebooks, int T, int t0, std::vector<float>& wav_tail,
                       std::string& err) const;

    /// Reset streaming state (conv histories + post WLT K/V). Call once per SPEAK / utterance.
    bool begin_stream(std::string& err);
    /// Decode only the next `n` frames (codebook-major [num_codebooks × n]); appends PCM of length n*frame_samples().
    bool push_frames(const int32_t* codes, int num_codebooks, int n, std::vector<float>& pcm, std::string& err);
    /// Enqueue decode on the DAC stream; call `poll_pcm` to collect. One chunk in flight.
    bool push_frames_async(const int32_t* codes, int num_codebooks, int n, std::string& err);
    /// Collect PCM from the last `push_frames_async`. If `wait` is false and not ready, leaves `pcm` empty and returns true.
    bool poll_pcm(std::vector<float>& pcm, bool wait, std::string& err);
    /// Frames already pushed in the current stream (0 after begin_stream).
    int stream_position() const;

    bool encode_wav(const float* pcm, int n_samples, std::vector<int32_t>& codes, int& T, std::string& err) const {
        return cpu_.encode_wav(pcm, n_samples, codes, T, err);
    }

    int sample_rate() const { return cpu_.sample_rate(); }
    int frame_samples() const { return cpu_.frame_samples(); }
    bool has_encoder() const { return cpu_.has_encoder(); }
    /// True when device weights and cuBLAS are ready (GPU decode will be used).
    bool ok() const { return ready_; }

private:
    struct Stream;

    bool ensure_blas(std::string& err) const;
    bool from_indices_gpu(const int32_t* codes, int num_codebooks, int T, std::vector<float>& wav,
                          std::string& err) const;
    bool push_frames_gpu(const int32_t* codes, int num_codebooks, int n, std::vector<float>& pcm, std::string& err);

    DacCpu cpu_;
    float* d_w_ = nullptr;
    size_t w_n_ = 0;
    float* d_cb_table_ = nullptr;   // folded quantizer tables [semantic + residual codebooks][latent_dim]
    int cb_rows_ = 0;
    mutable void* blas_ = nullptr;     // cublasHandle_t
    mutable void* stream_ = nullptr;   // cudaStream_t (non-blocking decode stream)
    bool ready_ = false;
    std::unique_ptr<Stream> st_;
};

}  // namespace basalt::models::fishdrama3
