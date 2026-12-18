// include/basalt/models/fishdrama3/dac_cpu.hpp - host FP32 DAC decode: codes → 44.1 kHz mono.
#pragma once

#include "basalt/models/fishdrama3/pack.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::fishdrama3 {

/// Fish Drama 3 codec: decode (from_indices) and encode (wav → codes) on host FP32.
/// Weights are folded weight_norm → plain conv at load.
class DacCuda;

class DacCpu {
public:
    /// Read the pack's `codec` section, fold weight_norm, bind encode + decode tensors.
    bool load(const AudioPack& pack, std::string& err);

    /// `codes` is [num_codebooks][T] row-major (10 × T for Drama 3): codebook0 = semantic, 1..9 = residual.
    /// Writes mono float samples at `geo.sample_rate` into `wav` (cleared first).
    bool from_indices(const int32_t* codes, int num_codebooks, int T, std::vector<float>& wav, std::string& err) const;

    /// Encode mono float PCM at `sample_rate_` into codes [num_codebooks × T] (codebook-major). Pads to a
    /// multiple of frame_length (= hop 512 × 4 = 2048) like Fish DAC.encode.
    bool encode_wav(const float* pcm, int n_samples, std::vector<int32_t>& codes, int& T, std::string& err) const;

    int sample_rate() const { return sample_rate_; }
    int frame_samples() const { return frame_samples_; }
    bool has_encoder() const { return encoder_bound_; }

    // Nested weight views: public so DacCuda's translation unit can walk them (friend alone is not enough).
    struct Tensor {
        size_t off = 0;
        int64_t n0 = 0, n1 = 0, n2 = 0;   // dims; n2=0 for 2D, n1=n2=0 for 1D
        int64_t numel() const {
            int64_t n = n0;
            if (n1) n *= n1;
            if (n2) n *= n2;
            return n;
        }
        const float* data(const std::vector<float>& pool) const { return pool.data() + off; }
    };
    struct PostLayer {
        Tensor wqkv, wo;           // [3072,1024], [1024,1024]
        Tensor w1, w3, w2;         // [3072,1024]×2, [1024,3072]
        Tensor attn_norm, ffn_norm;
        Tensor attn_scale, ffn_scale;   // LayerScale gamma [1024]
    };
    struct UpsampleStage {
        Tensor t_w, t_b;   // transpose conv [in, out, k] PyTorch layout
        Tensor gamma;
        Tensor dw_w, dw_b;
        Tensor norm_w, norm_b;
        Tensor pw1_w, pw1_b, pw2_w, pw2_b;
    };
    struct Conv1d {
        Tensor w, b;   // [out,in,k], [out]
        int stride = 1, dilation = 1;
        bool transpose = false;
    };
    struct ResidualUnit {
        Tensor alpha0, alpha1;
        Conv1d conv7, conv1;
    };
    struct DecoderBlock {
        Tensor snake_alpha;
        Conv1d up;   // transpose
        ResidualUnit ru[3];
    };

private:
    friend class DacCuda;

    int sample_rate_ = 44100;
    int frame_samples_ = 2048;
    int latent_dim_ = 1024;
    int semantic_size_ = 4096;
    int residual_size_ = 1024;
    int codebook_dim_ = 8;
    int n_residual_ = 9;

    std::vector<uint8_t> blob_;   // full codec section (source for views)
    std::vector<float> folded_;   // folded/owned FP32 weights contiguous

    // RVQ codebooks + out_proj (1×1 conv folded).
    Tensor sem_codebook_;                 // [4096, 8]
    Tensor sem_out_w_, sem_out_b_;        // [1024, 8, 1], [1024]
    std::vector<Tensor> res_codebook_;    // 9 × [1024, 8]
    std::vector<Tensor> res_out_w_, res_out_b_;

    // post_module WindowLimitedTransformer (8 layers, dim 1024, window 128).
    Tensor post_norm_;
    std::vector<PostLayer> post_;

    // upsample: 2 × (ConvTranspose stride 2 + ConvNeXt)
    std::vector<UpsampleStage> up_;

    // decoder.model: first conv, 4 DecoderBlocks, final Snake+conv+tanh
    Conv1d dec0_;
    DecoderBlock dec_blocks_[4];
    Tensor dec_final_alpha_;
    Conv1d dec_final_;

    // ---- encode path ----
    bool encoder_bound_ = false;
    int hop_length_ = 512;          // prod(encoder_rates) = 2*4*8*8
    int frame_length_ = 2048;       // hop * 4
    Conv1d enc0_;                   // 1 → 64, k=7
    struct EncResidual {
        Tensor alpha0, alpha1;
        Conv1d conv7, conv1;
    };
    struct EncBlock {
        EncResidual ru[3];
        Tensor snake_alpha;
        Conv1d down;   // stride conv
        bool has_tf = false;
        Tensor tf_norm;
        std::vector<PostLayer> tf;   // WindowLimitedTransformer (dim 1024)
    };
    EncBlock enc_blocks_[4];
    Tensor enc_final_alpha_;
    Conv1d enc_final_;   // 1024 → 1024, k=3

    // quantizer.downsample (2 × stride-2 + ConvNeXt) + pre_module (8L WLT)
    struct DownStage {
        Conv1d conv;   // plain weight (no WN)
        Tensor gamma, dw_w, dw_b, norm_w, norm_b, pw1_w, pw1_b, pw2_w, pw2_b;
    };
    DownStage down_[2];
    Tensor pre_norm_;
    std::vector<PostLayer> pre_;

    // VQ in_proj (folded WN 1024→8)
    Tensor sem_in_w_, sem_in_b_;
    std::vector<Tensor> res_in_w_, res_in_b_;

    bool bind(const AudioPack& pack, std::string& err);
    bool bind_encoder(const AudioPack& pack, std::string& err);
    Tensor take(std::vector<float>& pool, const float* src, int64_t n0, int64_t n1 = 0, int64_t n2 = 0);
    bool fold_wn(const AudioPack& pack, const std::string& prefix, Tensor& w, Tensor& b, std::string& err);
    bool fold_wn_param(const AudioPack& pack, const std::string& prefix, Tensor& w, Tensor& b, std::string& err);
    bool load_f32(const AudioPack& pack, const std::string& name, std::vector<float>& out, std::vector<int64_t>& shape,
                  std::string& err) const;
    bool load_plain_conv(const AudioPack& pack, const std::string& prefix, Conv1d& c, int stride, std::string& err);
    bool run_post_like(const std::vector<PostLayer>& layers, const Tensor& norm, std::vector<float>& x /*[T,D]*/, int T,
                       int window, std::string& err) const;
};

/// Write little-endian 16-bit PCM wav (mono).
bool write_wav_s16(const std::string& path, const float* samples, int n, int sample_rate, std::string& err);

}  // namespace basalt::models::fishdrama3
